from pathlib import Path
import pandas as pd,numpy as np
from scipy.special import expit,logit
from scipy.stats import rankdata
import json,hashlib
out=Path(__file__).resolve().parent
root=out.parent
src=root/'SkinGuard_C_replay_9B/calibrated.csv'
x=pd.read_csv(src,float_precision='round_trip').sort_values('id')
truth=pd.read_csv(root/'SkinGuard_latest_phase9/phase10/cv5_651_predictions.csv').set_index('DDI_ID').loc[x.id]
y=x.y.to_numpy(bool);g=truth.skin_tone.to_numpy();fold=x.fold.to_numpy()
assert len(x)==x.id.nunique()==651 and x.role.eq('E').all() and np.array_equal(y,truth.malignant)
assert np.isfinite(x.to_numpy()[:,3:].astype(float)).all()
assert [(sum(g==i),sum((g==i)&y)) for i in [12,34,56]]==[(204,45),(240,73),(207,48)]
B,Q,V,off,cut,p1,p2,c1,c2=x[['B','Q','M2','offset','cut','p1','p2','cut1','cut2']].to_numpy().T
out=Path(__file__).parent
# 1 basis point. Include every grid value, merge adjacent identical classifications/routes.
rows=[]
for fc in (1,0):
 t,lo,hi=[expit(logit(u)+fc*off) for u in (cut,.35,.65)]
 slope=(Q-B)/10000
 for iv in range(500,2001):
  intercept=B+iv/10000*(V-B)
  crossings=np.vstack((t-intercept,lo-intercept,hi-intercept,t-B))
  roots=np.divide(crossings,slope,out=np.full_like(crossings,-1.),where=slope!=0)
  uq=np.unique(np.r_[0,501,np.ceil(roots[(roots>=0)&(roots<=500)]).astype(int),np.floor(roots[(roots>=0)&(roots<=500)]).astype(int)+1])
  start=uq[:-1,None]
  raw=intercept+slope*start
  h=raw>=t;ok=h==y;gray=(raw>=lo)&(raw<=hi)
  d=dict(FairCal=fc,V_bp=iv,Q_start_bp=uq[:-1],Q_end_bp=uq[1:]-1,correct=ok.sum(1),fn=(~h&y).sum(1),fp=(h&~y).sum(1),fixed=(ok&~ok[0]).sum(1),harmed=(~ok&ok[0]).sum(1))
  for i in (12,34,56):
   d['fn'+str(i)]=(~h&y&(g==i)).sum(1)
   d['fp'+str(i)]=(h&~y&(g==i)).sum(1)
  for tag,one in [('gray',gray),('extra',gray|(h!=((B+slope*start)>=t)))]:
   two=one&(p1>=.35)&(p1<=.65);auto=~(two&(p2>=.35)&(p2<=.65))
   final=np.where(two,p2>=c2,np.where(one,p1>=c1,h));both=auto&auto[0]
   for metric,val in [('p1',one),('p2',two),('auto',auto),('correct',auto&(final==y)),('fn',auto&~final&y),('fp',auto&final&~y),('common',both),('fixed',both&(final==y)&(final[0]!=y)),('harmed',both&(final!=y)&(final[0]==y))]:
    d[tag+'_'+metric]=val.sum(1)
  rows.append(pd.DataFrame(d))
r=pd.concat(rows,ignore_index=True)
r['n']=r.Q_end_bp-r.Q_start_bp+1
assert r.n.sum()==2*501*1501
r['accuracy']=r.correct/651
s=np.array([1-r['fn'+str(i)].values/n for i,n in [(12,45),(34,73),(56,48)]])
r['gap']=np.ptp(s,axis=0);r['worst']=s.min(0)
b=pd.read_csv(out/'M2_fine.csv').query('Q_pct<=5 and 5<=V_pct<=20').copy()
b['V_bp']=(100*b.V_pct).round().astype(int)
m=b.merge(r,on=['V_bp','FairCal'],suffixes=('','_new'))
m=m[(m.Q_start_bp<=m.Q_pct*100)&(m.Q_end_bp>=m.Q_pct*100)]
assert len(m)==len(b)
for k in r.columns:
 if k+'_new' in m:np.testing.assert_allclose(m[k],m[k+'_new'],atol=1e-8)
print('verified',len(m),'rows',len(r),r.n.sum())
r.to_csv(out/'M2_dense_intervals.csv.gz',index=False,float_format='%.9g')
stats=[]
for fc in [1,0]:
 for low,high in [(500,999),(1000,1500),(1501,2000)]:
  a=r[(r.FairCal==fc)&r.V_bp.between(low,high)]
  base=a[a.Q_start_bp==0].set_index('V_bp')
  for q in (0,100,200,300,400,500):
   z=a[(a.Q_start_bp<=q)&(a.Q_end_bp>=q)].set_index('V_bp')
   change=z-base
   noharm=(change[['fn12','fn34','fn56']]<=0).all(axis=1)
   stats.append([fc,low,high,q,len(z),z.correct.min(),z.correct.max(),z.fn.min(),z.fn.max(),(change.correct>0).sum(),(change.fn>0).sum(),((change.correct>0)&noharm).sum(),(change.extra_fn>0).sum()])
t=pd.DataFrame(stats,columns='fair vlow_bp vhigh_bp q_bp n min_correct max_correct min_fn max_fn gain more_fn gain_no_group_fn_increase extra_more_fn'.split())
t.to_csv(out/'dense_summary.csv',index=False)
print(t[(t.fair==1)&(t.vlow_bp==1000)].to_string(index=False))
a=r[(r.FairCal==1)&(r.V_bp==1500)]
print(a.groupby(['correct','fn','fp']).agg({'Q_start_bp':'min','Q_end_bp':'max'}))

