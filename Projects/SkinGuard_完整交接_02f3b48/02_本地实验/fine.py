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
qs=np.arange(61)/200
rows=[];paired=[];boot=[]
def sumrow(z):return z.sum(axis=-1)
def diff(a,b):
 return dict(fixed=sumrow(a&~b),harmed=sumrow(~a&b),net=sumrow(a)-sumrow(b))
def ci(a,b):
 delta=a.astype(int)-b.astype(int);rng=np.random.default_rng(42)
 draws=np.zeros(5000)
 for k in range(5):
  d=delta[fold==k];draws+=rng.choice(d,(5000,len(d))).sum(1)
 return np.percentile(draws,[2.5,97.5])
for iv in range(61):
 v=iv/200
 z=logit((1-qs[:,None]-v)*B+qs[:,None]*Q+v*V)
 for fair in [1,0]:
  p=expit(z-fair*off)
  h=p>=cut;ok=h==y
  base=expit(logit((1-qs[:,None])*B+qs[:,None]*Q)-fair*off)>=cut
  gray=(p>=.35)&(p<=.65)
  d=dict(B_pct=(200-iv-np.arange(61))/2,Q_pct=qs*100,V_pct=iv/2,FairCal=fair,
   correct=sumrow(ok),accuracy=ok.mean(1),fn=sumrow(~h&y),fp=sumrow(h&~y),sens=h[:,y].mean(1),spec=(~h[:,~y]).mean(1),
   auc=(rankdata(p,axis=1)[:,y].sum(1)-166*167/2)/(166*485),brier=((p-y)**2).mean(1),**diff(ok,ok[0]),
   recovered=sumrow(h&~h[0]&y),new_fn=sumrow(~h&h[0]&y),gray=sumrow(gray))
  for i in [12,34,56]:
   mask=g==i
   d['sens'+str(i)]=h[:,mask&y].mean(1);d['acc'+str(i)]=ok[:,mask].mean(1)
   d['fn'+str(i)]=sumrow(~h&mask&y);d['fp'+str(i)]=sumrow(h&mask&~y)
  ss=np.array([d['sens'+str(i)] for i in [12,34,56]])
  d['gap']=np.ptp(ss,axis=0);d['worst']=ss.min(0)
  for route,one in [('gray_',gray),('extra_',gray|(h!=base))]:
   two=one&(p1>=.35)&(p1<=.65);auto=~(two&(p2>=.35)&(p2<=.65))
   final=np.where(two,p2>=c2,np.where(one,p1>=c1,h));both=auto&auto[0]
   vals=dict(p1=sumrow(one),p2=sumrow(two),handoff=sumrow(~auto),auto=sumrow(auto),correct=sumrow(auto&(final==y)),fn=sumrow(auto&~final&y),fp=sumrow(auto&final&~y),common=sumrow(both),**diff((final==y)&both,(final[0]==y)&both))
   d.update({route+k:t for k,t in vals.items()})
  if iv in (0,10,20,30,40,50,60):
   for j in [4,10,20]:
    for name,a,b in [('correct',ok[j],ok[0]),('FN',~h[j]&y,~h[0]&y)]:
     lo,hi=ci(a,b);boot.append([fair,iv/2,j/2,name,int(sum(a))-int(sum(b)),lo,hi])
  if fair: old=ok;oh=h
  else:paired.append(pd.DataFrame(dict(Q_pct=np.arange(61)/2,V_pct=iv/2,**diff(ok,old),delta_fn=sumrow(~h&y)-sumrow(~oh&y))))
  rows.append(pd.DataFrame(d))
data=pd.concat(rows,ignore_index=True);data.Q_pct=data.Q_pct.round(1)
assert len(data)==7442
for fc,it,target in [(1,15,(500,87,64,482,481)),(1,0,(491,86,74,478,478)),(0,15,(501,88,62,485,None))]:
 row=data.query('FairCal==@fc and Q_pct==5 and V_pct==@it').iloc[0]
 assert all(b is None or row[a]==b for a,b in zip(['correct','fn','fp','gray_correct','extra_correct'],target))
assert (data.correct+data.fn+data.fp==651).all()
old=pd.read_csv(out/'M2_fixed_grid_descriptive_only.csv')
t=data[data.FairCal==1].merge(old,on=['Q_pct','V_pct'],suffixes=('','_old'))
assert len(t)==36
for col in ['auc','correct','fn','fp']:np.testing.assert_allclose(t[col],t[col+'_old'])
data.to_csv(out/'M2_fine.csv',index=False,float_format='%.9g')
pd.concat(paired).to_csv(out/'fair_off_minus_on.csv',index=False)
pd.DataFrame(boot,columns=['FairCal','V_pct','Q_pct','metric','delta','lo','hi']).to_csv(out/'Q_intervals.csv',index=False)
print(hashlib.sha256(src.read_bytes()).hexdigest())
print(data.query('V_pct==15 and Q_pct in [0,2,5,10,15,20,30]')[['FairCal','Q_pct','correct','fn','fp','auc','fixed','harmed','recovered','new_fn','fn12','fn34','fn56','gap','gray_net','extra_net']].round(4).to_string(index=False))

