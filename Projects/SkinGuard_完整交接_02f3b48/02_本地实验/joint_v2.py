"""Offline exploratory P0 scan. No fitting or threshold selection."""
from pathlib import Path
import numpy as np,pandas as pd
from scipy.special import expit,logit
root=Path(__file__).resolve().parents[1]
d=root/'SkinGuard_latest_phase9/.runtime/experiments/campus_v2_pair60'
groups=(12,34,56)
def grid(x,k,fc,step):
 b,q,v=x.B.values,x.Q.values,x['V_'+k].values
 t=expit(logit(x.cut.values)+fc*x.offset.values)
 g=x.skin_tone.values;y=x.y.values.astype(bool)
 weights=np.stack([((g==j)&y).astype(int) for j in groups]+[((g==j)&~y).astype(int) for j in groups],1)
 slope=(q-b)/10000
 frames=[]
 for iv in range(0,10001,step):
  lim=10000-iv
  a=b+iv/10000*(v-b)
  if step==100:
   start=np.arange(0,lim+1,step)
   end=start
  else:
   r=np.divide(t-a,slope,out=np.full_like(t,-1.),where=slope!=0)
   m=np.floor(r[(r>=0)&(r<=lim)]).astype(int)
   edges=np.unique(np.r_[0,m,m+1,lim+1])
   start,end=edges[:-1],edges[1:]-1
  h=a+start[:,None]*slope>=t
  if step==1:
   assert np.array_equal(h,a+end[:,None]*slope>=t)
   keep=np.r_[True,np.any(h[1:]!=h[:-1],axis=1)]
   start,h=start[keep],h[keep]
   end=np.r_[start[1:]-1,lim]
  errors=(h!=y)@weights
  frames.append(np.column_stack((np.full(len(start),iv),start,end,lim-end,lim-start,errors)))
 z=pd.DataFrame(np.vstack(frames),columns='V_bp Q_min Q_max B_min B_max fn12 fn34 fn56 fp12 fp34 fp56'.split())
 z['fn']=z.fn12+z.fn34+z.fn56;z['fp']=z.fp12+z.fp34+z.fp56
 z['correct']=len(x)-z.fn-z.fp
 z['worst_group_fn']=z[['fn12','fn34','fn56']].max(axis=1)
 z['n']=z.Q_max-z.Q_min+1
 assert z.n.sum()==(10000//step+1)*(10000//step+2)//2
 return z
def check(c,z):
 a=z[z.V_bp%100==0]
 idx=np.searchsorted((a.V_bp*10001+a.Q_min).values,(c.V_bp*10001+c.Q_min).values,side='right')-1
 assert (a.Q_max.values[idx]>=c.Q_min.values).all()
 for col in ['V_bp','correct','fn12','fn34','fn56','fp12','fp34','fp56']:
  assert np.array_equal(a[col].values[idx],c[col].values)
def run(x):
 regions=[]
 for k in ['single','five']:
  for fc in (1,0):
   name=k+'_fair'+str(fc)
   c=grid(x,k,fc,100)
   c.to_csv(d/(name+'_coarse.csv'),index=False)
   z=grid(x,k,fc,1)
   check(c,z)
   z.to_csv(d/(name+'_fine.csv.gz'),index=False,compression=dict(method='gzip',compresslevel=1))
   print(name,len(c),len(z),z.n.sum())
   for ql,qh in [(0,0),(1,199),(200,300),(301,500),(501,1000),(1001,2000),(2001,3000),(3001,10000)]:
    for vl,vh in [(0,0),(1,499),(500,999),(1000,1500),(1501,2000),(2001,3000),(3001,10000)]:
     a=z[(z.Q_max>=ql)&(z.Q_min<=qh)&z.V_bp.between(vl,vh)]
     if not len(a):continue
     n=np.minimum(a.Q_max,qh)-np.maximum(a.Q_min,ql)+1
     row=dict(arm=k,fair=fc,qlo=ql,qhi=min(qh,10000-vl),vlo=vl,vhi=min(vh,10000-ql),blo=max(0,10000-qh-vh),bhi=10000-ql-vl,n=n.sum())
     for col in ['correct','fn','fp','fn12','fn34','fn56','worst_group_fn']:
      row[col+'_min']=a[col].min();row[col+'_max']=a[col].max();row[col+'_mean']=np.average(a[col],weights=n)
     regions.append(row)
 r=pd.DataFrame(regions)
 assert r.n.sum()==4*50015001
 r.to_csv(d/'regions.csv',index=False)
if __name__=='__main__':run(pd.read_csv(d/'scan_ready.csv',float_precision='round_trip'))

