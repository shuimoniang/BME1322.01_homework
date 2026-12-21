from pathlib import Path
import numpy as np, pandas as pd
from scipy.special import expit, logit
import joint_v2 as j

d=j.d
x=pd.read_csv(d/'scan_ready.csv',float_precision='round_trip')

def qualify(z, base):
 return (z.correct>=base.correct)&(z.fn<=base.fn)&(z.worst_group_fn<=base.worst_group_fn)

def pair(v,q,fc):
 b=10000-v-q
 t=expit(logit(x.cut.to_numpy())+fc*x.offset.to_numpy())
 y=x.y.to_numpy(bool)
 def predict(k):
  return x.B.to_numpy()+(v/10000)*(x['V_'+k].to_numpy()-x.B.to_numpy())+(q/10000)*(x.Q.to_numpy()-x.B.to_numpy())>=t
 s,f=predict('single'),predict('five')
 a=s==y;c=f==y
 row=dict(fair=fc,V_bp=v,Q_bp=q,B_bp=b,fixed=int((~a&c).sum()),harmed=int((a&~c).sum()))
 for g in j.groups:
  m=x.skin_tone.to_numpy()==g
  row['fixed_'+str(g)]=int((~a&c&m).sum());row['harmed_'+str(g)]=int((a&~c&m).sum())
 return row

def main():
 j.run(x)
 summary=[];pairs=[]
 for fc in (0,1):
  for k in ('single','five'):
   name=k+'_fair'+str(fc)
   c=pd.read_csv(d/(name+'_coarse.csv'))
   z=pd.read_csv(d/(name+'_fine.csv.gz'))
   base=c[(c.V_bp==0)&(c.Q_min==0)].iloc[0]
   good=c[qualify(c,base)].copy();good.to_csv(d/(name+'_coarse_qualified.csv'),index=False)
   fine=z[qualify(z,base)].copy();fine.to_csv(d/(name+'_fine_qualified_segments.csv.gz'),index=False,compression=dict(method='gzip',compresslevel=1))
   row=dict(arm=k,fair=fc,base_correct=int(base.correct),base_fn=int(base.fn),base_fp=int(base.fp),base_worst_group_fn=int(base.worst_group_fn),coarse_points=len(good),fine_points=int(fine.n.sum()))
   for prefix,a in [('coarse',good),('fine',fine)]:
    if len(a):
     for col in ('V_bp','Q_min','B_min','correct','fn','fp','fn12','fn34','fn56','fp12','fp34','fp56'):
      row[prefix+'_'+col+'_min']=int(a[col].min());row[prefix+'_'+col+'_max']=int(a[col].max())
     row[prefix+'_Q_max_max']=int(a.Q_max.max());row[prefix+'_B_max_max']=int(a.B_max.max())
   summary.append(row)
  # Every qualifying coarse weight from either arm, with both predictions paired.
  a=pd.read_csv(d/('single_fair%d_coarse_qualified.csv'%fc));b=pd.read_csv(d/('five_fair%d_coarse_qualified.csv'%fc))
  weights=pd.concat([a[['V_bp','Q_min']],b[['V_bp','Q_min']]]).drop_duplicates()
  pairs.extend(pair(int(r.V_bp),int(r.Q_min),fc) for r in weights.itertuples())
 pd.DataFrame(summary).to_csv(d/'qualified_summary.csv',index=False)
 pd.DataFrame(pairs).to_csv(d/'paired_qualified_coarse.csv',index=False)
 print('Analysis complete; qualified intervals and paired coarse weights saved',flush=True)
if __name__=='__main__':main()
