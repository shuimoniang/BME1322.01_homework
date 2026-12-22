from pathlib import Path
import sys,json,os
import numpy as np,pandas as pd
from scipy.special import expit,logit
from sklearn.metrics import roc_auc_score
root=Path(os.environ.get('SKINGUARD_PROJECT',Path.cwd())).resolve(); out=Path(__file__).resolve().parent
sys.path.insert(0,str(root/'src'))
from skinguard.phase11_data import load_clean_split,design,WORK,GROUPS
from skinguard.phase11_fit import fit_model,linear_params,apply_linear,operating_point,offsets,fair

def scan(p,t,y,weights,fold,kind):
 rows=[]
 for start in range(0,len(weights),512):
  w=weights[start:start+512]; alpha=t@w.T
  mix=np.clip(p[:,1,None]+alpha*(p[:,0,None]-p[:,1,None]),1e-12,1-1e-12)
  loss=-(y[:,None]*np.log(mix)+(1-y[:,None])*np.log1p(-mix)).mean(axis=0)
  rows.append(pd.DataFrame(dict(fold=fold,kind=kind,w12=w[:,0],w34=w[:,1],w56=w[:,2],logloss=loss)))
 return pd.concat(rows,ignore_index=True)

def main():
 df=load_clean_split();y=df.y.to_numpy();g=df.skin_str.to_numpy(); ids=df.DDI_ID.to_numpy(); allpred=[];locks=[];traces=[]
 v=np.arange(30,71)/100
 dynamic=np.stack(np.meshgrid(v,v,v,indexing='ij'),-1).reshape(-1,3)
 fixed=np.repeat((np.arange(101)/100)[:,None],3,axis=1)
 for name,f,c,d,e,inner in list(design(df))[:5]:
  bank=np.load(WORK/name/'vision.npz');p=expit(bank['heads'][:,[1,3]]);tone=bank['tones'];est=np.asarray(GROUPS)[tone.argmax(axis=1)]
  assert np.isfinite(p).all() and np.isfinite(tone).all() and np.allclose(tone.sum(1),1)
  curves=[]
  for kind,ws in [('fixed',fixed),('dynamic',dynamic)]:
   tab=scan(p[f],tone[f],y[f],ws,name,kind);curves.append(tab);traces.append(tab)
  selections={}
  for tab in curves:
   kind=tab.kind.iloc[0];a=tab if kind=='fixed' else tab[tab[['w12','w34','w56']].ge(.45).all(axis=1)&tab[['w12','w34','w56']].le(.55).all(axis=1)]
   selections[kind if kind=='fixed' else 'dynamic_narrow']=a.loc[a.logloss.idxmin(),['w12','w34','w56']].to_numpy(float)
   if kind=='dynamic':selections['dynamic']=tab.loc[tab.logloss.idxmin(),['w12','w34','w56']].to_numpy(float)
   if kind=='fixed':
    narrow=tab[tab.w12.between(.45,.55)]; selections['fixed_narrow']=narrow.loc[narrow.logloss.idxmin(),['w12','w34','w56']].to_numpy(float)
  arms={'resnet':np.ones(3),'vit':np.zeros(3),'equal':np.full(3,.5),**selections}
  for arm,w in arms.items():
   mix=np.clip(p[:,1]+(tone@w)*(p[:,0]-p[:,1]),1e-12,1-1e-12)
   for calibrated in ([False,True] if arm in ('resnet','vit') else [True]):
    raw=logit(mix)
    par=linear_params(fit_model(raw[f,None],y[f],1)) if calibrated else None
    z=apply_linear(par,raw[:,None]) if calibrated else raw
    for fc in (0,1):
     cal=offsets(z[c],y[c],est[c]) if fc else None
     score=fair(z,est,cal) if fc else z
     op=operating_point(y[d],score[d]); threshold=op['threshold']; pred=score[e]>=threshold
     label=arm+('_platt' if calibrated else '_raw')
     locks.append(dict(fold=name,arm=label,fair=fc,w12=w[0],w34=w[1],w56=w[2],threshold=threshold,d_tp=op['tp'],d_tn=op['tn'],d_spec=op['spec'],platt=json.dumps(par),offset=json.dumps(cal)))
     allpred.extend(dict(id=int(ids[i]),fold=name,y=int(y[i]),skin=g[i],arm=label,fair=fc,score=float(score[i]),prob=float(expit(score[i])),pred=int(h),estimated_skin=est[i]) for i,h in zip(e,pred))
  print(name,'complete',flush=True)
 pd.concat(traces,ignore_index=True).to_csv(out/'selection_trace.csv.gz',index=False,compression=dict(method='gzip',compresslevel=1))
 pd.DataFrame(locks).to_csv(out/'fold_locks.csv',index=False)
 data=pd.DataFrame(allpred);data.to_csv(out/'oof.csv',index=False)
 summary=[];paired=[];rng=np.random.default_rng(42)
 for (arm,fc),z in data.groupby(['arm','fair']):
  z=z.sort_values('id'); yy=z.y.to_numpy(bool);hh=z.pred.to_numpy(bool);gg=z.skin.to_numpy();pp=z.prob.to_numpy()
  se=[hh[(gg==t)&yy].mean() for t in GROUPS]
  summary.append(dict(arm=arm,fair=fc,correct=int((yy==hh).sum()),accuracy=(yy==hh).mean(),fn=int((yy&~hh).sum()),fp=int((~yy&hh).sum()),auc=roc_auc_score(yy,pp),sensitivity=hh[yy].mean(),specificity=(~hh[~yy]).mean(),acc12=(hh[gg=='12']==yy[gg=='12']).mean(),acc34=(hh[gg=='34']==yy[gg=='34']).mean(),acc56=(hh[gg=='56']==yy[gg=='56']).mean(),sens12=se[0],sens34=se[1],sens56=se[2],sensitivity_gap=max(se)-min(se),worst_group=min(se)))
  for ref in ('resnet_raw','vit_raw','resnet_platt','vit_platt','equal_platt','fixed_narrow_platt'):
   refdata=data[(data.arm==ref)&(data.fair==fc)].sort_values('id'); assert np.array_equal(z.id,refdata.id)
   old=refdata.pred.to_numpy(bool)==yy;new=hh==yy;delta=new.astype(int)-old.astype(int)
   draws=np.zeros(5000)
   for _,idx in z.reset_index(drop=True).groupby(['fold','skin','y']).indices.items():
    draws+=rng.choice(delta[idx],size=(5000,len(idx)),replace=True).sum(axis=1)
   lo,hi=np.percentile(draws,[2.5,97.5]);paired.append(dict(arm=arm,fair=fc,reference=ref,fixed=int((~old&new).sum()),harmed=int((old&~new).sum()),net=int(delta.sum()),net_ci_low=lo,net_ci_high=hi))
 pd.DataFrame(summary).to_csv(out/'metrics.csv',index=False);pd.DataFrame(paired).to_csv(out/'paired.csv',index=False)
 print(pd.DataFrame(summary).to_string(index=False),flush=True)
if __name__=='__main__':main()




