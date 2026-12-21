"""Single-image development and locked evaluation. No network access."""
from pathlib import Path
import sys,json,hashlib
import numpy as np,pandas as pd
from scipy.special import expit,logit
from sklearn.metrics import roc_auc_score
root=Path(__file__).resolve().parents[2]
repo=root/'SkinGuard_latest_phase9'
sys.path.insert(0,str(repo/'src'))
from skinguard.phase11_data import WORK,design,load_clean_split,GROUPS,combined_norm_vecs
from skinguard.phase11_fit import fit_model,linear_params,apply_linear,operating_point
from skinguard.phase11_collect import ranked_pairs
out=repo/'.runtime/experiments/single_full'
def read(p):return json.loads(p.read_bytes())
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def write(p,obj):
 tmp=p.with_suffix('.tmp');tmp.write_text(json.dumps(obj,ensure_ascii=False,indent=2),encoding='utf8');tmp.replace(p)
def prepare():
 df=load_clean_split();ids=df.DDI_ID.to_numpy();y=df.y.to_numpy()
 bank=pd.read_csv(root/'SkinGuard_ablation/visual_base/fold_locks.csv')
 records=read(out/'inputs.json');rmap={(r['fold'],r['id']):r for r in records}
 with np.load(WORK/'features.npz') as raw:
  assert np.array_equal(raw['ddi_ids'],ids)
  vec=combined_norm_vecs(raw,np.arange(len(ids)))
 sim=vec@vec.T;frames=[]
 for k,(name,f,c,d,e,inner) in enumerate(list(design(df))[:5]):
  lock=bank[(bank.fold==name)&(bank.arm=='dynamic_narrow_platt')&(bank.fair==1)].iloc[0]
  a=np.load(WORK/name/'vision.npz');tone=a['tones'];r,v=expit(a['heads'][:,[1,3]]).T
  alpha=tone@np.array([lock.w12,lock.w34,lock.w56])
  B=expit(apply_linear(json.loads(lock.platt),logit(alpha*r+(1-alpha)*v)[:,None]))
  gap=np.full(len(ids),np.nan)
  for train,test in list(inner)+[(f,np.r_[c,d,e])]:
   for i in test:
    refs=ranked_pairs(sim[i],y,train,ids)[:4]
    if i in f:pass
    else:
     rec=rmap[k,ids[i]]
     refs=np.array([np.flatnonzero(ids==j).item() for j in rec['refs']])
     assert set(refs)<=set(f) and y[refs].tolist()==[1,0,1,0]
    gap[i]=(sim[i,refs[::2]]-sim[i,refs[1::2]]).mean()
  Q=fit_model(gap[f,None],y[f],1).predict_proba(gap[:,None])[:,1]
  for role,u in [('C',c),('D',d),('E',e)]:
   assert all(rmap[k,i]['role']==role for i in ids[u])
   frames.append(pd.DataFrame(dict(id=ids[u],fold=k,role=role,B=B[u],Q=Q[u],y=y[u],skin=df.skin_str.to_numpy()[u],est=np.array(GROUPS)[tone[u].argmax(1)])))
 frame=pd.concat(frames,ignore_index=True)
 assert len(frame)==1451 and frame[frame.role=='E'].id.nunique()==651
 frame.to_csv(out/'visual.csv',index=False)
 print('visual records',frame.groupby('role').size().to_dict())
def candidates(c,d,w,fc):
 # w in thousandths, columns Q,V. B is the remainder.
 weights=np.c_[1000-w.sum(1),w]/1000
 zc=logit(weights@c[['B','Q','V']].values.T)
 neg=c.y.values==0
 shifts=np.zeros((len(w),3))
 if fc:
  pooled=np.quantile(zc[:,neg],.8,axis=1)
  for j,g in enumerate([12,34,56]):
   m=neg&(c.est.values==g)
   if m.sum()>=10:shifts[:,j]=np.quantile(zc[:,m],.8,axis=1)-pooled
 z=logit(weights@d[['B','Q','V']].values.T)-shifts[:,np.searchsorted([12,34,56],d.est.values)]
 y=d.y.values.astype(bool)
 # Highest possible TP at the specificity constraint, then largest threshold retaining those TP.
 floor=np.sort(z[:,~y],axis=1)[:,::-1][:,(~y).sum()//5]
 cut=np.where(z[:,y]>floor[:,None],z[:,y],np.inf).min(1)
 cut=np.where(np.isinf(cut),np.nextafter(z.max(1),np.inf),cut)
 h=z>=cut[:,None]
 se=np.stack([h[:,y&(d.skin.values==g)].mean(1) for g in [12,34,56]])
 return pd.DataFrame(dict(q=w[:,0],v=w[:,1],fn=(~h[:,y]).sum(1),worst=se.min(0),fp=h[:,~y].sum(1),loss=(np.logaddexp(0,z)-z*y).mean(1),cut=cut,o12=shifts[:,0],o34=shifts[:,1],o56=shifts[:,2]))
def pick(c,d,fc):
 def best(w):
  return candidates(c,d,w,fc).sort_values(['fn','worst','fp','loss','v','q'],ascending=[True,False,True,True,True,True]).iloc[0]
 w=np.array([(q,v) for q in range(0,1001,10) for v in range(0,1001-q,10)])
 a=best(w);q0,v0=int(a.q),int(a.v)
 w=np.array([(q,v) for q in range(max(0,q0-10),q0+11) for v in range(max(0,v0-10),v0+11) if q+v<=1000])
 return best(w)
def predict(t,row):
 offs=np.array([row.o12,row.o34,row.o56])[np.searchsorted([12,34,56],t.est.values)]
 return logit(t[['B','Q','V']].values@np.array([1000-row.q-row.v,row.q,row.v])/1000)-offs
def develop(df,smoke=False):
 locks=[]
 for k,fold in df.groupby('fold'):
  c=fold[fold.role=='C'].copy();d=fold[fold.role=='D'].copy()
  assert len(c)==len(d)==80
  par=linear_params(fit_model(c[['z']].values,c.y.values,1))
  for t in (c,d):t['V']=expit(apply_linear(par,t[['z']].values))
  for fc in (0,1):
   for arm,pt in [('B',[0,0]),('BQ',[50,0]),('preset',[25,150]),('joint',None)]:
    row=pick(c,d,fc) if pt is None else candidates(c,d,np.array([pt]),fc).iloc[0]
    op=operating_point(d.y.values,predict(d,row))
    assert op['fn']==row.fn and op['fp']==row.fp and op['spec']>=.8
    locks.append(dict(fold=int(k),arm=arm,fair=fc,platt=par,**(row.to_dict()|dict(cut=float(op['threshold']),specificity=float(op['spec'])))))
 return locks
def evaluate(df,locks):
 from sklearn.metrics import log_loss
 later=pd.read_csv(root/'SkinGuard_C_replay_9B/calibrated.csv')[['id','fold','y','p1','p2','cut1','cut2']]
 e=df[df.role=='E'].merge(later,on=['id','fold','y'],validate='one_to_one')
 assert len(e)==651 and e.id.nunique()==651 and e.y.sum()==166
 frames=[]
 for obj in locks:
  r=pd.Series(obj);t=e[e.fold==r.fold].copy()
  t['V']=expit(apply_linear(r.platt,t[['z']].values))
  z=predict(t,r);t['prob']=expit(z);t['pred']=(z>=r.cut).astype(int)
  t['arm']=r.arm;t['fair']=r.fair
  one=t.prob.between(.35,.65);two=one&t.p1.between(.35,.65)
  t['p1_used']=one;t['p2_used']=two;t['handoff']=two&t.p2.between(.35,.65)
  t['last']=np.where(two,t.p2>=t.cut2,np.where(one,t.p1>=t.cut1,t.pred)).astype(int)
  frames.append(t)
 x=pd.concat(frames);x.to_csv(out/'oof.csv',index=False)
 summary=[];paired=[]
 for (arm,fc),t in x.groupby(['arm','fair']):
  t=t.sort_values('id');y=t.y.values.astype(bool);h=t.pred.values.astype(bool);ok=h==y
  se=[h[y&(t.skin.values==g)].mean() for g in [12,34,56]]
  auto=~t.handoff;ex=auto&t.p1_used
  summary.append(dict(arm=arm,fair=fc,correct=ok.sum(),accuracy=ok.mean(),fn=(~h&y).sum(),fp=(h&~y).sum(),auc=roc_auc_score(y,t.prob),loss=log_loss(y,t.prob),sensitivity=h[y].mean(),specificity=(~h[~y]).mean(),sens12=se[0],sens34=se[1],sens56=se[2],gap=np.ptp(se),worst=min(se),p1=t.p1_used.sum(),p2=t.p2_used.sum(),handoff=t.handoff.sum(),exit_n=ex.sum(),exit_before=ok[ex].sum(),exit_after=(t['last'][ex]==y[ex]).sum(),auto_n=auto.sum(),auto_correct=(t['last'][auto]==y[auto]).sum()))
  if arm!='joint':continue
  visual=pd.read_csv(root/'SkinGuard_ablation/visual_base/oof.csv')
  for label,src in [('resnet_platt',visual),('vit_platt',visual),('B',x),('BQ',x),('preset',x)]:
   a=src[(src.arm==label)&(src.fair==fc)].sort_values('id')
   assert np.array_equal(t.id,a.id) and np.array_equal(t.y,a.y)
   delta=ok.astype(int)-(a.pred.values==y).astype(int)
   rng=np.random.default_rng(42);draws=np.zeros(5000)
   for idx in t.groupby(['fold','skin','y']).indices.values():draws+=rng.choice(delta[idx],(5000,len(idx))).sum(1)
   lo,hi=np.percentile(draws,[2.5,97.5])
   paired.append(dict(fair=fc,reference=label,fixed=(delta==1).sum(),harmed=(delta==-1).sum(),net=delta.sum(),lo=lo,hi=hi))
 pd.DataFrame(summary).to_csv(out/'metrics.csv',index=False)
 pd.DataFrame(paired).to_csv(out/'paired.csv',index=False)
 print(pd.DataFrame(summary).to_string(index=False))
if __name__=='__main__':
 if '--prepare' in sys.argv:
  prepare()
  check=pd.read_csv(out/'visual.csv');check['z']=logit(check.Q)
  print('offline functional check, Q placeholder only, no evaluation',len(develop(check,True)))
 else:
  keys=['id','fold','role']
  df=pd.read_csv(out/'visual.csv').merge(pd.read_csv(out/'scores.csv'),on=keys,validate='one_to_one')
  assert len(df)==1451 and np.isfinite(df.z).all()
  path=out/'locked.json'
  binding={n:sha(out/n) for n in ['visual.csv','scores.csv','manifest.json']}
  if not path.exists():write(path,dict(inputs=binding,locks=develop(df[df.role!='E'])))
  config=read(path);assert config['inputs']==binding
  evaluate(df,config['locks'])

