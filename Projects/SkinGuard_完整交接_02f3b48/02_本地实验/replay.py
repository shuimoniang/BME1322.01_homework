from pathlib import Path
import numpy as np,pandas as pd,json,sys,hashlib
from scipy.special import expit,logit
from sklearn.metrics import roc_auc_score,log_loss
out=Path(__file__).resolve().parent
root=out.parent
v=root/'SkinGuard_latest_phase9'
m=root.parent/'期末项目/SkinGuard_M2_68de5f87/experiments/m2'
r=root/'SkinGuard_C_replay_9B'
sys.path[:0]=[str(v/'src'),str(m)]
from skinguard.phase11_data import load_clean_split,design,WORK,GROUPS,combined_norm_vecs
from skinguard.phase11_fit import operating_point,apply_linear
from paired_replay import replay
arc=v/'.runtime/experiments/p0_neighbor_scan_20261217/scale_private.json'
a=json.loads(arc.read_bytes())
hashes={Path(k).name:h for h,k in (line.split(maxsplit=1) for line in (r/'SHA256SUMS').read_text().splitlines())}
for name in ['numeric.csv','manifest.json','inputs.json']:
 assert hashlib.sha256((r/name).read_bytes()).hexdigest()==hashes[name]
x=pd.read_csv(r/'calibrated.csv',float_precision='round_trip').sort_values('id').reset_index(drop=True)
numeric=pd.read_csv(r/'numeric.csv',float_precision='round_trip')
res=replay(r/'calibrated.csv',arc,v/'phase10/cv5_651_predictions.csv')
(out/'paired_replay_results.json').write_text(json.dumps(res,indent=2))
df=load_clean_split();ids=df.DDI_ID.to_numpy();y=df.y.to_numpy();g=df.skin_str.to_numpy()
assert np.array_equal(ids,x.id) and np.array_equal(y,x.y)
with np.load(WORK/'features.npz') as raw: vec=combined_norm_vecs(raw,np.arange(len(ids)))
sim=vec@vec.T
pred={};scan=[];dev=[];cuts=[]
for k,(name,f,c,d,e,inner) in enumerate(design(df)):
 if k==5:break
 assert set(x.id[x.fold==k])==set(ids[e])
 cfg=a['settings'][name];lock=cfg['locks']['chosen_5']
 bank=np.load(WORK/name/'vision.npz');tone=bank['tones'];est=np.array(GROUPS)[tone.argmax(1)]
 rv=expit(bank['heads'][:,[1,3]]);w=tone@cfg['w']
 b=expit(apply_linear(cfg['platt']['chosen'],logit(w*rv[:,0]+(1-w)*rv[:,1])[:,None]))
 gap=sum(sign*np.sort(sim[:,f[y[f]==j]],axis=1)[:,-2:].mean(axis=1) for j,sign in [(1,1),(0,-1)])
 q=expit(apply_linear(cfg['gap'],gap[:,None]))
 lookup={row['id']:row for row in a['rows']}
 np.testing.assert_allclose(q[e],[lookup[i]['q'] for i in ids[e]],atol=1e-7)
 np.testing.assert_allclose(expit(logit(.95*b[e]+.05*q[e])-np.array([lock['cal']['delta'][t] for t in est[e]])),[lookup[i]['arms']['chosen_5']['p'] for i in ids[e]],atol=1e-7)
 for iq in [0,2,5,10,15,20]:
  p=b*(1-iq/100)+q*iq/100
  dev.append(dict(fold=k,Q_pct=iq,B_pct=100-iq,T_pct=0,C_logloss=log_loss(y[c],p[c])))
 for label,B,off,cut in [('V6',b,np.array([lock['cal']['delta'][t] for t in est]),lock['cut']),('M2',x.B.to_numpy(),x.offset.to_numpy(),x.cut.iloc[e[0]])]:
  if label=='M2':
   q=x.Q.to_numpy()
   nocut=cut
  else:
   z=logit(.95*B+.05*q)
   nocut=expit(operating_point(y[d],z[d])['threshold'])
   np.testing.assert_allclose(expit(operating_point(y[d],z[d]-off[d])['threshold']),cut)
  cuts.append([name,label,cut,nocut])
  for fair in ([True,False,'fixed_off'] if label=='V6' else [True,'fixed_off']):
   t=nocut if fair is False else cut;delta=off[e] if fair is True else 0
   for it in ([0] if label=='V6' else [0,15]):
    p=expit(logit((.95-it/100)*B[e]+.05*q[e]+it/100*x.M2.values[e])-delta)
    key=(label,it,fair)
    if key not in pred:pred[key]=np.zeros((651,2))
    pred[key][e]=np.column_stack((p,p>=t))
pd.DataFrame(cuts,columns=['fold','base','with_fair','without_fair']).to_csv(out/'cuts.csv',index=False)
pd.DataFrame(dev).to_csv(out/'BQ_development.csv',index=False)
print(pd.DataFrame(dev).groupby('Q_pct').C_logloss.mean())
def metrics(p,h):
 h=h.astype(bool);glist=['12','34','56']
 se=[h[(g==t)&(y==1)].mean() for t in glist]
 return dict(correct=int(sum(h==y)),fn=int(sum(~h&(y==1))),fp=int(sum(h&(y==0))),auc=roc_auc_score(y,p),accuracy=(h==y).mean(),sens=h[y==1].mean(),spec=1-h[y==0].mean(),s12=se[0],s34=se[1],s56=se[2],gap=max(se)-min(se),**{'acc'+t:(h[g==t]==y[g==t]).mean() for t in glist})
rows=[]
for (label,it,fair),(p,h) in [(key,val.T) for key,val in pred.items()]:
 old=pred[label,it,True][:,1];gray=(p>=.35)&(p<=.65)
 if label=='V6':
  history=[[lookup[i]['later']['complete'][j] for i in ids] for j in (0,1)]
  two=gray&np.array([t['gray'] for t in history[0]])
  auto=~(two&np.array([t['gray'] for t in history[1]]))
  final=np.where(two,[t['positive'] for t in history[1]],np.where(gray,[t['positive'] for t in history[0]],h))
 else:
  two=gray&x.p1.between(.35,.65).values;auto=~(two&x.p2.between(.35,.65).values)
  final=np.where(two,x.p2>=x.cut2,np.where(gray,x.p1>=x.cut1,h))
 draws=np.zeros(5000);rng=np.random.default_rng(42)
 diff=(h==y).astype(int)-(old==y).astype(int)
 for fold in range(5):
  part=diff[x.fold.values==fold];draws+=rng.choice(part,(5000,len(part))).sum(1)
 lo,hi=np.percentile(draws,[2.5,97.5])
 rows.append(dict(lo=lo,hi=hi,base=label,V_pct=it,FairCal=fair,**metrics(p,h),fixed=sum((old!=y)&(h==y)),harmed=sum((old==y)&(h!=y)),gray=sum(gray),auto=sum(auto),auto_correct=sum(auto&(final==y)),auto_fn=sum(auto&(final==0)&(y==1)),auto_fp=sum(auto&(final==1)&(y==0))))
a=pd.DataFrame(rows);print(a[['base','V_pct','FairCal','lo','hi','correct','auto','auto_correct','auto_fn','auto_fp']].to_string(index=False));a.to_csv(out/'faircal.csv',index=False)
assert a.correct.iloc[[0,3,4]].tolist()==[491,491,500]
for iq in [0,2,5,10,15,20]:
 for it in [0,2,5,10,15,20]:
  p=expit(logit(((100-iq-it)*x.B+iq*x.Q+it*x.M2)/100)-x.offset).to_numpy()
  scan.append(dict(B_pct=100-iq-it,Q_pct=iq,V_pct=it,**metrics(p,p>=x.cut.values)))
pd.DataFrame(scan).to_csv(out/'M2_fixed_grid_descriptive_only.csv',index=False)
text=json.loads((v/'.runtime/video/revision5/initial_text.json').read_bytes())
print(len(text['first']),text['counts'])
print('roles',numeric.role.value_counts().to_dict(),x.role.value_counts().to_dict())
