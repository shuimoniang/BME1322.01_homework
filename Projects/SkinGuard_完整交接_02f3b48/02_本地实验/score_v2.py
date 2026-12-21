from pathlib import Path
import hashlib,json,sys
import numpy as np,pandas as pd
from scipy.special import expit
from scipy.stats import rankdata
root=Path(__file__).resolve().parents[1]
repo=root/'SkinGuard_latest_phase9'
d=repo/'.runtime/experiments/campus_v2_pair60'
def load(path):return json.loads(path.read_bytes())
m=load(d/'manifest.json')
x=pd.read_csv(root/'SkinGuard_C_replay_9B/calibrated.csv',float_precision='round_trip').set_index('id')
truth=pd.read_csv(repo/'phase10/cv5_651_predictions.csv').set_index('DDI_ID')
assert len(set(m['ids']))==60 and not set(m['excluded'])&set(m['ids'])
rows=[];allcalls=[]
for rec in m['records']:
 i=rec['id']
 assert x.at[i,'fold']==rec['fold'] and x.at[i,'y']==truth.at[i,'malignant']
 for f in (0,1):
  for r in (0,1):
   path=d/f'{i:04d}_{f}_{r}.json'
   if '--check' in sys.argv and not path.exists():continue
   o=load(path);resp=o['response'];t=resp['logprobs']['content'][0]
   assert (o['case'],o['five'],o['rev'])==(i,f,r) and rec['evidence'] in o['prompt']
   assert resp['content'].strip()==t['token'].strip() in ('A','B')
   a,b=[sum(np.exp(v['logprob']) for v in t['top_logprobs'] if v['token'].strip()==k) for k in 'AB']
   assert 0<min(a,b) and a+b<=1.00001
   z=(1-2*r)*(np.log(b)-np.log(a))
   allcalls.append(dict(id=i,five=f,rev=r,start=o['start'],end=o['end'],model=resp['model'],answer=t['token'].strip(),massA=a,massB=b,logit=z,p_malignant=expit(z),tokens=resp['usage']['total_tokens'],ms=resp['elapsed_ms'],key=o['key'],prompt=o['prompt'],receipt=path.name,sha256=hashlib.sha256(path.read_bytes()).hexdigest()))
a=pd.DataFrame(allcalls).sort_values('start')
gap=(a.start-a.end.shift()).min()
print(len(a),'responses, min gap',gap,'min AB mass',(a.massA+a.massB).min(),a.model.value_counts().to_dict())
assert gap>=2.99 and a.model.nunique()==1 and a.key.is_unique
if '--check' in sys.argv:sys.exit()
assert len(a)==240 and a.groupby(['id','rev']).prompt.nunique().eq(1).all()
a.drop(columns='prompt').to_csv(d/'calls.csv',index=False)
p=x.loc[m['ids']].copy().rename(columns={'M2':'M2_9B'})
p['skin_tone']=truth.skin_tone
for c in ['cards','refs']:p[c]=['|'.join(map(str,r[c])) for r in m['records']]
for f,k in enumerate(['single','five']):
 h=a[a.five==f].set_index(['id','rev'])
 for r,t in enumerate(['forward','reverse']):
  v=h.xs(r,level='rev')
  p[k+'_'+t]=v.p_malignant
  p[k+'_z_'+t]=v.logit
  p[k+'_call_'+t]=(v.answer==('A' if r else 'B')).astype(int)
 p['z_'+k]=(p[k+'_z_forward']+p[k+'_z_reverse'])/2
 p['V_'+k]=expit(p['z_'+k])
 p[k+'_agrees']=p[k+'_call_forward']==p[k+'_call_reverse']
p.to_csv(d/'scan_ready.csv')
assert p.groupby(['skin_tone','y']).size().eq(10).all()
y=p.y.to_numpy(bool)
s=p[['V_single','V_five']].to_numpy().T
def auc(v):return (rankdata(v,axis=-1)[...,y].sum(axis=-1)-465)/900
def metrics(v):
 pred=v>=.5
 return np.stack([(pred==y).sum(-1),(~pred&y).sum(-1),(pred&~y).sum(-1),auc(v),((v-y)**2).mean(-1)],axis=-1)
rng=np.random.default_rng(42)
idx=np.empty((10000,60),int)
for g in p.groupby(['skin_tone','y']).indices.values():idx[:,g]=rng.choice(g,(10000,len(g)))
boot=metrics(s[:,idx])
ci=np.percentile(boot[1]-boot[0],[2.5,97.5],axis=0)
ok=(s>=.5)==y
summary=dict(metrics=['correct','FN','FP','AUROC','Brier'],single=metrics(s)[0].tolist(),five=metrics(s)[1].tolist(),five_minus_single_95CI=ci.tolist(),fixed=int((~ok[0]&ok[1]).sum()),harmed=int((ok[0]&~ok[1]).sum()),min_gap=gap,elapsed=a.end.max()-a.start.min(),calls=len(a),model=a.model.iloc[0],cards_used=len({c for r in m['records'] for c in r['cards']}))
for f,k in enumerate(['single','five']):
 h=a[a.five==f]
 summary[k+'_stats']=dict(agree=int(p[k+'_agrees'].sum()),tokens=int(h.tokens.sum()),mean_ms=h.ms.mean(),ties=int((s[f]==.5).sum()),by_group={str(g):[int(ok[f,u].sum()),int((~ok[f,u]&y[u]).sum()),int((~ok[f,u]&~y[u]).sum())] for g,u in p.groupby('skin_tone').indices.items()})
print(summary)
(d/'summary.json').write_text(json.dumps(summary,indent=2),encoding='utf8')

