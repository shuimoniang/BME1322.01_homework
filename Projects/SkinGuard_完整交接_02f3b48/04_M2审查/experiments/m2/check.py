"""Independent checks on folds, card selection, probabilities, pathways and paired uncertainty."""
from protocol import *
from evaluation_validation import require
from collections import Counter
import json,math
import pandas as pd
import numpy as np
from scipy.stats import rankdata
from sklearn.metrics import roc_auc_score
from skinguard.phase11_data import design,load_clean_split
sys.path[:0]=['SkinGuard/knowledge_lab_20261217','SkinGuard/scripts/film4']
from lookup import Guide
from observations import descriptors
truth=load_clean_split()
ids=truth.DDI_ID.to_numpy()
dx=dict(zip(ids,truth.disease))
guide=Guide()
obs=json.loads((RUN/'optical.json').read_text())
rows=json.loads((RUN/'inputs.json').read_text())
cards_used=Counter()
checks=0
for j,(_,f,c,d,e,_) in enumerate(design(truth)):
    if j==5:break
    cues=dict(zip(ids,descriptors(obs,ids,f)))
    for r in rows:
        if r['fold']!=j: continue
        assert r['id'] in ids[c if r['role']=='C' else e] and set(r['refs'])<=set(ids[f])
        got=guide._from_refs([dx[i] for i in r['refs']],cues[r['id']])
        assert r['cards']==[v['id'] for v in got['comparisons']]
        if r['role']=='E':cards_used.update(r['cards'])
        checks+=1
assert checks==1051
out=RUN/'results'
pd.DataFrame(sorted(cards_used.items()),columns=['card','E_count']).to_csv(out/'coverage.csv',index=False)
x=pd.read_csv(RUN/'calibrated.csv').set_index('id')
paths=pd.read_csv(RUN/'paths.csv')
assert len(paths)==651*8
for t in paths.itertuples(index=False):
    a=x.loc[t.id]
    w=0 if t.arm=='baseline' else .15
    s=(.95-w)*a.B+.05*a.Q+(w*a[t.arm] if w else 0)
    p=s/(s+math.exp(a.offset)*(1-s))
    s0=.95*a.B+.05*a.Q
    b=s0/(s0+math.exp(a.offset)*(1-s0))
    assert abs(t.p-p)<1e-12 and t.hit==(p>=a.cut)
    first=.35<=p<=.65 or (t.extra and (p>=a.cut)!=(b>=a.cut))
    second=first and .35<=a.p1<=.65
    assert t.one==first and t.two==second and t.hand==(second and .35<=a.p2<=.65)
    final,threshold=(a.p2,a.cut2) if second else (a.p1,a.cut1) if first else (p,a.cut)
    assert abs(final-t.final)<1e-12 and t.positive==(final>=threshold)
def scores(arm):
    return paths[(paths.arm==arm)&paths.extra].set_index('id').loc[x.index,'p'].to_numpy()
y=x.y.to_numpy()
def auc(y,p):
    n=y.sum(axis=1)
    require(((n > 0) & (n < y.shape[1])).all(), 'AUC bootstrap sample has only one class')
    return ((rankdata(p,axis=1)*y).sum(axis=1)-n*(n+1)/2)/(n*(y.shape[1]-n))
rng=np.random.default_rng(42)
sample=np.hstack([rng.choice(np.flatnonzero(x.fold==j),(5000,sum(x.fold==j))) for j in range(5)])
summary=[]
for arm in ['baseline','C','two']:
    p,q=scores('M2'),scores(arm)
    diff=roc_auc_score(y,p)-roc_auc_score(y,q)
    da=np.concatenate([auc(y[z],p[z])-auc(y[z],q[z]) for z in np.array_split(sample,25)])
    db=(p-y)**2-(q-y)**2
    summary.append([arm,diff,*np.quantile(da,[.025,.975]),db.mean(),*np.quantile(db[sample].mean(1),[.025,.975])])
pd.DataFrame(summary,columns='control auc_diff auc_lo auc_hi brier_diff brier_lo brier_hi'.split()).to_csv(out/'uncertainty.csv',index=False)
print('Checked',checks,'inputs,',len(paths),'routes and',len(cards_used),'distinct cards')
