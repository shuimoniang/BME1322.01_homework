"""Fixed M2, no tuning. Aggregate only after verification of all inference directions."""
from protocol import *
from evaluation_validation import require, join_inputs, paired_rows, fused_scores, pathway
import json
import numpy as np
import pandas as pd
from scipy.special import expit,logit
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score,average_precision_score
from skinguard.phase11_data import load_clean_split

rows=json.loads((RUN/'inputs.json').read_text())
manifest=json.loads((RUN/'manifest.json').read_text())
require(digest(rows)==manifest['fingerprint'], 'input fingerprint mismatch')
lib=cards()
seen=set()
records=[]
for r in rows:
    row={k:r[k] for k in ['id','role','fold']}
    for arm in ARMS:
        diffs=[]
        for v in (0,1):
            k=key(r,message(r,arm,v,lib))
            item=json.loads((RUN/'cache'/f'{k}.json').read_text())
            require(item['key']==k and item['rev']==v and item['d']==(item['b']-item['a'])*(1-2*v) and np.isfinite([item['a'],item['b'],item['d']]).all(), f'invalid cache record {k}')
            seen.add(k)
            diffs.append(item['d'])
        row['z'+arm]=np.mean(diffs)
    records.append(row)
require(len(seen)==manifest['directions'], 'cache direction count mismatch')
df=join_inputs(records, pd.read_csv(RUN/'numeric.csv',float_precision='round_trip'))
truth=load_clean_split().set_index('DDI_ID').y
pred=[]
cal=[]
for fold,g in df.groupby('fold'):
    c=g[g.role=='C']
    e=g[g.role=='E'].copy()
    require(len(c)==80 and not set(c.id)&set(e.id), f'fold {fold}: invalid calibration split')
    for arm in ARMS:
        col='z'+arm
        fit=LogisticRegression(C=1).fit(c[[col]].values,truth.loc[c.id].values)
        e[arm]=fit.predict_proba(e[[col]].values)[:,1]
        cal.append(dict(fold=fold,arm=arm,slope=fit.coef_[0,0],bias=fit.intercept_[0]))
    pred.append(e)
x=pd.concat(pred,ignore_index=True)
require(x.id.nunique()==len(x)==651, 'invalid evaluation IDs')
x['y']=truth.loc[x.id].values
x.to_csv(RUN/'calibrated.csv',index=False)
pd.DataFrame(cal).to_csv(RUN/'calibration.csv',index=False)
out=RUN/'results'
out.mkdir(exist_ok=True)
initial=[]
route=[]
paths=[]
for arm in ['baseline',*ARMS]:
    base,p=fused_scores(x,arm)
    hit,gray,cross,_,_,_,_,_=pathway(x,p,base,False)
    for fold in ['all',*range(5)]:
        mask=x.fold>=0 if fold=='all' else x.fold==fold
        y=x.y[mask]
        s=p[mask]
        initial.append(dict(arm=arm,fold=fold,n=len(y),auc=roc_auc_score(y,s),
            ap=average_precision_score(y,s),brier=np.mean((s-y)**2),
            fn=((y==1)&~hit[mask]).sum(),fp=((y==0)&hit[mask]).sum(),
            correct=(y==hit[mask]).sum(),gray=gray[mask].sum(),cross=cross[mask].sum()))
    for extra in (False,True):
        _,_,_,one,two,hand,final,positive=pathway(x,p,base,extra)
        ok=positive==x.y
        route.append(dict(arm=arm,extra=extra,p1=one.sum(),p2=two.sum(),handoff=hand.sum(),
            auto=(~hand).sum(),correct=(ok&~hand).sum(),accuracy=ok[~hand].mean(),
            fn=((x.y==1)&~positive&~hand).sum(),fp=((x.y==0)&positive&~hand).sum()))
        paths.append(pd.DataFrame(dict(id=x.id,fold=x.fold,arm=arm,extra=extra,p=p,hit=hit,y=x.y,
            one=one,two=two,hand=hand,final=final,positive=positive)))
table=pd.DataFrame(initial)
table.to_csv(out/'initial.csv',index=False)
pd.DataFrame(route).to_csv(out/'routes.csv',index=False)
print(table[table.fold=='all'].to_string(index=False))
print(pd.DataFrame(route).to_string(index=False),flush=True)
paths=pd.concat(paths,ignore_index=True)
paths.to_csv(RUN/'paths.csv',index=False)
def view(arm,extra):
    return paths[(paths.arm==arm)&(paths.extra==extra)].reset_index(drop=True)
def interval(delta,fold):
    rng=np.random.default_rng(42)
    draws=np.zeros(5000)
    for f in range(5):
        part=np.asarray(delta)[np.asarray(fold)==f]
        draws+=rng.choice(part,(5000,len(part))).sum(1)
    return np.percentile(draws,[2.5,97.5])
pairs=[]
for control in ['baseline','C','two']:
    for stage in ['initial','gray','extra']:
        a,b=[view(k,stage=='extra') for k in ['M2',control]]
        paired_rows(a,b)
        keep=~(a.hand|b.hand) if stage!='initial' else pd.Series(True, index=a.index)
        col='hit' if stage=='initial' else 'positive'
        delta=((a[col]==a.y).astype(int)-(b[col]==b.y).astype(int))[keep]
        lo,hi=interval(delta,a.fold[keep])
        pairs.append(dict(control=control,stage=stage,n=keep.sum(),fixed=(delta==1).sum(),
            harmed=(delta==-1).sum(),net=delta.sum(),low=lo,high=hi))
pd.DataFrame(pairs).to_csv(out/'paired.csv',index=False)
print(pd.DataFrame(pairs).to_string(index=False))
