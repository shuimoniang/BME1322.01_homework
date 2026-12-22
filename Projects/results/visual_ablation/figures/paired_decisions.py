"""Recompute fixed-budget screening and exit transitions from private out-of-fold scores."""
import argparse
import json
from pathlib import Path
import pandas as pd


def changes(t, before, after):
    y = t.y.astype(bool)
    a, b = before.astype(bool), after.astype(bool)
    return dict(n=len(t), correct_before=int((a==y).sum()), correct_after=int((b==y).sum()),
                fp_fixed=int((a & ~b & ~y).sum()), fn_fixed=int((~a & b & y).sum()),
                fp_added=int((~a & b & ~y).sum()), fn_added=int((a & ~b & y).sum()))


def run(exp, visual, pool, path):
    x = pd.read_csv(exp/'centered15_oof.csv').query("arm=='auc_fixed' and fair==1").set_index('id',verify_integrity=True).sort_index()
    assert len(x)==651 and x.y.sum()==166
    entries = json.loads(pool.read_bytes())['rows']
    # Only the common initial screen flag and fold membership are used from this file.
    screen = pd.DataFrame([(r['id'], r['neg'], r['fold']) for r in entries],
                          columns=['id','neg','partition']).set_index('id',verify_integrity=True).sort_index()
    assert screen.index.equals(x.index) and ('cv'+(x.fold+1).astype(str)).equals(screen.partition)
    x['neg']=screen.neg
    x['SkinGuard']=x.prob
    tools=pd.read_csv(visual)
    names=['resnet_platt','vit_platt']
    result={}
    auto=x[~x.handoff]
    for k in names:
        t=tools[(tools.arm==k)&(tools.fair==1)].set_index('id',verify_integrity=True).sort_index()
        assert t.index.equals(x.index) and t.y.equals(x.y) and t.fold.equals(screen.partition)
        x[k]=t.prob
        result[k+'_to_system']=changes(auto,t.loc[auto.index,'pred'],auto['last'])
    neg=x[x.neg].copy()
    counts=dict(pool=len(neg),misses=int(neg.y.sum()),slots=0)
    for key in names+['SkinGuard']:
        ranked=[g.sort_values(key,ascending=False,kind='stable').iloc[:len(g)//5] for _,g in neg.groupby('fold')]
        counts[key]=int(sum(g.y.sum() for g in ranked))
        counts['slots']=sum(map(len,ranked))
    result['review']=counts
    direct=x[~x.p1_used]
    exit_cases=auto[auto.p1_used]
    result['direct']=dict(n=len(direct),fn=int(((direct.pred==0)&(direct.y==1)).sum()),
                          correct=int((direct.pred==direct.y).sum()))
    result['all_provisional']=changes(x,x.pred,x['last'])
    for key,subset in [('entered',x[x.p1_used]),('auto',auto),('handoff_provisional',x[x.handoff])]:
        result[key]=changes(subset,subset.pred,subset['last'])
    result['exit']=changes(exit_cases,exit_cases.pred,exit_cases['last'])
    result['handoff']=dict(n=int(x.handoff.sum()),positive=int(x.loc[x.handoff,'y'].sum()))
    path.write_text(json.dumps(result,indent=2)+'\n',encoding='utf8')
    print(result)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    for arg in ['experiment','visual','pool']:
        p.add_argument(arg,type=Path)
    p.add_argument('--out',type=Path,default=Path(__file__).resolve().parents[2]/'paired_decisions.json')
    a=p.parse_args()
    run(a.experiment,a.visual,a.pool,a.out)
