"""Scan B/Q/V on development rows. The fixed weights maximize mean AUROC with FairCal on.

Usage: python development_grid.py <private experiment directory> <output CSV>
"""
from pathlib import Path
from argparse import ArgumentParser
import json

import numpy as np
import pandas as pd
from scipy.special import expit, logit
from scipy.stats import rankdata


def candidates(c, d, w, fc):
    weights = np.c_[1000 - w.sum(1), w] / 1000
    columns = ['B', 'Q', 'V']
    offset = np.zeros((len(w), 3))
    if fc:
        z = logit(weights @ c[columns].values.T)
        neg = c.y.values == 0
        pooled = np.quantile(z[:, neg], .8, axis=1)
        for j, group in enumerate([12, 34, 56]):
            subset = neg & (c.est.values == group)
            if subset.sum() >= 10:
                offset[:, j] = np.quantile(z[:, subset], .8, axis=1) - pooled
    scores = logit(weights @ d[columns].values.T)
    scores -= offset[:, np.searchsorted([12, 34, 56], d.est.values)]
    y = d.y.values.astype(bool)
    # The threshold must be strictly above the first disallowed false positive.
    floor = np.sort(scores[:, ~y], axis=1)[:, ::-1][:, (~y).sum() // 5]
    cut = np.where(scores[:, y] > floor[:, None], scores[:, y], np.inf).min(1)
    pred = scores >= cut[:, None]
    # Rank-sum AUROC with midranks for tied probabilities.
    npos = int(y.sum())
    auc = (rankdata(scores, axis=1)[:,y].sum(1) - npos*(npos+1)/2)/(npos*(len(y)-npos))
    return pd.DataFrame(dict(q=w[:,0], v=w[:,1], auc=auc, acc=(pred==y).mean(1),
                             fn=(~pred[:,y]).sum(1), fp=pred[:,~y].sum(1)))


def grid(path, target):
    keys = ['fold', 'role', 'id']
    visual = pd.read_csv(path / 'visual.csv').query("role in ['C','D']")
    scores = pd.read_csv(path / 'scores.csv', usecols=keys+['z']).query("role in ['C','D']")
    dev = visual.merge(scores, on=keys, validate='one_to_one')
    assert len(dev) == len(visual) == len(scores) == 800
    locks = json.loads((path/'locked.json').read_bytes())['locks']
    scan = np.array([(q,v) for q in range(0,1001,5) for v in range(0,1001-q,5)])
    tables=[]
    for fair in (0,1):
        frames=[]
        for lock in locks:
            if lock['arm']!='preset' or lock['fair']!=fair:
                continue
            t=dev[dev.fold==lock['fold']].copy()
            platt=lock['platt']
            t['V']=expit(t[['z']].values @ platt['weights']+platt['intercept'])
            c,d=t[t.role=='C'],t[t.role=='D']
            assert len(c)==len(d)==80 and set(c.id).isdisjoint(d.id)
            m=candidates(c,d,scan,fair)
            frames.append(m.assign(fold=lock['fold']))
        all_rows=pd.concat(frames)
        assert all_rows.fold.nunique()==5 and not all_rows.duplicated(['fold','q','v']).any()
        avg=all_rows.groupby(['q','v'],as_index=False).agg(
            auc_mean=('auc','mean'),acc_mean=('acc','mean'),fn_mean=('fn','mean'),fp_mean=('fp','mean'))
        avg['fair']=fair
        avg['B_pct']=(1000-avg.q-avg.v)/10
        avg['Q_pct'],avg['V_pct']=avg.q/10,avg.v/10
        if fair:
            best=avg[avg.auc_mean==avg.auc_mean.max()]
            assert len(best)==1
            print('FairCal-on maximum mean AUROC:',best.to_dict('records'))
        tables.append(avg.drop(columns=['q','v']))
    pd.concat(tables).to_csv(target,index=False)


if __name__ == '__main__':
    p = ArgumentParser(description=__doc__)
    p.add_argument('private', type=Path)
    p.add_argument('output', type=Path)
    args = p.parse_args()
    grid(args.private, args.output)
