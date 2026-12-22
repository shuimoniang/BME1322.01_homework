"""Fixed three-score fusion and component ablations from private, frozen predictions.

Usage: python paired_weights.py EXPERIMENT_DIR
Uses only calibration and development rows for fitting. No queries or new splits.
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.special import expit, logit
from sklearn.metrics import roc_auc_score

PROJECT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(PROJECT / 'src'))
from skinguard.phase11_fit import operating_point, offsets, fair

grid = pd.read_csv(PROJECT/'results/single_full/development_grid.csv').query('fair==1')
winner = grid.loc[grid.auc_mean==grid.auc_mean.max()]
assert len(winner)==1
BASE = winner[['B_pct','Q_pct','V_pct']].to_numpy()[0]/100
WEIGHTS = {'auc_fixed': BASE}
for i, key in enumerate(('B', 'Q', 'V')):
    w = BASE.copy()
    w[i] = 0
    WEIGHTS['without_'+key] = w / w.sum()
WEIGHTS['B'] = np.array([1., 0., 0.])


def paired(ref, test, stage):
    mask = (~ref.handoff & ~test.handoff) if stage == 'last' else np.ones(len(ref), bool)
    data = ref[mask]
    y = data.y.to_numpy(bool)
    a, b = data[stage].to_numpy(bool), test.loc[mask, stage].to_numpy(bool)
    delta = (b == y).astype(int) - (a == y).astype(int)
    rng = np.random.default_rng(42)
    draws = np.zeros(5000, dtype=int)
    for idx in data.groupby(['fold','skin','y']).indices.values():
        draws += rng.choice(delta[idx], (len(draws),len(idx))).sum(1)
    lo,hi = np.percentile(draws, [2.5,97.5])
    return dict(stage=stage, n=len(data), before=int((a==y).sum()), after=int((b==y).sum()),
                fixed=int((delta==1).sum()), harmed=int((delta==-1).sum()), net=int(delta.sum()),
                lo=lo, hi=hi, fn_fixed=int((~a & b & y).sum()), fn_added=int((a & ~b & y).sum()),
                fp_fixed=int((a & ~b & ~y).sum()), fp_added=int((~a & b & ~y).sum()))


def review_diagnostics(full, no_v):
    """Decompose pooled AUROC and track the false positives unique to the full model."""
    y = full.y.to_numpy(bool)
    entered = full.p1_used.to_numpy(bool)
    first = full.prob.to_numpy()
    last = np.where(full.p2_used, full.p2, np.where(entered, full.p1, first))
    def concordance(p):
        diff = p[y, None] - p[None, ~y]
        return (diff > 0) + 0.5 * (diff == 0)
    a, b = concordance(first), concordance(last)
    np.testing.assert_allclose([a.mean(), b.mean()], [roc_auc_score(y, p) for p in (first, last)])
    count = entered[y, None].astype(int) + entered[None, ~y]
    pairs = {}
    for k, label in enumerate(('neither', 'one', 'both')):
        mask = count == k
        pairs[label] = dict(n=int(mask.sum()), initial=float(a[mask].sum()), final=float(b[mask].sum()))
    assert full.index.equals(no_v.index) and full.y.equals(no_v.y)
    extra = full[(full.y == 0) & (full.pred == 1) & (no_v.pred == 0)]
    fp = dict(n=len(extra), entered=int(extra.p1_used.sum()), handed_off=int(extra.handoff.sum()),
              corrected_auto=int((~extra.handoff & (extra['last'] == 0)).sum()),
              persistent_auto=int((~extra.handoff & (extra['last'] == 1)).sum()))
    return dict(auc_pairs_by_number_reviewed=pairs, initial_fp_only_in_full=fp)


def run(d, out):
    keys = ['id','fold','role']
    data = pd.read_csv(d/'visual.csv').merge(pd.read_csv(d/'scores.csv'), on=keys, validate='one_to_one')
    assert len(data)==1451 and np.isfinite(data[['B','Q','z']]).all().all()
    locks = pd.DataFrame(json.loads((d/'locked.json').read_bytes())['locks'])
    original = pd.read_csv(d/'oof.csv')
    frames, params = [], []
    for fold, part in data.groupby('fold'):
        part = part.copy()
        par = locks[(locks.fold==fold)&(locks.arm=='preset')&(locks.fair==1)].iloc[0].platt
        part['V'] = expit(par['intercept'] + par['weights'][0]*part.z)
        c, dev = part[part.role=='C'], part[part.role=='D']
        assert len(c)==len(dev)==80 and set(c.id).isdisjoint(dev.id)
        for name,w in WEIGHTS.items():
            z = logit(part[['B','Q','V']].to_numpy() @ w)
            cal = offsets(z[part.role=='C'], c.y, c.est.astype(str))
            for fc in (0,1):
                score = fair(z,part.est.astype(str),cal) if fc else z
                op = operating_point(dev.y,score[part.role=='D'])
                assert op['spec'] >= .8
                params.append(dict(fold=fold,arm=name,fair=fc,B_pct=w[0]*100,Q_pct=w[1]*100,
                                   V_pct=w[2]*100,specificity=op['spec'],fn=op['fn'],fp=op['fp'],
                                   cut=expit(op['threshold'])))
                t=part[part.role=='E'].copy()
                assert set(t.id).isdisjoint(set(dev.id)|set(c.id))
                val=score[part.role=='E']
                t['prob']=expit(val)
                t['cut']=expit(op['threshold'])
                t['base']=expit(z[part.role=='E'])
                t['offset']=val-z[part.role=='E']
                t['pred']=(val>=op['threshold']).astype(int)
                t['fair']=fc
                t['arm']=name
                frames.append(t)
    # P1/P2 scores and thresholds are shared across all P0 variants.
    later=original[(original.arm=='preset')&(original.fair==1)][['id','fold','y','skin','p1','p2','cut1','cut2']]
    x=pd.concat(frames).merge(later,on=['id','fold','y','skin'],validate='many_to_one')
    assert len(x)==651*2*len(WEIGHTS)
    probabilities=x[['prob','p1','p2']].to_numpy()
    thresholds=x[['cut','cut1','cut2']].to_numpy()
    scores=expit(logit(probabilities)-logit(thresholds))
    np.testing.assert_array_equal(scores>=.5,probabilities>=thresholds)
    x[['score0','score1','score2']]=scores
    inside=(scores>=.425)&(scores<=.575)
    x[['p1_used','p2_used','handoff']]=np.logical_and.accumulate(inside,axis=1)
    np.testing.assert_array_equal(x.pred,x.score0>=.5)
    x['last']=np.where(x.p2_used,x.score2>=.5,np.where(x.p1_used,x.score1>=.5,x.pred)).astype(int)
    for arm in ('B',):
        a=x[x.arm==arm].set_index(['fair','id']).sort_index()
        b=original[original.arm==arm].set_index(['fair','id']).sort_index()
        assert a.index.equals(b.index)
        np.testing.assert_allclose(a.prob,b.prob,rtol=0,atol=1e-12)
        np.testing.assert_array_equal(a.pred,b.pred)
    # Keep individual predictions only beside the private inputs.
    primary=x[(x.arm=='auc_fixed')&(x.fair==1)].sort_values('id')
    assert len(primary)==primary.id.nunique()==651
    primary.to_csv(d/'centered15_oof.csv',index=False)
    rows=[]; pairs=[]; groups=[]; arms={}; terminal=[]
    for (name,fc),g in x.groupby(['arm','fair']):
        g=g.set_index('id',verify_integrity=True).sort_index()
        arms[name,fc]=g
        assert len(g)==651 and g.y.sum()==166
        y=g.y==1; h=g.pred==1; ok=h==y
        ex=g.p1_used & ~g.handoff
        au=~g.handoff
        sens=[]
        for skin,t in g.groupby('skin'):
            hit=(t.y==t.pred)
            tp=int((hit & (t.y==1)).sum()); positive=int(t.y.sum())
            groups.append(dict(arm=name,fair=fc,skin=skin,n=len(t),correct=hit.sum(),positive=positive,tp=tp,
                               fn=positive-tp,fp=int((~hit & (t.y==0)).sum()),acc=hit.mean(),sens=tp/positive))
            sens.append(tp/positive)
        last=g['last'].to_numpy(bool)
        truth=g.y.to_numpy(bool)
        final_prob=np.where(g.p2_used,g.p2,np.where(g.p1_used,g.p1,g.prob))
        final_sens=[last[truth & (g.skin.to_numpy()==k)].mean() for k in (12,34,56)]
        terminal.append(dict(arm=name,fair=fc,n=len(g),correct=int((last==truth).sum()),
            accuracy=float((last==truth).mean()),auc=roc_auc_score(truth,final_prob),
            fn=int((~last & truth).sum()),fp=int((last & ~truth).sum()),
            sensitivity=float(last[truth].mean()),specificity=float((~last[~truth]).mean()),
            sens12=final_sens[0],sens34=final_sens[1],sens56=final_sens[2],
            worst=min(final_sens),gap=np.ptp(final_sens),p1=int(g.p1_used.sum()),
            p2=int(g.p2_used.sum()),handoff=int(g.handoff.sum()),auto_n=int(au.sum()),
            auto_correct=int((g.loc[au,'last']==g.loc[au,'y']).sum()),
            auto_accuracy=float((g.loc[au,'last']==g.loc[au,'y']).mean())))
        rows.append(dict(arm=name,fair=fc,correct=ok.sum(),accuracy=ok.mean(),fn=(~h&y).sum(),fp=(h&~y).sum(),
                         auc=roc_auc_score(y,g.prob),sensitivity=h[y].mean(),specificity=(~h[~y]).mean(),
                         sens12=sens[0],sens34=sens[1],sens56=sens[2],gap=np.ptp(sens),worst=min(sens),
                         p1=g.p1_used.sum(),p2=g.p2_used.sum(),handoff=g.handoff.sum(),exit_n=ex.sum(),
                         exit_before=ok[ex].sum(),exit_after=(g['last'][ex]==g.y[ex]).sum(),
                         auto_n=au.sum(),auto_correct=(g['last'][au]==g.y[au]).sum()))
    for (name,fc),t in arms.items():
        if name=='auc_fixed' and fc==1:continue
        ref=arms['auc_fixed',1 if name=='auc_fixed' else fc]
        assert t[['fold','skin','y']].equals(ref[['fold','skin','y']])
        for stage in ['pred','last']:
            pairs.append(dict(reference='auc_fixed',ref_fair=int(ref.fair.iloc[0]),compared=name,fair=fc,**paired(ref,t,stage)))
    details = review_diagnostics(arms['auc_fixed',1], arms['without_V',1])
    (out/'review_diagnostics.json').write_text(json.dumps(details, indent=2)+'\n', encoding='utf8')
    lock=pd.DataFrame(params)
    selected=lock.query("arm=='auc_fixed' and fair==1")
    np.testing.assert_allclose(selected[['fn','fp']].mean(),winner[['fn_mean','fp_mean']].iloc[0])
    fold_errors=[]
    for row in lock[(lock.fair==1)&(lock.arm=='auc_fixed')].sort_values('fold').itertuples():
        part=arms[row.arm,1]
        held=part[part.fold==row.fold]
        fold_errors.append(dict(fold=row.fold+1,arm=row.arm,dev_n=80,dev_fn=int(row.fn),dev_fp=int(row.fp),
                                held_n=len(held),held_fn=int(((held.y==1)&(held.pred==0)).sum()),
                                held_fp=int(((held.y==0)&(held.pred==1)).sum())))
    pd.DataFrame([p for p in pairs if p['ref_fair']==1 and p['stage']=='pred']).to_csv(
        out/'paired.csv',index=False,lineterminator='\n')
    pd.DataFrame(fold_errors).to_csv(out/'fold_errors.csv',index=False,lineterminator='\n')
    terminal_selected=[r for r in terminal if (r['arm']=='auc_fixed' and r['fair'] in (0,1)) or (r['arm'] in ('without_Q','without_V') and r['fair']==1)]
    for table,name in [(terminal_selected,'terminal_ablation'),(lock,'development_locks'),(rows,'metrics'),(groups,'module_groups'),(pairs,'paired_weights')]:
        pd.DataFrame(table).to_csv(out/(name+'.csv'),index=False,lineterminator='\n')
    print(pd.DataFrame(rows).query('fair==1').to_string(index=False))


if __name__ == '__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('experiment',type=Path)
    p.add_argument('--out',type=Path,default=PROJECT/'results/single_full')
    args=p.parse_args()
    run(args.experiment,args.out)
