"""Symmetric routing around the locked Spec80 boundaries, without fitting on E.

Usage: python scan_gray.py EXPERIMENT_DIR
Inputs are private. Only aggregate counts and rates are written.
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.special import expit, logit

PROJECT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(PROJECT / 'src'))
from skinguard.phase11_fit import offsets, fair, operating_point

# Total width increases by 5 percentage points. Even rows also give the
# requested 5-point grid on either side. Zero is the no-review control.
WIDTHS = range(0, 101, 5)


def band(scores, width):
    return (scores >= (100-width)/200) & (scores <= (100+width)/200) if width else np.zeros_like(scores, bool)


def development(exp, locks):
    keys = ['fold','role','id']
    a = pd.read_csv(exp/'visual.csv').query("role in ['C','D']")
    b = pd.read_csv(exp/'scores.csv', usecols=keys+['z']).query("role in ['C','D']")
    x = a.merge(b,on=keys,validate='one_to_one')
    assert len(x)==len(a)==len(b)==800
    pars = json.loads((exp/'locked.json').read_bytes())['locks']
    scores = []
    for f, t in x.groupby('fold'):
        c = t.role.eq('C').to_numpy()
        assert c.sum()==(~c).sum()==80 and t.id.is_unique
        par, = [r['platt'] for r in pars if r['arm']=='preset' and r['fair']==1 and r['fold']==f]
        v = expit(t.z.to_numpy()*par['weights'][0]+par['intercept'])
        w = locks.loc[f,['B_pct','Q_pct','V_pct']].to_numpy(dtype=float)/100
        np.testing.assert_allclose(w,[.365,.145,.49])
        z = logit(np.column_stack((t.B,t.Q,v)) @ w)
        g = t.est.astype(str).to_numpy()
        delta = offsets(z[c],t.y.to_numpy()[c],g[c])
        val = fair(z[~c],g[~c],delta)
        op = operating_point(t.y.to_numpy()[~c],val)
        np.testing.assert_allclose(expit(op['threshold']),locks.loc[f,'cut'],rtol=0,atol=1e-12)
        scores.append(expit(val-op['threshold']))
    s = np.stack(scores)
    assert s.shape==(5,80)
    return np.array([band(s,w).sum(1) for w in WIDTHS])


def scan(exp,out):
    locks = pd.read_csv(out/'development_locks.csv').query("arm=='auc_fixed' and fair==1").set_index('fold')
    counts = development(exp, locks)
    # Use development workload only, before loading evaluation outcomes.
    closest = min(range(1,len(counts)),key=lambda j:abs(counts[j].sum()-40))
    selected = WIDTHS[closest]
    print('Development: closest to 10% by total width (pp)',selected,counts[closest],counts[closest].sum()/400)
    x = pd.read_csv(exp/'centered15_oof.csv').sort_values('id')
    assert len(x)==x.id.nunique()==651 and x.y.sum()==166
    assert x.arm.eq('auc_fixed').all() and x.fair.eq(1).all()
    p = x[['prob','p1','p2']].to_numpy()
    cuts = x[['cut','cut1','cut2']].to_numpy()
    assert np.all((cuts>0)&(cuts<1)) and np.all((p>0)&(p<1))
    np.testing.assert_allclose(cuts[:,0],x.fold.map(locks.cut),rtol=0,atol=1e-12)
    s = expit(logit(p)-logit(cuts))
    pred = s>=.5
    np.testing.assert_array_equal(pred,p>=cuts)
    y = x.y.to_numpy(bool)
    initial = pred[:,0]
    ix = np.arange(len(x))
    records = []
    for w, dc in zip(WIDTHS, counts):
        enter, second, hand = np.logical_and.accumulate(band(s,w),axis=1).T
        stage = enter.astype(int)+second.astype(int)
        after1 = pred[ix,enter.astype(int)]
        last = pred[ix,stage]
        auto = ~hand
        exits = enter & auto
        fixed = auto & (initial!=y) & (last==y)
        harmed = auto & (initial==y) & (last!=y)
        correct = auto & (last==y)
        fn = auto & ~last & y
        fp = auto & last & ~y
        assert correct.sum()+fn.sum()+fp.sum()==auto.sum()
        assert (fixed|harmed).sum()==(exits & (initial!=last)).sum()
        def rate(num,den):
            return num.sum()/den.sum() if den.any() else np.nan
        r = dict(width_pp=w,half_width_pp=w/2,low=(100-w)/200,high=(100+w)/200,
                 dev_enter=dc.sum(),dev_rate=dc.sum()/400,nearest_dev_10=int(w==selected),
                 p1=enter.sum(),review_rate=enter.mean(),p2=second.sum(),exits=exits.sum(),
                 handoff=hand.sum(),handoff_malignant=(hand&y).sum(),auto=auto.sum(),coverage=auto.mean(),
                 auto_before=(auto & (initial==y)).sum(),correct=correct.sum(),auto_acc=rate(correct,auto),
                 fn=fn.sum(),fp=fp.sum(),sens=rate(correct&y,auto&y),spec=rate(correct&~y,auto&~y),
                 fixed=fixed.sum(),harmed=harmed.sum(),net=fixed.sum()-harmed.sum(),
                 fn_fixed=(fixed&y).sum(),fn_added=(harmed&y).sum(),fp_fixed=(fixed&~y).sum(),fp_added=(harmed&~y).sum(),
                 provisional_p1_correct=(after1==y).sum(),p2_fixed=((after1!=y)&(last==y)).sum(),
                 p2_harmed=((after1==y)&(last!=y)).sum(),
                 provisional_correct=(last==y).sum(),provisional_acc=(last==y).mean())
        for k in [12,34,56]:
            mask=auto & y & (x.skin.to_numpy()==k)
            r['sens'+str(k)] = rate(correct&mask,mask)
        r['sens_min'] = min(r['sens12'],r['sens34'],r['sens56']) if all(
            np.isfinite(r['sens'+str(k)]) for k in [12,34,56]) else np.nan
        records.append(r)
    result=pd.DataFrame(records)
    result['reported'] = result.width_pp.eq(15).astype(int)
    r = result.loc[result.reported.eq(1)].iloc[0]
    assert (r.p1,r.p2,r.handoff,r.provisional_correct)==(x.p1_used.sum(),x.p2_used.sum(),x.handoff.sum(),(x['last']==x.y).sum())
    result.to_csv(out/'gray_scan.csv',index=False,lineterminator='\n')
    print(result[['width_pp','dev_rate','p1','p2','handoff','correct','auto','auto_acc','fn','fp','fixed','harmed','provisional_correct']].round(4).to_string(index=False))
    print(result[result.reported==1].to_string(index=False))


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('experiment',type=Path)
    args=parser.parse_args()
    scan(args.experiment,PROJECT/'results/single_full')
