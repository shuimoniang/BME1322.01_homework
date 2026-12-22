"""Audit fixed-score routing, preserving the actual stopping stage for each case.
Usage: python audit_rounds.py PRIVATE/centered15_oof.csv ORIGINAL_REPLAY_DIRECTORY
"""
import argparse
import hashlib
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score


def audit(predictions, archive, out):
    x = pd.read_csv(predictions).set_index(['fold','id'],verify_integrity=True).sort_index()
    assert len(x)==651 and x.y.sum()==166 and (x.arm=='auc_fixed').all() and x.fair.eq(1).all()
    # The numeric archive contains hypothetical later scores for every E case.
    digest=next(row.split()[0] for row in (archive/'SHA256SUMS').read_text().splitlines()
                if row.split()[-1]=='m2/numeric.csv')
    assert hashlib.sha256((archive/'numeric.csv').read_bytes()).hexdigest()==digest
    fields=['p1','cut1','p2','cut2']
    for file in ['numeric.csv','calibrated.csv']:
        source=pd.read_csv(archive/file).query("role=='E'").set_index(['fold','id'],verify_integrity=True).sort_index()
        assert x.index.equals(source.index)
        np.testing.assert_allclose(source[fields],x[fields],rtol=0,atol=1e-12)
        print(file,'max absolute errors:',(source[fields]-x[fields]).abs().max().to_dict())

    scores=x[['score0','score1','score2']].to_numpy()
    p=x[['prob','p1','p2']].to_numpy()
    t=x[['cut','cut1','cut2']].to_numpy()
    np.testing.assert_allclose(scores,p*(1-t)/(p*(1-t)+(1-p)*t),rtol=0,atol=1e-12)
    np.testing.assert_array_equal(scores>=.5,p>=t)
    used1=x.score0.between(.425,.575)
    used2=used1 & x.score1.between(.425,.575)
    refer=used2 & x.score2.between(.425,.575)
    assert used1.equals(x.p1_used) and used2.equals(x.p2_used) and refer.equals(x.handoff)
    probs=[x.prob,x.p1.where(used1,x.prob)]
    probs.append(x.p2.where(used2,probs[1]))
    cuts=[x.cut,x.cut1.where(used1,x.cut)]
    cuts.append(x.cut2.where(used2,cuts[1]))
    pred=[p>=c for p,c in zip(probs,cuts)]
    assert pred[0].equals(x.pred.astype(bool)) and pred[2].equals(x['last'].astype(bool))
    masks={'all_provisional':x.y.notna(),'auto':~refer,'entered_P1':used1,'entered_P2':used2,
           'exit_P1':used1 & ~used2,'exit_P2':used2 & ~refer,'handoff_provisional':refer}
    rows=[]
    for cohort,mask in masks.items():
        for stage in range(3):
            y=x.loc[mask,'y'].astype(bool)
            a=pred[max(0,stage-1)][mask]
            b=pred[stage][mask]
            tp=int((y&b).sum());tn=int((~y&~b).sum())
            rows.append(dict(cohort=cohort,stage='P'+str(stage),n=len(y),positive=y.sum(),
                             tp=tp,tn=tn,fn=y.sum()-tp,fp=(~y).sum()-tn,
                             acc=(y==b).mean(),sens=b[y].mean(),spec=(~b[~y]).mean(),
                             auc=roc_auc_score(y,probs[stage][mask]),
                             fn_added=(a&~b&y).sum(),fn_fixed=(~a&b&y).sum(),
                             fp_added=(~a&b&~y).sum(),fp_fixed=(a&~b&~y).sum()))
    results=pd.DataFrame(rows)
    results.to_csv(out/'round_metrics.csv',index=False,lineterminator='\n')
    print(results.round(4).to_string(index=False))
    assert x.groupby(level='fold')[['cut','cut1','cut2']].nunique().eq(1).all().all()
    thresholds=x.groupby(level='fold')[['cut','cut1','cut2']].first()
    thresholds.index+=1
    thresholds.to_csv(out/'round_thresholds.csv',lineterminator='\n')


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('predictions',type=Path)
    parser.add_argument('archive',type=Path)
    parser.add_argument('--out',type=Path,default=Path(__file__).resolve().parents[2]/'single_full')
    args=parser.parse_args()
    audit(args.predictions,args.archive,args.out)
