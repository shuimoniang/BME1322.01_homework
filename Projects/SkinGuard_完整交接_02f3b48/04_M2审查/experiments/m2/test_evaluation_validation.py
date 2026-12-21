import numpy as np
import pandas as pd
import pytest
from evaluation_validation import join_inputs, paired_rows, fused_scores, pathway

def make_data():
    rows = []
    for fold in range(5):
        rows += [dict(id=10000+fold*100+i, role='C', fold=fold) for i in range(80)]
        rows += [dict(id=fold*131+i, role='E', fold=fold) for i in range(131 if fold == 0 else 130)]
    numeric = pd.DataFrame(rows)
    for key in ['B','Q','offset','cut','p1','p2','cut1','cut2']:
        numeric[key] = 0.5
    numeric.loc[numeric.role == 'C', ['p1','p2','cut1','cut2']] = np.nan
    return rows, numeric

def test_valid_join_and_order():
    rows, numeric = make_data()
    result = join_inputs(rows, numeric.sample(frac=1, random_state=2))
    assert result.id.tolist() == [r['id'] for r in rows]

def test_missing_extra_and_duplicate_keys():
    rows, numeric = make_data()
    with pytest.raises(ValueError, match='keys differ'):
        join_inputs(rows, numeric.iloc[:-1])
    with pytest.raises(ValueError, match='duplicate keys'):
        join_inputs(rows, pd.concat([numeric, numeric.iloc[:1]]))

def test_bad_fold_and_nonfinite():
    rows, numeric = make_data()
    numeric.loc[0,'B'] = np.nan
    with pytest.raises(ValueError, match='finite'):
        join_inputs(rows, numeric)
    rows[0]['fold'] = 7
    numeric.loc[0,'fold'] = 7
    with pytest.raises(ValueError, match='folds'):
        join_inputs(rows, numeric)

def test_pairing_checks_order_fold_and_truth():
    a = pd.DataFrame(dict(id=[0,1], fold=[0,1], y=[1,0]))
    paired_rows(a, a.copy())
    for col in ['id','fold','y']:
        b = a.copy()
        b[col] = b[col].iloc[::-1].to_numpy()
        with pytest.raises(ValueError, match=col):
            paired_rows(a, b)
def test_missing_evaluation_pathway_rejected():
    rows, numeric = make_data()
    numeric.loc[numeric.role == 'E', 'p1'] = np.nan
    with pytest.raises(ValueError, match='pathway'):
        join_inputs(rows, numeric)

def test_production_fusion_and_pathways():
    x = pd.DataFrame(dict(B=[.2,.8], Q=[.4,.6], M2=[.8,.2], offset=[0.,0.]))
    base, score = fused_scores(x, 'M2')
    np.testing.assert_allclose(base, [.21,.79])
    np.testing.assert_allclose(score, [.30,.70])
    p = pd.Series([.35,.65,.2,.8,.2])
    base = pd.Series([.35,.65,.8,.2,.2])
    x = pd.DataFrame(dict(cut=[.5]*5,p1=[.35,.65,.2,.8,.5],p2=[.35,.65,.8,.2,.5],cut1=[.5]*5,cut2=[.5]*5))
    hit, gray, cross, one, two, hand, final, positive = pathway(x,p,base,True)
    assert gray.tolist() == [True,True,False,False,False]
    assert cross.tolist() == [False,False,True,True,False]
    assert one.tolist() == [True,True,True,True,False]
    assert two.tolist() == [True,True,False,False,False]
    assert hand.tolist() == [True,True,False,False,False]
    np.testing.assert_allclose(final, [.35,.65,.2,.8,.2])
    assert positive.tolist() == [False,True,False,True,False]
    assert pathway(x,p,base,False)[3].tolist() == [True,True,False,False,False]

def test_existing_summary_invariants():
    from pathlib import Path
    root = Path(__file__).parent / 'results'
    initial = pd.read_csv(root/'initial.csv')
    routes = pd.read_csv(root/'routes.csv')
    pairs = pd.read_csv(root/'paired.csv')
    assert len(initial) == 24 and len(routes) == 8 and len(pairs) == 9
    assert ((initial.correct + initial.fn + initial.fp) == initial.n).all()
    assert ((routes.auto + routes.handoff) == 651).all()
    assert ((routes.correct + routes.fn + routes.fp) == routes.auto).all()
    assert ((routes.handoff <= routes.p2) & (routes.p2 <= routes.p1)).all()
    assert (pairs.net == pairs.fixed - pairs.harmed).all()
    assert (pairs.low <= pairs.high).all()