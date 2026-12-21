"""Validation for the frozen M2 evaluation protocol."""
import numpy as np
import pandas as pd
from scipy.special import expit, logit

KEYS = ['id', 'role', 'fold']

def require(condition, message):
    if not condition:
        raise ValueError(message)

def join_inputs(records, numeric):
    left = pd.DataFrame(records)
    for name, frame in [('inputs', left), ('numeric', numeric)]:
        require(all(k in frame for k in KEYS), f'{name}: missing key column')
        require(not frame[KEYS].isna().any().any(), f'{name}: null keys')
        require(not frame.duplicated(KEYS).any(), f'{name}: duplicate keys')
    left = left.copy()
    left['_input_order'] = np.arange(len(left))
    merged = left.merge(numeric, on=KEYS, how='outer', validate='1:1', indicator=True, sort=False)
    require((merged['_merge'] == 'both').all(), 'inputs and numeric keys differ')
    merged = merged.sort_values('_input_order', kind='stable').drop(columns=['_merge', '_input_order']).reset_index(drop=True)
    require(len(merged) == 1051, 'expected 1051 calibration and evaluation rows')
    require(set(merged.fold) == set(range(5)), 'expected folds 0 through 4')
    require(set(merged.role) == {'C', 'E'}, 'unexpected role')
    for fold, group in merged.groupby('fold'):
        c = group[group.role == 'C']
        e = group[group.role == 'E']
        require(len(c) == 80 and len(e) in (130, 131), f'fold {fold}: invalid role counts')
        require(not set(c.id).intersection(e.id), f'fold {fold}: C/E overlap')
    evaluation = merged[merged.role == 'E']
    require(len(evaluation) == 651 and evaluation.id.is_unique, 'evaluation IDs must be unique and total 651')
    cols = ['B','Q','offset','cut','p1','p2','cut1','cut2']
    require(all(c in merged for c in cols), 'numeric columns missing')
    require(np.isfinite(merged[['B','Q','offset','cut']].to_numpy(dtype=float)).all(), 'common numeric values must be finite')
    require(np.isfinite(evaluation[['p1','p2','cut1','cut2']].to_numpy(dtype=float)).all(), 'evaluation pathway values must be finite')
    for col in ['B','Q','cut']:
        require(merged[col].between(0, 1).all(), f'{col}: outside [0, 1]')
    for col in ['p1','p2','cut1','cut2']:
        require(evaluation[col].between(0, 1).all(), f'{col}: outside [0, 1]')
    return merged

def paired_rows(a, b):
    require(len(a) == len(b), 'paired rows have unequal lengths')
    for column in ('id', 'fold', 'y'):
        require(a[column].equals(b[column]), f'paired {column} mismatch')

def fused_scores(x, arm):
    base = expit(logit(.95*x.B + .05*x.Q) - x.offset)
    p = base if arm == 'baseline' else expit(logit(.80*x.B + .05*x.Q + .15*x[arm]) - x.offset)
    return base, p

def pathway(x, p, base, extra):
    hit = p >= x.cut
    gray = p.between(.35, .65)
    cross = hit != (base >= x.cut)
    one = gray | (extra & cross)
    two = one & x.p1.between(.35, .65)
    hand = two & x.p2.between(.35, .65)
    final = np.where(two, x.p2, np.where(one, x.p1, p))
    cut = np.where(two, x.cut2, np.where(one, x.cut1, x.cut))
    return hit, gray, cross, one, two, hand, final, final >= cut