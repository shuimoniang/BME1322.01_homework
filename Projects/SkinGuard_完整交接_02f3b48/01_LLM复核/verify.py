"""Offline verification of already locked predictions. No labels or API needed."""
from pathlib import Path
import hashlib,json
import numpy as np
import pandas as pd
base=Path(__file__).resolve().parent
for row in (base/'SHA256SUMS').read_text().splitlines():
    sha,path=row.split('  ',1)
    assert hashlib.sha256((base/path).read_bytes()).hexdigest()==sha, path
s=pd.read_csv(base/'scores_CDE.csv')
x=pd.read_csv(base/'oof_8arms.csv')
locks=json.loads((base/'fold_locks.json').read_bytes())
assert len(s)==1451 and not s.duplicated(['fold','role','id']).any()
assert s.role.value_counts().to_dict()=={'C':400,'D':400,'E':651}
e=s[s.role=='E']
assert e.id.nunique()==len(e)==651
a=e[e.ab_audit]
assert len(a)==s.z_reverse.notna().sum()==200
assert ((a.z_forward>=0)==(a.z_reverse>=0)).sum()==185
expit=lambda z:1/(1+np.exp(-z))
np.testing.assert_allclose(expit(s.z_forward),s.V_raw,atol=1e-12,rtol=0)
assert len(locks)==40 and len(x)==5208
for l in locks:
    k=l['fold']
    t=x[(x.fold==k)&(x.arm==l['arm'])&(x.fair==l['fair'])].sort_values('id')
    r=e[e.fold==k].sort_values('id')
    assert t.id.tolist()==r.id.tolist()
    p=l['platt']
    v=expit(p['intercept']+p['weights'][0]*r.z_forward)
    np.testing.assert_allclose(v,t.V,atol=1e-12,rtol=0)
    mix=(r.B*(1000-l['q']-l['v'])+r.Q*l['q']+v*l['v'])/1000
    z=np.log(mix/(1-mix))-r.est.map({g:l['o'+str(g)] for g in [12,34,56]})
    np.testing.assert_allclose(expit(z),t.prob,atol=1e-12,rtol=0)
    assert np.array_equal(z>=l['cut'],t.pred)
    p1=t.prob.between(.35,.65)
    p2=p1&t.p1.between(.35,.65)
    assert p1.equals(t.p1_used) and p2.equals(t.p2_used)
    assert (p2&t.p2.between(.35,.65)).equals(t.handoff)
    assert np.array_equal(np.where(p2,t.p2>=t.cut2,np.where(p1,t.p1>=t.cut1,t.pred)),t.last_model_prediction)
print('OK: all hashes, 1451 scores, 200 swaps, 40 locks, 5208 OOF rows, decisions and handoffs')
