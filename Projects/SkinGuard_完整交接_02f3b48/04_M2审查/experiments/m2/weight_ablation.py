"""Matched numeric-only ablation on the original local V6 features. No LLM imputation."""
import argparse
import hashlib
import json
import sys
from itertools import product
from pathlib import Path

import numpy as np
from scipy.special import expit, logit
from sklearn.metrics import roc_auc_score, average_precision_score, brier_score_loss


def run(root):
    sys.path.insert(0, str(root/'src'))
    from skinguard.phase11_data import WORK, GROUPS, design, load_clean_split, combined_norm_vecs
    from skinguard.phase11_fit import fit_model, offsets, fair, operating_point
    from skinguard.phase11_collect import ranked_pairs
    archive=root/'.runtime/experiments/p0_neighbor_scan_20261217/scale_private.json'
    blob=archive.read_bytes()
    if hashlib.sha256(blob).hexdigest()!='900b509564285fbf1023528210c7a7381b4245f58563e397c2a10cfc3318c350':
        raise ValueError('Unexpected V6 archive')
    saved=json.loads(blob)
    by_id={row['id']:row for row in saved['rows']}
    df=load_clean_split()
    ids=df.DDI_ID.to_numpy()
    y=df.y.to_numpy()
    with np.load(WORK/'features.npz') as feats:
        np.testing.assert_array_equal(ids,feats['ddi_ids'])
        vec=combined_norm_vecs(feats,np.arange(len(ids)))
    sim=vec@vec.T
    grid=np.array([g for g in product([.45,.475,.5,.525,.55],repeat=3) if abs(sum(g)-1.5)<1e-7])
    outputs={}; chosen={}
    for name,f,c,d,e,_ in design(df):
        if name not in saved['settings']:continue
        cfg=saved['settings'][name]
        assert all(by_id[int(ids[i])]['fold']==name for i in e)
        with np.load(WORK/name/'vision.npz') as v:
            tones=v['tones'];r,v=expit(v['heads'][:,[1,3]]).T
        blends=v[:,None]+(r-v)[:,None]*(tones@grid.T)
        w=grid[np.argmin(np.mean((blends[f]-y[f,None])**2,axis=0))]
        chosen[name]={'rebuilt':w.tolist(),'sealed':cfg['w']}
        ix=np.r_[c,d,e]; gap=np.zeros(len(y))
        for i in ix:
            refs=ranked_pairs(sim[i],y,f,ids)[:4]
            gap[i]=(sim[i,refs[::2]]-sim[i,refs[1::2]]).mean()
        q=expit(cfg['gap']['intercept']+cfg['gap']['weights'][0]*gap)
        np.testing.assert_allclose(q[e],[by_id[int(ids[i])]['q'] for i in e],rtol=0,atol=1e-10)
        est=np.array(GROUPS)[tones.argmax(1)]
        for tag,weights,reg in [('rebuilt',w,.1),('old_weights',cfg['w'],.1),('old_weights_and_C',cfg['w'],1.)]:
            m=v+(r-v)*(tones@weights)
            x=logit(m)[:,None]
            b=fit_model(x[f],y[f],reg).predict_proba(x)[:,1]
            raw=logit(.95*b+.05*q)
            adj=fair(raw,est,offsets(raw[c],y[c],est[c]))
            cut=operating_point(y[d],adj[d])['threshold']
            if tag=='old_weights_and_C':
                np.testing.assert_allclose(expit(adj[e]),[by_id[int(ids[i])]['arms']['chosen_5']['p'] for i in e],atol=1e-10,rtol=0)
            for i in e:
                outputs.setdefault(tag,[]).append((int(ids[i]),name,y[i],float(expit(adj[i])),bool(adj[i]>=cut)))
    out={'weights':chosen,'arms':{},'paired':{}}
    for tag,rows in outputs.items():
        if len({r[0] for r in rows})!=651 or len(rows)!=651:raise ValueError('Incomplete evaluation')
        a=np.array([r[2:] for r in rows]);truth,p,hit=a.T
        out['arms'][tag]=dict(correct=int(sum(truth==hit)),fn=int(sum((truth==1)&(hit==0))),fp=int(sum((truth==0)&(hit==1))),auc=roc_auc_score(truth,p),ap=average_precision_score(truth,p),brier=brier_score_loss(truth,p),gray=int(sum((p>=.35)&(p<=.65))))
        ref=outputs['rebuilt']
        assert [r[:3] for r in rows]==[r[:3] for r in ref]
        delta=np.array([int(r[2]==r[4])-int(s[2]==s[4]) for r,s in zip(rows,ref)])
        rng=np.random.default_rng(42);draws=np.zeros(5000)
        for fold in sorted(chosen):
            vec=delta[[r[1]==fold for r in rows]]
            draws+=rng.choice(vec,(5000,len(vec))).sum(1)
        out['paired'][tag]=dict(fixed=int(sum(delta==1)),harmed=int(sum(delta==-1)),net=int(delta.sum()),interval=np.percentile(draws,[2.5,97.5]).tolist(),mean_shift_pp=float(np.mean([100*abs(r[3]-s[3]) for r,s in zip(rows,ref)])))
    return out


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('root',type=Path)
    print(json.dumps(run(parser.parse_args().root),indent=2))
