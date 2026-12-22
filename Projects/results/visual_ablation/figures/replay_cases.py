"""Reconstruct the four reported cases offline.

Run with paths to the authorized SkinGuard .runtime directory and ddi_metadata.csv.
P0 uses recorded references. P1/P2 images are reconstructed locally from embeddings.
The probabilities and decision cutoffs come from the actual out-of-fold run.
"""
import argparse
import csv
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.special import expit, logit


def read(path):
    return json.loads(path.read_bytes())


def norm(x):
    return x / np.maximum(np.linalg.norm(x, axis=1, keepdims=True), 1e-12)


def nearest(sim, labels, keys, allowed):
    pairs = []
    for label in (1, 0):
        pool = allowed[labels[allowed] == label]
        pairs.append(pool[np.lexsort((keys[pool], -sim[pool]))][:2])
    return np.array(pairs).T.ravel()


def write_csv(path, rows):
    with path.open('w', newline='', encoding='utf8') as stream:
        w = csv.DictWriter(stream, fieldnames=list(rows[0]), lineterminator='\n')
        w.writeheader()
        w.writerows(rows)


def main(runtime, metadata, predictions, out):
    exp = runtime/'experiments/expanded41'
    records = pd.read_csv(predictions).set_index('id',verify_integrity=True)
    initial = {r['id']:r for r in read(exp/'inputs.json') if r['role']=='E'}
    with metadata.open(encoding='utf-8-sig') as f:
        meta = {int(r['DDI_ID']): r for r in csv.DictReader(f)}
    studio = runtime/'video/revision4'
    archive = read(studio/'visual_bound.json')

    def embeddings(name):
        bank = read(studio/f'{name}_bio.json')
        path = studio/f'{name}_bio.npz'
        assert hashlib.sha256(path.read_bytes()).hexdigest() == bank['file']
        with np.load(path) as data:
            a = data['emb'].astype(float)
        return bank['entries'], norm(a[:,0]+a[:,1]), norm(a[:,2])

    ddi, full, central = embeddings('ddi')
    pad, pf, pc = embeddings('pad')
    ids = np.array([r['id'] for r in ddi])
    index = {i:k for k,i in enumerate(ids)}
    assert len(index) == len(records) == 651 and len(pad)==1240
    labels = np.array([int(meta[i]['malignant'].lower()=='true') for i in ids])
    assert labels.sum() == 166
    py = np.array([r['y'] for r in pad])
    with np.load(runtime/'phase11/features.npz') as f:
        assert np.array_equal(f['ddi_ids'],ids)
        classic = norm(np.hstack([norm(f[k].astype(float)) for k in ['vit_tta','resnet_tta']]))
    target, external = norm(full+central), norm(pf+pc)

    rows, references, effects = [], [], []
    for case in [22,137,1]:
        rec = records.loc[case]
        fold = 'cv'+str(int(rec.fold)+1)
        v = archive['folds'][fold]
        i=index[case]
        lib=np.array([index[k] for k in v['F']])
        assert case in v['E'] and i not in lib
        sim0=classic@classic[i]
        first=np.array([index[j] for j in initial[case]['refs']])
        assert set(first)<=set(lib)
        sim1=full@full[i]
        second=nearest(sim1,labels,ids,lib[~np.isin(lib,first)])
        sim2=external@target[i]
        third=nearest(sim2,py,np.arange(len(py)),np.arange(len(py)))
        groups_of_refs=[(first,sim0),(second,sim1),(third,sim2)]
        gaps=[float((s[k[::2]]-s[k[1::2]]).mean()) for k,s in groups_of_refs]
        base=rec.base
        assert abs(expit(logit(base)+rec.offset)-rec.prob)<1e-12
        effects.append(dict(case=case,B=rec.B,Q=rec.Q,V=rec.V,precal=base,offset=rec.offset,
                            calibrated=rec.prob,est=int(rec.est),skin=int(rec.skin)))
        path=[(rec.prob,rec.cut,rec.score0)]
        if rec.p1_used:path.append((rec.p1,rec.cut1,rec.score1))
        if rec.p2_used:path.append((rec.p2,rec.cut2,rec.score2))
        assert (path[-1][2]>=.5)==rec['last']
        for j,(prob,cut,score) in enumerate(path):
            assert abs(expit(logit(prob)-logit(cut))-score)<1e-12
            refs,sim=groups_of_refs[j]
            source='DDI' if j<2 else 'PAD'
            rr=dict(case=case,round=j,p=prob,cut=cut,score=score,source=source)
            for field,k in zip(['mal1','ben1','mal2','ben2'],refs):
                no=int(ids[k]) if j<2 else int(k)
                dx=meta[no]['disease'] if j<2 else pad[k]['label']
                assert (labels[k] if j<2 else py[k])==int(field.startswith('mal'))
                rr[field]=f'{no} ({sim[k]:.3f})'
                references.append(dict(case=case,round=j,source=source,ref=no,
                                       label='malignant' if field.startswith('mal') else 'benign',
                                       diagnosis=dx,cosine=float(sim[k])))
            rows.append(dict(**rr,gap=gaps[j],target_label='malignant' if labels[i] else 'benign',
                             target_diagnosis=meta[case]['disease'],positive=int(score>=.5),gray=int(.425<=score<=.575)))
    write_csv(out/'case_trajectories.csv',rows)
    write_csv(out/'case_references.csv',references)
    write_csv(out/'case_contributions.csv',effects)


if __name__ == '__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('runtime',type=Path)
    parser.add_argument('metadata',type=Path)
    parser.add_argument('--predictions',type=Path,required=True)
    parser.add_argument('--out',type=Path,default=Path(__file__).resolve().parents[2])
    args=parser.parse_args()
    main(args.runtime,args.metadata,args.predictions,args.out)
