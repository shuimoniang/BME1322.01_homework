"""Integration test using the original sealed V6 artifacts and code."""
import os
import sys
from pathlib import Path
import numpy as np
from scipy.special import expit

def replay(root):
    sys.path.insert(0,str(root.parent/"src"))
    from numeric_v6 import ArchiveV6
    a=ArchiveV6(root,root/'phase11/features.npz')
    with np.load(root/'phase11/features.npz') as f:
        ids=f['ddi_ids']
        vec=[]
        for key in ('vit_tta','resnet_tta'):
            x=f[key].astype(float);vec.append(x/np.maximum(np.linalg.norm(x,axis=1,keepdims=True),1e-12))
        x=np.concatenate(vec,axis=1);x/=np.maximum(np.linalg.norm(x,axis=1,keepdims=True),1e-12)
        sim=x@x.T
    index={int(k):i for i,k in enumerate(ids)}
    n=0
    for fold in range(5):
        name='cv'+str(fold+1); b=a.bound['folds'][name]
        parts=tuple(np.array([index[k] for k in b[t]]) for t in 'FCDE')
        path=root/'phase11'/name/'vision.npz'
        a.verify_fold(name,ids,parts,path,a.blind['settings'][name]['vision_sha256'])
        with np.load(path) as z:
            r,v=expit(z['heads'][:,[1,3]]).T;tone=z['tones']
        gaps=np.zeros(len(ids)); inputs={}
        for i in np.r_[parts[1],parts[3]]:
            refs=a.study['folds'][name]['rows'][str(ids[i])]['refs'][:4]
            ix=[index[k] for k in refs]
            gaps[i]=(sim[i,ix[0]]-sim[i,ix[1]]+sim[i,ix[2]]-sim[i,ix[3]])/2
            inputs[fold,int(ids[i])]={'refs':refs}
        a.calculate(name,ids,(parts[1],parts[3]),r,v,tone,gaps,inputs,fold)
        bad=dict(inputs)
        key=(fold,int(ids[parts[3][0]]))
        bad[key]={'refs':list(reversed(bad[key]['refs']))}
        try:
            a.calculate(name,ids,(parts[1],parts[3]),r,v,tone,gaps,bad,fold)
        except ValueError:
            pass
        else:
            raise AssertionError('changed references accepted')
        n+=len(parts[3])
    print('archived E replay passed:',n)
    assert n == 651

def test_real_archive():
    replay(Path(os.environ["SKINGUARD_V6_RUNTIME"]))

if __name__ == "__main__":
    replay(Path(sys.argv[1]))
