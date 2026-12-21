"""Replay frozen V6 parameters only after checking their original inputs."""
import hashlib
import json
import numpy as np
from scipy.special import expit, logit
from skinguard.phase11_data import GROUPS

HASHES = {
    'experiments/p0_neighbor_scan_20261217/scale_private.json': '900b509564285fbf1023528210c7a7381b4245f58563e397c2a10cfc3318c350',
    'experiments/p0_neighbor_scan_20261217/blind.json': '34763709e7621a3f5bc9a80ec4efdd90a172f97470987080479783087ddd2d6c',
    'phase11/study.json': '0dc78e1397f8b0c58dd2e7bc0a013b364cb85f57e2d0e8e9ce428f6459f72518',
    'video/revision4/visual_bound.json': '1cf978d749edefb95e7a05757ddebfc56b49d49ea1cee153670772737f6681a7',
}
def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()
def require(condition, message):
    if not condition:
        raise ValueError('archived-v6: '+message)
def close(a,b,message):
    require(np.allclose(a,b,rtol=0,atol=1e-10),message)

class ArchiveV6:
    def __init__(self,root,features):
        data={}
        for rel,expected in HASHES.items():
            path=root/rel
            require(sha(path)==expected,rel+' digest mismatch')
            data[rel]=json.loads(path.read_text(encoding='utf8'))
        self.scale=data[next(iter(HASHES))]
        self.blind=data['experiments/p0_neighbor_scan_20261217/blind.json']
        self.study=data['phase11/study.json']
        self.bound=data['video/revision4/visual_bound.json']
        require(sha(features)==self.study['features'],'feature cache digest mismatch')
        require(len(self.scale['rows'])==651 and len({r['id'] for r in self.scale['rows']})==651,'invalid archived rows')
    def verify_fold(self,name,ids,parts,vision,vision_sha):
        bound=self.bound['folds'][name]
        for label,part in zip('FCDE',parts):
            require(ids[part].tolist()==bound[label],name+' '+label+' split mismatch')
        expected=self.blind['settings'][name]['vision_sha256']
        require(vision_sha==expected and sha(vision)==expected,name+' vision cache digest mismatch')
    def calculate(self,name,ids,parts,r,v,tone,gaps,inputs,fold):
        s=self.scale['settings'][name]
        targets=np.concatenate(parts)
        refs=self.study['folds'][name]['rows']
        for i in targets:
            item=inputs.get((fold,int(ids[i])))
            require(item is not None and item['refs']==refs[str(ids[i])]['refs'][:4],name+' reference mismatch for '+str(ids[i]))
        weights=np.asarray(s['w'])
        mix=v+(r-v)*(tone@weights)
        fit=s['platt']['chosen']
        b=expit(fit['intercept']+fit['weights'][0]*logit(mix))
        gap=s['gap']
        q=expit(gap['intercept']+gap['weights'][0]*gaps)
        est=np.asarray(GROUPS)[tone.argmax(axis=1)]
        delta=s['locks']['chosen_5']['cal']['delta']
        offset=np.array([delta[x] for x in est])
        cut=s['locks']['chosen_5']['cut']
        archived={row['id']:row for row in self.scale['rows'] if row['fold']==name}
        require(set(archived)==set(ids[parts[1]].tolist()),name+' archived E IDs mismatch')
        for i in parts[1]:
            row=archived[int(ids[i])]
            close([r[i],v[i],*tone[i],gaps[i],q[i],mix[i]], [row['res'],row['vit'],*row['group_probs'],row['g'],row['q'],row['vraw']],name+' inputs mismatch for '+str(ids[i]))
            p=expit(logit(.95*b[i]+.05*q[i])-offset[i])
            close(p,row['arms']['chosen_5']['p'],name+' output mismatch for '+str(ids[i]))
            require(bool(p>=cut)==row['arms']['chosen_5']['positive'],name+' classification mismatch')
        return b,q,offset,cut
