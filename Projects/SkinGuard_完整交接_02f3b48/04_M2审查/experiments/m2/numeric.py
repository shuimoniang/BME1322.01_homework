"""Rebuild B/Q using historical V6 grid and DMY feature banks. Project P1/P2 for all targets."""
import sys,json,argparse
from pathlib import Path
from itertools import product
import numpy as np
import pandas as pd
from scipy.special import expit,logit
from PIL import Image
sys.path[:0]=['replay/src','SkinGuard/scripts/film4']
from skinguard.phase11_data import WORK,design,load_clean_split,combined_norm_vecs,GROUPS,read_json
from skinguard.phase11_fit import fit_model,offsets,fair,operating_point
from skinguard.phase11_archive import Archive
from skinguard.phase11_collect import ranked_pairs
import upgrade as up
from observations import measure
parser=argparse.ArgumentParser()
parser.add_argument('--mode', choices=['original','archived-v6'], default='original')
parser.add_argument('--archive-root', type=Path, help='historical .runtime directory')
args=parser.parse_args()
if args.mode == 'archived-v6' and args.archive_root is None:
    parser.error('--archive-root is required for archived-v6')
if args.mode == 'archived-v6':
    from numeric_v6 import ArchiveV6
    archive_v6=ArchiveV6(args.archive_root, WORK/'features.npz')
out=Path('m2')
df=load_clean_split()
ids=df.DDI_ID.to_numpy()
a=np.load(WORK/'features.npz')
assert np.array_equal(a['ddi_ids'],ids)
base=combined_norm_vecs(a,np.arange(len(ids)))
sim=base@base.T
optical=out/'optical.json'
if not optical.exists():
    raw={}
    for i in ids:
        with Image.open(up.FILES/f'{i:06d}.png') as im:
            raw[str(i)]=measure(im)
    optical.write_text(json.dumps(raw))
obs=read_json(optical)
def get(name):
    path=out/'bio'/(name+'_bio.npz')
    meta=read_json(path.with_suffix('.json'))
    assert up.sha(path)==meta['file'] and meta['model']==up.MODEL_SHA
    v=np.load(path)['emb'].astype(float)
    return meta['entries'],up.norm(v[:,0]+v[:,1]),up.norm(v[:,2])
dr,full,detail=get('ddi')
pr,pf,pc=get('pad')
assert len(pr)==1240 and [r['id'] for r in dr]==ids.tolist()
assert len({r['sha'] for r in dr+pr})==len(dr)+len(pr)
ext,rank,psim,_=up.prep_external(full,detail,pf,pc,pr)
# Generate potential outcomes before applying the M2 routing mask.
up.within=lambda p:True
inputs={(r['fold'],r['id']):r for r in read_json(out/'inputs.json')}
grid=np.array([g for g in product([.45,.475,.5,.525,.55],repeat=3) if abs(sum(g)-1.5)<1e-7])
records=[]
for fold,(name,f,c,d,e,inner) in enumerate(design(df)):
    if fold==5:break
    arc=Archive('local',name)
    path=WORK/name/'vision.npz'
    assert up.sha(path)==arc.body['vision_sha']
    vis=dict(np.load(path))
    if args.mode == 'archived-v6':
        archive_v6.verify_fold(name, ids, (f,c,d,e), path, arc.body['vision_sha'])
    y=df.y.to_numpy().copy()
    y[e]=-1
    data=up.split_payload(name,(f,c,d,e,inner),y,{j:df.disease.iloc[j] for j in f},arc,vis,ids,
                          full,detail,sim,full@full.T,(ext,rank,psim,pr),obs)
    later={r['id']:r['local'] for r in data['rows']}
    tone=vis['tones']
    est=np.array(GROUPS)[tone.argmax(1)]
    r,v=expit(vis['heads'][:,[1,3]]).T
    if args.mode == 'original':
        blends=v[:,None]+(r-v)[:,None]*(tone@grid.T)
        k=np.argmin(np.mean((blends[f]-y[f,None])**2,axis=0))
        x=logit(blends[:,k])[:,None]
        b=fit_model(x[f],y[f],.1).predict_proba(x)[:,1]
    gaps=np.zeros(len(ids))
    for tr,te in list(inner)+[(f,np.r_[c,d,e])]:
        for i in te:
            refs=ranked_pairs(sim[i],y,tr,ids)[:4]
            if (fold,int(ids[i])) in inputs:
                if inputs[fold,int(ids[i])]['refs'] != ids[refs].tolist():
                    raise ValueError(f'reference mismatch: fold={fold}, id={ids[i]}')
            gaps[i]=(sim[i,refs[::2]]-sim[i,refs[1::2]]).mean()
    if args.mode == 'archived-v6':
        b,q,offset,cut = archive_v6.calculate(name, ids, (c,e), r, v, tone, gaps, inputs, fold)
        print(name, 'archived-v6', cut, flush=True)
    else:
        q=fit_model(gaps[f,None],y[f],1).predict_proba(gaps[:,None])[:,1]
        raw=logit(.95*b+.05*q)
        adjusted=fair(raw,est,offsets(raw[c],y[c],est[c]))
        offset=raw-adjusted
        cut=expit(operating_point(y[d],adjusted[d])['threshold'])
        print(name,grid[k],cut,flush=True)
    for i in np.r_[c,e]:
        rec=dict(id=ids[i],fold=fold,role='C' if i in c else 'E',B=b[i],Q=q[i],offset=offset[i],cut=cut)
        if i in e:
            for t,item in enumerate(later[ids[i]],1):
                rec[f'p{t}']=item['p']
                rec[f'cut{t}']=item['cut']
        records.append(rec)
pd.DataFrame(records).to_csv(out/('numeric.csv' if args.mode == 'original' else 'numeric_v6.csv'),index=False)
