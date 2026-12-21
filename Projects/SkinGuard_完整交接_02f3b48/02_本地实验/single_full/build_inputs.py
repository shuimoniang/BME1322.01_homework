"""Reconstruct all C/D/E inputs with the same local feature and card rules."""
from pathlib import Path
import sys,json,hashlib,collections
import numpy as np
from PIL import Image

root=Path(__file__).resolve().parents[2]
repo=root/'SkinGuard_latest_phase9'
sys.path[:0]=[str(repo/'src'),str(repo/'scripts/film4'),str(repo/'knowledge_lab_20261217')]
from skinguard.phase11_data import load_clean_split,design,WORK,DDI_ROOT
from skinguard.phase11_collect import plan
from observations import measure,descriptors
from lookup import Guide

def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()

def main():
 df=load_clean_split();ids=df.DDI_ID.to_numpy();meta=df.set_index('DDI_ID'); pics=DDI_ROOT/'Files_files'
 with np.load(WORK/'features.npz') as archive:features={k:archive[k] for k in archive.files}
 assert np.array_equal(ids,features['ddi_ids'])
 plans=plan(df,features); raw={};hashes={}
 for i in ids:
  path=pics/str(meta.at[i,'DDI_file']);hashes[int(i)]=sha(path)
  with Image.open(path) as im:raw[str(i)]=measure(im)
 base=root/'SkinGuard_C_replay_9B/inputs.json'
 old={(r['fold'],r['role'],r['id']):r for r in json.loads(base.read_bytes())}
 guide=Guide();rows=[];counts=collections.Counter()
 provenance=dict(features_sha256=sha(WORK/'features.npz'),features_manifest_sha256=sha(WORK/'features.json'),metadata_sha256=sha(DDI_ROOT/'ddi_metadata.csv'),old_inputs_sha256=sha(base),observation_sha256=sha(repo/'scripts/film4/observations.py'),lookup_sha256=sha(repo/'knowledge_lab_20261217/lookup.py'),reference_sha256=sha(repo/'src/skinguard/phase11_collect.py'),guide_files=guide.fingerprint)
 for fold,(name,f,c,d,e,inner) in enumerate(list(design(df))[:5]):
  observed=dict(zip(ids,descriptors(raw,ids,f)));allowed=set(map(int,ids[f]))
  for role,indices in [('C',c),('D',d),('E',e)]:
   for ix in indices:
    i=int(ids[ix]);refs=list(map(int,plans[name]['rows'][str(i)]['refs'][:4]));assert len(set(refs))==4 and set(refs)<=allowed and i not in refs
    cards=[v['id'] for v in guide._from_refs([meta.at[k,'disease'] for k in refs],observed[i])['comparisons']]
    assert 1<=len(cards)<=2 and len(set(cards))==len(cards) and all(k in guide.guides for k in cards)
    r=dict(id=i,fold=fold,role=role,refs=refs,images=[hashes[k] for k in [i,*refs]],cards=cards)
    legacy=old.get((fold,role,i))
    if legacy is not None:
     diff={k:legacy[k] for k in ('refs','cards') if legacy[k]!=r[k]}
     if diff:r['previous_input_difference']=diff;counts.update([role+'_'+k for k in diff])
    rows.append(r)
  print(name,'F',len(f),'C',len(c),'D',len(d),'E',len(e),flush=True)
 assert len(rows)==1451 and len({(r['fold'],r['role'],r['id']) for r in rows})==1451
 out=repo/'.runtime/experiments/single_full/inputs.json'
 out.write_text(json.dumps(rows,ensure_ascii=False,indent=2)+'\n',encoding='utf8')
 provenance.update(rows=len(rows),roles=dict(collections.Counter(r['role'] for r in rows)),previous_differences=dict(counts),inputs_sha256=sha(out))
 (out.parent/'inputs_provenance.json').write_text(json.dumps(provenance,ensure_ascii=False,indent=2)+'\n',encoding='utf8')
 print('rows',len(rows),'differences',dict(counts),'sha256',provenance['inputs_sha256'],flush=True)
if __name__=='__main__':main()
