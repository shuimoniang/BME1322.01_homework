from protocol import *
import json, numpy as np
from PIL import Image
sys.path[:0]=['SkinGuard/scripts/film4','SkinGuard/knowledge_lab_20261217']
from observations import measure,descriptors
from lookup import Guide,META
from skinguard.phase11_data import load_clean_split,design
from skinguard.phase11_collect import plan
assert sha('../Data/ddi_data/ddi_metadata.csv')==META
df=load_clean_split()
ids=df.DDI_ID.to_numpy()
dx=dict(zip(ids,df.disease))
guide=Guide()
a=np.load('replay/.runtime/phase11/features.npz')
assert np.array_equal(ids,a['ddi_ids'])
plans=plan(df,a)
raw={}
for i in ids:
    with Image.open(image_path(i)) as im:
        raw[str(i)]=measure(im)
rows=json.loads((old.BASE/'inputs.json').read_text())
banks=json.loads((old.BASE/'banks.json').read_text())
hashes={i:sha(image_path(i)) for i in ids}
for fold,(name,f,c,d,e,_) in enumerate(design(df)):
    if fold==5:break
    for part,idx in zip('FCDE',[f,c,d,e]):
        assert set(ids[idx])==set(banks[fold][part])
    obs=dict(zip(ids,descriptors(raw,ids,f)))
    for r in rows:
        if r['fold']!=fold:continue
        i=r['id']
        refs=plans[name]['rows'][str(i)]['refs'][:4]
        assert i in banks[fold][r['role']] and set(refs)<=set(ids[f]) and i not in refs
        assert [int(df.set_index('DDI_ID').at[k,'y']) for k in refs]==[1,0,1,0]
        r['changed']=refs!=r['refs']
        r['refs']=refs
        r['images']=[hashes[j] for j in [i,*refs]]
        result=guide._from_refs([dx[j] for j in refs],obs[i])
        r['cards']=[g['id'] for g in result['comparisons']]
        for field in ['B','Q','offset']:r.pop(field)
lib=cards()
keys={key(r,message(r,g,v,lib)) for r in rows for g in ARMS for v in (0,1)}
cfg=dict(fingerprint=digest(rows),transformers='5.8.0',model=str(MODEL),directions=len(keys))
print(cfg,flush=True)
(RUN/'inputs.json').write_text(json.dumps(rows))
(RUN/'manifest.json').write_text(json.dumps(cfg))
