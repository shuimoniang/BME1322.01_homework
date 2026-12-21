"""Fixed-window optical cues for retrieval. A central crop is not a lesion segmentation."""
from common4 import *
import numpy as np
from PIL import Image,ImageOps
import cv2
from skinguard.vlm_audit import _to_rgb
cv2.setNumThreads(1)
FEATURES=('colour','balance','texture','red','dark')
def measure(img):
    x=np.asarray(ImageOps.fit(_to_rgb(img),(256,256),Image.Resampling.LANCZOS),np.uint8)
    lab=cv2.cvtColor(x.astype('float32')/255,cv2.COLOR_RGB2LAB)
    lab=cv2.GaussianBlur(lab,(5,5),1.25)
    valid=(lab[:,:,0]>6)&(lab[:,:,0]<97)
    yy,xx=np.ogrid[:256,:256]
    dist=np.sqrt((xx-127.5)**2+(yy-127.5)**2)
    ring=valid&(dist>=96)&(dist<122)
    bg=np.median(lab[ring],axis=0) if ring.sum()>=100 else np.median(lab.reshape(-1,3),axis=0)
    grain=abs(lab[:,:,0]-cv2.GaussianBlur(lab[:,:,0],(17,17),4.))
    measures=[]
    for r in (58,80):
        ok=valid&(dist<r)
        if ok.sum()<80:return {'ok':False,'values':[[0.]*5]*2}
        mid=np.median(lab[ok],axis=0)
        dev=np.linalg.norm(lab[ok]-mid,axis=1)
        delta=np.linalg.norm(lab-lab[::-1,::-1],axis=2)
        pairs=ok&ok[::-1,::-1]
        if pairs.sum()<80:return {'ok':False,'values':[[0.]*5]*2}
        measures.append([float(np.quantile(dev,.85)),float(np.median(delta[pairs])/(np.quantile(dev,.85)+1.)),
            float(np.quantile(grain[ok],.80)),float(mid[1]-bg[1]),float(bg[0]-mid[0])])
    return dict(values=measures,ok=bool(valid[dist<80].mean()>.8 and valid[(dist>=96)&(dist<122)].mean()>.65))
def build():
    from skinguard.phase11_data import METADATA_SHA
    import csv
    meta=DDI_ROOT/'ddi_metadata.csv'
    assert sha(meta)==METADATA_SHA
    base=read_json(WORK/'features.json')
    with meta.open(encoding='utf-8-sig') as f:names={r['DDI_ID']:r['DDI_file'] for r in csv.DictReader(f)}
    result={}
    for k,m in base['images'].items():
        p=FILES/names[k]
        assert p.parent==FILES and sha(p)==m
        with Image.open(p) as img:result[k]=measure(img)
    assert len(result)==651
    print('Optical observations',len(result),'usable windows',sum(r['ok'] for r in result.values()))
    freeze(STUDIO/'optical.json',dict(script=sha(Path(__file__)),images=seal(base['images']),values=result))
def descriptors(observed,ids,train):
    x=np.array([observed[str(i)]['values'] for i in ids])
    qualified=np.asarray([observed[str(i)]['ok'] for i in ids])
    sample=x[train[qualified[train]]]
    assert len(sample)>250
    quant=np.quantile(sample,[.3,.7],axis=0)
    scores=(x>quant[0]).astype(int)+(x>=quant[1]).astype(int)
    out=[]
    for i in range(len(ids)):
        stable=[(feat,('low','mid','high')[a]) for feat,a,b in zip(FEATURES,*scores[i]) if a==b]
        out.append(dict(stable) if qualified[i] else {})
    return out
if __name__=='__main__':build()
