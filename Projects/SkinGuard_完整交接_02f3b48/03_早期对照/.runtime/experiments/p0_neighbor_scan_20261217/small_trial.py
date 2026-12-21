"""Nested calibration of weak first-panel signals. All data and decisions remain on the host."""
from first_scan import (np,ROOT,HERE,WORK,STUDIO,FOLDS,LOCAL,LIB_HASH,V4_HASH,
    logreg,logloss,prob,logit,expit,calibrate,freeze,sha,band,arr_ids,hash_obj,read_bound,
    load_clean_split,verify_snapshot,read_json,design,GROUPS,pair_row,check_close)
from skinguard.phase11_data import combined_norm_vecs, FILES
from PIL import Image, ImageOps
from pathlib import Path
WEIGHTS=(2,3,4,5)
OLD='34763709e7621a3f5bc9a80ec4efdd90a172f97470987080479783087ddd2d6c'
def crop(img):
    x=ImageOps.exif_transpose(img).convert('RGB')
    w,h=x.size
    s=min(w,h)*7//10;i=(w-s)//2;j=(h-s)//2
    if s<1:raise ValueError('Empty crop')
    return np.asarray(x.crop((i,j,i+s,j+s)).resize((128,128),Image.Resampling.LANCZOS),dtype=np.float64).reshape(-1)
def pixel_similarity(df):
    md=read_json(WORK/'features.json')
    x=np.empty((len(df),128*128*3),np.float64)
    for i,r in enumerate(df.itertuples()):
        path=FILES/r.DDI_file
        assert path.parent==FILES and sha(path)==md['images'][str(r.DDI_ID)]
        with Image.open(path) as pic:x[i]=crop(pic)
    sq=np.sum(x*x,axis=1)
    mse=(sq[:,None]+sq[None,:]-2*(x@x.T))/x.shape[1]
    assert np.all(np.diag(mse)==0) and np.min(mse)>=0
    count=int(np.sum(np.triu(mse==0,1)))
    ps=10*np.log10(255.**2/np.maximum(mse,1.e-12))
    for i in range(0,len(df)-1,10):
        check_close(10*np.log10(255.**2/max(1.e-12,np.mean((x[i]-x[i+1])**2))),ps[i,i+1])
    return ps,count
def gap(aff,r,i):
    return float(aff[i,r[::2]].mean()-aff[i,r[1::2]].mean())
def signals(sim,ps,ids,y,F,C,D,E,inner,meta,source):
    n=len(ids);ix={int(v):i for i,v in enumerate(ids)}
    g=np.full((n,2),np.nan);q=g.copy();banks={}
    assert not set(F)&set(E)
    for j,(u,v) in enumerate([*inner,(F,np.r_[C,D,E])]):
        assert set(u)<=set(F) and not set(u)&set(v)
        for i in v:
            r,z=pair_row(sim,y,u,i,ids)
            assert i not in banks
            banks[i]=r
            sealed=source['rows'][str(ids[i])]
            assert sealed['refs'][:4]==arr_ids(ids,r) and source['parts'][sealed['part']]['library']==arr_ids(ids,u)
            g[i,:]=z,gap(ps,r,i)
        if j<len(inner):
            sub=meta['nested'][j]
            assert sub['u']==arr_ids(ids,u) and sub['v']==arr_ids(ids,v)
            deep=np.full((n,2),np.nan)
            for s in sub['splits']:
                a,b=(np.array([ix[l] for l in s[k]]) for k in ('fit','val'))
                assert set(a)|set(b)==set(u) and not set(a)&set(b) and np.isnan(deep[b]).all()
                for i in b:
                    r,z=pair_row(sim,y,a,i,ids)
                    deep[i,:]=z,gap(ps,r,i)
            assert np.isfinite(deep[u]).all() and np.isnan(deep[v]).all()
            for k in (0,1):
                m=logreg(deep[u,k,None],y[u],1.)
                q[v,k]=prob(m,g[v,k,None])
    assert np.isfinite(g).all()
    both={}
    for k,mode in enumerate(('cos','psnr')):
        m=logreg(g[F,k,None],y[F],1.)
        q[np.r_[C,D,E],k]=prob(m,g[np.r_[C,D,E],k,None])
        both[mode]=m
    assert np.isfinite(q).all()
    return q,g,both
def build():
    if not __debug__:raise RuntimeError('Assertions required')
    df=load_clean_split()
    parent=read_bound(HERE/'blind.json',OLD)
    study=read_bound(WORK/'study.json',LIB_HASH)
    assert sha(WORK/'features.npz')==study['features']
    with np.load(WORK/'features.npz') as z:
        ids=z['ddi_ids']
        v=combined_norm_vecs(z,np.arange(len(df)))
    assert np.array_equal(ids,df.DDI_ID.to_numpy())
    sim=v@v.T
    ps,zero=pixel_similarity(df)
    print('Centred RGB crops checked',len(df),'off-diagonal zero MSE',zero,flush=True)
    locks={};samples=[]
    for name,F,C,D,E,inner in design(df):
        if name not in FOLDS:continue
        arc=verify_snapshot(read_json(WORK/'local'/name/'automatic.json'))
        meta=read_json(WORK/name/'vision.json')
        assert meta['file']==sha(WORK/name/'vision.npz')==parent['settings'][name]['vision_sha256']
        assert meta['train']==arr_ids(ids,F) and meta['targets']==arr_ids(ids,np.r_[C,D,E])
        assert arc['run_id']==parent['settings'][name]['source']
        with np.load(WORK/name/'vision.npz') as v:
            raw=v['stack'][:,0];est=np.array(GROUPS)[v['tones'].argmax(axis=1)]
        y=np.full(len(ids),-1,int);dev=np.r_[F,C,D]
        y[dev]=df.loc[dev,'y'].to_numpy()
        assert np.all(y[E]==-1) and y[F].tolist()==meta['train_y']
        q,g,mapping=signals(sim,ps,ids,y,F,C,D,E,inner,meta,study['folds'][name])
        p=expit(raw);prior=float(y[F].mean())
        preds={'baseline':raw};losses={}
        for j,mode in enumerate(('cos','psnr','shrink')):
            val=q[:,j] if mode!='shrink' else prior
            for w in WEIGHTS:
                mixture=(1-w/100)*p+w/100*val
                tag=mode+str(w);preds[tag]=logit(mixture)
                losses[tag]=logloss(y[F],mixture[F])
        win=min((mode+str(w) for mode in ('cos','psnr') for w in WEIGHTS),
                key=lambda k:(losses[k],int(k.startswith('psnr')),int(k[-1])))
        preds['selected']=preds[win]
        prev=parent['folds'][name]
        held=[dict(id=r['id'],fold=name,neg=r['neg'],later={'complete':r['later']['complete']},arms={}) for r in prev]
        assert [r['id'] for r in held]==arr_ids(ids,E)
        check_close(q[E,0],[r['q'] for r in prev],1e-10)
        mask=np.array([r['neg'] for r in held],bool);K=arc['lock']['k']
        arm_locks={}
        for tag,z in preds.items():
            score,lock=calibrate(z,y,est,C,D,E)
            order=np.lexsort((ids[E],-score));queue=set(order[mask[order]][:K].tolist())
            assert len(queue)==K
            arm_locks[tag]=lock
            for t,i in enumerate(E):
                a=float(expit(score[t]))
                step=dict(p=a,positive=bool(score[t]>=lock['op']['threshold']),gray=band(a),selected=t in queue)
                if tag in ('baseline','cos2','cos5'):
                    old=prev[t]['arms'][{'baseline':'w000','cos2':'w002','cos5':'w005'}[tag]]
                    check_close(a,old['p'],1.e-12)
                    assert all(step[k]==old[k] for k in ('positive','gray','selected'))
                held[t]['arms'][tag]=step
        locks[name]=dict(source=arc['run_id'],choice=win,F_losses=losses,Q=mapping,arms=arm_locks)
        samples.extend(held)
        print(name,'chosen on F:',win,'validated',len(E),flush=True)
    assert len(samples)==len({r['id'] for r in samples})==651
    return dict(engine=sha(Path(__file__)),protocol=sha(HERE/'small_protocol.md'),old=OLD,
                zero_other_pairs=zero,folds=locks,rows=samples)
if __name__=='__main__':print('Sealed',freeze(HERE/'small_private.json',build()))
