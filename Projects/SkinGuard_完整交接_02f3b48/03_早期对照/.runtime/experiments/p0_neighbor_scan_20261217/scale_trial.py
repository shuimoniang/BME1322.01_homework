"""Learn bounded group contributions from disjoint training folds. Never use target group labels."""
from pathlib import Path
from first_scan import (np,sys,ROOT,HERE,WORK,STUDIO,read_json,read_bound,V4_HASH,LIB_HASH,sha,freeze,band,
                   prob,logreg,logloss,expit,logit,load_clean_split,verify_snapshot,design,GROUPS,
                   arr_ids,check_close,FOLDS,calibrate,balance,fit_model)
from skinguard.phase11_fit import tone_probs,weights_for
from skinguard.phase11_data import combined_norm_vecs
from itertools import product
CAPS=(0,5,10,15,20)
OLD='34763709e7621a3f5bc9a80ec4efdd90a172f97470987080479783087ddd2d6c'
def values(h):
    r=round(h/2.5)
    return [i for i in range(-r,r+1)]
def candidate(h):
    q=values(h)
    triples=sorted([p for p in product(q,repeat=3) if sum(p)==0],
                   key=lambda p:(sum(a*a for a in p),p))
    return .5+np.array(triples,dtype=float)/40.
def estimates(r,v,gate,w):
    t=gate@np.asarray(w)
    if t.min()<.30-1.e-10 or t.max()>.70+1.e-10:raise ValueError('weight limit')
    return t*r+(1-t)*v
def mean_loss(y,p):
    p=np.clip(p,1.e-12,1-1.e-12)
    return -np.mean(np.where(y[:,None]==1,np.log(p),np.log1p(-p)),axis=0)
def constant(r,v,y,h):
    q=np.array(sorted(values(h),key=lambda k:(abs(k),k)))/40.+.5
    losses=mean_loss(y,v[:,None]+(r-v)[:,None]*q)
    return float(q[np.argmin(losses)])
def groupfit(r,v,gate,y,h):
    weights=candidate(h)
    p=v[:,None]+(r-v)[:,None]*(gate@weights.T)
    loss=len(y)*mean_loss(y,p)
    for column in weights.T:
        loss+=100*mean_loss(y,v[:,None]+(r-v)[:,None]*column)
    w=weights[np.argmin(loss)]
    assert abs(w.sum()-1.5)<1e-10 and np.max(abs(w-.5))<=h/100+1.e-12
    return w
def nest(meta,f,ids,a,sx,y,t,r,v,gate):
    ix={int(val):i for i,val in enumerate(ids)}
    totals={h:0. for h in CAPS}; seen=set()
    for uval in meta['nested']:
        u,va=[np.array([ix[z] for z in uval[k]]) for k in ('u','v')]
        assert not set(u)&set(va) and set(u)|set(va)==set(f) and not set(va)&seen
        seen.update(va)
        oof=np.full((len(ids),5),np.nan)
        for sub in uval['splits']:
            train,valid=[np.array([ix[z] for z in sub[k]]) for k in ('fit','val')]
            assert set(train)|set(valid)==set(u) and not set(train)&set(valid)
            assert np.isnan(oof[valid]).all()
            for col,feature in enumerate(('resnet_tta','vit_tta')):
                m=fit_model(a[feature][train],y[train],.001,weights_for(y[train],t[train]))
                oof[valid,col]=expit(m.decision_function(a[feature][valid]))
            oof[valid,2:]=tone_probs(sx,t,train,valid)
        assert np.isfinite(oof[u]).all() and np.isnan(oof[va]).all()
        for h in CAPS:
            w=groupfit(oof[u,0],oof[u,1],oof[u,2:],y[u],h)
            totals[h]+=len(va)*logloss(y[va],estimates(r[va],v[va],gate[va],w))
    assert seen==set(f)
    test={h:float(totals[h]/len(f)) for h in CAPS}
    selected=next((h for h in CAPS[1:] if test[h]<=min(test.values())+.001),0)
    return selected,test
def build():
    if not __debug__:raise RuntimeError("Checks required")
    old=read_bound(HERE/'blind.json',OLD)
    study=read_bound(WORK/'study.json',LIB_HASH)
    check=read_bound(STUDIO/'visual_bound.json',V4_HASH)
    assert sha(WORK/'features.npz')==study['features']
    with np.load(WORK/'features.npz') as raw:
        ids=raw['ddi_ids']
        a={name:raw[name] for name in ('resnet_tta','vit_tta','ita')}
    vec=combined_norm_vecs(a,np.arange(len(ids)));sx=np.column_stack([vec,a['ita']/50.]);sim=vec@vec.T
    df=load_clean_split()
    assert np.array_equal(df.DDI_ID.to_numpy(),ids)
    settings={};samples=[]
    for name,F,C,D,E,inner in design(df):
        if name not in FOLDS:continue
        arc=verify_snapshot(read_json(WORK/'local'/name/'automatic.json'))
        f=check['folds'][name]
        assert arc['run_id']==f['base']==old['settings'][name]['source']
        for ix,key in [(F,'F'),(C,'C'),(D,'D'),(E,'E')]:assert f[key]==arr_ids(ids,ix)
        meta=read_json(WORK/name/'vision.json')
        assert meta['file']==old['settings'][name]['vision_sha256']==sha(WORK/name/'vision.npz')
        assert meta['train']==arr_ids(ids,F) and meta['targets']==arr_ids(ids,np.r_[C,D,E])
        with np.load(WORK/name/'vision.npz') as model:
            r=expit(model['heads'][:,1]);v=expit(model['heads'][:,3])
            gate=model['tones'];stack=expit(model['stack'][:,0])
        check_close(np.sum(gate,axis=1),np.ones(len(ids)))
        assert np.all(gate>=0)
        est=np.array(GROUPS)[gate.argmax(axis=1)]; hard=np.eye(3)[gate.argmax(axis=1)]
        y=np.full(len(ids),-1,int); t=np.full(len(ids),'??',dtype='<U2');legal=np.r_[F,C,D]
        y[legal]=df.loc[legal,'y'].to_numpy();t[F]=df.loc[F,'skin_str'].to_numpy()
        assert y[F].tolist()==meta['train_y'] and t[F].tolist()==meta['train_tone'] and (y[E]==-1).all() and (t[E]=='??').all()
        cap,loss=nest(meta,F,ids,a,sx,y,t,r,v,gate)
        g,q,refs,mapping=balance(ids,sim,y,F,C,D,E,inner,meta,study['folds'][name])
        prev=old['folds'][name]
        check_close(q[E],[z['q'] for z in prev])
        predictions={'stack':stack,'resnet':r,'vit':v,'half':.5*r+.5*v}
        ws={};alphas={}
        for h in CAPS[1:]:
            w=groupfit(r[F],v[F],gate[F],y[F],h)
            c=constant(r[F],v[F],y[F],h)
            hw=groupfit(r[F],v[F],hard[F],y[F],h)
            ws[h]=dict(soft=w.tolist(),common=c,hard=hw.tolist())
            predictions['soft'+str(h)]=estimates(r,v,gate,w)
            predictions['global'+str(h)]=c*r+(1-c)*v
            predictions['hard'+str(h)]=estimates(r,v,hard,hw)
            alphas[h]=gate@w
        chosen='soft'+str(cap) if cap else 'half'
        predictions['chosen']=predictions[chosen]
        predictions['global_chosen']=predictions['global'+str(cap)] if cap else predictions['half']
        predictions['hard_chosen']=predictions['hard'+str(cap)] if cap else predictions['half']
        wsel=ws[cap]['soft'] if cap else [.5,.5,.5]
        weights=gate@wsel
        rec=[dict(fold=name,id=z['id'],neg=z['neg'],later={'complete':z['later']['complete']},arms={},
            w=float(weights[i]),group_probs=gate[i].tolist(),est=str(est[i]),res=float(r[i]),vit=float(v[i]),
            vraw=float(predictions['chosen'][i]),q=float(q[i]),g=float(g[i])) for i,z in zip(E,prev,strict=True)]
        assert [z['id'] for z in rec]==arr_ids(ids,E)
        neg=np.array([z['neg'] for z in rec]);K=arc['lock']['k']
        locks={};platt={}
        for key,visual in predictions.items():
            if key!='stack':
                p=logreg(logit(visual[F])[:,None],y[F],1.0)
                assert p['weights'][0]>0
                platt[key]=p
                visual=prob(p,logit(visual)[:,None])
            for pct in (0,5):
                tag=key+'_'+str(pct)
                base=visual if not pct else .95*visual+.05*q
                z,lock=calibrate(logit(base),y,est,C,D,E)
                order=np.lexsort((ids[E],-z));keep=set(order[neg[order]][:K].tolist())
                assert len(keep)==K
                locks[tag]=lock
                for j,row in enumerate(rec):
                    p=float(expit(z[j]))
                    step=dict(p=p,positive=bool(z[j]>=lock['op']['threshold']),gray=band(p),selected=j in keep)
                    if key=='stack':
                        src=prev[j]['arms']['w005' if pct else 'w000']
                        check_close(p,src['p'])
                        assert all(step[m]==src[m] for m in ('positive','gray','selected'))
                    row['arms'][tag]=step
        settings[name]=dict(cap=cap,w=wsel,validation={str(k):v for k,v in loss.items()},
             grid={str(h):z for h,z in ws.items()},locks=locks,platt=platt,gap=mapping['final'],run=arc['run_id'])
        samples.extend(rec)
        print(name,cap,wsel,'range',round(min(weights[E]),5),round(max(weights[E]),5),flush=True)
    assert len(samples)==len({r['id'] for r in samples})==651
    return dict(engine=sha(Path(__file__)),protocol=sha(HERE/'scale_protocol.md'),base_protocol=sha(HERE/'tone_protocol.md'),old=OLD,settings=settings,rows=samples)
if __name__=='__main__':print('Sealed',freeze(HERE/'scale_private.json',build()))
