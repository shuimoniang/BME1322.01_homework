"""Compare early, deferred and absent initial DDI panels without calling a language model."""
from first_scan import (np,sys,Path,ROOT,HERE,STUDIO,WORK,FOLDS,LOCAL,V4_HASH,V5_HASH,LIB_HASH,sha,read_json,read_bound,check_close,
    load_clean_split,load_vectors,prep_external,design,verify_snapshot,arr_ids,GROUPS,ranked_pairs,pair_row,
    calibrate,fit_model,apply_linear,logreg,expit,fair,freeze,band)
from collections import Counter
from evidence4 import subject,cards
SEALED='39ccadbb1b01b01e9e46bfad6518eb54352d6f542717b603ec99319a00da2240'
def documents(obs,diseases):
    # Same initial ranker as policy5.passages. Only the F reference descriptions change.
    kb=cards()
    dx=Counter(subject(y) for y in diseases)
    marks={k+':'+v for k,v in obs.items() if v!='mid'}
    rank=[]
    for k,c in kb.items():
        m=marks.intersection(c['matches']); hits=sum(dx[d] for d in c['dx'])
        if m or hits:rank.append((k,len(m),hits,3*len(m)+min(hits,3)+.6*int(bool(m and hits))))
    rank.sort(key=lambda r:(-r[3],-r[2],r[0]))
    top=[]
    for side in (1,-1,0):
        z=next((v for v in rank if v[1] and kb[v[0]]['side']==side),None)
        if z:top.append(z)
    for z in rank:
        if len(top)==6:break
        if z not in top:top.append(z)
    for key in ('A06','A03'):
        if len(top)>=2:break
        if all(r[0]!=key for r in top):top.append((key,0,0,0))
    return dict(order=[z[0] for z in sorted(top,key=lambda r:(-r[3],-r[2],r[0]))],hits=len(rank),
                fallback=sum(z[3]==0 for z in top),dx_only=sum(z[2]>0 and not z[1] for z in top))
def compare_docs(r,first_dx):
    a=documents(r['observations'],first_dx);b=documents(r['observations'],[])
    return dict(changed_order=a['order']!=b['order'],changed_set=set(a['order'])!=set(b['order']),
        new_titles=len(set(a['order'])-set(b['order'])),old_dx_only=a['dx_only'],
        gained_natural=bool(a['hits'] and not b['hits']),match_a=a['hits']>0,match_b=b['hits']>0,
        pad_a=a['fallback']>0,pad_b=b['fallback']>0,n_a=len(a['order']),n_b=len(b['order']),order=a['order'])
def blind():
    assert __debug__
    ids,full,detail,base,pf,pc,pr,_=load_vectors()
    df=load_clean_split()
    assert np.array_equal(ids,df.DDI_ID.to_numpy())
    ext,pi,_,pm=prep_external(full,detail,pf,pc,pr)
    original=read_bound(STUDIO/'visual_bound.json',V4_HASH)
    expected={s['id']:s for s in read_bound(STUDIO/'sealed_paths42.json',SEALED)['results']['local']}
    trial={r['id']:r for r in read_bound(STUDIO.parent/'revision5/normal_paths.json',V5_HASH)['rows']}
    study=read_bound(WORK/'study.json',LIB_HASH)
    assert len(trial)==20 and len(expected)==651
    sim=base@base.T;bio=full@full.T
    samples=[];models={};receipt_matches=0
    for fold,F,C,D,E,inner in design(df):
        if fold not in FOLDS: continue
        orig=original['folds'][fold]
        for k,ix in [('F',F),('C',C),('D',D),('E',E)]: assert orig[k]==arr_ids(ids,ix)
        snap=verify_snapshot(read_json(WORK/'local'/fold/'automatic.json'))
        assert snap['run_id']==orig['base'] and snap['lock']['main']==LOCAL
        meta=read_json(WORK/fold/'vision.json')
        assert meta['file']==sha(WORK/fold/'vision.npz') and meta['features']==study['features']
        with np.load(WORK/fold/'vision.npz') as archive:
            base_raw=archive['stack'][:,0]
            estimated=np.asarray(GROUPS)[archive['tones'].argmax(axis=1)]
        ya=np.full(len(ids),-1,int);dev=np.r_[F,C,D]
        ya[dev]=df.loc[dev,'y'].to_numpy()
        assert (ya[E]==-1).all() and set(dev).isdisjoint(E)
        conditional=expit(fair(base_raw[E],estimated[E],snap['lock']['cal'][LOCAL]))
        grey={i for i,q in zip(E,conditional,strict=True) if band(q)}
        # E in the deferred path has no first-panel query until the grey flag is known.
        fresh={}; direct={}; early={}; late={}; count=np.zeros(len(ids),int)
        with_first=np.full((len(ids),6),np.nan);with_first[:,0]=base_raw;with_first[:,4:]=ext
        direct_gap=np.full(len(ids),np.nan)
        for u,v in [*inner,(F,np.r_[C,D,E])]:
            assert set(u)<=set(F) and set(u).isdisjoint(v)
            count[v]+=1
            for array,j in [(full,1),(detail,3)]:
                with_first[v,j]=fit_model(array[u],ya[u],.005).decision_function(array[v])
            for i in v:
                r,_=pair_row(sim,ya,u,i,ids)
                early[i]=r
                col=u[~np.isin(u,r)]
                later,g=pair_row(bio,ya,col,i,ids)
                fresh[i]=later
                with_first[i,2]=np.mean(bio[i,later[::2]]-bio[i,later[1::2]])
                check_close(g,with_first[i,2])
                raw,g=pair_row(bio,ya,u,i,ids)
                direct[i]=raw
                direct_gap[i]=np.mean(bio[i,raw[::2]]-bio[i,raw[1::2]])
                check_close(g,direct_gap[i])
                if i in grey:
                    deferred,_=pair_row(sim,ya,F,i,ids)
                    after,g2=pair_row(bio,ya,F[~np.isin(F,deferred)],i,ids)
                    assert np.array_equal(deferred,r) and np.array_equal(after,later)
                    late[i]=g2
        assert (count==1).all() and set(late)==grey and np.isfinite(with_first).all()
        without=with_first.copy();without[:,2]=direct_gap
        assert np.isfinite(without).all()
        delayed=with_first.copy()
        for i,t in late.items():delayed[i,2]=t
        locks=[];probs={k:[] for k in ('current','deferred','no_first','frozen_sensitivity')}
        for j,n in enumerate((3,6)):
            orig_lock=orig['lock'][j]
            same=logreg(with_first[F,:n],ya[F],.15)
            check_close(same['weights'],orig_lock['fusion']['weights'],1e-7)
            check_close(same['intercept'],orig_lock['fusion']['intercept'],1e-8)
            learner=logreg(without[F,:n],ya[F],.15)
            _,new=calibrate(apply_linear(learner,without[:,:n]),ya,estimated,C,D,E)
            new['fusion']=learner;locks.append(new)
            for arm,x,lock in [('current',with_first,orig_lock),('deferred',delayed,orig_lock),
                               ('no_first',without,new),('frozen_sensitivity',without,orig_lock)]:
                raw=apply_linear(lock['fusion'],x[E,:n])
                z=fair(raw,estimated[E],lock['cal'])
                probs[arm].append([(float(expit(a)),bool(a>=lock['op']['threshold'])) for a in z])
        models[fold]=locks
        for t,i in enumerate(E):
            row=orig['rows'][t];did=int(ids[i]);old=expected[did]
            assert row['id']==did and row['refs0']==arr_ids(ids,early[i])
            assert row['gray']==(i in grey) and row['p0']==old['history'][0]['p']
            check_close(conditional[t],row['p0'])
            if row['gray']:
                check_close(row['x'],with_first[i])
                assert arr_ids(ids,fresh[i])==[r['id'] for r in row['refs'][1]]
                assert pi[i].tolist()==[r['id'] for r in row['refs'][2]]
            assert set(early[i])<=set(F) and not set(E)&set(early[i])
            fdx=df.loc[early[i],'disease'].tolist()
            lookup=compare_docs(row,fdx)
            if did in trial:
                assert lookup['order']==trial[did]['initial_review']['documents']
                receipt_matches+=1
            del lookup['order']
            paths={}
            for arm,both in probs.items():
                path=[(row['p0'],bool(row['positive0']))]
                for page in both:
                    if band(path[-1][0]):path.append(page[t])
                paths[arm]=path
            for k in ('current','deferred'):
                assert len(paths[k])==len(old['history'])
                for (p,q),s in zip(paths[k],old['history'],strict=True):
                    check_close(p,s['p']);assert q==s['positive'] and band(p)==s['gray']
            samples.append(dict(id=did,fold=fold,gray=row['gray'],weak=row['ood'],text=lookup,
                overlap=len(set(early[i])&set(direct[i])) if i in grey else None,paths=paths))
        print(fold,len(E),len(grey),'verified')
    assert {r['id'] for r in samples}==set(expected) and len(samples)==651 and receipt_matches==20
    return dict(engine=sha(Path(__file__)),protocol=sha(HERE/'retrieval_protocol.md'),models=models,rows=samples)
if __name__=='__main__':
    print('Locked',freeze(HERE/'retrieval_private.json',blind()))
