"""Isolated training and blind projection. No network, receipts or changes to released models."""
import csv, hashlib, json, os, sys
from pathlib import Path
for k in ("OMP_NUM_THREADS","MKL_NUM_THREADS","OPENBLAS_NUM_THREADS"):
    os.environ[k]="2"
HERE=Path(__file__).resolve().parent
ROOT=next(p for p in HERE.parents if (p/'src/skinguard/phase11_fit.py').is_file())
sys.path[:0]=[str(ROOT/"src"),str(ROOT/"scripts/film4")]
import numpy as np
from scipy.special import expit,logit
from skinguard.phase11_data import (WORK, GROUPS, design, load_clean_split, inner_fold,
                                     canonical, digest, read_json)
from skinguard.phase11_fit import (apply_linear,linear_params,fit_model,operating_point,
                                    fair, offsets, LOCAL, NUM)
from skinguard.phase11_collect import ranked_pairs
from skinguard.phase11_benchmark import verify_snapshot
from upgrade import load_vectors, prep_external
from common4 import STUDIO,sha,read_bound
GRID=tuple(sorted({2,*range(0,101,5)}))
BASE='w000'
FOLDS=tuple('cv'+str(i) for i in range(1,6))
V4_HASH='1cf978d749edefb95e7a05757ddebfc56b49d49ea1cee153670772737f6681a7'
LIB_HASH='0dc78e1397f8b0c58dd2e7bc0a013b364cb85f57e2d0e8e9ce428f6459f72518'
V3_HASH='a484279ddf184df7708694143f7f0c8d8313f223094256f73928fd51e00a004f'
V5_HASH='514377142887d3ad977cf4f22fd2b050e770f1598b32aa844730ee16a3d962ca'
# Columns 0 (Numeric), 1 (full), 2 (DDI gap), 3 (central), 4 (external head), 5 (external gap).
ABLATE={'refit':[[0],[0]], 'heads':[[0,1],[0,1,3,4]],'gaps':[[0,2],[0,2,5]],
        'complete':[[0,1,2],[0,1,2,3,4,5]]}
for col,tag in ((1,'full'),(2,'ddi_gap'),(3,'center'),(4,'pad_head'),(5,'pad_gap')):
    ABLATE['no_'+tag]=[[k for k in x if k!=col] for x in ABLATE['complete']]
def hash_obj(obj):return digest(canonical(obj).encode())
def locked_file(path,content):
    if path.exists():
        if path.read_bytes()!=content:raise FileExistsError(str(path))
    else:
        with path.open('xb') as f:f.write(content)
    return sha(path)
def freeze(path,obj):return locked_file(path,canonical(obj).encode('utf8'))
def arr_ids(ids,a):return list(map(int,ids[a]))
def band(p):return .35<=p<=.65
def logloss(y,p):
    p=np.clip(p,1e-12,1-1e-12)
    return float(-np.mean(y*np.log(p)+(1-y)*np.log1p(-p)))
def prob(m,x):return expit(apply_linear(m,x))
def logreg(x,y,c):return linear_params(fit_model(x,y,c))
def check_close(a,b,eps=1e-10):
    if not np.allclose(a,b,rtol=0,atol=eps):raise ValueError(('mismatch',float(np.max(np.abs(np.array(a)-np.array(b))))))
def pair_row(sim,y,pool,i,ids):
    assert i not in pool and set(np.unique(y[pool]))=={0,1}
    r=ranked_pairs(sim[i],y,pool,ids)[:4]
    assert y[r].tolist()==[1,0,1,0] and len(set(r))==4
    g=float(sim[i,r[y[r]==1]].mean()-sim[i,r[y[r]==0]].mean())
    return r,g
def gaps(sim,y,pool,query,ids):
    assert not np.intersect1d(pool,query).size
    return np.array([pair_row(sim,y,pool,i,ids)[1] for i in query])
def balance(ids,X,y,F,C,D,E,inner,meta,lib):
    # Each outer training target uses its own smaller training bank.
    m=len(ids);g=np.full(m,np.nan); q=np.full(m,np.nan)
    ref4={};scope={};selected=[]
    for j,(u,v) in enumerate([*inner,(F,np.r_[C,D,E])]):
        assert set(u)<=set(F) and not set(v)&set(u)
        if j<len(inner):
            sub=meta['nested'][j]
            assert arr_ids(ids,u)==sub['u'] and arr_ids(ids,v)==sub['v']
        for i in v:
            assert i not in ref4
            r,g[i]=pair_row(X,y,u,i,ids)
            ref4[i]=r
            z=lib['rows'][str(ids[i])]
            assert z['refs'][:4]==arr_ids(ids,r)
            check_close(z['similarities'][:4],X[i,r])
            assert lib['parts'][z['part']]['library']==arr_ids(ids,u)
    assert len(ref4)==m and np.isfinite(g).all()
    # The Platt mapping for each block V is trained on new splits wholly in U.
    rev={int(k):i for i,k in enumerate(ids)}
    for j,(u,v) in enumerate(inner):
        sub=meta['nested'][j];deep=np.full(m,np.nan)
        for item in sub['splits']:
            a,b=([rev[t] for t in item[k]] for k in ('fit','val'))
            assert not set(a)&set(b) and set(a+b)==set(u)
            assert np.isnan(deep[b]).all()
            deep[b]=gaps(X,y,np.array(a),np.array(b),ids)
        assert np.all(np.isfinite(deep[u])) and np.isnan(deep[v]).all()
        model=logreg(deep[u,None],y[u],1.0)
        q[v]=prob(model,g[v,None]);selected.append(model)
    model=logreg(g[F,None],y[F],1.0)
    outer=np.r_[C,D,E]
    q[outer]=prob(model,g[outer,None])
    assert np.isfinite(q).all()
    return g,q,ref4,dict(final=model,sub=selected)
def calibrate(z,y,groups,C,D,E):
    fit=offsets(z[C],y[C],groups[C])
    assert np.all(y[E]==-1)
    xd=fair(z[D],groups[D],fit)
    op=operating_point(y[D],xd)
    xe=fair(z[E],groups[E],fit)
    assert op['spec']>=.8
    return xe,dict(cal=fit,op=op,cut=float(expit(op['threshold'])))
def evaluate_first(num,q,g,y,est,ids,F,C,D,E,archive):
    base=expit(num)
    losses={str(w):logloss(y[F],(1-w/100)*base[F]+(w/100)*q[F]) for w in GRID}
    chosen=min(GRID,key=lambda w:(losses[str(w)],w))
    choose=chosen/100.
    raw={}
    for w in GRID:
        raw['w%03d'%w]=num if w==0 else logit((1-w/100)*base+(w/100)*q)
    raw['selected']=raw['w%03d'%chosen]
    raw['shrink']=logit((1-choose)*base+choose*y[F].mean()) if chosen else num
    lr={}
    for k,x in [('refit_num',num[:,None]),('learned',np.column_stack([num,g]))]:
        lr[k]=logreg(x[F],y[F],.15)
        raw[k]=apply_linear(lr[k],x)
    info=dict(w_pct=chosen,train_loss=losses,lr=lr,f_prevalence=float(y[F].mean()),arms={})
    pre={int(row['id']):row for row in archive['rows']}
    mask=np.array([pre[int(j)]['initial_negative'] for j in ids[E]],bool)
    N=int(mask.sum());K=archive['lock']['k']
    assert N==archive['lock']['n_neg']
    info.update(N=N,K=K)
    outputs={}
    for arm,z in raw.items():
        rank,lock=calibrate(z,y,est,C,D,E)
        order=np.lexsort((ids[E],-rank))
        rowids=arr_ids(ids[E],order[mask[order]])
        assert len(rowids)==N
        kept=set(rowids[:K])
        if arm==BASE:
            assert lock['op']==archive['lock']['op'][LOCAL] and lock['cal']==archive['lock']['cal'][LOCAL]
            assert rowids==sorted([j for j,r in pre.items() if r['initial_negative']],key=lambda k:(-pre[k]['score'][LOCAL],k))
        info['arms'][arm]=dict(lock,ranking_sha256=hash_obj(rowids))
        vals=[]
        for i,k in enumerate(ids[E]):
            p=float(expit(rank[i]));yes=bool(rank[i]>=lock['op']['threshold'])
            rec=dict(p=p,positive=yes,gray=band(p),selected=int(k) in kept)
            if arm==BASE:
                orig=pre[int(k)]
                check_close(orig['prob'][LOCAL],p,1e-12)
                assert orig['positive'][LOCAL]==yes and orig['selected'][LOCAL]==rec['selected']
                assert rec['gray']==band(orig['prob'][LOCAL])
            vals.append(rec)
        outputs[arm]=vals
    return info,outputs
def later_features(ids,y,num,F,C,D,E,inner,refs,full,detail,bsim,pad,original,est_current):
    ex,pi,pv,prs=pad
    x=np.full((len(ids),6),np.nan)
    x[:,0]=num;x[:,4:]=ex
    fresh={}
    for u,v in [*inner,(F,np.r_[C,D,E])]:
        assert not np.intersect1d(u,v).size and set(u)<=set(F)
        for inp,col in ((full,1),(detail,3)):
            l=fit_model(inp[u],y[u],.005)
            x[v,col]=l.decision_function(inp[v])
        for i in v:
            other=u[~np.isin(u,refs[i])]
            r,diff=pair_row(bsim,y,other,i,ids)
            assert len(set(np.r_[refs[i],r]))==8
            fresh[i]=r
            x[i,2]=np.mean(bsim[i,r[::2]]-bsim[i,r[1::2]])
            check_close(x[i,2],diff)
    assert np.isfinite(x).all()
    for rec,i in zip(original['rows'],E,strict=True):
        assert rec['id']==ids[i] and rec['refs0']==arr_ids(ids,refs[i])
        if rec['gray']:
            check_close(rec['x'],x[i])
            assert [z['id'] for z in rec['refs'][1]]==arr_ids(ids,fresh[i])
            assert [z['id'] for z in rec['refs'][2]]==pi[i].tolist()
    controls={};locks={}
    for arm,steps in ABLATE.items():
        locks[arm]=[]
        controls[arm]=[[] for _ in E]
        for j,cols in enumerate(steps):
            a=x[:,cols];model=logreg(a[F],y[F],.15)
            z=apply_linear(model,a)
            rank,lock=calibrate(z,y,est_current,C,D,E)
            locks[arm].append(dict(lock,cols=cols,model=model))
            if arm=='complete':
                fixed=original['lock'][j]
                check_close(fixed['fusion']['weights'],model['weights'],1.e-7)
                check_close(fixed['fusion']['intercept'],model['intercept'],1.e-8)
                check_close(fixed['cut'],lock['cut'],1.e-8)
                # The actual rescoring in the P0 scan always uses the original frozen round.
                ref=apply_linear(fixed['fusion'],a[E])
                before=fair(ref,est_current[E],fixed['cal'])
                check_close(before,rank,1.e-8)
                assert np.array_equal(before>=fixed['op']['threshold'],rank>=lock['op']['threshold'])
                rank=before;lock=fixed
            for ix,zv in enumerate(rank):
                p=float(expit(zv))
                item=dict(p=p,positive=bool(zv>=lock['op']['threshold']),gray=band(p))
                if arm=='complete' and original['rows'][ix]['gray']:
                    old=original['rows'][ix]['local'][j]
                    check_close(old['p'],p,1.e-9)
                    assert item['positive']==old['positive']
                controls[arm][ix].append(item)
    return locks,controls
def build():
    if not __debug__:raise RuntimeError('Run with assertions')
    df=load_clean_split()
    ids,full,detail,classical,pf,pc,pr,_=load_vectors()
    assert np.array_equal(df.DDI_ID.to_numpy(),ids)
    sim=classical@classical.T;bsim=full@full.T
    ext,prank,psim,model=prep_external(full,detail,pf,pc,pr)
    pad=(ext,prank,psim,pr)
    bound=read_bound(STUDIO/'visual_bound.json',V4_HASH)
    observe=read_bound(STUDIO.parent/'revision5'/'normal_paths.json',V5_HASH)
    check_close(model['weights'],bound['pad_model']['weights'],1e-7)
    old={v['did']:v for v in read_bound(STUDIO.parent/'revision3'/'paths_blind.json',V3_HASH)['paths']}
    study=read_bound(WORK/'study.json',LIB_HASH)
    assert study['features']==read_json(WORK/'features.json')['sha']
    allout={}; selectors={}; oof_table=[]
    for fold,F,C,D,E,inner in design(df):
        vpath=WORK/fold/'vision.npz'
        meta=read_json(WORK/fold/'vision.json')
        assert meta['features']==study['features'] and sha(vpath)==meta['file']
        assert meta['train']==arr_ids(ids,F) and meta['targets']==arr_ids(ids,np.r_[C,D,E])
        stamp=hash_obj({k:v for k,v in meta.items() if k not in ('file','stamp')})
        assert stamp==meta['stamp']
        with np.load(vpath) as weights:
            num=weights['stack'][:,0]
            est=np.array(GROUPS)[weights['tones'].argmax(axis=1)]
        archive=verify_snapshot(read_json(WORK/'local'/fold/'automatic.json'))
        lock=archive['lock']
        assert lock['vision']==stamp and lock['main']==LOCAL
        for name,index in [('fit_indices',F),('cal_indices',C),('dev_indices',D)]:
            assert lock[name]==arr_ids(ids,index)
        assert arr_ids(ids,E)==[r['id'] for r in archive['rows']]
        y=np.full(len(ids),-1,int)
        dev=np.r_[F,C,D];y[dev]=df.loc[dev,'y'].to_numpy()
        assert np.all(y[E]==-1) and y[F].tolist()==meta['train_y']
        g,q,refs,models=balance(ids,sim,y,F,C,D,E,inner,meta,study['folds'][fold])
        info,first=evaluate_first(num,q,g,y,est,ids,F,C,D,E,archive)
        info.update(fold=fold,library=LIB_HASH,vision_sha256=meta['file'],source=archive['run_id'],
                    gap_model=models,sizes=list(map(len,(F,C,D,E))))
        for i in F:
            oof_table.append(dict(fold=fold,id=int(ids[i]),p=float(expit(num[i])),q=float(q[i]),g=float(g[i])))
        controls={};prev=None
        if fold in FOLDS:
            orig=bound['folds'][fold]
            assert archive['run_id']==orig['base']
            for k,ind in [('F',F),('C',C),('D',D),('E',E)]:assert arr_ids(ids,ind)==orig[k]
            info['controls'],controls=later_features(ids,y,num,F,C,D,E,inner,refs,full,detail,bsim,pad,orig,est)
        rows=[]
        for pos,i in enumerate(E):
            did=int(ids[i]);rec=archive['rows'][pos];base=first[BASE][pos]
            assert rec['est']==est[i] and rec['refs']==arr_ids(ids,refs[i])
            z=dict(id=did,fold=fold,est=str(est[i]),gap=float(g[i]),q=float(q[i]),refs=rec['refs'],
                   neg=bool(rec['initial_negative']),arms={k:v[pos] for k,v in first.items()})
            if controls:
                z['later']={k:v[pos] for k,v in controls.items()}
                orig=old[did]
                assert orig['fold']==fold and orig['base']==archive['run_id']
                check_close(orig['history'][0]['p'],base['p'],1.e-12)
                assert base['gray']==(orig['status']!='outside_band')
                z['previous']=[dict(p=t['p'],positive=t['positive'],gray=band(t['p'])) for t in orig['history'][1:]]
            rows.append(z)
        allout[fold]=rows;selectors[fold]=info
        print(fold,'sizes',info['sizes'],'K',info['K'],'F weight (%)',info['w_pct'],'matched',len(E),flush=True)
    assert len({t['id'] for f in FOLDS for t in allout[f]})==651
    assert sum(selectors[f]['K'] for f in FOLDS)==98
    assert sum(r['arms'][BASE]['gray'] for f in FOLDS for r in allout[f])==123
    assert sum(len(r['later']['complete']) for f in FOLDS for r in allout[f])==1302
    for item in observe['rows']:
        r=next(v for v in allout['cv4'] if v['id']==item['id'])
        check_close(item['history'][0]['p'],r['arms'][BASE]['p'],1.e-12)
    return dict(protocol=sha(HERE/'protocol.md'),engine=sha(Path(__file__)),
         original=V4_HASH,recording=V5_HASH,grid=list(GRID),settings=selectors,folds=allout,training=oof_table)
if __name__=='__main__':
    data=build()
    out=HERE/'blind.json'
    print('Lock',freeze(out,data),flush=True)
