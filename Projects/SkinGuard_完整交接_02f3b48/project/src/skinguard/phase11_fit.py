"""Strict image-level cross-fitting. Never train on a global OOF matrix."""
from collections import Counter
import numpy as np
from scipy.special import expit, logit
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from .phase11_data import (GROUPS, SEED, WORK, canonical, combined_norm_vecs, digest,
                           inner_fold, read_json, save_json)
from .phase11_collect import payload
from .phase11_transport import Ledger

HEADS = ["ResNet50_Raw_P0","ResNet50_TTA_Bal","ViT_Raw_P0","ViT_TTA_Bal"]
RAW = HEADS[0]
NUM = "Numeric_Stack"
KNN = NUM+"_kNN"
RAG = "VLM_CaseRAG"
FUS = "Fusion_Num_VLM"
MAIN = FUS+"_FairCal"
LOCAL = NUM+"_FairCal"
SEL = "Selective_VLM_UncertainOrDark"
SOFT = "Fusion_SoftGate_pDark"
FEATURES = ["resnet_raw","resnet_tta","vit_raw","vit_tta"]


def fit_model(x,y,c,weights=None):
    pipe = make_pipeline(StandardScaler(),LogisticRegression(C=c, max_iter=2000,random_state=SEED))
    pipe.fit(x,y,logisticregression__sample_weight=weights)
    return pipe


def linear_params(pipe):
    scaler,clf = pipe.steps[0][1],pipe.steps[1][1]
    weights = clf.coef_[0]/scaler.scale_
    return {"weights":weights.tolist(),"intercept":float(clf.intercept_[0]-weights @ scaler.mean_)}


def apply_linear(params, x):
    return np.asarray(x) @ np.asarray(params["weights"]) + params["intercept"]


def weights_for(y,tone):
    cells=list(zip(y,tone))
    freq = Counter(cells)
    return np.array([len(cells)/(len(freq)*freq[p]) for p in cells])


def knn_values(sim, ids, y, train, test):
    if np.intersect1d(train,test).size:
        raise ValueError("Self or validation target in kNN")
    v = []
    for i in test:
        r = train[np.lexsort((ids[train],-sim[i,train]))[:4]]
        w = np.exp(sim[i,r]*10)
        v.append(logit(np.clip(np.average(y[r],weights=w),1.e-4,1-1.e-4)))
    return np.asarray(v)


def head_values(a,sim,y,tone,train,test):
    if np.intersect1d(train,test).size:
        raise ValueError("Head train and validation overlap")
    vals = []
    for name in FEATURES:
        w = weights_for(y[train],tone[train]) if name.endswith("_tta") else None
        pipe = fit_model(a[name][train],y[train],.001,w)
        vals.append(pipe.decision_function(a[name][test]))
    vals.append(knn_values(sim,a["ddi_ids"],y,train,test))
    return np.column_stack(vals)


def stack_preds(heads, y, train, test):
    return np.column_stack([fit_model(heads[train,:j],y[train],.1).decision_function(heads[test,:j])
                            for j in (4,5)])


def tone_probs(x,tone,train,test):
    # The target tone is not consumed by any inference method.
    model=fit_model(x[train],tone[train],.05)
    return model.predict_proba(x[test])[:,[list(model.classes_).index(g) for g in GROUPS]]


def fit_vision(df,a,split,*,use_cache=True):
    name,f,c,d,e,inner = split
    ids = a["ddi_ids"]
    y = df.y.to_numpy()
    tone = df.skin_str.to_numpy()
    strata = np.asarray([f"{v}_{t}" for v,t in zip(y,tone)])
    outer = np.r_[c,d,e]
    subfolds = [inner_fold(u,strata) for u,v in inner]
    provenance = dict(name=name,features=read_json(WORK/"features.json")["sha"],
                      train=ids[f].tolist(),targets=ids[outer].tolist(),
                      train_y=y[f].tolist(),train_tone=tone[f].tolist(),
                      nested=[dict(u=ids[u].tolist(),v=ids[v].tolist(),
                                   splits=[dict(fit=ids[t].tolist(),val=ids[h].tolist()) for t,h in subs])
                              for (u,v),subs in zip(inner,subfolds)])
    # Bind the actual computation, not the version of downstream reporting code.
    import inspect
    import sklearn
    provenance["sklearn"] = sklearn.__version__
    provenance["training"] = digest(canonical([inspect.getsource(k) for k in
        (fit_vision,weights_for,fit_model,head_values,stack_preds,tone_probs,knn_values,combined_norm_vecs)]).encode())
    stamp = digest(canonical(provenance).encode())
    p = WORK/name/"vision.npz"
    lock = WORK/name/"vision.json"
    if use_cache and p.exists() and lock.exists():
        prev = read_json(lock)
        if prev["stamp"]==stamp and prev["file"]==digest(p.read_bytes()):
            with np.load(p) as data:
                return {k:data[k] for k in data.files},stamp
    vec = combined_norm_vecs(a,np.arange(len(df)))
    sim = vec@vec.T
    sx = np.column_stack([vec,a["ita"]/50.])
    heads = np.full((len(df),5),np.nan)
    stack = np.full((len(df),2),np.nan)
    tones = np.full((len(df),3),np.nan)
    for (u,v),subs in zip(inner,subfolds):
        nested = np.full_like(heads,np.nan)
        for tr,va in subs:
            nested[va] = head_values(a,sim,y,tone,tr,va)
        nested[v] = head_values(a,sim,y,tone,u,v)
        heads[v] = nested[v]
        stack[v] = stack_preds(nested,y,u,v)
        tones[v] = tone_probs(sx,tone,u,v)
    heads[outer] = head_values(a,sim,y,tone,f,outer)
    stack[outer] = stack_preds(heads,y,f,outer)
    tones[outer] = tone_probs(sx,tone,f,outer)
    if not all(np.isfinite(v).all() for v in (heads,stack,tones)):
        raise ValueError("Incomplete OOF features")
    if use_cache:
        p.parent.mkdir(parents=True,exist_ok=True)
        tmp=p.with_suffix(".tmp.npz")
        np.savez_compressed(tmp,heads=heads,stack=stack,tones=tones)
        tmp.replace(p)
        save_json(lock,dict(provenance,stamp=stamp,file=digest(p.read_bytes())))
    return dict(heads=heads,stack=stack,tones=tones),stamp


def operating_point(y,s):
    y,s=np.asarray(y,int),np.asarray(s,float)
    if len(y)!=len(s) or set(y)!={0,1} or not np.isfinite(s).all():
        raise ValueError("Incomplete development set")
    neg = int((y==0).sum())
    pos = len(y)-neg
    candidates = []
    for t in np.r_[np.unique(s),np.nextafter(s.max(),np.inf)]:
        pred = s>=t
        tn = int((~pred & (y==0)).sum())
        tp = int((pred & (y==1)).sum())
        if 5*tn >= 4*neg:
            candidates.append((tp,tn,float(t)))
    tp,tn,t=max(candidates)
    return dict(threshold=t,tp=tp,tn=tn,fp=neg-tn,fn=pos-tp,sens=tp/pos,spec=tn/neg)


def offsets(score,y,est):
    score,y,est=map(np.asarray,(score,y,est))
    if not np.isfinite(score).all() or not (y==0).any() or not set(est)<=set(GROUPS):
        raise ValueError("Incomplete FairCal set")
    q = float(np.quantile(score[y==0],.8))
    counts,delta = {},{}
    for g in GROUPS:
        group = score[(est==g)&(y==0)]
        counts[g] = len(group)
        delta[g] = float(np.quantile(group,.8)-q) if len(group)>=10 else 0.
    return dict(global_q=q,counts=counts,delta=delta,small=[g for g in GROUPS if counts[g]<10])


def fair(score,est,cal):
    return np.array([float(v)-cal["delta"][g] for v,g in zip(score,est)])


def read_evidence(df,lib,name,*,allow_partial=False):
    path=WORK/name/"signals.json"
    cache = read_json(path) if path.is_file() else {}
    ledger = Ledger()
    meta = {int(r.DDI_ID):r for r in df.itertuples()}
    vals = np.full((len(df),3),np.nan)
    failure=[]
    for i,target in enumerate(df.DDI_ID):
        key=str(target)
        row = lib["rows"][key]
        if key not in cache:
            failure.append(target)
            continue
        record = cache[key]
        if record["top_k"]!=20:
            raise ValueError("Non-locked top_logprobs")
        msgs=payload(target,row,set(lib["parts"][row["part"]]["library"]),meta)
        results = [ledger.call("p0",m,top_k=20) for m in msgs]
        if [v[0] for v in results]!=record["keys"] or any(not v[2] for v in results):
            raise ValueError("Response provenance mismatch")
        fwd,swp=[v[1]["a"]-v[1]["b"] for v in results]
        vals[i] = [(fwd-swp)/2,fwd,-swp]
        if not np.array_equal(vals[i],[record["s"],record["forward"],record["swap"]]):
            raise ValueError("A/B value drift")
    if failure and not allow_partial:
        raise ValueError(f"{name}: {len(failure)} records unavailable")
    return vals


def score_fold(df,a,split,vision,lib,signals=None):
    name,f,c,d,e,inner=split
    y = df.y.to_numpy()
    est = np.asarray(GROUPS)[vision["tones"].argmax(axis=1)]
    dark = vision["tones"][:,2]
    heads = vision["heads"]
    num,knn = vision["stack"].T
    scores = {h:expit(heads[:,j]) for j,h in enumerate(HEADS)}
    scores["Equal_Heads"] = expit(heads[:,:4]).mean(axis=1)
    scores.update({NUM:num,KNN:knn})
    lock = dict(fold=name,cal={},linear={},op={},fit_indices=a["ddi_ids"][f].tolist(),
                cal_indices=a["ddi_ids"][c].tolist(),dev_indices=a["ddi_ids"][d].tolist())
    def adjusted(arm,raw):
        cal = offsets(raw[c],y[c],est[c])
        lock["cal"][arm]=cal
        scores[arm]=fair(raw,est,cal)
    adjusted(LOCAL,num)
    full = signals is not None
    probs = {}
    if full:
        vlm = signals[:,0]
        features = np.column_stack((num,vlm))
        platt = fit_model(vlm[f,None],y[f],1.)
        lock["linear"][RAG]=linear_params(platt)
        scores[RAG] = vlm
        probs[RAG] = expit(apply_linear(lock["linear"][RAG],vlm[:,None]))
        lock["linear"][FUS]=linear_params(fit_model(features[f],y[f],.5))
        scores[FUS] = apply_linear(lock["linear"][FUS],features)
        adjusted(MAIN,scores[FUS])
        alpha = np.clip(.50+.45*dark,.05,.90)
        means = features[f].mean(axis=0)
        sd = np.maximum(1.e-6,features[f].std(axis=0))
        zn,zv = ((features-means)/sd).T
        mix = ((1-alpha)*zn+alpha*zv)[:,None]
        lock["linear"][SOFT]=linear_params(fit_model(mix[f],y[f],1.))
        lock["softgate"] = dict(mean=means.tolist(),sd=sd.tolist(),a0=.5,gamma=.45)
        scores[SOFT] = apply_linear(lock["linear"][SOFT],mix)
        u = float(np.quantile(abs(expit(num[f])-.5),.3))
        route = (est=="56") | (abs(expit(num)-.5)<=u)
        lock.update(uncertainty=u,drift95=float(np.quantile(abs(signals[f,1]-signals[f,2]),.95)))
        scores[SEL] = np.where(route,scores[MAIN],scores[LOCAL])
    else:
        features = num[:,None]
        route=np.zeros(len(df),bool)
    sims = np.array([lib["rows"][str(k)]["similarities"] for k in a["ddi_ids"]])
    lock["similarity05"]=float(np.quantile(sims[f,:2].max(axis=1),.05))
    # Additional panels are CUMULATIVE and disjoint, two matched pairs per step.
    increments = (sims[:,4::2]-sims[:,5::2]).reshape(len(df),2,2).mean(axis=2)
    for t in (1,2):
        arm=f"Round{t}"
        x = np.column_stack((features,increments[:,:t]))
        lock["linear"][arm]=linear_params(fit_model(x[f],y[f],.5))
        adjusted(arm,apply_linear(lock["linear"][arm],x))
        # No extra information. The baseline is refit with the exact same inputs.
        empty=apply_linear(linear_params(fit_model(features[f],y[f],.5)),features)
        adjusted(f"Null{t}",empty)
    for arm,x in scores.items():
        lock["op"][arm]=operating_point(y[d],x[d])
        if arm not in probs:
            probs[arm] = x if arm in HEADS+["Equal_Heads"] else expit(x)
    return scores,probs,lock,est,route
