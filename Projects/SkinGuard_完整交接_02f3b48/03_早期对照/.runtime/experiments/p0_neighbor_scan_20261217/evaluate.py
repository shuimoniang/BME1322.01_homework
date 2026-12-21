"""Attach outcomes only after one set of trial scores and routes has been sealed."""
from first_scan import (BASE, GRID, FOLDS, HERE, ABLATE, ROOT, load_clean_split, logloss,
                        read_bound, hash_obj, freeze, locked_file, sha, np, csv)
from sklearn.metrics import roc_auc_score
from collections import Counter
import io
from pathlib import Path
LOCK='34763709e7621a3f5bc9a80ec4efdd90a172f97470987080479783087ddd2d6c'
def csv_export(root,name,rows):
    stream=io.StringIO(newline='')
    w=csv.DictWriter(stream,fieldnames=list(rows[0].keys()),lineterminator='\n')
    w.writeheader();w.writerows(rows)
    return locked_file(root/name,stream.getvalue().encode('utf-8-sig'))
def ratio(num,den):return num/den if den else None
def score(row,arm=BASE,ctl='complete'):
    a=row['arms'][arm];steps=[a]
    if 'later' in row:
        seq=row['previous'] if ctl=='previous' else row['later'][ctl]
        for step in seq:
            if not steps[-1]['gray']:break
            steps.append(step)
        assert len(steps)==3 or not steps[-1]['gray']
    return dict(id=row['id'],fold=row['fold'],p=a['p'],pos=a['positive'],gray=a['gray'],
                sel=a['selected'],neg=row['neg'],n=len(steps)-1,post=steps[-1]['positive'],
                cap=steps[-1]['gray'],tail=steps[-1]['p'],trajectory=steps)
def run_paths(rows,truth,arm=BASE,ctl='complete'):
    out=[]
    for row in rows:
        s=score(row,arm,ctl)
        y,tone=truth[s['id']]
        s.update(y=y,tone=tone,ok=s['pos']==y,ok_final=s['post']==y,exit=s['gray'] and not s['cap'])
        out.append(s)
    return out
def initial(samples):
    y=np.array([r['y'] for r in samples],int)
    pos=np.array([r['pos'] for r in samples],bool)
    p=np.array([r['p'] for r in samples])
    tp,tn,fp,fn=map(int,[sum((y==1)&pos),sum((y==0)&~pos),sum((y==0)&pos),sum((y==1)&~pos)])
    f=np.array([r['fold'] for r in samples])
    auc=sum(int((f==k).sum())*roc_auc_score(y[f==k],p[f==k]) for k in np.unique(f))/len(y)
    n=len(samples);neg=[r for r in samples if r['neg']]
    assert n==tp+tn+fp+fn
    assert not any(r['sel'] and not r['neg'] for r in samples)
    return dict(n=n,correct=tp+tn,accuracy=(tp+tn)/n,tp=tp,tn=tn,fp=fp,fn=fn,
            sens=tp/(tp+fn),spec=tn/(tn+fp),auc=float(auc),auc_pooled=float(roc_auc_score(y,p)),
            loss=logloss(y,p),brier=float(np.mean((y-p)**2)),gray=sum(r['gray'] for r in samples),
            pool=len(neg),pool_fn=sum(r['y'] for r in neg),k=sum(r['sel'] for r in neg),
            captured=sum(r['sel'] and r['y'] for r in neg))
def routes(ob,reference):
    base={q['id']:q for q in reference}
    gray=[r for r in ob if r['gray']];exiters=[r for r in ob if r['exit']]
    count=sum(r['ok_final'] for r in exiters)
    return dict(gray=len(gray),new_gray=sum(not base[r['id']]['gray'] for r in gray),
        left_before=sum(base[r['id']]['gray'] and not r['gray'] for r in ob),
        joint_gray=sum(base[r['id']]['gray'] for r in gray),
        exits=len(exiters),exit_correct=count,exit_accuracy=ratio(count,len(exiters)),
        fixed=sum(not r['ok'] and r['ok_final'] for r in exiters),
        spoiled=sum(r['ok'] and not r['ok_final'] for r in exiters),
        exit_fn=sum(r['y'] and not r['post'] for r in exiters),
        early_exit=sum(r['n']==1 for r in exiters),
        cap=sum(r['cap'] for r in gray),cap_in_k=sum(r['cap'] and r['sel'] for r in gray),
        cap_in_pool=sum(r['cap'] and r['neg'] for r in gray),
        cap_fn=sum(r['cap'] and r['y'] and not r['post'] for r in gray),
        gray_correct=sum(r['ok_final'] for r in gray),gray_fn=sum(r['y'] and not r['post'] for r in gray),
        finished=sum(not r['cap'] for r in ob),
        finished_correct=sum(not r['cap'] and r['ok_final'] for r in ob),
        finished_fn=sum(not r['cap'] and r['y'] and not r['post'] for r in ob),
        final_correct=sum(r['ok_final'] for r in ob),final_fn=sum(r['y'] and not r['post'] for r in ob),
        final_fp=sum(not r['y'] and r['post'] for r in ob),steps=sum(r['n'] for r in gray))
def pair(a,b):
    assert [r['id'] for r in a]==[r['id'] for r in b]
    def deltas(what):
        return sum(int(what(u,v)) for u,v in zip(a,b))
    return dict(fixed_initial=deltas(lambda u,v:not u['ok'] and v['ok']),
        spoiled_initial=deltas(lambda u,v:u['ok'] and not v['ok']),
        add_k=deltas(lambda u,v:not u['sel'] and v['sel']),
        add_capture=deltas(lambda u,v:not u['sel'] and v['sel'] and v['y']),
        lost_capture=deltas(lambda u,v:u['sel'] and not v['sel'] and v['y']),
        fixed_final=deltas(lambda u,v:not u['ok_final'] and v['ok_final']),
        spoiled_final=deltas(lambda u,v:u['ok_final'] and not v['ok_final']),
        new_fn=deltas(lambda u,v:u['y'] and u['post'] and not v['post']),
        recovered_fn=deltas(lambda u,v:u['y'] and not u['post'] and v['post']))
def uncertainty(a,b):
    f=np.array([r['fold'] for r in a]);idx=np.random.default_rng(42).integers(0,5,(5000,5))
    n=np.array([sum(f==fold) for fold in FOLDS])
    out={}
    for tag,key in [('loss',lambda q:-np.log(q['p'] if q['y'] else 1-q['p'])),
              ('accuracy',lambda q:int(q['ok'])),('brier',lambda q:(q['y']-q['p'])**2),
              ('final_accuracy',lambda q:int(q['ok_final']))]:
        delta=np.array([key(w)-key(v) for v,w in zip(a,b)])
        sums=np.array([delta[f==fold].sum() for fold in FOLDS])
        sim=sums[idx].sum(1)/n[idx].sum(1)
        out[tag]=[float(delta.mean()),*np.quantile(sim,[.025,.975]).tolist()]
    return out
def selected_train_check(data,truth):
    summaries=[];losses=[]
    for fold,r in data['settings'].items():
        train=[x for x in data['training'] if x['fold']==fold]
        assert len(train)==r['sizes'][0]==len(set(x['id'] for x in train))
        assert not set(t['id'] for t in train)&set(t['id'] for t in data['folds'][fold])
        y=np.array([truth[t['id']][0] for t in train])
        p=np.array([t['p'] for t in train]);q=np.array([t['q'] for t in train])
        opts={w:logloss(y,(1-w/100)*p+(w/100)*q) for w in GRID}
        assert all(abs(opts[w]-r['train_loss'][str(w)])<1.e-12 for w in GRID)
        j=min(opts,key=lambda w:(opts[w],w));assert j==r['w_pct']
        for w,v in opts.items():losses.append(dict(fold=fold,percent=w,train_loss=v,selected=(j==w)))
        summaries.append(dict(fold=fold,train_n=len(y),outer_n=r['sizes'][-1],w_pct=j,
            loss0=opts[0],loss_selected=opts[j],loss_neighbor=opts[100],
            gap_intercept=r['gap_model']['final']['intercept'],gap_slope=r['gap_model']['final']['weights'][0],
            learned_numeric=r['lr']['learned']['weights'][0],learned_gap=r['lr']['learned']['weights'][1],
            selected_cut=r['arms']['selected']['cut'],original_cut=r['arms'][BASE]['cut']))
    return summaries,losses
def strata(samples):
    out=[]
    for code in ['12','34','56']:
        z=[r for r in samples if r['tone']==code]
        n=len(z);pos=sum(r['y'] for r in z);right=sum(r['ok_final'] for r in z)
        miss=sum(r['y'] and not r['post'] for r in z)
        out.append(dict(group=code,n=n,malignant=pos,correct=right,accuracy=right/n,fn=miss,
                        sensitivity=(pos-miss)/pos,gray=sum(r['gray'] for r in z),referred=sum(r['cap'] for r in z)))
    return out
def stop_type(v):
    if not v['gray']:return 'direct'
    if v['cap']:return 'cap'
    return 'exit1' if v['n']==1 else 'exit2'
def error_analysis(v3,v5,data):
    transitions=Counter();detail=[]; findings={}
    for one,two in zip(v3,v5):
        assert one['id']==two['id'] and one['pos']==two['pos'] and one['gray']==two['gray']
        if not two['gray']:continue
        t=two['trajectory']
        flags=(two['pos'],two['post'])
        direction='mal_to_ben' if flags==(True,False) else 'ben_to_mal' if flags==(False,True) else 'same'
        a,b=one['ok_final'],two['ok_final']
        status='fixed' if not a and b else ('spoiled' if a and not b else ('kept_correct' if b else 'kept_wrong'))
        transitions[(two['y'],status,stop_type(two))]+=1
        f=data['settings'][two['fold']]
        thresholds=[f['arms'][BASE]['cut']]+[k['cut'] for k in f['controls']['complete']]
        u=t[-1]['p'];cut=thresholds[two['n']]
        detail.append(dict(id=two['id'],fold=two['fold'],truth=two['y'],initial=two['pos'],old=one['post'],
            new=two['post'],stop_before=stop_type(one),stop=stop_type(two),n=two['n'],direction=direction,status=status,
            common_pool=two['neg'],queued=two['sel'],p0=t[0]['p'],p1=t[1]['p'],p2=t[2]['p'] if len(t)>2 else '',
            initial_cut=thresholds[0],last_cut=cut,post_p=u,
            initial_score_with_last_cut=bool(t[0]['p']>=cut),last_score_with_initial_cut=bool(u>=thresholds[0])))
    for tag,sel in [('new_misses',lambda u:u['truth'] and u['status']=='spoiled'),
             ('recovered_misses',lambda u:u['truth'] and u['status']=='fixed'),
             ('mal_to_ben_exit',lambda u:u['direction']=='mal_to_ben' and u['stop']!='cap'),
             ('mal_to_ben_exit_missed',lambda u:u['direction']=='mal_to_ben' and u['stop']!='cap' and u['truth']),
             ('old_flow_miss',lambda u:u['truth'] and not u['old']),
             ('new_flow_miss',lambda u:u['truth'] and not u['new'])]:
        re=[u for u in detail if sel(u)]
        findings[tag]=dict(n=len(re),stop=dict(Counter(u['stop'] for u in re)),
            change_from_initial=dict(Counter(u['direction'] for u in re)),
            in_k=sum(u['queued'] for u in re),pool=sum(u['common_pool'] for u in re),
            malignant=sum(u['truth'] for u in re),by_fold=dict(Counter(u['fold'] for u in re)),
            would_positive_at_initial_cut=sum(u['last_score_with_initial_cut'] for u in re))
    return detail,findings
def budget(z):
    # Descriptive re-ranking only. Keep the original eligible population and per-fold capacity.
    strategy={'original':lambda r:False,'exit_flip':lambda r:r['exit'] and r['pos'] and not r['post'],
              'cap_first':lambda r:r['cap']}
    results=[]
    for name,condition in strategy.items():
        orig=set();new=set()
        for f in FOLDS:
            cases=[r for r in z if r['fold']==f and r['neg']]
            k=sum(r['sel'] for r in cases)
            orig.update(r['id'] for r in cases if r['sel'])
            new.update(r['id'] for r in sorted(cases,key=lambda r:(-int(condition(r)),-r['p'],r['id']))[:k])
        assert len(new)==len(orig)==98
        if name=='original':assert orig==new
        def mal(idx):return sum(r['id'] in idx and r['y'] for r in z)
        results.append(dict(strategy=name,k=len(new),captured=mal(new),added=len(new-orig),gained=mal(new-orig),
                         dropped=mal(orig-new),review_cap=sum(r['cap'] and r['id'] in new for r in z),
                         exit_flip_misses_in_queue=sum(strategy['exit_flip'](r) and r['y'] and r['id'] in new for r in z)))
    return results
def compute():
    b=read_bound(HERE/'blind.json',LOCK)
    assert b['protocol']==sha(HERE/'protocol.md') and b['engine']==sha(HERE/'first_scan.py')
    df=load_clean_split()
    truth={int(x.DDI_ID):(int(x.y),x.skin_str) for x in df.itertuples()}
    dev,loss=selected_train_check(b,truth)
    cv=[r for f in FOLDS for r in b['folds'][f]]
    hold=b['folds']['test90']
    assert len(cv)==len(truth)==len({r['id'] for r in cv})==651
    by_arm=['w%03d'%w for w in GRID]+['selected','shrink','refit_num','learned']
    line0=run_paths(cv,truth)
    tables={'weight_choice.csv':dev,'training_losses.csv':loss}
    comparison={};fold_detail=[]
    for split,raw in [('cv5',cv),('test90',hold)]:
        base=run_paths(raw,truth)
        rows=[];rr=[]
        for k in by_arm:
            paths=run_paths(raw,truth,k)
            met=initial(paths)
            assert (met['n'],met['pool'],met['pool_fn'],met['k'])==((651,497,88,98) if split=='cv5' else (90,met['pool'],met['pool_fn'],14))
            rows.append(dict(arm=k,**met))
            if split=='cv5':
                rr.append(dict(arm=k,**routes(paths,base),**pair(base,paths)))
                if k in ('selected','w010','learned','shrink','refit_num'):
                    comparison[k]=uncertainty(base,paths)
                for f in FOLDS:
                    cut=b['settings'][f]['arms'][k]['cut']
                    s=[p for p in paths if p['fold']==f]
                    fold_detail.append(dict(arm=k,fold=f,cut=cut,**initial(s),**{'end_'+tag:v for tag,v in routes(s,base).items()}))
            if k in (BASE,'w010','selected','learned'):
                print(split,k,'right/fn/gray/captured',met['correct'],met['fn'],met['gray'],met['captured'],
                      'loss/AUC',round(met['loss'],5),round(met['auc'],5),flush=True)
        tables[split+'_initial.csv']=rows
        if rr:tables['cv5_replay.csv']=rr
    tables['outer_fold_results.csv']=fold_detail
    old=run_paths(cv,truth,ctl='previous')
    detail,findings=error_analysis(old,line0,b)
    tables['gray_diagnostics_private.csv']=detail
    tables['queue_scenarios.csv']=budget(line0)
    table=[];tones=[];byfold=[]
    for k in ['previous',*ABLATE]:
        path=run_paths(cv,truth,ctl=k)
        route=routes(path,line0)
        assert route['gray']==123 and route['new_gray']==0 and route['left_before']==0
        row=dict(arm=k,**route,**pair(line0,path))
        table.append(row)
        tones.extend(dict(arm=k,**r) for r in strata(path))
        for f in FOLDS:
            s=[r for r in path if r['fold']==f]
            byfold.append(dict(arm=k,fold=f,**routes(s,line0)))
        if k in ['refit','gaps','heads','complete','previous']:
            print(k,'exits/correct/cap/last right/FN/FP',*[row[z] for z in ['exits','exit_correct','cap','final_correct','final_fn','final_fp']])
        if k=='complete':
            assert (route['final_correct'],route['final_fn'],route['exits'],route['exit_correct'],route['cap'])==(515,93,72,52,51)
        if k=='previous':
            assert (route['final_correct'],route['final_fn'],route['exits'],route['exit_correct'],route['cap'])==(500,80,18,10,105)
    tables['ablation.csv']=table;tables['ablation_folds.csv']=byfold
    tables['groups_diagnostic.csv']=tones
    sanity=dict(cover=651,hold=90,folds=5,armed=len(GRID),recomputed_eligible=651,matched_original_gray=123,
       locked=LOCK,checking_script=sha(Path(__file__)),historical_to_current=pair(old,line0),
       interval=comparison,findings=findings,queue=tables['queue_scenarios.csv'])
    hashes={k:csv_export(HERE,k,v) for k,v in tables.items()}
    sanity['outputs']=hashes
    print('Summary',freeze(HERE/'results.json',sanity))
if __name__=='__main__':compute()
