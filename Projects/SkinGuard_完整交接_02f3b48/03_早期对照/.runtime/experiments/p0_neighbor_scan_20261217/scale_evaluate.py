"""Join the labels only after sealing the five independent test vectors."""
from first_scan import HERE,FOLDS,read_bound,load_clean_split,sha,np,GROUPS
from evaluate import run_paths,initial,routes,pair,csv_export,uncertainty
LOCK='900b509564285fbf1023528210c7a7381b4245f58563e397c2a10cfc3318c350'
def read():
    a=read_bound(HERE/'scale_private.json',LOCK)
    assert a['engine']==sha(HERE/'scale_trial.py') and a['protocol']==sha(HERE/'scale_protocol.md')
    labels={int(r.DDI_ID):(int(r.y),str(r.skin_str)) for r in load_clean_split().itertuples()}
    rows=a['rows']
    assert len(labels)==len(rows)==651 and set(labels)=={r['id'] for r in rows}
    return a,rows,labels

def counts(ob):
    return dict(n=len(ob),tn=sum(not r['y'] and not r['pos'] for r in ob),fp=sum(not r['y'] and r['pos'] for r in ob),
        fn=sum(r['y'] and not r['pos'] for r in ob),tp=sum(r['y'] and r['pos'] for r in ob),
        correct=sum(r['ok'] for r in ob),last_correct=sum(r['ok_final'] for r in ob),
        auto_n=sum(not r['cap'] for r in ob),auto_correct=sum(not r['cap'] and r['ok_final'] for r in ob))

def join():
    a,rows,labels=read()
    ref=run_paths(rows,labels,'stack_0')
    summary=[];folds=[];params=[];groups=[];conf=[];contrasts=[]
    for name in FOLDS:
        f=a['settings'][name]; c=f['locks']['chosen_5'];q=f['gap']
        w=[z['w'] for z in rows if z['fold']==name]
        params.append(dict(fold=name,cap_pp=f['cap'],**{'w_'+k:i for k,i in zip(GROUPS,f['w'])},
            actual_min=min(w),mean=np.mean(w),actual_max=max(w),**{'val_logloss_cap_'+k:v for k,v in f['validation'].items()},
            slope=q['weights'][0],intercept=q['intercept'],**{'offset_'+k:v for k,v in c['cal']['delta'].items()},
            threshold=c['cut'],dev_spec=c['op']['spec']))
    for real in GROUPS:
        subset=[r for r in rows if labels[r['id']][1]==real]
        conf.append(dict(actual=real,n=len(subset),**{'estimated_'+g:sum(r['est']==g for r in subset) for g in GROUPS}))
    for tag in sorted(rows[0]['arms']):
        ob=run_paths(rows,labels,tag)
        r=dict(arm=tag,**initial(ob));r.update(routes(ob,ref));r.update(pair(ref,ob))
        r.update(switches=sum(x['pos']!=y['pos'] for x,y in zip(ref,ob)),mean_abs_shift_pp=np.mean([100*abs(x['p']-y['p']) for x,y in zip(ref,ob)]))
        summary.append(r)
        for fold in FOLDS:
            group=[s for s in ob if s['fold']==fold];control=[s for s in ref if s['fold']==fold]
            z=dict(arm=tag,fold=fold,**initial(group));z.update(routes(group,control));folds.append(z)
        for g in [*GROUPS,'all','direct','exit','pending','gray']:
            bucket=[s for s in ob if g=='all' or s['tone']==g or (g=='direct' and not s['gray']) or (g=='exit' and s['exit']) or (g=='pending' and s['cap']) or (g=='gray' and s['gray'])]
            groups.append(dict(arm=tag,group=g,**counts(bucket)))
        if tag in ('chosen_5','half_5','chosen_0','resnet_0','vit_0','stack_0','stack_5','soft20_5','global_chosen_5','hard_chosen_5'):
            print(tag,*(round(r[k],6) for k in ['loss','brier','auc','correct','captured','gray','cap','exit_correct','exits','fixed','spoiled','final_correct','final_fn','final_fp','steps','finished_correct']))
    final=run_paths(rows,labels,'chosen_5')
    for tag in ['stack_0','half_5','chosen_0','global_chosen_5','hard_chosen_5']:
        control=run_paths(rows,labels,tag)
        for key,(mean,lo,hi) in uncertainty(control,final).items():
            contrasts.append(dict(new='chosen_5',control=tag,measure=key,delta=mean,fold_bootstrap_low=lo,fold_bootstrap_high=hi,**pair(control,final)))
    for k,v in [('summary',summary),('folds',folds),('params',params),('groups',groups),('estimates',conf),('contrasts',contrasts)]:
        csv_export(HERE,'scale_'+k+'.csv',v)
if __name__=='__main__':join()
