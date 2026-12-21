"""Score the bounded-weight side experiment after locking all five held-out prediction vectors."""
from first_scan import HERE,FOLDS,read_bound,load_clean_split,sha,csv
from evaluate import run_paths,initial,routes,pair,csv_export
LOCK="ff49527428dc325841378b6c13da7e8794f0d699a87c98e08c85f657d4376ee6"
def join():
    a=read_bound(HERE/'small_private.json',LOCK)
    assert a['engine']==sha(HERE/'small_trial.py') and a['protocol']==sha(HERE/'small_protocol.md')
    labels={int(r.DDI_ID):(int(r.y),str(r.skin_str)) for r in load_clean_split().itertuples()}
    rows=a['rows'];assert len(labels)==len(rows)==651 and set(labels)=={r['id'] for r in rows}
    ref=run_paths(rows,labels,'baseline')
    tags=['baseline',*[k+str(w) for k in ['cos','psnr','shrink'] for w in range(2,6)],'selected']
    summary=[];folds=[];params=[];decisions=[]
    for name in FOLDS:
        f=a['folds'][name]
        decisions.append(dict(fold=name,choice=f['choice'],**f['F_losses']))
        for tag in ['cos2','cos3','cos4','cos5','psnr2','psnr3','psnr4','psnr5']:
            c=f['arms'][tag]; q=f['Q'][tag[:-1]]
            params.append(dict(fold=name,signal=tag[:-1],weight=int(tag[-1])/100,
                slope=q['weights'][0],intercept=q['intercept'],**{'offset_'+k:v for k,v in c['cal']['delta'].items()},
                threshold=c['cut'],dev_spec=c['op']['spec']))
    for tag in tags:
        ob=run_paths(rows,labels,tag)
        allstats=dict(arm=tag,**initial(ob));allstats.update(routes(ob,ref));allstats.update(pair(ref,ob))
        allstats.update(mean_abs_shift_pp=sum(100*abs(y['p']-x['p']) for x,y in zip(ref,ob))/651,
                        switches=sum(x['pos']!=y['pos'] for x,y in zip(ref,ob)),
                        route_changes=sum((x['n'],x['cap'])!=(y['n'],y['cap']) for x,y in zip(ref,ob)))
        summary.append(allstats)
        for fold in FOLDS:
            group=[s for s in ob if s['fold']==fold];control=[s for s in ref if s['fold']==fold]
            r=dict(arm=tag,fold=fold,**initial(group));r.update(routes(group,control));folds.append(r)
        print(tag,*(round(allstats[k],6) for k in ['loss','brier','auc','correct','captured','gray','new_gray','left_before','cap','exit_correct','exits','exit_fn','final_correct','final_fn','final_fp','steps','switches','mean_abs_shift_pp']))
    assert {r['arm']:r['final_correct'] for r in summary if r['arm'] in ('baseline','cos2','cos5')}==dict(baseline=515,cos2=515,cos5=515)
    csv_export(HERE,'small_summary.csv',summary)
    csv_export(HERE,'small_folds.csv',folds)
    csv_export(HERE,'small_train_choice.csv',decisions)
    csv_export(HERE,'small_params.csv',params)
if __name__=='__main__':join()
