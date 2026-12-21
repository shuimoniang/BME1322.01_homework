"""Join labels once and export aggregate tables only. No endpoint calls or clinical images."""
from first_scan import HERE,read_bound,load_clean_split,sha,band
from evaluate import csv_export
from collections import Counter
LOCK='d77dac57d4344f4706cfeb4048bab0b84d29e7fedacfa98b9e57edeab946b2cd'
def evaluate():
    data=read_bound(HERE/'retrieval_private.json',LOCK)
    assert data['engine']==sha(HERE/'retrieval_trial.py') and data['protocol']==sha(HERE/'retrieval_protocol.md')
    df=load_clean_split();truth=dict(zip(df.DDI_ID,df.y,strict=True));rows=data['rows']
    assert set(truth)=={x['id'] for x in rows} and len(truth)==len(rows)==651
    gray=[x for x in rows if x['gray']]
    summaries=[];queries=[]
    for name,subset in [('all',rows),('gray',gray),('straight',[x for x in rows if not x['gray']])]:
        item=dict(population=name,n=len(subset),warnings=sum(r['weak'] for r in subset))
        for k in ['changed_set','changed_order','new_titles','match_a','match_b','gained_natural','old_dx_only','pad_a','pad_b','n_a','n_b']:
            item[k]=sum(r['text'][k] for r in subset)
        queries.append(item)
    for arm in ('current','deferred','no_first','frozen_sensitivity'):
        for fold in ['all',*sorted(data['models'])]:
            grp=[x for x in rows if fold=='all' or x['fold']==fold]
            stats=Counter()
            for r in grp:
                s=r['paths'][arm];o=r['paths']['current'];y=truth[r['id']]
                ok=s[-1][1]==y;prior=o[-1][1]==y
                gray=r['gray'];cap=band(s[-1][0]);ex=gray and not cap
                assert cap==(len(s)==3 and band(s[-1][0]))
                stats.update(dict(n=1,first_queries=1 if arm=='current' else int(gray) if arm=='deferred' else 0,
                  retry_queries=len(s)-1,gray=int(gray),entered2=int(len(s)==3),cap=int(cap),exits=int(ex),
                  exit_correct=int(ex and ok),exit_fn=int(ex and not ok and y==1),
                  gray_correct=int(gray and ok),gray_fn=int(gray and not ok and y==1),auto=int(not cap),
                  auto_correct=int(not cap and ok),final_correct=int(ok),final_fn=int(not ok and y==1),
                  final_fp=int(not ok and y==0),fixed_vs_A=int(ok and not prior),spoiled_vs_A=int(prior and not ok),
                  changed_cap=int(cap!=band(o[-1][0])),changed_path=int((len(s),cap)!=(len(o),band(o[-1][0]))),
                  early_weak_obs=int(r['weak'] and arm=='current'),early_weak_n=int(arm=='current'),
                  overlap_any=int(gray and r['overlap']>0),overlap_count=r['overlap'] or 0))
            assert stats['final_correct']+stats['final_fn']+stats['final_fp']==len(grp)
            summaries.append(dict(arm=arm,fold=fold,**stats))
    csv_export(HERE,'retrieval_arms.csv',summaries)
    csv_export(HERE,'retrieval_text.csv',queries)
    for r in summaries:
        if r['fold']=='all':print(r)
    print(queries)
if __name__=='__main__':evaluate()
