"""Read-only, network-free checks of the shipped trajectory, access boundary and feedback."""
from normal5 import *
from fallback5 import briefing,citations
from brief5 import RUN,load_path
from transport5 import DB,past
from contextlib import closing
import sqlite3
def exactly(d):
    return sqlite3.connect(d.resolve().as_uri()+'?mode=ro',uri=True)
def verify(take):
    paths5=load_path()
    assert len(paths5)==20 and set(paths5)==set(sample())
    assert len(frozen())==len(snapshot())==651
    assert verify_scope()==dict(visual=1302,applied=2579,boundary=25)
    assert assign(.35,.3,10)['reason']=='boundary' and assign(.65,.3,90)['reason']=='boundary'
    assert assign(.3074438604,.3074438605,90)['reason']=='boundary'
    assert assign(.59,.31,50)['p']==.59 and assign(.59,.31,None)['p']==.59
    assert len([x for x in first_trials().values() if x['weight']])==2
    dry=next(i for i in snapshot() if i not in sample())
    assert text_review(dry)['status']=='not_sampled'
    with closing(exactly(DB)) as db:
        calls=db.execute('SELECT kind,status,started,ended,tokens FROM log ORDER BY started').fetchall()
        assert Counter((k,s) for k,s,*_ in calls)==Counter({('initial','ok'):20,('summary','invalid'):1})
        assert all(t[2]<=t[3] for t in calls)
        assert min(v[2]-u[2] for u,v in zip(calls,calls[1:]))>=7.5
        assert all(b[2]>=a[3] for a,b in zip(calls,calls[1:]))
    assert past()[0]==1608
    for i in sample():
        msg=letters(i)
        u=json.loads(msg[1]['content'])
        assert set(u)=={'observations','cards'} and 2<=len(u['cards'])<=6
        assert set(z['id'] for z in u['cards'])==set(first_trials()[i]['documents'])
        assert i not in frozen()[i]['refs0']
    h=briefing()
    assert h==read_bound(STUDIO5/'local_brief.json','da5bf2edd461a51c4d827e23a6b1eb7c6937ffa673ece4421e0b24ccb4c50d3d')
    assert h['current_response']=='invalid' and h['guard']=='neutral' and h['case']==479
    t=STUDIO5/take
    trace=read_json(t/'trace.json')
    with closing(exactly(t/'review_cv4'/'station.sqlite')) as db:
        rr=db.execute('select k,sid,version,data from reports order by rowid').fetchall()
        reviews=db.execute('select k,record from feedback').fetchall()
        assert len(rr)==3 and len(reviews)==1 and rr[-1][0]==reviews[0][0]
        for item,(key,sid,version,blob) in zip(trace['cases'],rr,strict=True):
            case=json.loads(blob);expected=paths5[case['case_id']]
            assert item['key']==key and case['run_id']==RUN and version==1 and case['decision']['history']==expected['history']
            assert case['initial_text']==expected['initial_review'] and not any(k in case for k in ['truth','diagnosis','y','feedback'])
            steps=[json.loads(r[0]) for r in db.execute('select entry from steps where sid=? order by idx',(sid,))]
            assert [s['tool'] for s in steps]==['open','retrieve','compare','initial_text','fusion']+['expand']*(len(expected['history'])-1)+['report']
            assert all(z['output']['text_recheck_calls']==0 and not z['output']['weight'] for z in steps if z['tool']=='expand')
            assert steps[3]['output']['receipt']==expected['initial_review']['receipt']
            assert all('truth' not in z['output'] for z in steps)
            if case['case_id']==479:assert case['budget']['request_human'] and item['after'] is None
        feedback=json.loads(reviews[0][1])
        assert feedback==trace['receipt'] and feedback['auto']==seal(json.loads(rr[-1][-1]))
        assert feedback['source']=='simulated' and feedback['parent']==1 and feedback['version']==2 and feedback['verdict']=='benign'
    return dict(automatic_reports=len(rr),simulated_decisions=len(reviews),attempts=len(calls),
        elapsed_s=calls[-1][3]-calls[0][2],total_to_date=past()[0]+len(calls),tokens=sum(t[4] for t in calls),min_interval_s=min(v[2]-u[2] for u,v in zip(calls,calls[1:])),
        local_briefing=h['current_response']=='invalid',initial_accepted=[r['id'] for r in first_trials().values() if r['weight']],
        scope=verify_scope(),independent_guard=True)
if __name__=='__main__':print(verify(sys.argv[1] if len(sys.argv)>1 else 'take01'))
