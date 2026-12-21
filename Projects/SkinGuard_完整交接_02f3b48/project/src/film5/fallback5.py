"""Refuse an invalid handoff. Bind citations from the same photo to the current, independently verified facts."""
from brief5 import authorized,confirmed,check,load_path,ORDER,CAP,RUN,STUDIO5,MODEL
from normal5 import V4,SEALED,seal,read_bound,freeze,cards,lookup,canonical
import handoff4,json
OLD_BRIEF='2d601c7cd0116d4e9ae2d079d853b3cb59a1c95d3d7fa5bbfd44310f873db43a'
def citations():
    job,msg=authorized()
    failed=lookup('summary',job['key'])
    if not failed or not (failed['status']=='invalid' and failed['plan'] is None and failed['model']==MODEL and failed['msghash']==job['msghash']):
        raise ValueError('Expected a recorded invalid briefing')
    cur,row=confirmed()
    prior,oldrow=handoff4.confirmed()
    old=read_bound(V4/'doctor_brief.json',OLD_BRIEF)
    assert old==handoff4.briefing() and old['receipt_run']==SEALED
    assert prior['id']==cur['id']==row['id']==old['case']==CAP and oldrow==row
    assert prior['route']==cur['route']=='cap' and prior['fold']==cur['fold']
    for before,now in zip(prior['history'],cur['history'],strict=True):
        for k in ('p','cut','round','positive','refs','gray','cards'):
            if before[k]!=now[k]:raise ValueError('Evidence differs, skip archived citations')
    _,om=handoff4.authorized()
    a=json.loads(msg[1]['content']);b=json.loads(om[1]['content'])
    for k in ('scores','cuts','views','retrieval','benign_choices','concern_choices','cards'):
        if a[k]!=b[k]:raise ValueError('Unmatched briefing evidence')
    # Re-read only the three citations. No earlier score, text ruling, reasoning or heading is reused.
    ids={k:old['plan'][k] for k in ('benign','concern','ask')}
    check(canonical(dict(ids,focus='uncertain')),msg)
    return cur,failed,a,ids
def briefing():
    cur,failed,data,ids=citations()
    def entry(role):
        i=ids[role];return dict(id=i,**data['cards'][i],url=cards()[i]['url'])
    z=cur['history']
    assert all(t['positive'] and t['gray'] for t in z) and cur['initial_review']['reason']=='neutral'
    return dict(source='local_with_verified_prior_citations',external_calls=0,receipt_run=RUN,key=failed['k'],case=CAP,
           current_response=failed['status'],current_attempt_hash=seal(failed),prior_citation_source=OLD_BRIEF,
           focus=data['facts']['uncertain'],observations=data['views'],notes=[data['facts'][k] for k in ('same','opposite','neutral')],
           plan=ids,rounds=[dict(round=r['round'],p=r['p'],threshold=r['cut'],positive=r['positive']) for r in z],
           panels=data['retrieval'],guard=cur['initial_review']['reason'],sources=[entry(k) for k in ('benign','concern','ask')])
if __name__=='__main__':
    item=briefing();print('Local handoff with revalidated citations',freeze(STUDIO5/'local_brief.json',item),item['plan'])
