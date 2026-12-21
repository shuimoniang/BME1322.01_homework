"""Versioned online-equivalent operators. Initial review is always before the first decision.
A network response is a dependency of the briefing only; cached receipts enable replay.
"""
from policy5 import *
from transport5 import lookup
from paths42 import start,advance
from handoff4 import similarities
from evidence4 import observations
from collections import Counter
TEXT_SHA='359a61a53254eddb395dc12643e0bed1a87acd82a31b5c932b4e89b6e34bc1f1'
@lru_cache(maxsize=1)
def first_trials():
    results=read_bound(STUDIO5/'initial_text.json',TEXT_SHA)
    assert results['manifest']==seal(consent())==sha(STUDIO5/'initial_requests.json')
    assert results['proof']==verify_scope()
    return {r['id']:r for r in results['first']}
def text_review(did):
    job,msg=scorejob(did)
    reply=lookup('initial',job['key'])
    if not reply:
        # Real-time offline policy for images outside the finite text pilot: no artificial response.
        return dict(id=did,documents=[d['id'] for d in passages(did)],plan=None,visual=frozen()[did]['p0'],
           aux=frozen()[did]['p0'],weight=0.,reason='no_receipt',status='not_sampled',links={},receipt=None)
    checked=accept(did,reply)
    if checked!=first_trials()[did]:raise ValueError('Initial review receipt has changed')
    return checked
def first(did):
    text=text_review(did)
    h=start(frozen()[did])
    assert h['p']==text['visual'] and h['positive']==(h['p']>=h['cut']) and h['gray']==within(h['p'])
    assert h['positive']==(text['aux']>=h['cut']) and h['gray']==within(text['aux'])
    return h,text
def step_visual(row,lock,history):
    # Neither an appraisal object nor an auxiliary score is present in this function's inputs.
    assert all(z['weight']==0 and z['q'] is None and 'aux' not in z for z in history)
    h,rec=advance(row,lock,history,None,False)
    assert rec is None and not h['weight'] and h['q'] is None
    return h
def paths():
    vis=visual()
    registered=sample();rows=[]
    for did in registered:
        r=frozen()[did];initial,txt=first(did)
        h=[initial]
        while h[-1]['gray'] and len(h)<3:
            h.append(step_visual(r,vis['folds'][r['fold']]['lock'],h))
        route='outside_band' if len(h)==1 else ('cap' if h[-1]['gray'] else 'exit')
        ref=snapshot()[did]
        assert h==ref['history'] and ref['route']==route and txt['status']!='not_sampled'
        rows.append(dict(id=did,fold=r['fold'],initial_review=txt,history=h,route=route,
             request=route=='cap',selected=ref['selected'],warning=ref['warning']))
    assert [q['route'] for q in rows[:3]]==['outside_band','exit','cap']
    return dict(version='SG5.0',base=SEALED,sample=TEXT_SHA,rows=rows,all_visual=seal(snapshot_as_list()),code=sha(HERE5/'normal5.py'))
def snapshot_as_list():return [snapshot()[i] for i in sorted(snapshot())]
if __name__=='__main__':
    batch=paths()
    print('Sealed pilot',freeze(STUDIO5/'normal_paths.json',batch))
    print('Nested visual control',batch['all_visual'])
    for r in batch['rows'][:3]:print(r['id'],r['initial_review']['reason'],r['route'])
    print('Applied',[(r['id'],round(r['aux']*100,3),round(r['visual']*100,3)) for r in first_trials().values() if r['weight']])
