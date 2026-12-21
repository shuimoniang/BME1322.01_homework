"""A live, local, receipt-bound replay. All outcomes are joined in a separate operation."""
from pathlib import Path
from functools import lru_cache
import sys,json,csv
HERE=Path(__file__).resolve().parent
ROOT=HERE.parents[1]
STUDIO=ROOT/'.runtime/video/revision6'
SCAN=ROOT/'.runtime/experiments/p0_neighbor_scan_20261217'
sys.path[:0]=[str(ROOT/'src'),str(ROOT/'scripts/film5'),str(ROOT/'knowledge_lab_20261217'),str(SCAN)]
import live5 as op
import fallback5
from lookup import Frozen
from fusion import decide,gray
from first_scan import read_bound,sha
LOCK='900b509564285fbf1023528210c7a7381b4245f58563e397c2a10cfc3318c350'
CASES=(315,140,479)
@lru_cache(None)
def archive():
    s=read_bound(SCAN/'scale_private.json',LOCK)
    assert s['engine']==sha(SCAN/'scale_trial.py') and s['protocol']==sha(SCAN/'scale_protocol.md')
    assert s['base_protocol']==sha(SCAN/'tone_protocol.md') and len(s['rows'])==651
    return s['settings'],{z['id']:z for z in s['rows']}
@lru_cache(None)
def bank():
    return Frozen(op.DDI_ROOT)
def setup():
    assert __debug__
    archive();op.instrument();bank();op.first_trials()
    return True
def close(x,y):
    if abs(x-y)>1e-10:raise ValueError(('results differ',x,y))
def review(i):
    answer=op.assess_text(i)
    case=bank().lookup('cv4',i)
    assert case['conditions'] and not case['unmapped']
    return dict(review=answer,reference=case)
def run_vote(i,m,panel,t):
    settings,record=archive();a=record[i]
    f=settings[a['fold']]
    assert a['fold']=='cv4' and t['id']==i and t['receipt'] and t['status']=='ok'
    assert len(set(z['id'] for z in panel))==4
    for u,v in zip(m['tone_prob'],a['group_probs'],strict=True):close(u,v)
    close(m['heads'][1],a['res']);close(m['heads'][3],a['vit'])
    v=decide(f,m['heads'][1],m['heads'][3],m['tone_prob'],[(z['role'],z['similarity']) for z in panel],
             validated_text=t['plan']['score'] if t['reason']=='applied' else None)
    for current,old in [('w','w'),('Q','q'),('gap','g'),('M','vraw')]:close(v[current],a[old])
    locked=a['arms']['chosen_5']
    close(v['visual'],locked['p'])
    assert v['positive']==locked['positive'] and v['gray']==locked['gray']
    return dict(v,round=1,refs=[z['id'] for z in panel])
def later(i,hist):
    # The independently trained rescorers consume image features, round and reference IDs.
    # No P0 blend or receipt is re-used as an extra probability in P1/P2.
    n=len(hist)
    assert n in (1,2) and hist[-1]['gray']
    slim=[dict(round=d['round'],gray=d['gray'],refs=d['refs'],weight=0.,q=None) for d in hist]
    step,rich=op.subsequent(i,slim)
    z=archive()[1][i]['later']['complete'][n-1]
    close(step['p'],z['p'])
    assert step['positive']==z['positive'] and step['gray']==z['gray']
    assert not set(step['refs']).intersection(t for d in hist for t in d['refs'])
    return step,rich
def brief(i,hist):
    assert i==CASES[2] and len(hist)==3 and all(z['gray'] for z in hist)
    b=fallback5.briefing()
    assert b['case']==i and b['current_response']=='invalid'
    assert [z['id'] for z in b['sources']]==['D01','S04','A05']
    assert all(z['positive'] for z in hist)
    available={c['id'] for c in op.cards().values()}
    assert all(s['id'] in available for s in b['sources'])
    return dict(source='local_rebuild',citations=b['sources'],legacy_receipt=b['prior_citation_source'],
                probabilities=[z['p'] for z in hist],cuts=[z['cut'] for z in hist])
def disclose(i):
    e=read_bound(op.V4/'joined_eval.json','ec359914e277cc8f883cdc74f9aea73758760bbdea58f20dc15ae0b9dba87668')
    r=next(z for z in e['local'] if z['id']==i)
    assert r['fold']=='cv4'
    return dict(label=r['y'],diagnosis={'lipoma':'脂肪瘤','acrochordon':'皮赘','epidermal-cyst':'表皮样囊肿'}[r['dx']])
def check():
    setup()
    STUDIO.mkdir(parents=True,exist_ok=True)
    records=[]
    for i in op.sample():
        op.target(i);m=op.measurement(i);refs=op.first(i);t=review(i)
        p=run_vote(i,m,refs['panel'],t['review'])
        history=[p];files=refs['panel'][:]
        if i in CASES:
            while history[-1]['gray'] and len(history)<3:
                h,r=later(i,history);history.append(h);files+=r['panel']
            for r in files:assert op.picture(r['id'])
            if history[-1]['gray']:brief(i,history)
            print(i,'ITA',round(m['ita'],2),'w / B / Q / visual / final',*[round(p[k],6) for k in ['w','B','Q','visual','p']],
                  [(round(v['p'],4),round(v['cut'],4),v['positive']) for v in history],disclose(i),flush=True)
            print('panels',[(v['role'],round(v['similarity'],3)) for v in files])
        records.append(dict(id=i,receipt=t['review']['receipt'],check=t['review']['reason'],p0=p))
    from collections import Counter
    from first_scan import freeze
    print(Counter(r['check'] for r in records),Counter(r['p0']['reason'] for r in records))
    print('Bound',freeze(STUDIO/'review_20_private.json',records))
if __name__=='__main__':check()
