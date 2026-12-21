"""The same first-round policy for all samples. External text is never a routing input."""
from pathlib import Path
import sys,hashlib,csv
HERE5=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE5.parent/'film4'))
from common4 import *
from handoff4 import SEALED,FOLD,ORDER,GUARD
from guard42 import audit,read_guard,MODEL
from evidence4 import query,parse,cards,subject,visual,LEVELS
from collections import Counter
from functools import lru_cache
from skinguard.phase11_archive import Archive
from skinguard.phase11_data import METADATA_SHA
V4=STUDIO;STUDIO5=STUDIO.parent/'revision5'
# The published visual-only arm is independent of the retired V4 text trial.
RATIO=.02
def assign(p,cut,q):
    if q is None or q==50:return dict(p=p,weight=0.,reason='visual')
    if type(q)!=int or q not in LEVELS:raise ValueError('Invalid index')
    alt=(1-RATIO)*p+RATIO*q/100.
    if (alt>=cut)!=(p>=cut) or within(alt)!=within(p):
        return dict(p=p,weight=0.,reason='boundary')
    return dict(p=alt,weight=RATIO,reason='applied')
@lru_cache(maxsize=1)
def snapshot():
    b=read_bound(V4/'sealed_paths42.json',SEALED)
    assert b['guard']==GUARD==seal(read_guard())
    return {r['id']:r for r in b['results']['local']}
@lru_cache(maxsize=1)
def frozen():
    folds=visual()['folds']
    return {r['id']:r for f in folds.values() for r in f['rows']}
@lru_cache(maxsize=5)
def fit_index(name):
    a=Archive('local',name);path=DDI_ROOT/'ddi_metadata.csv'
    assert sha(path)==METADATA_SHA and a.library.isdisjoint(a.rows)
    with path.open(encoding='utf-8-sig') as src:
        ref={int(x['DDI_ID']):x['disease'] for x in csv.DictReader(src) if int(x['DDI_ID']) in a.library}
    assert set(ref)==a.library
    return ref
def passages(did):
    r=frozen()[did];ref=fit_index(r['fold'])
    assert did not in ref and len(set(r['refs0']))==4
    dx=Counter(subject(ref[i]) for i in r['refs0'])
    marks={k+':'+v for k,v in r['observations'].items() if v!='mid'}
    rank=[]
    for c in cards().values():
        m=sorted(marks.intersection(c['matches']));hits=sum(dx[o] for o in c['dx'])
        if m or hits:rank.append(dict(id=c['id'],aligned=m,neighbors=hits,
             points=3*len(m)+min(hits,3)+.6*int(bool(m and hits))))
    # Include the closest optical matches on both sides, including contrary evidence.
    rank.sort(key=lambda q:(-q['points'],-q['neighbors'],q['id']))
    chosen=[]
    for side in (1,-1,0):
        h=next((v for v in rank if v['aligned'] and cards()[v['id']]['side']==side),None)
        if h:chosen.append(h)
    for v in rank:
        if len(chosen)==6:break
        if v not in chosen:chosen.append(v)
    # A standard follow-up question provides a second citation if no presenting feature is stable.
    for key in ('A06','A03'):
        if len(chosen)>=2:break
        if all(v['id']!=key for v in chosen):chosen.append(dict(id=key,aligned=[],neighbors=0,points=0))
    return sorted(chosen,key=lambda z:(-z['points'],-z['neighbors'],z['id']))
def letters(did):
    row=frozen()[did]
    docs=passages(did)
    msg=query(row['observations'],docs)
    msg[0]['content']+=' 本次评阅是每例的初评固定步骤。卡片中的检查项目只作追问。若未提供方向鲜明的依据，请选择 50。'
    assert not any(z in canonical(msg) for z in ('DDI','http','image_url','data:','病理记录','api_key','case_id','diagnosis','probability','skin_tone','patient_id'))
    return msg
def sample():
    rest=[k for k,r in frozen().items() if r['fold']==FOLD and k not in ORDER]
    return list(ORDER)+sorted(rest,key=lambda i:seal(['SG5-preregistered-17',i]))[:17]
def scorejob(i):
    msg=letters(i);r=frozen()[i]
    job=dict(id=i,fold=r['fold'],first_refs=r['refs0'],msghash=seal(msg))
    job['key']=seal(['initial-5',SEALED,job])
    return job,msg
def consent():
    files=['protocol.md','policy5.py','transport5.py']
    return dict(version='SG5.0',base=SEALED,guard=GUARD,ratio=RATIO,
          files={k:sha(HERE5/k) for k in files},jobs=[scorejob(i)[0] for i in sample()])
def accept(did,reply):
    row=frozen()[did];p=row['p0'];cut=row['cut0']
    docs=passages(did);job,msg=scorejob(did)
    assert reply['k']==job['key'] and reply['msghash']==job['msghash']
    valid=reply['status']=='ok'
    plan=parse(reply['plan'],msg) if valid else None
    guard=audit(plan,reply['status'],reply['model'],row['ood'],docs,read_guard()['folds'][row['fold']]['table'])
    use=guard['reason']=='admitted'
    aux=assign(p,cut,plan['score'] if use else None)
    return dict(id=did,documents=[d['id'] for d in docs],plan=plan,visual=p,aux=aux['p'],weight=aux['weight'],
                reason=aux['reason'] if use else guard['reason'],links=guard['links'],status=reply['status'],receipt=seal(reply))
def verify_scope():
    proof=Counter()
    for i,r in frozen().items():
        p=r['p0'];cut=r['cut0'];path=snapshot()[i]
        assert p==path['history'][0]['p'] and r['positive0']==(p>=cut) and r['gray']==within(p)
        assert all(s['weight']==0 and s['q'] is None for s in path['history'])
        for q in (None,*LEVELS):
            x=assign(p,cut,q)
            assert abs(x['p']-p)<=RATIO and (x['p']>=cut)==(p>=cut) and within(x['p'])==within(p)
            proof[x['reason']]+=1
    assert sum(proof.values())==651*6
    return dict(proof)
if __name__=='__main__':
    manifest=consent()
    assert len(manifest['jobs'])==len(set(sample()))==20
    print('Manifest',freeze(STUDIO5/'initial_requests.json',manifest))
    print('Routing guard',verify_scope())
    print('Public cards selected',[z['id'] for z in passages(ORDER[0])])
