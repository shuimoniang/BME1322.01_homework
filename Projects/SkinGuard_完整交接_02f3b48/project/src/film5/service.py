"""Private loopback course station. A fresh SQLite event stream for each recording."""
from live5 import *
from fallback5 import briefing
import os,sqlite3,time,uuid,threading
from contextlib import closing
from fastapi import FastAPI,HTTPException
from fastapi.responses import FileResponse,Response
directory=Path(os.environ['SKINGUARD_STATE']).resolve()
assert directory.is_relative_to(STUDIO5.resolve())
directory.mkdir(parents=True,exist_ok=False)
DB=directory/'station.sqlite'
with closing(sqlite3.connect(DB)) as db:
    db.executescript("""
    CREATE TABLE steps (sid TEXT,idx INTEGER,entry TEXT NOT NULL,PRIMARY KEY(sid,idx));
    CREATE TABLE reports (k TEXT PRIMARY KEY, sid TEXT UNIQUE, version INTEGER, data TEXT NOT NULL);
    CREATE TABLE feedback (receipt TEXT PRIMARY KEY,k TEXT UNIQUE, record TEXT NOT NULL);
    """)
b=instrument()
cache={}; reports={}; mutex=threading.RLock()
app=FastAPI(openapi_url=None,docs_url=None,redoc_url=None)
P='/api/phase10/agent/'
@app.get('/')
def index():return FileResponse(HERE5/'screen.html')
@app.get('/mark.svg')
def mark():return FileResponse(ROOT/'web'/'mark.svg')
@app.get('/desk.css')
def css():return FileResponse(HERE5/'desk.css')
@app.get('/run.js')
def js():return FileResponse(HERE5/'run.js',media_type='text/javascript')
@app.get(P+'queue')
def queue():
    return dict(mode='local',run_id=RUN,batch=FOLD,width=.15,rows=[dict(case_id=i) for i in b['a'].rows])
def require(ok,code=409):
    if not ok:raise HTTPException(code)
def reply(z):
    return dict(session=z['sid'],case_id=z['did'],batch=FOLD,run=RUN,events=z['events'],cursor=len(z['events']),
        next=z['next'],case=dict(state=z['state']) if 'state' in z else None)
def add(z,op,t,out,nxt):
    e=dict(tool=op,status='done',elapsed_ms=round((time.perf_counter()-t)*1000,2),output=out)
    with closing(sqlite3.connect(DB)) as db,db:
        db.execute('insert into steps values(?,?,?)',(z['sid'],len(z['events']),canonical(e)))
        if op=='report':db.execute('insert into reports values(?,?,?,?)',(z['state']['key'],z['sid'],1,canonical(z['state'])))
    z['next']=nxt;z['events'].append(e)
    return reply(z)
@app.post(P+'station')
def begin(args:dict):
    with mutex:
        t=time.perf_counter()
        i=args.get('case_id');require(type(i)==int and i in ORDER and args==dict(case_id=i,scenario='observed'),404)
        s=uuid.uuid4().hex
        z=dict(sid=s,did=i,history=[],appraisal=None,events=[],refs=[],warnings=[],reviewed=False,brief=False)
        out=target(i)
        cache[s]=z
        return add(z,'open',t,out,'retrieve')
@app.get('/course/measurement/{did}')
def measurements(did:int):
    require(did in ORDER and any(z['did']==did for z in cache.values()),404)
    return measurement(did)
@app.post(P+'station/{sid}/next')
def step(sid:str,args:dict):
    with mutex:
        t=time.perf_counter()
        require(sid in cache,404)
        z=cache[sid];op=z['next'];i=z['did'];hist=z['history']
        require(args==dict(cursor=len(z['events'])) and op is not None)
        if op=='retrieve':
            out=first(i);nxt='compare';z['warnings'].extend(out['warnings'])
        elif op=='compare':out=compare(i);nxt='initial_text'
        elif op=='initial_text':
            out=assess_text(i);nxt='fusion'
            z['appraisal']={k:out[k] for k in b['blind'][i]['initial_review']}
            if out['reason']=='opposing_matches':z['warnings'].append('text_conflict')
        elif op in ('fusion','expand'):
            if op=='fusion':
                require(z['appraisal']==b['blind'][i]['initial_review'])
                point=classify(i);out=point
            else:
                point,out=subsequent(i,hist)
                if point['weak'] and 'ood_warning' not in z['warnings']:z['warnings'].append('ood_warning')
            hist.append(point)
            nxt='expand' if point['gray'] and len(hist)<3 else 'report'
        else:
            assert op=='report'
            truthfree=b['blind'][i]
            require(hist==truthfree['history'] and z['appraisal']==truthfree['initial_review'])
            route='outside_band' if len(hist)==1 else ('cap' if hist[-1]['gray'] else 'exit')
            require(route==truthfree['route'] and len(z['refs'])==4*len(hist))
            key=seal([z['sid'],RUN,i,seal(hist)])
            z['state']=dict(key=key,version=1,case_id=i,run_id=RUN,initial_text=z['appraisal'],decision=dict(status=route,history=hist),
                  inspection=dict(warnings=z['warnings'],block=False),budget=dict(request_human=route=='cap',
                  additional_slots=0,selected_in_initial_queue=truthfree['selected']))
            reports[key]=sid;out=dict(human=route=='cap',status=route);nxt=None
        if 'panel' in out:z['refs'].extend(q['id'] for q in out['panel'])
        return add(z,op,t,out,nxt)
@app.get(P+'station/{sid}/image/{slot}')
def image(sid:str,slot:str):
    require(sid in cache,404)
    z=cache[sid]
    if slot=='target':data=b['a'].view(z['did'],original=True)
    else:
        require(slot.startswith('ref-') and slot[4:].isdigit(),404)
        n=int(slot[4:])
        require(1<=n<=len(z['refs']),404)
        data=picture(z['refs'][n-1])
    return Response(data,media_type='image/jpeg')
def closed(key):
    require(key in reports,404)
    z=cache[reports[key]]
    require(z['next'] is None and z['state']['version']==1)
    with closing(sqlite3.connect(DB)) as db:
        require(json.loads(db.execute('select data from reports where k=?',(key,)).fetchone()[0])==z['state'])
    return z
@app.get('/course/handoff/{key}')
def text_summary(key:str):
    z=closed(key);require(z['did']==ORDER[-1] and z['state']['budget']['request_human'])
    hit=briefing()
    require(hit==read_bound(STUDIO5/'local_brief.json','da5bf2edd461a51c4d827e23a6b1eb7c6937ffa673ece4421e0b24ccb4c50d3d'))
    z['brief']=True
    return hit
@app.get('/course/after/{key}')
def after(key:str,review:bool=False):
    z=closed(key)
    if z['state']['budget']['request_human']:require(review and z['brief'])
    i=z['did']
    results=read_bound(V4/'joined_eval.json','ec359914e277cc8f883cdc74f9aea73758760bbdea58f20dc15ae0b9dba87668')
    q=next(r for r in results['local'] if r['id']==i)
    require(q['fold']==FOLD and q['route']==z['state']['decision']['status'])
    label={'epidermal-cyst':'表皮样囊肿','acrochordon':'皮赘','basal-cell-carcinoma':'基底细胞癌'}[q['dx']]
    z['reviewed']=True
    return dict(did=i,diagnosis=label,truth=q['y'])
@app.post(P+'feedback')
def feedback(form:dict):
    with mutex:
        z=closed(form.get('key'))
        require(z['reviewed'] and z['brief'] and z['state']['budget']['request_human'])
        require(set(form)=={'key','receipt','parent','source','kind','verdict','issue','note'})
        require(form['source']=='simulated' and form['kind']=='assessment' and form['parent']==1)
        require(form['verdict'] in ('benign','malignant','uncertain') and form['issue'] in ('score','retrieve',None)
                and isinstance(form['note'],str) and len(form['note'])<=500 and str(uuid.UUID(form['receipt']))==form['receipt'])
        record=dict(form,case_id=z['did'],version=2,auto=seal(z['state']),created=time.time())
        with closing(sqlite3.connect(DB)) as db,db:
            require(not db.execute('select receipt from feedback where k=?',(form['key'],)).fetchone())
            db.execute('insert into feedback values(?,?,?)',(form['receipt'],form['key'],canonical(record)))
        return dict(saved=True)
@app.get(P+'records')
def records():
    with closing(sqlite3.connect(DB)) as db:
        return [json.loads(r[0]) for r in db.execute('select record from feedback')]
