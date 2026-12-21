"""Film-only loopback workstation. No network model or patient upload."""
from engine6 import *
from fastapi import FastAPI,HTTPException
from fastapi.responses import FileResponse,Response
from threading import RLock
import sqlite3,time,os,uuid
from contextlib import closing
from hashlib import sha256
from lines6 import LINES

DB=Path(os.environ['SG6_DB'])
APP=FastAPI(docs_url=None,openapi_url=None,redoc_url=None)
setup()
with closing(sqlite3.connect(DB)) as con,con:
    con.execute('create table trace(session text, seq integer, op text, data text, elapsed real, primary key(session,seq))')
    con.execute('create table reports(session text, version integer, data text, primary key(session,version))')
lock=RLock();state={}
def require(cond):
    if not cond:raise HTTPException(409,'Invalid state')
def encode(r):
    return json.dumps(r,ensure_ascii=False,sort_keys=True,separators=(',',':'),allow_nan=False)
def credit(z,action,data,next_step,t0,version=None):
    serial=len(z['flow'])
    with closing(sqlite3.connect(DB)) as con,con:
        con.execute('insert into trace values (?,?,?,?,?)',(z['session'],serial,action,encode(data),time.perf_counter()-t0))
        if version:
            con.execute('insert into reports values (?,?,?)',(z['session'],version,encode(data)))
    z['flow'].append(action);z['next']=next_step
    return dict(sid=z['session'],next=next_step,data=data)
FIGURES=ROOT/'submission_v6/project/figures'
@APP.get('/')
def index():return FileResponse(HERE/'station6.html')
@APP.get('/interactive')
def interactive_index():return FileResponse(HERE/'interactive6.html')
@APP.get('/interactive.js')
def interactive_script():return FileResponse(HERE/'interactive6.js',media_type='text/javascript')
@APP.get('/figures/{name}')
def figure_asset(name:str):
    if Path(name).name!=name or not name.endswith('.png'):raise HTTPException(404,'Invalid figure')
    path=FIGURES/name
    if not path.is_file():raise HTTPException(404,'Figure not found')
    return FileResponse(path,media_type='image/png')
@APP.get('/desk.js')
def script():return FileResponse(HERE/'desk6.js',media_type='text/javascript')
@APP.get('/desk.css')
def style():return FileResponse(HERE/'desk6.css',media_type='text/css')
@APP.get('/queue')
def queue():return [dict(slot=j,label='甲乙丙'[j]) for j,_ in enumerate(CASES)]
@APP.post('/begin')
def begin(args:dict):
    with lock:
        t=time.perf_counter()
        require(args['mode'] in ('photo','numbers') and args['slot'] in (0,1,2))
        i=CASES[args['slot']]
        key=uuid.uuid4().hex
        z=dict(session=key,id=i,flow=[],panels=[],history=[],mode=args['mode'])
        state[key]=z
        return credit(z,'target',op.target(i),'measure',t)
@APP.get('/image/{key}/{pos}')
def image(key:str,pos:int):
    z=state[key]
    require(z['mode']=='photo' and 0<=pos<=len(z['panels']))
    body=op.instrument()['a'].view(z['id'],original=True) if pos==0 else op.picture(z['panels'][pos-1]['id'])
    return Response(body,media_type='image/jpeg',headers={'Cache-Control':'no-store'})
@APP.post('/step/{key}/{action}')
def step(key:str,action:str,args:dict):
    with lock:
        t=time.perf_counter();z=state[key];require(z['next']==action);i=z['id'];h=z['history'];ver=None
        if action=='measure':
            m=op.measurement(i)
            f=archive()[0]['cv4'];w=sum(u*v for u,v in zip(m['tone_prob'],f['w']))
            # Only the two current model heads are made available for the V6 P0 display.
            data=dict(ita=m['ita'],tone=m['tone_prob'],group=m['est'],r=m['heads'][1],v=m['heads'][3],w=w,
                      library=m['case_library'],anchors=f['w'])
            z['m']=m;next_step='first'
        elif action=='first':
            data=op.first(i);z['panels'].extend(data['panel'])
            g=sum(a['similarity']*(1 if a['role'] else -1) for a in data['panel'])/2
            from fusion import link
            data.update(gap=g,Q=link(archive()[0]['cv4']['gap'],g))
            next_step='knowledge'
        elif action=='knowledge':
            data=review(i);z['receipt']=data['review'];next_step='combine'
        elif action=='combine':
            data=run_vote(i,z['m'],z['panels'],z['receipt'])
            h.append(data);next_step='extra' if data['gray'] else 'report'
        elif action=='extra':
            record,data=later(i,h)
            h.append(record);z['panels'].extend(data['panel'])
            next_step='extra' if record['gray'] and len(h)<3 else 'report'
        elif action=='report':
            require(len(set(a['id'] for a in z['panels']))==len(h)*4 and all(d['gray'] for d in h[:-1]))
            route='handoff' if h[-1]['gray'] else ('exit' if len(h)>1 else 'direct')
            require(route!='handoff' or len(h)==3)
            data=dict(automatic=True,version=1,case_id=i,route=route,history=h,receipt=z['receipt']['receipt'],
                      selected_in_fixed_queue=archive()[1][i]['arms']['chosen_5']['selected'],review_slots_added=0,
                      result_hash=LOCK)
            z['auto']=sha256(encode(data).encode()).hexdigest();ver=1
            next_step='brief' if route=='handoff' else 'reference'
        elif action in ('brief','reference','sign'):
            with closing(sqlite3.connect(DB)) as con:
                value=con.execute('select data from reports where session=? and version=1',(key,)).fetchone()[0]
                require(sha256(value.encode()).hexdigest()==z['auto'])
            if action=='brief':
                data=brief(i,h);next_step='reference'
            elif action=='reference':
                data=disclose(i);next_step='sign' if h[-1]['gray'] else 'done'
            else:
                require(set(args)=={'verdict','issue','reason'} and args['verdict'] in ('benign','malignant','unknown'))
                require(isinstance(args['reason'],str) and len(args['reason'])<400 and args['issue'] in ('','model','neighbors'))
                data=dict(version=2,parent=z['auto'],source='simulated_review',**args);ver=2;next_step='done'
        else:raise HTTPException(409,'Closed')
        return credit(z,action,data,next_step,t,ver)
@APP.get('/aggregates')
def results():
    # A separate route after automatic evaluation. It never feeds back into the scorer.
    def table(name):
        with (SCAN/('scale_'+name+'.csv')).open(encoding='utf-8-sig') as src:return list(csv.DictReader(src))
    summary={r['arm']:r for r in table('summary')}
    groups={r['arm']+'_'+r['group']:r for r in table('groups')}
    key=summary['chosen_5']
    require([int(key[k]) for k in ('n','correct','gray','exits','exit_correct','cap','finished','finished_correct','fixed','spoiled')]==[651,491,116,74,56,42,609,481,25,10])
    require([int(groups['chosen_5_direct'][k]) for k in ('n','tn','fp','fn','tp')]==[535,400,28,82,25])
    return dict(summary={s:summary[s] for s in ('chosen_5','half_5','resnet_0','vit_0')},
                groups={k:v for k,v in groups.items() if v['arm'] in ('chosen_5','half_5','resnet_0','vit_0')})
