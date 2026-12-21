"""Version-specific, text-only score/handoff collection. No credentials in artifacts."""
from policy5 import *
from campus4 import past as earlier,DB as D4
from skinguard.phase11_transport import LEDGER,authorized_config,after,INTERVAL,LIMIT
from skinguard.phase11_brief import PATH as PRIOR
from skinguard import llm_client
from contextlib import closing,ExitStack
from filelock import FileLock
import argparse,sqlite3,time,httpx
DB=STUDIO5/'requests.sqlite'
def past():
    old,due=earlier()
    with closing(sqlite3.connect(D4.as_uri()+'?mode=ro',uri=True)) as db:
        total,end,until,pend=db.execute('select count(*),max(ended),max(until_time),sum(status="pending") from log').fetchone()
        assert total==26 and not pend and end and until
    return old+total,max(due,end+INTERVAL,until)
def registered(kind,i):
    if kind=='initial':
        manifest=read_json(STUDIO5/'initial_requests.json')
        if manifest!=consent():raise ValueError('Unregistered first-round request')
        job,msg=scorejob(i)
        if job not in manifest['jobs']:raise ValueError('Out of scope')
        return job['key'],msg,parse
    if kind=='summary' and i==ORDER[-1]:
        from brief5 import authorized,check
        job,msg=authorized()
        return job['key'],msg,check
    raise ValueError('Unregistered operation')
def lookup(purpose,key):
    if not DB.exists():return None
    with closing(sqlite3.connect(DB.resolve().as_uri()+'?mode=ro',uri=True)) as db:
        db.row_factory=sqlite3.Row
        item=db.execute('select * from log where kind=? and k=?',(purpose,key)).fetchone()
        return dict(item) if item else None
def send(kind,i):
    key,messages,validator=registered(kind,i)
    if len(messages)!=2 or [m['role'] for m in messages]!=['system','user'] or not all(type(m['content'])==str for m in messages):
        raise ValueError('Text only')
    if any(z in canonical(messages) for z in ('http','image_url','data:','DDI_','病理记录','api_key','access_token','case_id')):
        raise ValueError('Unapproved data type')
    mh=seal(messages)
    with ExitStack() as stack:
        for lock in (WORK/'collection.lock',Path(str(LEDGER)+'.lock'),PREV/'single_handoff.lock',STUDIO/'text_only.lock'):
            stack.enter_context(FileLock(str(lock),timeout=12))
        old,due=past()
        db=stack.enter_context(closing(sqlite3.connect(DB)))
        db.execute("""create table if not exists log(kind text,k text,msghash text,started real,
         ended real,until_time real,status text,tokens integer,plan text,model text,response_sha text,primary key(kind,k))""")
        hit=lookup(kind,key)
        if hit:
            if hit['msghash']!=mh or hit['status']=='pending':raise ValueError('Ambiguous attempt')
            return hit
        num,until,pending=db.execute('select count(*),max(until_time),sum(status="pending") from log').fetchone()
        here=db.execute('select count(*) from log where kind=?',(kind,)).fetchone()[0]
        if pending or old+num>=LIMIT or here>=(20 if kind=='initial' else 1):raise ValueError('No budget')
        cfg=authorized_config()
        gap=max(due,until or 0)-time.time()
        if gap>0:time.sleep(gap+.08)
        assert past()==(old,due) and INTERVAL>=7.5
        start=time.time()
        with db:db.execute('insert into log(kind,k,msghash,started,status) values(?,?,?,?,?)',(kind,key,mh,start,'pending'))
        cooldown=0;tokens=plan=model=rh=None
        try:
            res=llm_client.chat_completion(messages,config=cfg,temperature=0,max_tokens=180 if kind=='initial' else 300,timeout=42)
            tokens=res['usage'].get('total_tokens')
            model=res.get('model');rh=digest(res['content'].encode())
            plan=canonical(validator(res['content'],messages))
            status='ok'
        except httpx.HTTPStatusError as exc:
            status='http_'+str(exc.response.status_code)
            cooldown=max(60,after(exc.response.headers.get('retry-after')))
        except httpx.HTTPError:status='transport_unknown';cooldown=60
        except (IndexError,TypeError,ValueError,KeyError,AttributeError):status='invalid'
        end=time.time()
        with db:db.execute('update log set ended=?,until_time=?,status=?,tokens=?,plan=?,model=?,response_sha=? where kind=? and k=?',
          (end,max(start+INTERVAL+.06,end+cooldown),status,tokens,plan,model,rh,kind,key))
        return lookup(kind,key)
def collect(live):
    print('New normal-first requests',len(sample()),'initial ledger',past()[0])
    replies=[];failures=0
    for i in sample():
        k,msg,val=registered('initial',i)
        rec=send('initial',i) if live else lookup('initial',k)
        if not rec:continue
        if rec['status']=='pending':raise ValueError('Pending prior attempt')
        z=accept(i,rec)
        replies.append(z)
        print(len(replies),rec['status'],z['reason'],flush=True)
        failures=failures+1 if rec['status']!='ok' else 0
        if failures>=3 or rec['status'] in ('http_401','http_403','http_429'):
            raise RuntimeError('Paused after request failures; no blind retries')
    if len(replies)==20:
        joblist=consent()
        entries=[lookup('initial',j['key']) for j in joblist['jobs']]
        stamps=[v['started'] for v in entries]
        interval=min(y-x for x,y in zip(stamps,stamps[1:]))
        assert interval>=7.5
        res=dict(manifest=seal(joblist),base=SEALED,first=replies,counts=dict(Counter(x['reason'] for x in replies)),
              actual=len(replies),tokens=sum(z['tokens'] or 0 for z in entries),min_interval=interval,
              raw_ok=sum(z['status']=='ok' for z in entries),proof=verify_scope())
        print('Verified',freeze(STUDIO5/'initial_text.json',res),res['counts'],interval)
if __name__=='__main__':
    opt=argparse.ArgumentParser()
    opt.add_argument('--live',action='store_true')
    collect(opt.parse_args().live)
