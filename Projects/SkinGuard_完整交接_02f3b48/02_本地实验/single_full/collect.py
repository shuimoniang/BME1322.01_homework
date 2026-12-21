from pathlib import Path
import sys,json,csv,io,base64,time,hashlib,random,os,math
import httpx
from PIL import Image,ImageOps
root=Path(__file__).resolve().parents[2]
repo=root/'SkinGuard_latest_phase9'
sys.path.insert(0,str(repo/'src'))
from skinguard.llm_client import settings,chat_completion
cfg=settings()
assert cfg['base']=='https://genaiapi.shanghaitech.edu.cn/api/v1/start' and cfg['model']=='Qwen-3.8'
kb=root/'SkinGuard_ablation/knowledge_visual_v2/release/knowledge.json'
book={t['id']:t for t in json.loads(kb.read_bytes())['traits']}
base=repo/'.runtime/experiments'
folder=base/'single_full'
prior=base/'campus_v2_pair60'
cache=folder/'receipts'
cache.mkdir(exist_ok=True)
def sha(b):return hashlib.sha256(b).hexdigest()
def save(path,obj):
 tmp=path.with_suffix('.tmp')
 tmp.write_text(json.dumps(obj,ensure_ascii=False,indent=2),encoding='utf8')
 tmp.replace(path)
def evidence(r):
 return '\n'.join(book[c]['name']+'。'+book[c]['appearance'].replace('目标图与参考图中','照片中')+'相关鉴别：'+'、'.join(book[c]['candidates'])+'。' for c in r['cards'])
pics=Path(os.environ['SKINGUARD_DDI_IMAGES'])
def image(i,h):
 p=pics/f'{i:06d}.png'
 assert hashlib.sha256(p.read_bytes()).hexdigest()==h
 with Image.open(p) as im: im=ImageOps.pad(im.convert('RGB'),(320,320),Image.Resampling.BICUBIC)
 buf=io.BytesIO();im.save(buf,'JPEG',quality=90)
 return dict(type='image_url',image_url=dict(url='data:image/jpeg;base64,'+base64.b64encode(buf.getvalue()).decode()))
def txt(t):return dict(type='text',text=t)

rows=json.loads((folder/'inputs.json').read_bytes())
assert len(rows)==1451 and sha((folder/'inputs.json').read_bytes())=='2ee5e20078a109f46a8bbbe71133dd06181d3cc468696dec526be01b1a50b5c2'
assert sha(kb.read_bytes())==json.loads((prior/'manifest.json').read_bytes())['kb_sha256']
def make(r,rev):
 ev=evidence(r)
 parts=[txt('待评估照片'),image(r['id'],r['images'][0])]
 parts.append(txt('课程研究，判断第一张照片的病变更倾向良性还是恶性。只据可见证据，不推测病史。资料供核对：'+ev+(' A=恶性 B=良性。' if rev else ' A=良性 B=恶性。')+'只输出一个英文字母 A 或 B。'))
 msg=[dict(role='user',content=parts)]
 return msg,sha(json.dumps(msg,ensure_ascii=False).encode())
def scores(resp):
 assert resp['model']=='qwen-instruct'
 t=resp['logprobs']['content'][0]
 assert resp['content'].strip()==t['token'].strip() in ('A','B')
 a,b=[sum(math.exp(v['logprob']) for v in t['top_logprobs'] if v['token'].strip()==k) for k in 'AB']
 assert min(a,b)>0 and a+b<=1.00001
 return math.log(b/a)
def log(name,obj):
 with (folder/name).open('a',encoding='utf8') as f:print(json.dumps(obj),file=f)
keys={};manifest=[]
for r in sorted(rows,key=lambda a:a['role']):
 rec={k:r[k] for k in ['fold','role','id']}
 for rev in (False,True):
  msg,key=make(r,rev)
  keys.setdefault(key,(r,rev))
  rec['reverse' if rev else 'forward']=key
 manifest.append(rec)
for f in prior.glob('????_0_?.json'):
 a=json.loads(f.read_bytes())
 if a['key'] in keys:
  assert not a['five']
  scores(a['response'])
  dest=cache/f"{a['key']}.json"
  if not dest.exists():save(dest,a)
info=dict(model=cfg['model'],kb=sha(kb.read_bytes()),temperature=0,top_logprobs=20,max_tokens=4,rows=manifest)
if (folder/'manifest.json').exists():assert json.loads((folder/'manifest.json').read_bytes())==info
else:save(folder/'manifest.json',info)
sample=set(json.loads((folder/'audit_ids.json').read_bytes())['ids'])
audit={a['reverse'] for a in manifest if a['role']=='E' and a['id'] in sample}
keys={k:r for k,r in keys.items() if not r[1] or k in audit}
assert len(keys)==1407 and len(audit)==200
print('unique',len(keys),'cached',sum((cache/(k+'.json')).exists() for k in keys),flush=True)
attempts=folder/'attempts.jsonl'
count=len(attempts.read_text().splitlines()) if attempts.exists() else 0
for j,(key,(r,rev)) in enumerate(keys.items(),1):
 dest=cache/(key+'.json')
 if dest.exists():
  a=json.loads(dest.read_bytes());assert a['key']==key
  scores(a['response']);continue
 if '--audit' in sys.argv:continue
 msg,h=make(r,rev);assert h==key
 for retry in range(6):
  if count>=3200:raise RuntimeError('Call limit')
  time.sleep(2)
  start=time.time();count+=1
  log('attempts.jsonl',dict(key=key,start=start,n=count))
  try:
   resp=chat_completion(msg,logprobs=True,top_logprobs=20,max_tokens=4,timeout=60,config=cfg)
   break
  except (httpx.HTTPStatusError,httpx.TransportError) as e:
   status=e.response.status_code if isinstance(e,httpx.HTTPStatusError) else 0
   log('errors.jsonl',dict(key=key,status=status,kind=type(e).__name__,end=time.time()))
   if status not in (0,429,500,502,503,504) or retry==5:raise
   wait=e.response.headers.get('Retry-After','') if status else ''
   time.sleep(max(min(600,60*2**retry),int(wait) if wait.isdigit() else 0))
 save(dest,dict(case=r['id'],rev=rev,key=key,start=start,end=time.time(),prompt=msg[0]['content'][-1]['text'],response=resp))
 scores(resp)
 if count%25==0 or count<=3:print('done',j,len(keys),count,flush=True)
if all((cache/(k+'.json')).exists() for k in keys):
 for rec in manifest:
  def get(side):return scores(json.loads((cache/(rec[side]+'.json')).read_bytes())['response'])
  z=get('forward')
  test=rec['role']=='E' and rec['id'] in sample
  rec.update(z_forward=z,z_reverse=-get('reverse') if test else None,z=z,V_raw=1/(1+math.exp(-z)),ab_audit=test)
 with (folder/'scores.csv').open('w',newline='') as f:
  writer=csv.DictWriter(f,fieldnames=manifest[0]);writer.writeheader();writer.writerows(manifest)
 print('complete',len(manifest),flush=True)
