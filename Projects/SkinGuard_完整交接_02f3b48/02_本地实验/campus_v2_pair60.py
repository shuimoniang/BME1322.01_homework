from pathlib import Path
import sys,json,csv,io,base64,time,hashlib,random,os,math
import httpx
from PIL import Image,ImageOps
root=Path(__file__).resolve().parent.parent
repo=root/'SkinGuard_latest_phase9'
sys.path.insert(0,str(repo/'src'))
from skinguard.llm_client import settings,chat_completion
cfg=settings()
assert cfg['base']=='https://genaiapi.shanghaitech.edu.cn/api/v1/start' and cfg['model']=='Qwen-3.8'
cases={r['id']:r for r in json.loads((root/'SkinGuard_C_replay_9B/inputs.json').read_bytes()) if r['role']=='E'}
meta={int(r['DDI_ID']):r for r in csv.DictReader((repo/'phase10/cv5_651_predictions.csv').open(encoding='utf-8-sig'))}
kb=root/'SkinGuard_ablation/knowledge_visual_v2/release/knowledge.json'
book={t['id']:t for t in json.loads(kb.read_bytes())['traits']}
base=repo/'.runtime/experiments'
old={int(r['case']) for r in csv.DictReader((base/'campus_image_pair12/paired.csv').open())}
assert len(old)==12
rng=random.Random(20261221)
groups=[rng.sample(sorted(i for i in cases if i not in old and meta[i]['skin_tone']==g and meta[i]['malignant']==y),10) for g in ['12','34','56'] for y in ['True','False']]
ids=[i for row in zip(*groups) for i in row]
folder=base/'campus_v2_pair60'
folder.mkdir(exist_ok=True)
def sha(b):return hashlib.sha256(b).hexdigest()
def save(path,obj):
 tmp=path.with_suffix('.tmp')
 tmp.write_text(json.dumps(obj,ensure_ascii=False,indent=2),encoding='utf8')
 tmp.replace(path)
def evidence(r):
 return '\n'.join(book[c]['name']+'。'+book[c]['appearance'].replace('目标图与参考图中','照片中')+'相关鉴别：'+'、'.join(book[c]['candidates'])+'。' for c in r['cards'])
manifest=dict(seed=20261221,ids=ids,excluded=sorted(old),model=cfg['model'],kb_sha256=sha(kb.read_bytes()),protocol='v2-pair60-1',gap_seconds=3,temperature=0,top_logprobs=20,max_tokens=4,records=[])
for i in ids:
 r=cases[i]
 assert i not in r['refs'] and len(set(r['refs']))==4 and len(r['cards'])==2
 manifest['records'].append({k:r[k] for k in ['id','fold','refs','images','cards']}|{'evidence':evidence(r)})
mf=folder/'manifest.json'
if mf.exists():assert json.loads(mf.read_bytes())==manifest
else:save(mf,manifest)
pics=Path(os.environ['SKINGUARD_DDI_IMAGES'])
def image(i,h):
 p=pics/f'{i:06d}.png'
 assert hashlib.sha256(p.read_bytes()).hexdigest()==h
 with Image.open(p) as im: im=ImageOps.pad(im.convert('RGB'),(320,320),Image.Resampling.BICUBIC)
 buf=io.BytesIO();im.save(buf,'JPEG',quality=90)
 return dict(type='image_url',image_url=dict(url='data:image/jpeg;base64,'+base64.b64encode(buf.getvalue()).decode()))
def txt(t):return dict(type='text',text=t)
for j,i in enumerate(ids):
 r=cases[i];imgs=[image(k,h) for k,h in zip([i]+r['refs'],r['images'],strict=True)]
 assert [meta[k]['malignant'] for k in r['refs']]==['True','False','True','False']
 ev=evidence(r)
 for five in ([False,True] if (j+j//6)%2==0 else [True,False]):
  for rev in [False,True]:
   parts=[txt('待评估照片'),imgs[0]]
   if five:
    for lab,img in zip(['恶性','良性','恶性','良性'],imgs[1:]):parts.extend([txt('已知'+lab+'参照'),img])
   parts.append(txt('课程研究，判断第一张照片的病变更倾向良性还是恶性。只据可见证据，不推测病史。资料供核对：'+ev+(' A=恶性 B=良性。' if rev else ' A=良性 B=恶性。')+'只输出一个英文字母 A 或 B。'))
   msg=[dict(role='user',content=parts)]
   key=hashlib.sha256(json.dumps(msg,ensure_ascii=False).encode()).hexdigest()
   f=folder/f'{i:04d}_{int(five)}_{int(rev)}.json'
   if f.exists():
    assert json.loads(f.read_bytes())['key']==key
    continue
   for attempt in range(5):
    time.sleep(5)
    start=time.time()
    with (folder/'requests.jsonl').open('a') as log:
     print(json.dumps(dict(start=start,key=key,gap=5)),file=log)
    try:
     resp=chat_completion(msg,logprobs=True,top_logprobs=20,max_tokens=4,timeout=60,config=cfg)
     break
    except (httpx.HTTPStatusError,httpx.TransportError) as e:
     status=e.response.status_code if isinstance(e,httpx.HTTPStatusError) else 0
     with (folder/'errors.jsonl').open('a') as log:
      print(json.dumps(dict(time=time.time(),key=key,status=status,kind=type(e).__name__)),file=log)
     print('request failed',status,attempt,flush=True)
     if status not in (0,429,500,502,503,504) or attempt==4:raise
     wait=e.response.headers.get('Retry-After','') if status else ''
     time.sleep(max(60*2**attempt,int(wait) if wait.isdigit() else 0))
   o=dict(case=i,five=five,rev=rev,key=key,start=start,end=time.time(),prompt=parts[-1]['text'],response=resp)
   save(f,o)
   t=resp['logprobs']['content'][0]
   labels={a['token'].strip() for a in t['top_logprobs']}
   print(j+1,i,int(five),int(rev),resp['model'],repr(t['token']),{'A','B'}<=labels,flush=True)
   if t['token'].strip() not in ('A','B') or not {'A','B'}<=labels:raise ValueError('Check first token and coverage')

