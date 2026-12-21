import os
from pathlib import Path
import sys,json,csv,io,base64,time,hashlib,random,os,math
from PIL import Image,ImageOps
root=Path(__file__).resolve().parent.parent
repo=root/'SkinGuard_latest_phase9'
sys.path.insert(0,str(repo/'src'))
from skinguard.llm_client import settings,chat_completion
cfg=settings()
assert cfg['base']=='https://genaiapi.shanghaitech.edu.cn/api/v1/start' and cfg['model']=='Qwen-3.8'
cases={r['id']:r for r in json.loads((root/'SkinGuard_C_replay_9B/inputs.json').read_bytes()) if r['role']=='E'}
meta={int(r['DDI_ID']):r for r in csv.DictReader((repo/'phase10/cv5_651_predictions.csv').open(encoding='utf-8-sig'))}
book={r['id']:r for r in csv.DictReader((repo/'knowledge_lab_20261217/contrasts.psv').open(encoding='utf8'),delimiter='|')}
rng=random.Random(42)
ids=[i for g in ['12','34','56'] for y in ['True','False'] for i in rng.sample(sorted(i for i in cases if meta[i]['skin_tone']==g and meta[i]['malignant']==y),2)]
assert len(ids)==12
folder=repo/'.runtime/experiments/campus_image_pair12'
folder.mkdir(exist_ok=True)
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
 evidence=' '.join(book[k]['compare']+book[k]['question'] for k in r['cards'])
 for five in ([False,True] if j%2==0 else [True,False]):
  for rev in [False,True]:
   parts=[txt('待评估照片'),imgs[0]]
   if five:
    for lab,img in zip(['恶性','良性','恶性','良性'],imgs[1:]):parts.extend([txt('已知'+lab+'参照'),img])
   parts.append(txt('课程研究，判断第一张照片的病变更倾向良性还是恶性。只据可见证据，不推测病史。资料供核对：'+evidence+(' A=恶性 B=良性。' if rev else ' A=良性 B=恶性。')+'只输出一个英文字母 A 或 B。'))
   msg=[dict(role='user',content=parts)]
   key=hashlib.sha256(json.dumps(msg,ensure_ascii=False).encode()).hexdigest()
   f=folder/(key+'.json')
   if not f.exists():
    time.sleep(3)
    resp=chat_completion(msg,logprobs=True,top_logprobs=10,max_tokens=4,timeout=35,config=cfg)
    top=resp['logprobs']['content'][0]['top_logprobs']
    ab=[t for t in top if t['token'].strip() in ('A','B')]
    obj=dict(case=i,five=five,rev=rev,model=resp['model'],key=key,ab_variants=ab,token=resp['logprobs']['content'][0]['token'],usage=resp['usage'],ms=resp['elapsed_ms'])
    f.write_text(json.dumps(obj),encoding='utf8')
   o=json.loads(f.read_bytes())
   print(j+1,int(five),int(rev),o['model'],o['token'][:5],flush=True)
   if o['token'].strip() not in ['A','B']:raise ValueError('Non A/B')

