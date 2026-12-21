"""Offline operators used by the real-time recording. No outcome data or live model transport."""
from normal5 import *
from brief5 import RUN,load_path,briefing
from paths42 import start,apply_linear
from evidence4 import cards,visual,retrieve,subject,NAMES,BINS
from upgrade import Archive,norm,load_vectors,ranked_pairs
from observations import measure as optical
from skinguard.vlm_audit import preprocess_image
from skinguard.phase11_fit import LOCAL
from skinguard.phase11_data import GROUPS
from scipy.special import expit
from functools import lru_cache
import numpy as np,zipfile,io,base64
from PIL import Image
sys.path.insert(0,str(ROOT))
from scripts.film3.cohort import tone
@lru_cache(maxsize=1)
def instrument():
    a=Archive('local',FOLD);v=visual();m=v['folds'][FOLD]
    assert a.run==m['base'] and a.sha==m['archive']
    ids,full,detail,classic,pf,pc,bank,obs=load_vectors()
    ix={int(z):i for i,z in enumerate(ids)};f=np.array([ix[z] for z in m['F']])
    y=np.full(len(ids),-1,int)
    for i in f:y[i]=a.image_info(int(ids[i]))['class']
    data={r['id']:r for r in m['rows']}
    blind=load_path()
    assert all(snapshot()[i]['history']==blind[i]['history'] for i in blind)
    return dict(a=a,m=m,full=full,detail=detail,pad=norm(pf+pc),bank=bank,projector=v['pad_model'],
                data=data,blind=blind,obs=obs,ix=ix,ids=ids,f=f,y=y)
def target(did):
    b=instrument();a=b['a'];r=b['data'][did]
    assert did in a.rows and did not in a.library
    info=a.target(did,verify=True)
    assert 'class' not in a.image_info(did)
    with Image.open(FILES/a.image_info(did)['name']) as img:got=optical(img)
    assert got==b['obs'][str(did)]
    return dict(case_id=did,input_hash=info['sha'],feature_archive=a.body['vision_sha'],verified=True)
def measurement(did):
    b=instrument();a=b['a'];r=b['data'][did]
    m=tone(a,did)
    assert m['est']==r['group'] and abs(float(expit(a.row(did)['score']['Numeric_Stack']-m['offset']))-r['p0'])<1e-12
    material=cards()
    return dict(m,run=RUN,cuts=[r['cut0']]+[v['cut'] for v in b['m']['lock']],
            texts=len(material),sources=len({z['url'] for z in material.values()}),pad=len(b['bank']),
            example=[{k:material[i][k] for k in ('title','text','check','source','url')} for i in ('B02','D04')])
def first(did):
    b=instrument();a=b['a'];r=b['data'][did]
    p=a.references(did,recalculate=True)
    assert [s['id'] for s in p]==r['refs0']
    return dict(panel=[dict(id='DDI-'+str(s['id']),role=s['role'],similarity=s['similarity']) for s in p],
        total=4,library_size=len(a.library),warnings=['ood_warning'] if r['ood'] else [])
def compare(did):
    a=instrument()['a'];score,est=a.revalidate_visual(did)
    return dict(numeric=score,estimated=est,source='local_only')
def picture(tag):
    b=instrument();a=b['a']
    kind,n=tag.split('-');i=int(n)
    if kind=='DDI':
        if i not in a.library:raise ValueError('Not a reference')
        return a.view(i,original=True)
    if kind!='PAD' or not 0<=i<len(b['bank']):raise ValueError('Unknown image')
    r=b['bank'][i];assert r['archive'] in (1,2,3)
    with zipfile.ZipFile(PAD/'images'/('imgs_part_'+str(r['archive'])+'.zip')) as z:
        data=z.read(r['entry'])
    assert digest(data)==r['sha']
    with Image.open(io.BytesIO(data)) as im:encoded,_=preprocess_image(im,max_side=384,jpeg_quality=90)
    return base64.b64decode(encoded)
def assess_text(did):
    val=text_review(did)
    if val['status']=='not_sampled':raise ValueError('Missing local receipt for recording')
    # Only the first four references are available to this call.
    meta=passages(did);book=cards()
    details=[dict(chunk_id=t['id'],title=book[t['id']]['title'],source=book[t['id']]['source'],
                  text=book[t['id']]['text'],check=book[t['id']]['check'],url=book[t['id']]['url']) for t in meta]
    assert [q['chunk_id'] for q in details]==val['documents']
    measurements=observations(frozen()[did]['observations'])
    return dict(val,source='stored_initial_text',external_calls=0,tool='LLM + evidence verification',
                cards=details,measurements=measurements,limit=RATIO)
def classify(did):
    b=instrument();r=b['data'][did];a=b['a']
    raw,g=a.revalidate_visual(did)
    prob=float(expit(raw-a.lock['cal'][LOCAL]['delta'][g]))
    assert abs(prob-r['p0'])<1e-12
    t=start(r)
    assert t==b['blind'][did]['history'][0]
    return t
def subsequent(did,history):
    b=instrument();r=b['data'][did];m=b['m'];n=len(history)
    if n not in (1,2) or not history[-1]['gray']:raise ValueError('Stopped')
    i=b['ix'][did]
    def head(j,v):return float(apply_linear(m['heads'][str(j)],v))
    if n==1:
        all_ids=b['ids'];f=b['f'];y=b['y']
        f=f[~np.isin(all_ids[f],r['refs0'])]
        sim=b['full']@b['full'][i];origin='DDI'
    else:
        f=np.arange(len(b['bank']));all_ids=f;y=np.asarray([z['y'] for z in b['bank']])
        q=norm(b['full'][i:i+1]+b['detail'][i:i+1])[0]
        sim=b['pad']@q;origin='PAD'
    top=ranked_pairs(sim,y,f,all_ids)[:4]
    panel=[dict(id=origin+'-'+str(all_ids[j]),role=int(y[j]),similarity=float(sim[j])) for j in top]
    for shot,locked in zip(panel,r['refs'][n],strict=True):
        assert shot['id']==locked['source']+'-'+str(locked['id']) and shot['role']==locked['role']
        assert abs(shot['similarity']-locked['sim'])<1e-10
    delta=float((sim[top[::2]]-sim[top[1::2]]).mean())
    vals=([head(1,b['full'][i]),delta] if n==1 else [head(3,b['detail'][i]),float(apply_linear(b['projector'],q)),delta])
    assert np.allclose(vals,r['x'][1:3] if n==1 else r['x'][3:],atol=1e-10,rtol=0)
    current=step_visual(r,m['lock'],history)
    assert current==b['blind'][did]['history'][n] and [z['id'] for z in panel]==current['refs']
    snippets=[]
    for item in retrieve(r['observations'],r['refs'][:n+1]):
        k=item['id'];card=cards()[k]
        snippets.append(dict(chunk_id=k,title=card['title'],source=card['source'],text=card['text'],check=card['check'],
                             url=card['url'],matched=item['aligned'],reference_hits=item['neighbors']))
    assert [x['chunk_id'] for x in snippets]==current['cards']
    out=dict(current,panel=panel,total=4*(n+1),cards=snippets,library_size=len(f),retrieval=origin,mean_difference=delta,
             knowledge='local_medical_index',text_recheck_calls=0)
    return current,out
def demo():
    b=instrument()
    for did in ORDER:
        target(did);print(did,measurement(did)['ita'])
        p=first(did);compare(did);review=assess_text(did);history=[classify(did)]
        assert review['visual']==history[0]['p'] and review['receipt']==b['blind'][did]['initial_review']['receipt']
        refs=[r['id'] for r in p['panel']]
        while history[-1]['gray'] and len(history)<3:
            h,event=subsequent(did,history);history.append(h);refs.extend(h['refs'])
        assert all(picture(tag) for tag in refs)
        print('Verified panels',len(refs),'rounds',len(history),'p',[round(q['p'],4) for q in history])
if __name__=='__main__':demo()
