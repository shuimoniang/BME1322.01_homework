"""Prepare one case-bound briefing from released evidence only. Lookups are entirely offline."""
from normal5 import *
import argparse
import transport5
RUN='514377142887d3ad977cf4f22fd2b050e770f1598b32aa844730ee16a3d962ca'
CAP=ORDER[-1]
LABELS=('初评','首次补查','再次补查')
@lru_cache(maxsize=1)
def load_path():
    sealed=read_bound(STUDIO5/'normal_paths.json',RUN)
    assert sealed==paths()
    return {x['id']:x for x in sealed['rows']}
def confirmed():
    selected=load_path()[CAP];row=frozen()[CAP]
    h=selected['history']
    if (not selected['request'] or selected['route']!='cap' or len(h)!=3
            or not all(t['gray'] and within(t['p']) for t in h)):
        raise ValueError('An automatic referral is required')
    return selected,row
def similarities(row):
    r=[]
    for panel in row['refs']:
        high=max(t['sim'] for t in panel if t['role']==1)
        low=max(t['sim'] for t in panel if t['role']==0)
        r.append(dict(benign=round(low,3),malignant=round(high,3)))
    return r
INSTRUCTION="""你为医生整理一份已有系统转交的结构化交接摘要。已知病例三轮均处于灰区，核对输入中的数字、分轮检索和医学资料，安排复核重点。每一组的近邻只在组内比较。照片的整体统计量只用来检索。资料的临床表现均为待核对的问题，并非已经观察到的症状。请从数据中选择两项互补的复核依据和第三项独立追问，平衡良性和恶性两类解释。关注两次补查中最近参照的类别是否相反。优先安排可由医生追问或查体核实的项目，例如变化速度、中央开口、活动度。选择与两轮影像证据有关的鉴别线索。
只输出一个 JSON 对象，键严格为 focus、benign、concern、ask。focus 从给定 facts 的键中选最需要医生先看的一个，benign 从给定的 benign_choices 选一个，concern 从 concern_choices 选一个，ask 选其余材料中最必要的一项补充询问。三张卡编号必须互不相同。所有值均为字符串，禁止添加说明或自行补造诊断。"""
def prepare():
    selected,row=confirmed()
    h=selected['history']
    ids=h[-1]['cards'];texts=cards()
    def matches(role):
        words={subject(q['dx']) for panel in row['refs'] for q in panel if q['role']==role}
        return [k for k in ids if words.intersection(texts[k]['dx'])]
    sims=similarities(row)
    facts={'uncertain':'三轮均落在灰区，达到补查上限。'}
    if all(t['positive'] for t in h):facts['same']='三轮均达到各自的恶性分类阈值。'
    if (sims[1]['malignant']-sims[1]['benign'])*(sims[2]['malignant']-sims[2]['benign'])<0:
        facts['opposite']='两次补查最相似的参照分属不同类别。'
    if selected['initial_review']['reason']=='neutral':facts['neutral']='初评时文字意见为中性。'
    assert all(s['weight']==0 for s in h[1:])
    evidence=dict(facts=facts,scores=[round(100*t['p'],2) for t in h],cuts=[round(100*t['cut'],2) for t in h],
          views=observations(row['observations']),retrieval=sims,benign_choices=matches(0),concern_choices=matches(1),
          cards={k:{f:texts[k][f] for f in ('title','text','check','source')} for k in ids})
    assert evidence['benign_choices'] and evidence['concern_choices'] and len(ids)>=3
    messages=[dict(role='system',content=INSTRUCTION),dict(role='user',content=canonical(evidence))]
    assert not any(t in canonical(messages) for t in ('DDI','image_url','http','data:','病理','case_id','skin_tone','patient_id','file:','epidermal-cyst'))
    key=seal(['handoff-v5',RUN,FOLD,CAP,seal(selected),seal(messages)])
    return dict(sealed=RUN,case=CAP,fold=FOLD,path=seal(selected),key=key,msghash=seal(messages),
               code=sha(Path(__file__)),gate=sha(HERE5/'transport5.py')),messages
def check(text,messages):
    text=text.strip()
    if text.startswith(chr(96)*3):text=text.split('\n',1)[1].rsplit('\n',1)[0]
    obj=json.loads(text)
    data=json.loads(messages[-1]['content'])
    if set(obj)!={'benign','concern','ask','focus'} or not all(type(z)==str for z in obj.values()):raise ValueError('Invalid briefing')
    if obj['focus'] not in data['facts'] or obj['benign'] not in data['benign_choices'] or obj['concern'] not in data['concern_choices']:
        raise ValueError('Unlinked briefing')
    picked=[obj[k] for k in ('benign','concern','ask')]
    if len(set(picked))!=3 or not set(picked)<=set(data['cards']):raise ValueError('Invalid question')
    return obj
def authorized():
    plan,messages=prepare()
    if read_json(STUDIO5/'summary_manifest.json')!=plan:raise ValueError('Manifest drift')
    return plan,messages
def transmit():
    plan,msg=authorized()
    if seal(msg)!=plan['msghash'] or plan['case']!=CAP:raise ValueError('Request is not authorized')
    return transport5.send('summary',CAP)
def briefing():
    plan,msg=authorized()
    rec=transport5.lookup('summary',plan['key'])
    assert rec and rec['msghash']==plan['msghash'] and rec['status']=='ok' and rec['model']==MODEL
    choices=check(rec['plan'],msg)
    data=json.loads(msg[1]['content'])
    selected,row=confirmed()
    z=selected['history'];s=data['retrieval']
    focus=data['facts'][choices['focus']]
    def chosen(k):
        i=choices[k]
        return dict(id=i,**data['cards'][i],url=cards()[i]['url'])
    return dict(source='campus_llm_cached',external_calls=0,receipt_run=RUN,key=plan['key'],case=CAP,
         focus=focus,plan=choices,rounds=[dict(name=n,p=t['p'],threshold=t['cut'],positive=t['positive']) for n,t in zip(LABELS,z)],
         signals=data['views'],panels=s,guard=selected['initial_review']['reason'],sources=[chosen(k) for k in ('benign','concern','ask')],
         record_hash=seal(rec),tokens=rec['tokens'])
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--live',action='store_true');args=p.parse_args()
    form,messages=prepare()
    print('Case-bound request',freeze(STUDIO5/'summary_manifest.json',form))
    print(json.loads(messages[-1]['content'])['facts'])
    if args.live:
        result=transmit()
        print('Response',result['status'],result['model'],result['tokens'])
        if result['status']=='ok':
            report=briefing()
            print(report['plan'],freeze(STUDIO5/'doctor_brief.json',report))
