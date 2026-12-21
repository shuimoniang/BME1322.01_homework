"""Audit the published probability path without re-training or loading pathology outcomes."""
from pathlib import Path
import json, csv, math, statistics, hashlib
HERE=Path(__file__).resolve().parent
ROOT=HERE.parent
V=ROOT/'.runtime/video'
def read(p,sha=None):
    b=p.read_bytes()
    if sha and hashlib.sha256(b).hexdigest()!=sha: raise ValueError(p.name)
    return json.loads(b)
def sig(x):return 1/(1+math.exp(-x))
def put(rows, name):
    with (HERE/name).open('w',encoding='utf-8-sig',newline='') as output:
        w=csv.DictWriter(output,fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
def check():
    folds=read(V/'revision4/visual_bound.json','1cf978d749edefb95e7a05757ddebfc56b49d49ea1cee153670772737f6681a7')['folds']
    hist={s['id']:s for s in read(V/'revision4/sealed_paths42.json','39ccadbb1b01b01e9e46bfad6518eb54352d6f542717b603ec99319a00da2240')['results']['local']}
    pilot={s['id']:s for s in read(V/'revision5/normal_paths.json','514377142887d3ad977cf4f22fd2b050e770f1598b32aa844730ee16a3d962ca')['rows']}
    assert len(pilot)==20 and all(hist[i]['history']==s['history'] for i,s in pilot.items())
    errors=[];out=[];seen=set();impact=[[],[]];demos=[]
    for name,f in sorted(folds.items()):
        a=read(ROOT/'.runtime/phase11/local'/name/'automatic.json')
        m={s['id']:s for s in a['rows']}
        assert a['run_id']==f['base'] and set(m)==set(f['E']) and set(m).isdisjoint(seen)
        seen.update(m)
        k=a['lock']
        assert k['main']=='Numeric_Stack_FairCal'
        for j in range(3):
            if j:
                z=f['lock'][j-1]
                w=z['fusion']['weights']; b=z['fusion']['intercept']; cut=z['cut']; delta=z['cal']['delta']
            else:
                w=[1.]; b=0.; cut=sig(k['op'][k['main']]['threshold']); delta=k['cal'][k['main']]['delta']
            out.append(dict(fold=name,round='P'+str(j),intercept=b,**dict(zip(('numeric_stack','full','ddi_gap','center','external','pad_gap'),w+[0.]*(6-len(w)))),delta_12=delta['12'],delta_34=delta['34'],delta_56=delta['56'],threshold=cut))
        for r in f['rows']:
            i=r['id'];g=r['group']; h=hist[i]['history']; first=m[i]
            assert h and hist[i]['fold']==name and len(h) in (1,2,3)
            assert first['est']==g and r['refs0']==first['refs'] and (set(r['refs0'])<=set(f['F']))
            x0=first['score']['Numeric_Stack']
            for j,s in enumerate(h):
                c=out[-3+j];w=[c[u] for u in ('numeric_stack','full','ddi_gap','center','external','pad_gap')]
                x=r.get('x',[x0,0,0,0,0,0])
                assert abs(x[0]-x0)<1.e-10
                if j:
                    refs=r['refs'][j]
                    assert [u['role'] for u in refs]==[1,0,1,0]
                    assert [u['source']+'-'+str(u['id']) for u in refs]==s['refs']
                    if j==1:assert not set(r['refs0']) & {u['id'] for u in refs}
                    gap=sum((1 if u['role'] else -1)*u['sim'] for u in refs)/2
                    assert abs(gap-x[2 if j==1 else 5])<1e-11
                score=c['intercept']+sum(ai*bi for ai,bi in zip(x,w,strict=True))-c['delta_'+g]
                p=sig(score);errors.append(abs(p-s['p']))
                assert abs(c['threshold']-s['cut'])<1.e-11 and (p>=s['cut'])==s['positive']
                assert s['gray']==(.35<=p<=.65) and (j+1<len(h))==(j<2 and s['gray'])
                assert s['weight']==0 and s['q'] is None
                if j:
                    neutral=sig(score-x[2]*w[2]-x[5]*w[5])
                    impact[j-1].append(abs(p-neutral))
                    if i in (140,479):
                        demos.append(dict(example={140:'B',479:'C'}[i],round='P'+str(j),gap_ddi=x[2],gap_pad=x[5] if j==2 else '',ddi_logit=w[2]*x[2],pad_logit=w[5]*x[5],published=p,gaps_set_to_zero=neutral,change_pp=100*(p-neutral),cut=s['cut']))
    assert seen==set(hist) and len(seen)==651 and [len(x) for x in impact]==[123,73]
    assert max(errors)<1.e-10 and len(demos)==4
    put(out,'frozen_parameters.csv');put(demos,'worked_examples.csv')
    answer=dict(cases=len(seen),checks=len(errors),max_abs_error=max(errors),counts=[len(v) for v in impact],mean_abs_change_pp=[100*statistics.mean(v) for v in impact])
    (HERE/'scores_checked.json').write_text(json.dumps(answer,indent=2),'utf-8')
    print(answer)
if __name__=='__main__':check()
