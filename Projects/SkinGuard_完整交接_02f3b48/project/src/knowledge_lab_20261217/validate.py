"""Check mapping, limits and label isolation. Aggregate output only. No original files are modified."""
from lookup import BASE, ROOT, PAD, Guide, Frozen, check, digest, SCOPE, DATA
from pathlib import Path
from collections import Counter
from copy import deepcopy
import argparse, json, csv, sys
def verify_basics():
    b=Guide()
    check(set(b.unused)<={'w1','w2','q4'},'Unbound citations')
    check(b.by_label('not-in-index') is None and b.by_label('NEV') is None,'Unknown mapped')
    check(all(b.by_label(k,'PAD')==v for k,v in PAD.items()),'PAD')
    check(len(b.browse("红色结节、出血"))>0 and not b.browse("xyz-unknown"),'Guide lookup')
    for k in b.conditions:check(b.browse("D"+k)[0]["citations"],'Missing citations')
    for k in b.guides:check(b.browse(k)[0]["citations"],'Missing comparison citations')
    return dict(version=SCOPE,conditions=len(b.conditions),comparisons=len(b.guides),sources=len(b.sources),
                scope=dict(Counter(d['scope'] for d in b.conditions.values())),hashes=b.fingerprint,
                source_mix=dict(Counter(z['source'] for z in b.sources.values())))
def verify_case_data(ddi_root):
    b=Frozen(ddi_root);g=b.guide
    sys.path.insert(0,str(ROOT/'scripts/film4'))
    from evidence4 import subject, cards
    orig=cards();dx={k for c in orig.values() for k in c['dx']}
    old=lambda label:subject(label) in dx
    subjects={i for v in b.rows.values() for i in v}
    check(len(subjects)==651 and sum(map(len,b.rows.values()))==651,'Unexpected cohort')
    with (Path(ddi_root)/'ddi_metadata.csv').open(encoding='utf-8-sig',newline='') as f:
        diagnoses={int(r['DDI_ID']):r['disease'] for r in csv.DictReader(f) if int(r['DDI_ID']) in subjects}
    pad=Path(ddi_root).parent/'PAD-UFES-20/metadata.csv'
    with pad.open(encoding='utf-8-sig',newline='') as f:pool=Counter(row['diagnostic'] for row in csv.DictReader(f))
    actual=Counter(r['label'] for r in json.loads((ROOT/'.runtime/video/revision4/pad_bio.json').read_bytes())['entries'])
    check(set(pool)==set(PAD) and sum(actual.values())==1240 and set(actual)==set(PAD)-{'ACK'},'PAD source mismatch')
    topics=set(diagnoses.values());check(topics==g.index.keys(),'Incomplete vocabulary')
    stat=Counter();occurrences=[];checks=0;old_covered=0
    for fold,rows in b.rows.items():
        for did,row in rows.items():
            ref=[b.banks[fold][n] for n in row['refs']]
            occurrences.extend(ref)
            old_covered+=int(all(old(dx) for dx in ref))
            result=b.lookup(fold,did)
            check(result['unmapped']==0 and all(x['citations'] for x in result['conditions']+result['comparisons']),'Lost citations')
            check(len(result['conditions'])<=4 and len(result['comparisons'])<=2,'Too many selections')
            stat['returned']+=int(bool(result['conditions']));stat['with_comparison']+=int(bool(result['comparisons']))
            stat['empty']+=int(not result['conditions'])
            # Change the held-out truth and all non-training diagnostic fields in memory.
            # The locked corpus and the four training rows must be the entire read set.
            oldmeta=b.banks[fold]
            try:
                b.banks[fold]={i:(oldmeta[i] if i in oldmeta else 'MASKED_TARGET') for i in subjects}
                b.banks[fold][did]='masked-disease'
                b.rows[fold][did]={**row,'disease':'masked-disease','truth':1,'malignant':True,'skin_tone':99}
                check(result==b.lookup(fold,did),'Target affected lookup')
                checks+=1
            finally:
                b.rows[fold][did]=row;b.banks[fold]=oldmeta
    first=next(iter(b.rows));other=next(f for f in b.rows if f!=first);did=next(iter(b.rows[first]))
    try:b.lookup(other,did)
    except ValueError:pass
    else:raise AssertionError('Cross-fold request accepted')
    try:b.lookup(first,did,diagnosis='ignored')
    except TypeError:pass
    else:raise AssertionError('Override accepted')
    original=b.rows[first][did]
    invalid=next(iter(b.rows[other].keys()-b.banks[first].keys()))
    try:
        for faulty in [(did,)+original['refs'][1:],(invalid,)+original['refs'][1:],(original['refs'][1],)+original['refs'][1:]]:
            b.rows[first][did]={**original,'refs':faulty}
            try:b.lookup(first,did)
            except ValueError:continue
            raise AssertionError('Unlicensed reference')
    finally:b.rows[first][did]=original
    check(checks==651 and len(occurrences)==2604,'Sample size')
    return dict(cohort_rows=len(diagnoses),terms=len(topics),old_mapped_terms=sum(map(old,topics)),
                old_label_rows=sum(old(d) for d in diagnoses.values()),new_mapped_terms=sum(g.by_label(d)!=None for d in topics),
                appearances=len(occurrences),old_mapped_refs=sum(old(d) for d in occurrences),
                new_mapped_refs=sum(g.by_label(d)!=None for d in occurrences),old_all_four=old_covered,
                unique_ref_terms=len(set(occurrences)),heldout_invariance_checks=checks,invalid_input_tests=5,
                pad_all_terms=len(pool),pad_bank_terms=len(actual),pad_bank_n=sum(actual.values()),
                pad_bank_mapped=sum(n for dx,n in actual.items() if g.by_label(dx,'PAD')),**stat)
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--ddi-root',type=Path);p.add_argument('--record',action='store_true')
    a=p.parse_args()
    facts=verify_basics()
    if a.ddi_root:facts['observed']=verify_case_data(a.ddi_root)
    result=BASE/'coverage.json'
    if a.record:
        check('observed' in facts,'Aggregate report requires full validation')
        with result.open('x',encoding='utf8') as file:json.dump(facts,file,ensure_ascii=False,indent=2)
    elif result.exists():
        ref=json.loads(result.read_bytes())
        check(all(facts[k]==ref[k] for k in facts),'Guide or metrics changed since freeze')
    print(json.dumps(facts,ensure_ascii=False,indent=2))
