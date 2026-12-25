"""独立命令的课程结果与正式实现逐项比对，不参与选模。"""
import csv
import json
from pathlib import Path
import sys
from run_reference import ROOT, COURSE, SCRIPT, DATA, digest


def read(p):
    return json.loads(p.read_text(encoding='utf-8'))


def compare(out):
    pub = read(COURSE/'baseline_scores.json')
    rows = {}
    data_sha, code_sha = digest(DATA), digest(SCRIPT)
    for model in ('mlp','cnn','vit'):
        for seed in range(3):
            key=f'{model}_s{seed}'
            folder=out/'runs'/key
            ref=read(out/'figures/reference'/f'{key}.json')
            official=ref['result']
            ours=read(folder/'result.json')
            meta=read(folder/'manifest.json')
            assert ref['identity']['data']==meta['data_sha256']==data_sha
            assert ref['identity']['script']==code_sha
            assert ref['identity']['threads']==ours['config']['threads']==4
            assert official['model']==ours['model']==model and official['seed']==ours['seed']==seed
            assert official['params']==ours['params']==pub[model]['params']
            with (folder/'log.csv').open(encoding='utf8') as f:
                logs=list(csv.DictReader(f))
            assert len(logs)==len(ref['epochs'])==40
            changes=[]
            for a,b in zip(logs,ref['epochs']):
                assert int(a['epoch'])==b['epoch']
                if any(float(format(float(a[k]),'.4f'))!=b[z] for k,z in
                       [('train_loss','loss'),('val_macro_f1','val_macro_f1')]):
                    changes.append(b['epoch'])
            scores=pub[model]['seeds'][str(seed)]
            metrics=('acc','bacc','macro_f1','auc_ovr','auc_mel','ece','best_val_macro_f1')
            diffs={k:ours[k]-official[k] for k in metrics}
            fields=('acc','macro_f1')
            published={k:ours[k]-scores[k] for k in fields}
            matched=ours['confusion']==official['confusion']
            rows[key]=dict(epoch_mismatches=changes,confusion_identical=matched,delta_cli=diffs,
                local_match=not changes and matched and max(map(abs,diffs.values()))<1e-12,
                published_delta=published,passed=max(map(abs,published.values()))<=.015,
                official_seconds=official['seconds'],seconds=ours['seconds'],
                speedup=official['seconds']/ours['seconds'])
    result=dict(reference_hash=code_sha,table_hash=digest(COURSE/'baseline_scores.json'),
                identical_printed_epochs=sum(40-len(r['epoch_mismatches']) for r in rows.values()),
                local_matches=sum(r['local_match'] for r in rows.values()),
                publication_matches=sum(r['passed'] for r in rows.values()),runs=rows)
    (out/'figures/comparison.json').write_text(json.dumps(result,indent=2),encoding='utf8')
    return result


if __name__=='__main__':
    obj=compare(Path(sys.argv[1]) if len(sys.argv)>1 else ROOT)
    print({k:v for k,v in obj.items() if k!='runs'})
