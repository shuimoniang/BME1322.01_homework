"""直接从检查点、逐轮日志和预测 CSV 独立验收正式实验。"""
import csv
import json
from pathlib import Path
import numpy as np
import torch
from sklearn.metrics import f1_score
from ablations import specifications, CNN_CONFIG
from data import ROOT, DEFAULT_DATA, load_arrays, CLASSES, MEAN, STD
from utils import digest, save_json


def read(path):
    return json.loads(path.read_text(encoding='utf8'))


def audit(root=ROOT, data=DEFAULT_DATA):
    root = Path(root)
    y = load_arrays(data)['test_y']
    refs = read(data.parent/'baseline_scores.json')
    results = {}
    jobs = [(f'{m}_s{s}', m, {}) for m in refs if m in ('mlp','cnn','vit') for s in range(3)]
    assert len(jobs) == 9
    for key, model, kwargs in jobs + specifications():
        folder = root/'runs'/key
        r = read(folder/'result.json')
        cfg = r['config']
        stamp = read(folder/'manifest.json')
        assert cfg == stamp['config'] and stamp['data_sha256'] == digest(data)
        assert all(digest(ROOT/name)==value for name,value in stamp['sources'].items())
        assert cfg['epochs']==40 and cfg['workers']==4 and not cfg['smoke']
        assert cfg['fraction']==kwargs.get('fraction',1.) and cfg['mask']==kwargs.get('mask','full')
        assert cfg['model_config']==(CNN_CONFIG if model=='cnn' else kwargs.get('model_config',{}))
        with (folder/'log.csv').open(encoding='utf8') as f:
            rows = list(csv.DictReader(f))
        assert [int(x['epoch']) for x in rows]==list(range(1,41))
        best = max(rows, key=lambda x:float(x['val_macro_f1']))
        ck = torch.load(folder/'best.pt',map_location='cpu',weights_only=True)
        assert ck['manifest']==stamp and ck['model']==model and ck['seed']==cfg['seed']
        assert ck['classes']==CLASSES and ck['std']==list(STD) and ck['mean']==list(MEAN)
        assert ck['best_epoch']==r['best_epoch']==int(best['epoch'])
        assert ck['best_val_macro_f1']==r['best_val_macro_f1']==float(best['val_macro_f1'])
        limit = 900 if cfg['device']=='cpu' else 180
        row = dict(seconds=r['seconds'],limit=limit,budget_pass=r['seconds']<=limit,best_epoch=r['best_epoch'])
        results[key]=row
        if not key.endswith(('_s0','_s1','_s2')):
            continue
        assert int(key[-1])==cfg['seed']
        base = root/'preds'/key
        info = read(base.with_suffix('.metrics.json'))
        assert info['checkpoint_sha256']==digest(folder/'best.pt')
        c = info['contract']
        assert c['repeat_csv_identical'] and c['batch_max_abs_delta']<1e-6
        for suffix in ('', '_calibrated'):
            path = base.with_name(key+suffix+'.csv')
            with path.open(encoding='utf8') as f:
                assert next(csv.reader(f))==['index',*['prob_'+i for i in CLASSES],'pred','confidence']
            x=np.loadtxt(path,delimiter=',',skiprows=1)
            assert x.shape==(2005,10) and np.array_equal(x[:,0],np.arange(2005))
            p=x[:,1:8]
            assert np.all((p>=0)&(p<=1)) and abs(p.sum(1)-1).max()<1e-5
            assert np.array_equal(p.argmax(1),x[:,8]) and abs(p.max(1)-x[:,9]).max()<1e-7
            acc=float(np.mean(x[:,8]==y))
            f1=float(f1_score(y,x[:,8],average='macro'))
            assert abs(f1-r['macro_f1'])<1e-12 and abs(acc-r['acc'])<1e-12
        ref=refs[model]['seeds'][key[-1]]
        da,df=acc-ref['acc'],f1-ref['macro_f1']
        row.update(contract=c,acc_delta=da,macro_f1_delta=df,reference_pass=max(abs(da),abs(df))<=.015)
    for model in ['mlp','cnn','vit']:
        ids=[set(read(root/'runs'/(model+'_'+tag)/'train_indices.json')) for tag in ('n10','n25','n50','s0')]
        assert ids[0]<ids[1]<ids[2]<ids[3]==set(range(7007))
    summary=dict(verified_runs=len(results),csv_files=18,passed_budget=sum(v['budget_pass'] for v in results.values()),
                 passed_reference=sum(v.get('reference_pass',False) for v in results.values()),runs=results)
    save_json(root/'figures/verification.json',summary)
    return summary


if __name__=='__main__':
    import sys
    print(audit(Path(sys.argv[1]) if len(sys.argv)>1 else ROOT)['passed_reference'])
