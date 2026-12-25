"""事先固定 8 线程对照，保持正式 4 线程结果独立，不据此挑选测试分数。"""
from pathlib import Path
import csv
import json
import sys
from ablations import CNN_CONFIG
from train import run_training
from utils import save_json
from data import ROOT


def read(p):
    return json.loads(p.read_text(encoding='utf8'))


def study(root):
    rows = {}
    for model in ('mlp','vit','cnn'):
        for seed in range(3):
            key=f'{model}_s{seed}'
            folder=root/'runs'/key
            other=root/'runs/threads8'/key
            a=read(folder/'result.json')
            b=run_training(model,seed,other,threads=8,model_config=CNN_CONFIG if model=='cnn' else {})
            old=read(folder/'manifest.json')
            new=read(other/'manifest.json')
            for meta,n in ((old,4),(new,8)):
                assert meta['config'].pop('threads')==n
                assert meta['environment'].pop('torch_threads')==n
            assert old==new
            def history(f):
                with (f/'log.csv').open(encoding='utf8') as source:
                    return list(csv.DictReader(source))
            h1,h2=history(folder),history(other)
            assert len(h1)==len(h2)==40
            def first(field):
                return next((i for i,(x,y) in enumerate(zip(h1,h2),1) if x[field]!=y[field]),None)
            rows[key] = dict(first_loss_change=first('train_loss'),first_val_f1_change=first('val_macro_f1'),
                best_epochs=[a['best_epoch'],b['best_epoch']],acc=[a['acc'],b['acc']],
                macro_f1=[a['macro_f1'],b['macro_f1']],delta=b['macro_f1']-a['macro_f1'],
                val4=[float(x['val_macro_f1']) for x in h1], val8=[float(x['val_macro_f1']) for x in h2])
            save_json(root/'figures/thread_study.json',rows)


if __name__=='__main__':
    study(Path(sys.argv[1]) if len(sys.argv)>1 else ROOT)
