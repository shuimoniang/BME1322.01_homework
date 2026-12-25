"""十三次新增训练；全量数据的种子零结果复用主实验。"""
import argparse
from pathlib import Path
from data import DEFAULT_DATA, ROOT
from train import run_training
from utils import save_json


# 主实验和所有消融均与课程 CNN 的三个阶段对齐。
CNN_CONFIG = {'widths': [48, 96, 192]}


def specifications():
    jobs = []
    for name in ['mlp', 'cnn', 'vit']:
        for fraction in [.1, .25, .5]:
            jobs.append((f'{name}_n{int(fraction*100)}', name, {'fraction': fraction}))
    jobs += [('mlp_wide', 'mlp', {'model_config': {'hidden': 512}}),
             ('vit_no_position', 'vit', {'model_config': {'no_position': True}}),
             ('cnn_border', 'cnn', {'mask': 'border'}), ('cnn_center', 'cnn', {'mask': 'center'})]
    for _, model, kwargs in jobs:
        if model == 'cnn':
            kwargs['model_config'] = CNN_CONFIG
    return jobs


def run_ablations(data, output, epochs=40, workers=4, device='auto', threads=4, smoke=False):
    output = Path(output)
    results = {}
    for key, model, kwargs in specifications():
        results[key] = run_training(model, 0, output/'runs'/key, data, epochs, workers, device,
                                    threads=threads, smoke=smoke, **kwargs)
        save_json(output/'figures/ablations.json', results)
    return results


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--data', type=Path, default=DEFAULT_DATA)
    p.add_argument('--output', type=Path, default=ROOT)
    p.add_argument('--workers', type=int, default=4)
    p.add_argument('--device', default='auto')
    a = p.parse_args()
    run_ablations(a.data, a.output, workers=a.workers, device=a.device)
