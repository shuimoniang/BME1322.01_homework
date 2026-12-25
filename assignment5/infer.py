"""仅凭检查点重建模型；温度仅用验证集拟合。"""
import argparse
import csv
import hashlib
import time
from pathlib import Path
import numpy as np
import torch
from torch.utils.data import DataLoader
from data import CLASSES, DEFAULT_DATA, Derma, load_arrays
from models import build_model
from utils import calibration_bins, metrics, pyplot, risk_curve, save_json, select_device


def load_checkpoint(path, device):
    ck = torch.load(path, map_location=device, weights_only=True)
    if ck['classes'] != CLASSES:
        raise ValueError('检查点类别顺序错误')
    model = build_model(ck['model'], ck['model_config']).to(device)
    model.load_state_dict(ck['state_dict'])
    model.eval()
    return model, ck


@torch.no_grad()
def collect_logits(model, dataset, device, batch_size=256, workers=4):
    loader = DataLoader(dataset, batch_size=batch_size, shuffle=False, num_workers=workers)
    result = []
    for x, _ in loader:
        result.append(model(x.to(device)).float().cpu())
    return torch.cat(result)


def fit_temperature(logits, labels):
    # 确定性的有界黄金分割搜索 log(T)，完全不接触测试标签。
    logits = logits.double()
    labels = torch.as_tensor(labels, dtype=torch.long)
    def objective(log_t):
        return float(torch.nn.functional.cross_entropy(logits / np.exp(log_t), labels))
    lo, hi, phi = -5., 5., (5 ** .5 - 1) / 2
    a, b = hi - phi * (hi-lo), lo + phi * (hi-lo)
    fa, fb = objective(a), objective(b)
    for _ in range(80):
        if fa < fb:
            hi, b, fb = b, a, fa
            a = hi - phi * (hi-lo)
            fa = objective(a)
        else:
            lo, a, fa = a, b, fb
            b = lo + phi * (hi-lo)
            fb = objective(b)
    candidates = [(objective(0), 1.), (objective((lo+hi)/2), float(np.exp((lo+hi)/2)))]
    return min(candidates)[1]


def write_predictions(path, probs):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open('w', encoding='utf-8', newline='') as f:
        w = csv.writer(f, lineterminator='\n')
        w.writerow(['index'] + ['prob_' + c for c in CLASSES] + ['pred', 'confidence'])
        for i, row in enumerate(probs):
            w.writerow([i] + [format(float(v), '.9g') for v in row] +
                       [int(row.argmax()), format(float(row.max()), '.9g')])


strict_risk_curve = risk_curve


def inference(ckpt, data, out, split='test', batch_size=256, workers=4, device='auto', verify=False):
    device, out = select_device(device), Path(out)
    model, ck = load_checkpoint(ckpt, device)
    arrays = load_arrays(data)
    def ds(s):
        return Derma(arrays[s+'_x'], arrays[s+'_y'], mask=ck.get('mask', 'full'), mean=ck['mean'], std=ck['std'])
    if device.type == 'cuda':
        torch.cuda.synchronize(device)
    start = time.perf_counter()
    logits = collect_logits(model, ds(split), device, batch_size, workers)
    if device.type == 'cuda':
        torch.cuda.synchronize(device)
    seconds = time.perf_counter()-start
    probs = logits.softmax(1).numpy()
    write_predictions(out, probs)
    result = metrics(probs, arrays[split+'_y'])
    result.update(device=str(device), images_per_second=len(probs)/seconds, split=split,
                  checkpoint_sha256=hashlib.sha256(Path(ckpt).read_bytes()).hexdigest())
    if verify:
        repeated = collect_logits(model, ds(split), device, batch_size, workers).softmax(1).numpy()
        temp = out.with_suffix('.repeat.csv')
        write_predictions(temp, repeated)
        same = out.read_bytes() == temp.read_bytes()
        temp.unlink()
        different = collect_logits(model, ds(split), device, max(1, batch_size//2+1), workers).softmax(1).numpy()
        delta = float(np.abs(probs-different).max())
        result['contract'] = {'repeat_csv_identical': same, 'batch_max_abs_delta': delta,
                              'row_sum_max_error': float(np.abs(probs.sum(1)-1).max())}
        if not same or delta >= 1e-6:
            save_json(out.with_suffix('.metrics.json'), result)
            raise RuntimeError(f'推理契约未通过: {result["contract"]}')
    val_logits = collect_logits(model, ds('val'), device, batch_size, workers)
    temperature = fit_temperature(val_logits, arrays['val_y'])
    calibrated = (logits / temperature).softmax(1).numpy()
    write_predictions(out.with_name(out.stem + '_calibrated.csv'), calibrated)
    y = arrays[split+'_y']
    result['temperature'] = temperature
    result['calibrated'] = metrics(calibrated, y)
    result['risk_curve'] = strict_risk_curve(probs, y)
    result['calibrated_risk_curve'] = strict_risk_curve(calibrated, y)
    result['reliability'] = calibration_bins(probs, y)
    result['calibrated_reliability'] = calibration_bins(calibrated, y)
    save_json(out.with_suffix('.metrics.json'), result)
    return result


def plot_inference(results, figures):
    plt = pyplot()
    figures = Path(figures)
    figures.mkdir(parents=True, exist_ok=True)
    fig, axes = plt.subplots(1, 3, figsize=(13, 4))
    for ax, name in zip(axes, ['mlp', 'cnn', 'vit']):
        ax.plot([0, 1], [0, 1], 'k--')
        for field, label in [('reliability', 'raw'), ('calibrated_reliability', 'temperature')]:
            b = [b for b in results[name][field] if b['count']]
            ax.plot([x['confidence'] for x in b], [x['accuracy'] for x in b], 'o-', label=label)
        ax.set(title=name, xlabel='Confidence', ylabel='Accuracy', xlim=(0, 1), ylim=(0, 1))
        ax.legend()
    fig.tight_layout(); fig.savefig(figures/'reliability.png', dpi=150); plt.close(fig)
    fig, ax = plt.subplots()
    for name, result in results.items():
        curve = result['risk_curve']
        ax.plot(curve['coverage'], curve['risk'], label=name)
    ax.axhline(.1, color='k', linestyle='--')
    ax.set(xlabel='Coverage', ylabel='Error rate'); ax.legend()
    fig.tight_layout(); fig.savefig(figures/'risk_coverage.png', dpi=150); plt.close(fig)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--ckpt', type=Path, required=True)
    p.add_argument('--data', type=Path, default=DEFAULT_DATA)
    p.add_argument('--split', choices=['train', 'val', 'test'], default='test')
    p.add_argument('--out', type=Path, required=True)
    p.add_argument('--batch-size', type=int, default=256)
    p.add_argument('--workers', type=int, default=0)
    p.add_argument('--device', default='auto')
    p.add_argument('--verify', action='store_true')
    a = p.parse_args()
    torch.set_num_threads(4)
    inference(a.ckpt, a.data, a.out, a.split, a.batch_size, a.workers, a.device, a.verify)


if __name__ == '__main__':
    main()
