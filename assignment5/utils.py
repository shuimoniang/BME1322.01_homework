"""共享指标、实验身份与绘图设置。"""
import hashlib
import importlib.metadata
import json
import os
import platform
import random
from pathlib import Path
import numpy as np
import torch
from sklearn.metrics import confusion_matrix, f1_score, roc_auc_score
from data import ROOT


def save_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_suffix(path.suffix + '.tmp')
    temp.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False), encoding='utf-8')
    temp.replace(path)


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def environment():
    return {'python': platform.python_version(), 'platform': platform.platform(),
            'logical_cpus': os.cpu_count(), 'torch_threads': torch.get_num_threads(),
            'packages': {p: importlib.metadata.version(p) for p in
                         ['torch', 'torchvision', 'numpy', 'scikit-learn', 'Pillow', 'matplotlib', 'psutil']}}


def identity(config, data):
    return {'config': config, 'data_sha256': digest(data), 'environment': environment(),
            'sources': {p: digest(ROOT / p) for p in ['data.py', 'models.py', 'train.py', 'utils.py']}}


def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def select_device(name='auto'):
    return torch.device('cuda' if torch.cuda.is_available() else 'cpu') if name == 'auto' else torch.device(name)


def calibration_bins(probs, y):
    conf, pred = probs.max(1), probs.argmax(1)
    rows = []
    for lo, hi in zip(np.linspace(0, 1, 16)[:-1], np.linspace(0, 1, 16)[1:]):
        mask = (conf > lo) & (conf <= hi)
        n = int(mask.sum())
        rows.append({'low': float(lo), 'high': float(hi), 'count': n,
                     'confidence': float(conf[mask].mean()) if n else 0.,
                     'accuracy': float((pred[mask] == y[mask]).mean()) if n else 0.})
    return rows


def metrics(probs, y):
    probs, y = np.asarray(probs), np.asarray(y)
    if probs.shape != (len(y), 7) or not np.isfinite(probs).all() or (probs < 0).any():
        raise ValueError('概率形状、范围或有限性错误')
    if not np.allclose(probs.sum(1), 1, atol=1e-5, rtol=0):
        raise ValueError('概率行和错误')
    pred = probs.argmax(1)
    cm = confusion_matrix(y, pred, labels=range(7))
    recall = np.divide(cm.diagonal(), cm.sum(1), out=np.zeros(7), where=cm.sum(1) != 0)
    bins = calibration_bins(probs, y)
    binary, positive = y == 4, probs[:, 4] >= .5
    # 不完整测试子集不伪造 AUC，冒烟实验允许返回 null。
    auc = float(roc_auc_score(y, probs, multi_class='ovr', average='macro')) if len(np.unique(y)) == 7 else None
    return {'acc': float((pred == y).mean()), 'bacc': float(recall.mean()),
            'macro_f1': float(f1_score(y, pred, labels=range(7), average='macro', zero_division=0)),
            'per_class_recall': recall.tolist(), 'confusion': cm.tolist(), 'auc_ovr': auc,
            'auc_mel': float(roc_auc_score(binary, probs[:, 4])) if len(np.unique(binary)) == 2 else None,
            'mel_threshold': .5, 'mel_sensitivity': float(positive[binary].mean()) if binary.any() else None,
            'mel_specificity': float((~positive[~binary]).mean()) if (~binary).any() else None,
            'ece': sum(b['count'] / len(y) * abs(b['accuracy'] - b['confidence']) for b in bins)}


def risk_curve(probs, y):
    order = np.argsort(-probs.max(1), kind='stable')
    risk = np.cumsum(probs.argmax(1)[order] != y[order]) / np.arange(1, len(y) + 1)
    coverage = np.arange(1, len(y) + 1) / len(y)
    good = coverage[risk <= .1]
    return {'coverage': coverage.tolist(), 'risk': risk.tolist(),
            'max_coverage_risk_10': float(good.max()) if len(good) else 0.,
            'risk_at_80': float(risk[int(np.ceil(.8 * len(y))) - 1])}


def pyplot():
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    plt.rcParams['font.sans-serif'] = ['Microsoft YaHei', 'DejaVu Sans']
    plt.rcParams['axes.unicode_minus'] = False
    return plt
