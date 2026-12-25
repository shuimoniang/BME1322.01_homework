"""统一训练协议。每个已完成运行均绑定数据、源码、环境与配置。"""
import argparse
import copy
import csv
import json
import math
import sys
from functools import wraps
import time
from pathlib import Path
import psutil
import torch
from torch.nn import functional as F
from data import DEFAULT_DATA, CLASSES, MEAN, STD, load_arrays, make_loaders
from models import build_model
from utils import identity, metrics, save_json, select_device, set_seed


@torch.no_grad()
def predict(model, loader, device, logits=False):
    model.eval()
    outputs, labels = [], []
    for x, y in loader:
        out = model(x.to(device)).float()
        outputs.append((out if logits else F.softmax(out, 1)).cpu())
        labels.append(y)
    return torch.cat(outputs).numpy(), torch.cat(labels).numpy()


def lr_factor(step, total, warm):
    if step < warm:
        return (step + 1) / max(warm, 1)
    return .5 * (1 + math.cos(math.pi * ((step - warm) / max(total - warm, 1))))


def performance_cpus():
    """Windows 混合架构上，每个高性能物理核选一个当前允许使用的逻辑核。"""
    if sys.platform != 'win32':
        return []
    import ctypes
    import struct
    query = ctypes.windll.kernel32.GetLogicalProcessorInformationEx
    size = ctypes.c_ulong()
    query(0, None, ctypes.byref(size))
    if not size.value or struct.calcsize('P') != 8:
        return []
    buf = ctypes.create_string_buffer(size.value)
    if not query(0, buf, ctypes.byref(size)):
        return []
    cores = []
    pos = 0
    while pos < size.value:
        length = struct.unpack_from('I', buf, pos+4)[0]
        if length < 48 or pos+length > size.value or struct.unpack_from('H',buf,pos+40)[0] != 0:
            return []
        efficiency = buf.raw[pos+9]
        mask = struct.unpack_from('Q', buf, pos+32)[0]
        cores.append((efficiency, mask))
        pos += length
    if len({e for e,_ in cores}) < 2:
        return []
    best = max(e for e,_ in cores)
    allowed = psutil.Process().cpu_affinity()
    selected = []
    for level, mask in cores:
        candidates = [i for i in allowed if mask & (1 << i)]
        if level == best and candidates:
            selected.append(min(candidates))
    return selected


def pin_training(fn):
    """只临时限制本次训练进程，原有亲和性在退出时恢复。"""
    @wraps(fn)
    def run(*args, **kwargs):
        cores = performance_cpus()
        if len(cores) < 4 or torch.cuda.is_available():
            return fn(*args, **kwargs)
        proc = psutil.Process()
        original = proc.cpu_affinity()
        try:
            proc.cpu_affinity(cores)
            return fn(*args, **kwargs)
        finally:
            proc.cpu_affinity(original)
    return run


@pin_training
def run_training(model_name, seed, out, data=DEFAULT_DATA, epochs=40, workers=4,
                 device='auto', fraction=1., mask='full', model_config=None, threads=4,
                 smoke=False):
    out = Path(out)
    model_config = model_config or {}
    torch.set_num_threads(threads)
    dev = select_device(device)
    config = dict(model=model_name, seed=seed, epochs=epochs, workers=workers,
                  device=str(dev), fraction=fraction, mask=mask, model_config=model_config,
                  threads=threads, cpu_affinity=psutil.Process().cpu_affinity() if sys.platform=='win32' else None,
                  smoke=smoke, lr=.001, wd=.05, batch=128, smoothing=.1)
    stamp = identity(config, data)
    manifest = out / 'manifest.json'
    if manifest.exists():
        if json.loads(manifest.read_text(encoding='utf-8')) != stamp:
            raise RuntimeError(f'{out}: 配置、源码、环境或数据已变化，请使用新的输出目录')
        if (out / 'result.json').exists() and (out / 'best.pt').exists():
            return json.loads((out / 'result.json').read_text(encoding='utf-8'))
    save_json(manifest, stamp)
    set_seed(seed)
    arrays = load_arrays(data)
    loaders, ids = make_loaders(arrays, workers, fraction, mask)
    save_json(out / 'train_indices.json', ids.tolist())
    # 与课程参考相同：先构建 loaders，再构建模型，再开始迭代。
    model = build_model(model_name, model_config).to(dev)
    tr, va, te = loaders
    if not len(tr):
        raise ValueError('训练子集不足一个完整批次')
    opt = torch.optim.AdamW(model.parameters(), lr=.001, weight_decay=.05)
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: lr_factor(s, len(tr)*epochs, len(tr)*3))
    scaler = torch.amp.GradScaler('cuda', enabled=dev.type == 'cuda')
    best, best_epoch, best_state = -1., 0, None
    epoch_seconds = []
    start = time.perf_counter()
    process = psutil.Process()
    peak_memory = 0
    if dev.type == 'cuda':
        torch.cuda.reset_peak_memory_stats(dev)
    with (out / 'log.csv').open('w', newline='', encoding='utf-8') as f:
        writer = csv.writer(f)
        writer.writerow(['epoch', 'train_loss', 'val_acc', 'val_macro_f1', 'lr', 'seconds'])
        for epoch in range(epochs):
            t0 = time.perf_counter()
            model.train()
            loss_sum, n = 0., 0
            for batch, (x, y) in enumerate(tr):
                x, y = x.to(dev, non_blocking=True), y.to(dev, non_blocking=True)
                opt.zero_grad(set_to_none=True)
                with torch.amp.autocast('cuda', enabled=dev.type == 'cuda'):
                    loss = F.cross_entropy(model(x), y, label_smoothing=.1)
                scaler.scale(loss).backward()
                scaler.step(opt)
                scaler.update()
                sched.step()
                loss_sum += loss.item() * len(y)
                n += len(y)
                memory = process.memory_info().rss
                for child in (process.children() if batch % 12 == 0 else []):
                    try:
                        memory += child.memory_info().rss
                    except psutil.Error:
                        pass
                peak_memory = max(peak_memory, memory)
                if smoke and batch >= 1:
                    break
            probs, labels = predict(model, va, dev)
            val = metrics(probs, labels)
            if val['macro_f1'] > best:
                best, best_epoch = val['macro_f1'], epoch + 1
                best_state = copy.deepcopy(model.state_dict())
                checkpoint = dict(state_dict=best_state, model=model_name, model_config=model_config,
                                  classes=CLASSES, mean=list(MEAN), std=list(STD), seed=seed,
                                  best_epoch=best_epoch, best_val_macro_f1=best, mask=mask, manifest=stamp)
                torch.save(checkpoint, out / 'best.pt.tmp')
                (out / 'best.pt.tmp').replace(out / 'best.pt')
            elapsed = time.perf_counter() - t0
            epoch_seconds.append(elapsed)
            writer.writerow([epoch+1, loss_sum/n, val['acc'], val['macro_f1'], opt.param_groups[0]['lr'], elapsed])
            f.flush()
            print(f'{out.name}: {epoch+1}/{epochs} val_f1={val["macro_f1"]:.4f} {elapsed:.1f}s', flush=True)
    model.load_state_dict(best_state)
    probs, labels = predict(model, te, dev)
    result = dict(metrics(probs, labels), model=model_name, seed=seed,
                  params=sum(p.numel() for p in model.parameters()), best_epoch=best_epoch,
                  best_val_macro_f1=best, seconds=time.perf_counter()-start,
                  mean_epoch_seconds=sum(epoch_seconds)/len(epoch_seconds),
                  peak_memory_bytes_sampled=peak_memory,
                  peak_cuda_bytes=torch.cuda.max_memory_allocated(dev) if dev.type == 'cuda' else None,
                  config=config)
    save_json(out / 'result.json', result)
    return result


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--model', choices=['mlp', 'cnn', 'vit'], required=True)
    p.add_argument('--seed', type=int, default=0)
    p.add_argument('--data', type=Path, default=DEFAULT_DATA)
    p.add_argument('--out', type=Path, required=True)
    p.add_argument('--epochs', type=int, default=40)
    p.add_argument('--workers', type=int, default=4)
    p.add_argument('--device', default='auto')
    p.add_argument('--threads', type=int, default=4)
    a = p.parse_args()
    run_training(a.model, a.seed, a.out, a.data, a.epochs, a.workers, a.device, threads=a.threads)


if __name__ == '__main__':
    main()
