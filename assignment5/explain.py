"""手写 Grad-CAM 与 attention rollout，保留原始网格和选择索引。"""
import argparse
import json
from pathlib import Path
import numpy as np
import torch
from torch.nn import functional as F
from data import CLASSES, DEFAULT_DATA, Derma, load_arrays
from infer import collect_logits, load_checkpoint
from utils import pyplot, save_json, select_device


def grad_cam(model, x, target=None):
    model.eval()
    captured = {}
    def forward_hook(module, args, output):
        captured['activation'] = output
        output.register_hook(lambda gradient: captured.update(gradient=gradient))
    # stage3 输出为最终 ReLU 后的 7×7 特征，与全局平均池化直接相接。
    handle = model.stage3.register_forward_hook(forward_hook)
    try:
        model.zero_grad(set_to_none=True)
        logits = model(x)
        target = int(logits.argmax(1)[0]) if target is None else int(target)
        logits[:, target].sum().backward()
        alpha = captured['gradient'].mean(dim=(2, 3), keepdim=True)
        raw = (alpha * captured['activation']).sum(1)
        cam = raw.relu()
        # GAP + 线性头使未整流 CAM 的空间和等于 logit 减分类头偏置。
        conservation = float((raw.sum() - (logits[0, target] - model.head.bias[target])).abs().detach())
        return cam[0].detach().cpu(), logits.detach(), {
            'relu_max_error': float((cam - torch.maximum(raw, torch.zeros_like(raw))).abs().max().detach()),
            'gap_logit_conservation_error': conservation,
            'raw_min': float(raw.min().detach()), 'raw_max': float(raw.max().detach())}
    finally:
        handle.remove()


def attention_rollout(attentions):
    if not attentions:
        raise ValueError('注意力层列表为空')
    first = attentions[0]
    n, tokens = first.shape[0], first.shape[-1]
    eye = torch.eye(tokens, device=first.device, dtype=first.dtype).expand(n, -1, -1)
    joint = eye
    for attention in attentions:
        averaged = attention.mean(1) if attention.ndim == 4 else attention
        joint = ((averaged + eye) / 2) @ joint
    return joint


def display_map(grid):
    heat = F.interpolate(grid[None, None].float(), (28, 28), mode='bilinear', align_corners=False)[0, 0].numpy()
    span = heat.max()-heat.min()
    return (heat-heat.min())/span if span > 1e-12 else np.zeros_like(heat)


def select_cases(probs, y):
    conf = probs.max(1)
    correct = probs.argmax(1) == y
    right = np.flatnonzero(correct)
    wrong = np.flatnonzero(~correct)
    if len(right) < 4 or len(wrong) < 2:
        raise ValueError('不足以构造互不重复的三种情形各两张图')
    high = sorted(right, key=lambda i: (-conf[i], i))[:2]
    low = sorted([i for i in right if i not in high], key=lambda i: (conf[i], i))[:2]
    error = sorted(wrong, key=lambda i: (-conf[i], i))[:2]
    return [(int(i), group) for group, ids in [('correct_high', high), ('correct_low', low), ('wrong', error)] for i in ids]


def explain_checkpoint(ckpt, data, out, device='auto', workers=4, indices=None):
    out = Path(out); out.mkdir(parents=True, exist_ok=True)
    device = select_device(device)
    model, ck = load_checkpoint(ckpt, device)
    if ck['model'] == 'mlp':
        raise ValueError('MLP 不参与空间归因')
    arrays = load_arrays(data)
    ds = Derma(arrays['test_x'], arrays['test_y'], mean=ck['mean'], std=ck['std'])
    probs = collect_logits(model, ds, device, workers=workers).softmax(1).numpy()
    cases = select_cases(probs, arrays['test_y']) if indices is None else [(int(i), 'paired') for i in indices]
    plt = pyplot()
    records = []
    for index, group in cases:
        x = ds[index][0][None].to(device)
        if ck['model'] == 'cnn':
            grid, logits, checks = grad_cam(model, x)
        else:
            with torch.no_grad():
                logits, attention = model(x, return_attention=True)
                grid = attention_rollout(attention)[0, 0, 1:].reshape(7, 7).cpu()
            checks = {'attention_forward_max_delta': float((logits.softmax(1).cpu()-torch.from_numpy(probs[index:index+1])).abs().max())}
        heat = display_map(grid)
        stem = f'{group}_{index:04d}'
        np.save(out / (stem + '_7x7.npy'), grid.numpy())
        fig, axes = plt.subplots(1, 3, figsize=(9, 3))
        image = arrays['test_x'][index]
        axes[0].imshow(image); axes[0].set_title('Original')
        hm = axes[1].imshow(heat, cmap='jet', vmin=0, vmax=1)
        axes[1].set_title('Attribution'); fig.colorbar(hm, ax=axes[1], fraction=.046)
        axes[2].imshow(image); axes[2].imshow(heat, cmap='jet', alpha=.4, vmin=0, vmax=1)
        axes[2].set_title('Overlay (0.4)')
        for ax in axes:
            ax.axis('off')
        pred = int(probs[index].argmax()); truth = int(arrays['test_y'][index])
        fig.suptitle(f'{ck["model"]} #{index} {group}: true={CLASSES[truth]} pred={CLASSES[pred]} p={probs[index,pred]:.3f}', fontsize=9)
        fig.tight_layout(); fig.savefig(out / (stem+'.png'), dpi=150); plt.close(fig)
        records.append({'index': index, 'group': group, 'truth': truth, 'pred': pred,
                        'confidence': float(probs[index,pred]), 'figure': stem+'.png',
                        'grid': stem+'_7x7.npy', 'checks': checks})
    if ck['model'] == 'cnn':
        grid, _, checks = grad_cam(model, torch.zeros((1,3,28,28), device=device))
        np.save(out/'zero_input_7x7.npy', grid.numpy())
        checks.update(range=float(grid.max()-grid.min()), std=float(grid.std()),
                      note='零张量是归一化空间的零；边界与 BatchNorm 可能产生结构，须结合 hook 证据判断。')
        save_json(out/'zero_input_checks.json', checks)
    save_json(out/'cases.json', {'normalization': '逐图上采样后 min-max；常数图置零',
                               'target': '预测类别 logit（Grad-CAM）；CLS 信息流（rollout）', 'cases': records})
    return records


def paired_grids(cnn_dir, vit_dir, output):
    cnn_dir, vit_dir = Path(cnn_dir), Path(vit_dir)
    c = json.loads((cnn_dir/'cases.json').read_text(encoding='utf-8'))['cases']
    v = {r['index']: r for r in json.loads((vit_dir/'cases.json').read_text(encoding='utf-8'))['cases']}
    plt = pyplot()
    fig, axes = plt.subplots(len(c), 2, figsize=(5, 2*len(c)), squeeze=False)
    for row, record in enumerate(c):
        index = record['index']
        for col, (folder, case) in enumerate([(cnn_dir, record), (vit_dir, v[index])]):
            grid = np.load(folder/case['grid'])
            span = np.ptp(grid)
            grid = (grid-grid.min())/span if span > 1e-12 else np.zeros_like(grid)
            axes[row,col].imshow(grid, cmap='jet', vmin=0, vmax=1)
            axes[row,col].set_title(f'{"CNN" if col == 0 else "ViT"} #{index}')
            axes[row,col].axis('off')
    fig.tight_layout(); fig.savefig(output, dpi=150); plt.close(fig)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--ckpt', type=Path, required=True)
    p.add_argument('--data', type=Path, default=DEFAULT_DATA)
    p.add_argument('--out', type=Path, required=True)
    p.add_argument('--device', default='auto')
    p.add_argument('--workers', type=int, default=4)
    a = p.parse_args(); torch.set_num_threads(8)
    explain_checkpoint(a.ckpt, a.data, a.out, a.device, a.workers)


if __name__ == '__main__':
    main()
