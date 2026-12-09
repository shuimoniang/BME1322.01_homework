"""课程固定划分；增强顺序与参考实现一致。"""
from pathlib import Path
import numpy as np
import torch
from PIL import Image
from torch.utils.data import Dataset, DataLoader
from torchvision import transforms

ROOT = Path(__file__).resolve().parent
CLASSES = ['akiec', 'bcc', 'bkl', 'df', 'mel', 'nv', 'vasc']
MEAN = (0.7631, 0.5381, 0.5614)
STD = (0.1366, 0.1543, 0.1692)
DEFAULT_DATA = ROOT.parent / 'data/BME1322-Assignment-5-2026F/assignment5-data/dermamnist_28.npz'


def load_arrays(path=DEFAULT_DATA):
    out = {}
    with np.load(path, allow_pickle=False) as z:
        for split, count in [('train', 7007), ('val', 1003), ('test', 2005)]:
            x, y = z[split + '_images'], z[split + '_labels']
            if x.shape != (count, 28, 28, 3) or y.shape != (count, 1):
                raise ValueError(f'{split}: 数据形状不符合课程固定划分')
            if x.dtype != np.uint8 or y.dtype != np.uint8 or not np.isin(y, range(7)).all():
                raise ValueError(f'{split}: 数据类型或标签错误')
            out[split + '_x'], out[split + '_y'] = x, y.ravel().astype(np.int64)
    return out


def nested_indices(labels, fraction, seed=0):
    rng = np.random.default_rng(seed)
    ids = []
    for c in range(7):
        group = rng.permutation(np.flatnonzero(labels == c))
        ids.extend(group[:max(1, int(len(group) * fraction))])
    return np.sort(ids).astype(np.int64)


def apply_mask(x, mode):
    if mode == 'full':
        return x
    mask = torch.zeros((1, 28, 28), dtype=x.dtype)
    mask[:, 4:24, 4:24] = 1
    if mode == 'border':
        mask = 1 - mask
    elif mode != 'center':
        raise ValueError(mode)
    return x * mask


class Derma(Dataset):
    def __init__(self, images, labels, train=False, mask='full', mean=MEAN, std=STD):
        self.images, self.labels, self.mask = images, labels, mask
        ops = []
        if train:
            ops = [transforms.RandomResizedCrop(28, scale=(0.7, 1.0), antialias=True),
                   transforms.RandomHorizontalFlip(), transforms.RandomVerticalFlip(),
                   transforms.ColorJitter(0.1, 0.1, 0.1, 0.02)]
        self.tf = transforms.Compose(ops + [transforms.ToTensor()])
        self.normalize = transforms.Normalize(mean, std)

    def __len__(self):
        return len(self.labels)

    def __getitem__(self, i):
        x = self.tf(Image.fromarray(self.images[i]))
        return self.normalize(apply_mask(x, self.mask)), int(self.labels[i])


def make_loaders(arrays, workers=4, fraction=1., mask='full'):
    # 全量时保留参考训练集顺序，不额外消耗 PyTorch 随机数。
    ids = np.arange(len(arrays['train_y'])) if fraction == 1 else nested_indices(arrays['train_y'], fraction)
    datasets = [Derma(arrays['train_x'][ids], arrays['train_y'][ids], True, mask)]
    datasets += [Derma(arrays[s + '_x'], arrays[s + '_y'], mask=mask) for s in ('val', 'test')]
    loaders = [DataLoader(ds, batch_size=128 if i == 0 else 256, shuffle=i == 0,
                          num_workers=workers, drop_last=i == 0, pin_memory=i == 0)
               for i, ds in enumerate(datasets)]
    return loaders, ids
