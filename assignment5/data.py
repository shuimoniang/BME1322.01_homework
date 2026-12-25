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
        if isinstance(i, tuple):
            seed, i = i
            if getattr(self, '_epoch_seed', None) != seed:
                self._epoch_seed = seed
                torch.manual_seed(seed + torch.utils.data.get_worker_info().id)
        x = self.tf(Image.fromarray(self.images[i]))
        return self.normalize(apply_mask(x, self.mask)), int(self.labels[i])


class EpochBatches(torch.utils.data.BatchSampler):
    """首轮由加载器播种，后续轮在洗牌前补回参考加载器的基种子抽样。"""
    def __iter__(self):
        seed = self.seed
        for indices in super().__iter__():
            yield indices if seed is None else [(seed, i) for i in indices]


class SplitDataset(Dataset):
    """固定三个划分，按批次携带的划分编号路由，增强仅存在于训练集。"""
    def __init__(self, datasets):
        self.datasets = datasets

    def __getitem__(self, item):
        split, index = item
        return self.datasets[split][index]

    def __len__(self):
        return sum(map(len, self.datasets))


class SplitBatches:
    """三种批次只共享进程，采样器、顺序、尾批规则与课程脚本一致。"""
    def __init__(self, datasets):
        self.split = 0
        self.samplers = [EpochBatches(torch.utils.data.RandomSampler(datasets[0]), 128, True)]
        for ds in datasets[1:]:
            self.samplers.append(torch.utils.data.BatchSampler(
                torch.utils.data.SequentialSampler(ds), 256, False))

    def __iter__(self):
        split = self.split
        for batch in self.samplers[split]:
            yield [(split, i) for i in batch]

    def __len__(self):
        return len(self.samplers[self.split])


class SplitView:
    """顺序调用的加载器视图。每次迭代对应参考脚本一次 DataLoader 基种子抽样。"""
    def __init__(self, pool, split):
        self.pool, self.split = pool, split
        self.num_workers = pool.num_workers
        self.dataset = pool.dataset.datasets[split]

    def __len__(self):
        return len(self.pool.batch_sampler.samplers[self.split])

    def __iter__(self):
        batches = self.pool.batch_sampler
        batches.split = self.split
        # 创建迭代器时由 PyTorch 自动抽一次，此后复用进程时显式补抽。
        seed = None if self.pool._iterator is None else torch.empty((), dtype=torch.int64).random_().item()
        batches.samplers[0].seed = seed
        return iter(self.pool)


def make_loaders(arrays, workers=4, fraction=1., mask='full'):
    # 全量时保留参考训练集顺序，不额外消耗 PyTorch 随机数。
    ids = np.arange(len(arrays['train_y'])) if fraction == 1 else nested_indices(arrays['train_y'], fraction)
    datasets = [Derma(arrays['train_x'][ids], arrays['train_y'][ids], True, mask)]
    datasets += [Derma(arrays[s + '_x'], arrays[s + '_y'], mask=mask) for s in ('val', 'test')]
    if workers:
        pool = DataLoader(SplitDataset(datasets), batch_sampler=SplitBatches(datasets),
                          num_workers=workers, persistent_workers=True, pin_memory=torch.cuda.is_available())
        return [SplitView(pool, i) for i in range(3)], ids
    return [DataLoader(ds, batch_size=128 if i == 0 else 256, shuffle=i == 0, drop_last=i == 0)
            for i, ds in enumerate(datasets)], ids
