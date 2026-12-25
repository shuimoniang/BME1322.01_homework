"""跨轮比较常驻与课程四进程加载器。固定网络不更新，仅检查样本与增强。"""
import hashlib
import sys
from pathlib import Path
import torch
from data import DEFAULT_DATA, ROOT, load_arrays, make_loaders
from utils import set_seed, save_json
from models import build_model
sys.path.insert(0, str(DEFAULT_DATA.parent))
import baselines


def digest_batches(loader):
    h = hashlib.sha256()
    for x, y in loader:
        h.update(x.numpy().tobytes())
        h.update(y.numpy().tobytes())
    return dict(batches=len(loader),sha256=h.hexdigest())


def stream(arrays, official):
    set_seed(2)
    if official:
        loaders = []
        for i, key in enumerate(('train', 'val', 'test')):
            ds = baselines.Derma(arrays[key+'_x'], arrays[key+'_y'], i==0)
            loaders.append(torch.utils.data.DataLoader(
                ds, 128 if i==0 else 256, shuffle=i==0, drop_last=i==0, num_workers=4))
        baselines.SmallMLP()
    else:
        loaders, _ = make_loaders(arrays)
        build_model('mlp')
    train, val, test = loaders
    rows = []
    for epoch in range(3):
        rows.append(dict(epoch=epoch+1, train=digest_batches(train), val=digest_batches(val),
                         rng=hashlib.sha256(torch.get_rng_state().numpy().tobytes()).hexdigest()))
    return dict(epochs=rows, test=digest_batches(test))


if __name__ == '__main__':
    torch.set_num_threads(4)
    arrays = load_arrays()
    a = stream(arrays, True)
    b = stream(arrays, False)
    output = Path(sys.argv[1]) if len(sys.argv)>1 else ROOT
    save_json(output/'figures/loader_check.json', dict(reference=a, optimized=b, identical=a==b))
    if a != b:
        raise RuntimeError('增强序列不一致')
    print('三轮数据逐字节相同')
