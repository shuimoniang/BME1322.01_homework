"""查看正式实验进度，不加载模型或改写结果。"""
import argparse
import csv
import json
from pathlib import Path


def status(root):
    names=[f'{m}_s{s}' for m in ['mlp','cnn','vit'] for s in range(3)]
    names += [f'{m}_n{n}' for m in ['mlp','cnn','vit'] for n in [10,25,50]]
    names += ['mlp_wide','vit_no_position','cnn_border','cnn_center']
    complete=0
    for name in names:
        folder=root/'runs'/name
        if (folder/'result.json').exists():
            r=json.loads((folder/'result.json').read_text(encoding='utf-8'))
            print(f'{name:20} 完成  acc={r["acc"]:.4f} F1={r["macro_f1"]:.4f}')
            complete+=1
        elif (folder/'log.csv').exists():
            with (folder/'log.csv').open(encoding='utf-8') as f:
                rows=list(csv.DictReader(f))
            print(f'{name:20} 未完成，已记录 {len(rows)}/40 轮')
        else:
            print(f'{name:20} 等待运行')
    print(f'完成训练：{complete}/22；报告：{"已生成" if (root/"report.md").exists() else "尚未生成"}')
    acceptance=root/'figures/acceptance.json'
    if acceptance.exists():
        print(acceptance.read_text(encoding='utf-8'))


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--output',type=Path,default=Path(__file__).resolve().parent)
    status(p.parse_args().output)
