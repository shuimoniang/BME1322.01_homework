"""作业五统一入口：全量训练、独立推理或从存档重建报告。"""
import argparse
import json
from pathlib import Path
import torch
from ablations import run_ablations
from data import DEFAULT_DATA, ROOT
from explain import explain_checkpoint, paired_grids
from infer import inference, plot_inference
from reporting import exploration, generate
from train import run_training
from utils import save_json


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--stage', choices=['all','train','infer','explain','ablations','report'], default='all')
    p.add_argument('--data', type=Path, default=DEFAULT_DATA)
    p.add_argument('--output', type=Path, default=ROOT)
    p.add_argument('--device', default='auto')
    p.add_argument('--workers', type=int, default=4)
    p.add_argument('--threads', type=int, default=8)
    p.add_argument('--smoke', action='store_true', help='隔离目录内运行每模型两批一轮，不属于正式结果')
    a = p.parse_args()
    out = a.output.resolve()
    if a.smoke:
        out = out/'smoke'
    torch.set_num_threads(a.threads)
    def train_jobs():
        for model in ['mlp','cnn','vit']:
            for seed in range(1 if a.smoke else 3):
                run_training(model, seed, out/'runs'/f'{model}_s{seed}', a.data,
                             1 if a.smoke else 40, a.workers, a.device, threads=a.threads, smoke=a.smoke)
    def infer_jobs():
        curves = {}
        for model in ['mlp','cnn','vit']:
            for seed in range(1 if a.smoke else 3):
                key=f'{model}_s{seed}'; ckpt=out/'runs'/key/'best.pt'
                if not ckpt.exists():
                    raise FileNotFoundError(f'{ckpt} 不存在，请先运行 --stage train 或 all')
                r=inference(ckpt,a.data,out/'preds'/f'{key}.csv',workers=a.workers,device=a.device,verify=True)
                if seed == 0:
                    curves[model]=r
        plot_inference(curves,out/'figures')
    def explain_jobs():
        cases={}
        for model in ['cnn','vit']:
            cases[model]=explain_checkpoint(out/'runs'/f'{model}_s0'/'best.pt', a.data,
                out/'figures'/f'attribution_{model}', a.device, a.workers)
        explain_checkpoint(out/'runs/vit_s0/best.pt', a.data, out/'figures/attribution_vit_paired',
                           a.device,a.workers,[r['index'] for r in cases['cnn']])
        paired_grids(out/'figures/attribution_cnn',out/'figures/attribution_vit_paired',out/'figures/paired_grids.png')
        ckpt=out/'runs/vit_no_position/best.pt'
        if ckpt.exists():
            explain_checkpoint(ckpt,a.data,out/'figures/attribution_no_position',a.device,a.workers,
                               [r['index'] for r in cases['vit']])
    if a.stage in ['all','train']:
        exploration(a.data,out/'figures'); train_jobs()
    if a.stage in ['all','infer']:
        infer_jobs()
    if a.stage in ['all','ablations'] and not a.smoke:
        run_ablations(a.data,out,workers=a.workers,device=a.device,threads=a.threads)
    if a.stage in ['all','explain']:
        explain_jobs()
    if a.stage in ['all','report'] and not a.smoke:
        checks=generate(out,a.data.parent/'baseline_scores.json')
        notes_path=out/'attribution_notes.json'
        notes=json.loads(notes_path.read_text(encoding='utf-8')) if notes_path.exists() else {}
        required=[]
        for model in ['cnn','vit']:
            cases=json.loads((out/'figures'/f'attribution_{model}'/'cases.json').read_text(encoding='utf-8'))['cases']
            required.extend(f'{model}_{r["index"]}' for r in cases)
        missing=[key for key in required if not notes.get(key,'').strip()]
        save_json(out/'figures/acceptance.json',{
            'reference_all_pass':all(c['pass'] for c in checks),
            'attribution_review_complete':not missing,'missing_attribution_notes':missing})
        if not all(c['pass'] for c in checks):
            print('注意：存在参考数值超差；详情见 report.md，不能宣称完全复现。',flush=True)


if __name__ == '__main__':
    main()
