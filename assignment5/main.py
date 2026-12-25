"""作业五统一入口：全量训练、独立推理或从存档重建报告。"""
import argparse
import subprocess
import sys
import json
from pathlib import Path
import torch
from ablations import run_ablations, CNN_CONFIG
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
    p.add_argument('--threads', type=int, default=4)
    p.add_argument('--smoke', action='store_true', help='隔离目录内运行每模型两批一轮，不属于正式结果')
    p.add_argument('--diagnostics',action='store_true',help='另行执行本机 CPU 原脚本与线程对照')
    a = p.parse_args()
    if a.diagnostics and (a.smoke or a.stage not in ('report','all') or a.threads != 4
                          or a.workers != 4 or a.data.resolve()!=DEFAULT_DATA.resolve()
                          or torch.cuda.is_available()):
        p.error('独立对照使用默认课程数据、CPU、4 线程及四进程，配合 all 或 report')
    out = a.output.resolve()
    if a.smoke:
        out = out/'smoke'
    torch.set_num_threads(a.threads)
    def train_jobs():
        for model in ['mlp','cnn','vit']:
            for seed in range(1 if a.smoke else 3):
                run_training(model, seed, out/'runs'/f'{model}_s{seed}', a.data,
                             1 if a.smoke else 40, a.workers, a.device, threads=a.threads, smoke=a.smoke,
                             model_config=CNN_CONFIG if model == "cnn" else None)
    def infer_jobs():
        curves = {}
        for model in ['mlp','cnn','vit']:
            for seed in range(1 if a.smoke else 3):
                key=f'{model}_s{seed}'; ckpt=out/'runs'/key/'best.pt'
                if not ckpt.exists():
                    raise FileNotFoundError(f'{ckpt} 不存在，请先运行 --stage train 或 all')
                r=inference(ckpt,a.data,out/'preds'/f'{key}.csv',workers=0,device=a.device,verify=True)
                if seed == 0:
                    curves[model]=r
        plot_inference(curves,out/'figures')
    def explain_jobs():
        cases={}
        for model in ['cnn','vit']:
            cases[model]=explain_checkpoint(out/'runs'/f'{model}_s0'/'best.pt', a.data,
                out/'figures'/f'attribution_{model}', a.device, 0)
        explain_checkpoint(out/'runs/vit_s0/best.pt', a.data, out/'figures/attribution_vit_paired',
                           a.device,0,[r['index'] for r in cases['cnn']])
        paired_grids(out/'figures/attribution_cnn',out/'figures/attribution_vit_paired',out/'figures/paired_grids.png')
        ckpt=out/'runs/vit_no_position/best.pt'
        if ckpt.exists():
            explain_checkpoint(ckpt,a.data,out/'figures/attribution_no_position',a.device,0,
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
        from audit import audit
        from zero_control import check
        summary = audit(out, a.data)
        check(out)
        if a.diagnostics:
            for script in ('check_loader.py','sensitivity.py','run_reference.py','thread_study.py'):
                subprocess.run([sys.executable,str(ROOT/script),str(out)],check=True)
        paired = {}
        if (all((out/'figures/reference'/f'{m}_s{s}.json').exists()
                for m in ('mlp','cnn','vit') for s in range(3))
                and a.threads==4 and a.data.resolve()==DEFAULT_DATA.resolve()
                and (out/'figures/loader_check.json').exists() and (out/'figures/sensitivity.json').exists()):
            from evidence import build
            paired = build(out)
        checks=generate(out,a.data.parent/'baseline_scores.json')
        notes_path=out/'attribution_notes.json'
        notes=json.loads(notes_path.read_text(encoding='utf-8')) if notes_path.exists() else {}
        required=[]
        for model in ['cnn','vit']:
            cases=json.loads((out/'figures'/f'attribution_{model}'/'cases.json').read_text(encoding='utf-8'))['cases']
            required.extend(f'{model}_{r["index"]}' for r in cases)
        from reporting import review_matches
        verified = review_matches(out)
        missing=[key for key in required if not verified or not notes.get(key,'').strip()]
        if len(required)!=12 or len(set(required))!=12:
            raise RuntimeError('归因案例数量不符合要求')
        save_json(out/'figures/acceptance.json',{
            'local_reference_matches':paired.get('local_matches'),
            'matching_printed_epochs':paired.get('identical_printed_epochs'),
            'budget_all_pass':summary['passed_budget']==summary['verified_runs']==22,
            'inference_csv_verified':summary['csv_files'],
            'reference_pass_count':summary['passed_reference'],
            'reference_all_pass':all(c['pass'] for c in checks),
            'attribution_review_complete':not missing,'missing_attribution_notes':missing})
        if not all(c['pass'] for c in checks):
            print('注意：存在参考数值超差；详情见 report.md，不能宣称完全复现。',flush=True)


if __name__ == '__main__':
    main()
