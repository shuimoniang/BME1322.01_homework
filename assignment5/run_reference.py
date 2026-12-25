"""独立子进程直接运行课程脚本，保留输出、时间和逐轮打印值。"""
import hashlib
import json
import os
from pathlib import Path
import re
import subprocess
import sys

ROOT = Path(__file__).resolve().parent
COURSE = ROOT.parent/'data/BME1322-Assignment-5-2026F/assignment5-data'
DATA = COURSE/'dermamnist_28.npz'
SCRIPT = COURSE/'baselines.py'


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main(out):
    dest = out/'figures/reference'
    dest.mkdir(parents=True, exist_ok=True)
    logs = out/'runs/reference_logs'
    logs.mkdir(parents=True, exist_ok=True)
    env = dict(os.environ, OMP_NUM_THREADS='4', MKL_NUM_THREADS='4', PYTHONUTF8='1')
    stamp = dict(data=digest(DATA), script=digest(SCRIPT), threads=4, python=sys.version)
    for name in ('cnn','vit','mlp'):
        for seed in range(3):
            key = f'{name}_s{seed}'
            package = dest/f'{key}.json'
            if package.exists():
                if json.loads(package.read_text())['identity'] != stamp:
                    raise ValueError('reference environment changed')
                continue
            log, result = logs/f'{key}.log', logs/f'{key}.json'
            print(key, flush=True)
            with log.open('w', encoding='utf8') as f:
                subprocess.run([sys.executable, '-u', str(SCRIPT), '--model', name, '--seed', str(seed),
                                '--data', str(DATA), '--out', str(result)], env=env, check=True,
                               stdout=f, stderr=subprocess.STDOUT, cwd=COURSE)
            matches = re.findall(r'epoch (\d+)\s+loss ([\d.]+)\s+val_macro_f1 ([\d.]+)',log.read_text(encoding='utf8'))
            epochs = [dict(epoch=int(n), loss=float(l), val_macro_f1=float(v)) for n,l,v in matches]
            assert [r['epoch'] for r in epochs] == list(range(1,41))
            scores = json.loads(result.read_text())
            package.write_text(json.dumps(dict(identity=stamp, result=scores, epochs=epochs),indent=2))
            print(key, scores['acc'], scores['macro_f1'], flush=True)


if __name__ == '__main__':
    main(Path(sys.argv[1]).resolve() if len(sys.argv)>1 else ROOT)
