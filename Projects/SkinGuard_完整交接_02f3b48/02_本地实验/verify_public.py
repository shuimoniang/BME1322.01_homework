from pathlib import Path
import shutil,runpy
w=Path('SkinGuard_ablation/github_worktree/project')
local=Path('../BME1322-dmy/project')
p=w/'src/film6/plot_report_figures.py'
s=p.read_text(encoding='utf8')
s='\n'.join(l for l in s.splitlines() if '[(0.43, 0.32)' not in l)
s=s.replace('[(0.69, 0.56), (0.74, 0.56), (0.74, 0.66), (0.79, 0.66)]','[(0.69, 0.36), (0.718, 0.36), (0.718, 0.66), (0.79, 0.66)]').replace('0.593, 0.43, "落入区间"','0.593, 0.43, "初评概率"').replace('[(0.455, 0.14), (0.455, 0.56), (0.48, 0.56)]','[(0.455, 0.14), (0.455, 0.31), (0.48, 0.31)]').replace('0.448, 0.185, "重估概率"','0.448, 0.185, "补查概率"').replace('0.74, 0.335, "三轮未收敛"','0.74, 0.325, "仍在灰区"')
p.write_text(s+'\n',encoding='utf8')
shutil.copyfile(p,local/p.relative_to(w))
runpy.run_path(str(p))['make_fig1']()
shutil.copyfile(w/'figures/fig1_architecture.png',local/'figures/fig1_architecture.png')
from PIL import Image
im=Image.open(w/'figures/fig1_architecture.png');im.thumbnail((820,400));im.save('SkinGuard_ablation/visuals/check_fig1_architecture.png')
a=w/'results/visual_ablation'
for f in [*a.rglob('*'),w/'README.md',w/'report.md',*(w/'figures').glob('*.png')]:
 if not f.is_file():continue
 target=local/f.relative_to(w)
 if target.read_bytes()!=f.read_bytes(): print('mismatch',target)
 if f.suffix in ('.md','.py','.svg'): assert not any(v in f.read_text(encoding='utf-8-sig') for v in ['五图','five_fair','V_five'])
print('checked')

