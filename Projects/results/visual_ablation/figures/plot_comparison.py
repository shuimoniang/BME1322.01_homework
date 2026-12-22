from pathlib import Path
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch
import numpy as np
import pandas as pd

project=Path(__file__).resolve().parents[3]
import runpy
globals().update({k:v for k,v in runpy.run_path(str(Path(__file__).with_name('paper_style.py'))).items() if k.isupper()})
BAR_WIDTH = .389
BAR_XLIM = (-.55, 2.55)

def comparison_axes():
 fig, axes = plt.subplots(1, 2, figsize=(14, 4.65))
 fig.subplots_adjust(left=.065, right=.985, top=.795, bottom=.13, wspace=.20)
 return fig, axes

def axis_break(ax):
 # Parallel diagonal strokes, with a white gap over the truncated spine.
 dx = .09 / (ax.get_position().width * ax.figure.get_figwidth())
 for y in (.035,.061):
  for ink,width in [('white',4.0),(INK,1.5)]:
   ax.plot([-dx,dx],[y-.009,y+.009],transform=ax.transAxes,
           color=ink,lw=width,clip_on=False,zorder=8,solid_capstyle='butt')

# Compare all 651 cases, including the last model judgment before referral. Literature: Daneshjou et al. (2022), Fig. 1A, doi:10.1126/sciadv.abq6147.
scores = pd.read_csv(project/'results/workflow_comparison.csv')
use = np.where(scores.model.eq('SkinGuard'), 'all_provisional', 'all')
local = scores.loc[scores.cohort.eq(use)].set_index('model',verify_integrity=True).loc[
    ['M3a', 'ResNet50', 'ViT-B/16', 'SkinGuard']]
assert local.n.nunique() == 1
n = int(local.n.iloc[0])
assert (local.correct + local.fn + local.fp == local.n).all()
from matplotlib.patches import Patch

references = pd.Series({'ModelDerm': .65, 'HAM10000': .67})
categories = [('文献模型', '#9aa5b1'), ('自训随机森林', '#7c9ab0'),
              ('视觉工具', BLUE), ('SkinGuard', GREEN)]
names = {'M3a':'自训随机森林', 'SkinGuard':'SkinGuard 末次判断'}
for metric, values, title, filename in [
 ('auc', pd.concat([references, local.auc]), 'AUROC（含交接前模型判断）', 'fig2_baseline_comparison.png'),
 ('acc', 100*local.correct/local.n, '全队列模型准确率', 'fig3_workflow_accuracy.png')]:
 is_auc = metric == 'auc'
 fig, ax = plt.subplots(figsize=(14,4.5))
 fig.subplots_adjust(left=.065, right=.985, top=.793, bottom=.13)
 ticks = np.arange(.55,.801,.05) if is_auc else np.arange(60,86,5)
 lo, hi = ticks[[0,-1]]
 x = np.array([.51,1.44,2.65,3.6,4.55,5.5]) if is_auc else np.arange(4)*1.5+.75
 groups = ([0,0] if is_auc else []) + [1,2,2,3]
 ax.set(xlim=(0,6),ylim=(lo,hi))
 ax.set_axisbelow(True)
 ax.grid(axis='y',lw=.7,color='#7891a2',alpha=.22)
 axis_break(ax)
 # Match the physical bar width of the two FairCal axes (wspace=.20).
 width = BAR_WIDTH*6 / (2.2*(BAR_XLIM[1]-BAR_XLIM[0]))
 ax.bar(x,values.values-lo,bottom=lo,width=width,color=[categories[i][1] for i in groups])
 ax.set_xticks(x,[names.get(k,k) for k in values.index],fontsize=BODY)
 ax.set_yticks(ticks,[f'{v:.2f}' if is_auc else f'{v:.0f}%' for v in ticks])
 ax.tick_params(axis='x',length=0,pad=8)
 ax.tick_params(axis='y',length=3,labelsize=LABEL)
 ax.spines[['bottom','left']].set_color('#889aaa')
 ax.set_title(title,loc='left',weight='bold',fontsize=TITLE,pad=18)
 for xx,(name,v) in zip(x,values.items()):
  label=(f'{v:.2f}' if name in references.index else f'{v:.4f}') if is_auc else f'{v:.2f}%'
  ax.annotate(label,(xx,v),xytext=(0,5),textcoords='offset points',ha='center',va='bottom',
              fontsize=BODY,weight='bold',color=GREEN if name=='SkinGuard' else INK)
  if not is_auc:
   ax.annotate(f'{local.loc[name,"correct"]}/{n}',(xx,v),xytext=(0,-8),textcoords='offset points',
               ha='center',va='top',fontsize=LABEL,weight='bold',color='white')
 ax.get_xticklabels()[-1].set_color(GREEN)
 ax.get_xticklabels()[-1].set_weight('bold')
 if is_auc:
  ax.axvline(2.04,lw=1,ls='--',color=BLUE)
  for xx,label in [(1.0,'文献 · 原始 DDI 656 例'),(4.06,f'本地 · 全队列 {n} 例')]:
   ax.text(xx,.779,label,fontsize=BODY,ha='center',va='center',weight='bold')
 handles=[Patch(color=color,label=name) for i,(name,color) in enumerate(categories) if i in groups]
 ax.legend(handles=handles,loc='lower right',bbox_to_anchor=(1,1.035),ncol=len(handles),
           frameon=False,fontsize=BODY,handlelength=1.5,columnspacing=1.5)
 fig.savefig(project/'figures'/filename,dpi=300,facecolor='white')
 plt.close(fig)
