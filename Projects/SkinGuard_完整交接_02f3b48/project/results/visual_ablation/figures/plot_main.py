from pathlib import Path
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch
import numpy as np
import pandas as pd

project=Path(__file__).resolve().parents[3]
df=pd.read_csv(project/'results/scale_summary.csv').set_index('arm')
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

# Local results share 609 cases. Literature: Daneshjou et al. (2022), Fig. 1A, doi:10.1126/sciadv.abq6147.
scores = pd.read_csv(project/'results/workflow_comparison.csv')
local = scores.loc[scores.cohort == 'auto'].set_index('model').loc[
    ['M3a', 'ResNet50', 'ViT-B/16', 'SkinGuard']]
assert local.n.eq(609).all() and local.loc['SkinGuard','correct'] == df.loc['chosen_5','finished_correct']
assert (local.correct + local.fn + local.fp == local.n).all()
from matplotlib.patches import Patch

references = pd.Series({'ModelDerm': .65, 'HAM10000': .67})
categories = [('文献模型', '#9aa5b1'), ('自训随机森林', '#7c9ab0'),
              ('视觉工具', BLUE), ('SkinGuard', GREEN)]
names = {'M3a':'自训随机森林', 'SkinGuard':'SkinGuard 全流程'}
for metric, values, title, filename in [
 ('auc', pd.concat([references, local.auc]), 'AUROC', 'fig2_baseline_comparison.png'),
 ('acc', 100*local.correct/local.n, '分类准确率', 'fig3_workflow_accuracy.png')]:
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
  label=(f'{v:.2f}' if name in references.index else f'{v:.4f}') if is_auc else f'{v:.1f}%'
  ax.annotate(label,(xx,v),xytext=(0,5),textcoords='offset points',ha='center',va='bottom',
              fontsize=BODY,weight='bold',color=GREEN if name=='SkinGuard' else INK)
  if not is_auc:
   ax.annotate(f'{local.loc[name,"correct"]}/609',(xx,v),xytext=(0,-8),textcoords='offset points',
               ha='center',va='top',fontsize=LABEL,weight='bold',color='white')
 ax.get_xticklabels()[-1].set_color(GREEN)
 ax.get_xticklabels()[-1].set_weight('bold')
 if is_auc:
  ax.axvline(2.04,lw=1,ls='--',color=BLUE)
  for xx,label in [(1.0,'文献 · 原始 DDI 656 例'),(4.06,'本地 · 共同结案 609 例')]:
   ax.text(xx,.779,label,fontsize=BODY,ha='center',va='center',weight='bold')
 handles=[Patch(color=color,label=name) for i,(name,color) in enumerate(categories) if i in groups]
 ax.legend(handles=handles,loc='lower right',bbox_to_anchor=(1,1.035),ncol=len(handles),
           frameon=False,fontsize=BODY,handlelength=1.5,columnspacing=1.5)
 fig.savefig(project/'figures'/filename,dpi=300,facecolor='white')
 plt.close(fig)

fig,ax=plt.subplots(figsize=(14,4.95))
ax.set(xlim=(0,13.8),ylim=(0,4.95))
ax.axis('off')
fig.subplots_adjust(left=.01,right=.99,bottom=.01,top=.99)
def node(x,y,w,title,sub,color=INK,fill='white'):
 if fill=='white':
  fill={GREEN:'#def3eb',AMBER:'#fff0de'}.get(color,'#e8f1f8')
 ax.add_patch(FancyBboxPatch((x-w/2,y-.49),w,.98,boxstyle='round,pad=0,rounding_size=.06',lw=1.2,edgecolor=color,facecolor=fill))
 ax.text(x,y+.17,title,ha='center',va='center',fontsize=TITLE,weight='bold',color=color)
 ax.text(x,y-.19,sub,ha='center',va='center',fontsize=BODY,color=INK)
def edge(*points):
 for a,b in zip(points,points[1:]):
  assert a[0]==b[0] or a[1]==b[1]
 ax.plot(*zip(*points),color=BLUE,lw=1.3,solid_capstyle='butt',solid_joinstyle='miter')
 ax.add_patch(FancyArrowPatch(points[-2],points[-1],arrowstyle='-|>',mutation_scale=14,lw=1.3,color=BLUE,shrinkA=0,shrinkB=0))
r=df.loc['chosen_5']
assert [r.n-r.gray,r.gray,r.exits,r.exit_correct,r.fixed,r.spoiled,r.cap,r.finished_correct,r.finished]==[535,116,74,56,25,10,42,481,609]
green=GREEN
node(1.32,2.7,2.28,'全队列初评','651 例')
node(4.67,4.13,2.7,'直接结案','535 例 · 判对 425 例')
node(4.67,1.73,2.7,'进入灰区','116 例 · 最多补查两次')
node(8.46,2.7,2.94,'补查后退出灰区','74 例 · 判对 56 例')
node(8.46,.76,2.94,'转交医生','42 例 · 仍在灰区',AMBER,'#fffaf6')
node(12.05,4.13,3.08,'自动结案 609 例','判对 481 例（79.0%）',green,'#f0f8f5')
edge((2.46,2.7),(2.9,2.7),(2.9,4.13),(3.32,4.13))
edge((2.9,2.7),(2.9,1.73),(3.32,1.73))
edge((6.02,1.73),(6.5,1.73),(6.5,2.7),(6.99,2.7))
edge((6.5,1.73),(6.5,.76),(6.99,.76))
edge((6.02,4.13),(10.51,4.13))
edge((9.93,2.7),(12.05,2.7),(12.05,3.64))
ax.text(10.58,1.65,'退出灰区的 74 例',fontsize=TITLE,weight='bold',color=INK)
ax.text(10.58,1.16,'初评 41 例判对，补查后 56 例',fontsize=BODY,color=INK)
ax.text(10.58,.70,'纠正 25 例，改错 10 例',fontsize=BODY,color=INK)
ax.text(10.58,.25,'准确率提高 20.3 个百分点',fontsize=BODY,color=green)
fig.savefig(project/'figures/fig3_closed_loop_flow.png',dpi=300,facecolor='white')
plt.close(fig)

# Routing protocol. The separate judge arm uses a rank-based boundary.
fig,ax=plt.subplots(figsize=(14,5.75))
fig.subplots_adjust(left=.01,right=.99,bottom=.01,top=.99)
ax.set(xlim=(0,13.8),ylim=(0,5.65))
ax.axis('off')
def tag(x,y,label,ink=INK):
 ax.text(x,y,label,ha='center',va='center',fontsize=BODY,color=ink,weight='bold')
node(1.45,3.32,2.72,'初评','目标图 + 首批参照')
node(5.04,3.32,2.82,'第一次补查','全图 + 新 DDI 参照')
node(8.74,3.32,2.90,'第二次补查','中央区域 + PAD 参照')
node(12.33,3.32,2.67,'人工交接 · cap','医生复核并签署结论',AMBER)
node(5.04,5.02,3.25,'自动结案','保存判断及历次证据',GREEN)
for start,end,label in [(2.81,3.63,'灰区'),(6.45,7.29,'灰区'),(10.19,10.995,'灰区')]:
 edge((start,3.32),(end,3.32))
 ax.text((start+end)/2,3.62,label,ha='center',va='center',color=AMBER,weight='bold',fontsize=BODY,bbox=dict(boxstyle='round,pad=.19',fc='#fff0de',ec='none'))
edge((1.45,3.81),(1.45,5.02),(3.415,5.02))
edge((5.04,3.81),(5.04,4.53))
edge((8.74,3.81),(8.74,5.02),(6.665,5.02))
for x,y in [(2.42,5.26),(5.78,4.18),(7.69,5.26)]:
 tag(x,y,'灰区外',GREEN)
ax.add_patch(FancyBboxPatch((.1,.12),13.55,2.08,boxstyle='round,pad=0,rounding_size=.07',ec=BLUE,fc='white',lw=1,ls='--'))
tag(2.08,1.93,'独立策略对照 · 不计入主流程',BLUE)
node(2.1,.94,3.46,'补查前评阅','当前分数轨迹和参照证据')
node(7,.94,3.35,'继续补查','更新分数后复核边界')
node(11.80,.94,3.32,'提前转交 · early refer','交给医生复核',AMBER)
edge((3.83,.94),(5.325,.94))
tag(4.58,1.18,'继续')
edge((3.83,1.23),(4.08,1.23),(4.08,1.75),(11.80,1.75),(11.80,1.43))
tag(8,1.98,'评阅器预计末轮仍在边界带内并返回有效转交指令',AMBER)
fig.savefig(project/'figures/fig2_review_protocol.png',dpi=300)
plt.close(fig)

# FairCal paired comparison with identical visual inputs.
m=pd.read_csv(project/'results/visual_ablation/visual_base/metrics.csv')
m=m[m.arm=='dynamic_narrow_platt'].set_index('fair').sort_index()
assert m.index.tolist()==[0,1] and (m.correct+m.fn+m.fp==651).all()
groups=pd.read_csv(project/'results/scale_groups.csv')
g=groups[(groups.arm=='chosen_5')&groups.group.astype(str).isin(['12','34','56'])].sort_values('group')
fig,axes=comparison_axes()
for ax,prefix,title,den,lo,hi,step in [
 (axes[0],'acc','(a)  组内准确率',g.n.to_numpy(),68,84,4),
 (axes[1],'sens','(b)  恶性敏感度',(g.tp+g.fn).to_numpy(),35,75,10)]:
 axis_break(ax)
 ax.set_axisbelow(True)
 ax.grid(axis='y',lw=.7,color='#7891a2',alpha=.22)
 for fc,col,label in [(0,BLUE,'关闭 FairCal'),(1,GREEN,'开启 FairCal')]:
  rates=m.loc[fc,[prefix+i for i in ('12','34','56')]].values.astype(float)
  hits=np.rint(rates*den).astype(int)
  np.testing.assert_allclose(hits/den,rates)
  pos=np.arange(3)+(fc-.5)*.407
  ax.bar(pos,100*rates-lo,bottom=lo,width=BAR_WIDTH,color=col,label=label)
  for xx,r,h,n in zip(pos,rates,hits,den):
   ax.annotate(f'{r:.1%}',(xx,r*100),xytext=(0,5),textcoords='offset points',ha='center',va='bottom',fontsize=BODY,weight='bold',color=INK if fc==0 else GREEN)
   ax.annotate(f'{h}/{n}',(xx,r*100),xytext=(0,-8),textcoords='offset points',ha='center',va='top',fontsize=LABEL,weight='bold',color='white')
 ax.set(xlim=BAR_XLIM,ylim=(lo,hi))
 ax.set_yticks(np.arange(lo,hi+1,step),[f'{v}%' for v in range(lo,hi+1,step)])
 ax.set_xticks(range(3),['浅肤色  I–II','中等肤色  III–IV','深肤色  V–VI'])
 ax.tick_params(axis='x',length=0,pad=7)
 ax.tick_params(axis='y',length=3,labelsize=LABEL)
 ax.spines[['bottom','left']].set_color('#889aaa')
 ax.set_title(title,loc='left',weight='bold',fontsize=TITLE,color=INK,pad=12)
fig.legend(*axes[0].get_legend_handles_labels(),loc='upper center',ncol=2,frameon=False,fontsize=BODY)
fig.savefig(project/'figures/fig4_faircal_groups.png',dpi=300,facecolor='white')
plt.close(fig)
