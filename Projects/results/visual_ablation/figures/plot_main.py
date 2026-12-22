from pathlib import Path
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch
import numpy as np
import pandas as pd

project=Path(__file__).resolve().parents[3]
import json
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

runpy.run_path(str(Path(__file__).with_name('plot_comparison.py')))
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
counts=json.loads((project/'results/paired_decisions.json').read_text(encoding='utf-8'))
d,e,h=[counts[k] for k in ('direct','exit','handoff')]
gray=e['n']+h['n']
n=d['n']+gray
auto=n-h['n']
correct=d['correct']+e['correct_after']
node(1.32,2.7,2.28,'全队列初评',f'{n} 例')
node(4.67,4.13,2.7,'直接结案',f"{d['n']} 例 · 判对 {d['correct']} 例")
node(4.67,1.73,2.7,'进入灰区',f'{gray} 例 · 最多补查两次')
node(8.46,2.7,2.94,'补查后退出灰区',f"{e['n']} 例 · 判对 {e['correct_after']} 例")
node(8.46,.76,2.94,'转交医生',f"{h['n']} 例 · 仍在灰区",AMBER,'#fffaf6')
node(12.05,4.13,3.08,f'自动结案 {auto} 例',f'判对 {correct} 例（{correct/auto:.2%}）',GREEN,'#f0f8f5')
edge((2.46,2.7),(2.9,2.7),(2.9,4.13),(3.32,4.13))
edge((2.9,2.7),(2.9,1.73),(3.32,1.73))
edge((6.02,1.73),(6.5,1.73),(6.5,2.7),(6.99,2.7))
edge((6.5,1.73),(6.5,.76),(6.99,.76))
edge((6.02,4.13),(10.51,4.13))
edge((9.93,2.7),(12.05,2.7),(12.05,3.64))
total=counts['all_provisional']
ax.text(10.58,1.65,f"全队列 {n} 例 · 模型判断",fontsize=TITLE,weight='bold',color=INK)
ax.text(10.58,1.16,f"初评判对 {total['correct_before']} 例",fontsize=BODY,color=INK)
ax.text(10.58,.70,f"补查后判对 {total['correct_after']} 例（{total['correct_after']/n:.2%}）",fontsize=BODY,color=GREEN)
ax.text(10.58,.25,f"含 {h['n']} 例交接前的模型判断",fontsize=BODY,color=INK)
fig.savefig(project/'figures/fig3_closed_loop_flow.png',dpi=300,facecolor='white')
plt.close(fig)

# Routing protocol.
fig,ax=plt.subplots(figsize=(14,3.2))
fig.subplots_adjust(left=.01,right=.99,bottom=.01,top=.99)
ax.set(xlim=(0,13.8),ylim=(2.5,5.65))
ax.axis('off')
def tag(x,y,label,ink=INK):
 ax.text(x,y,label,ha='center',va='center',fontsize=BODY,color=ink,weight='bold')
tag(12.33,5.12,'决策分 ≥ 50% 判恶性')
tag(12.33,4.68,'灰区 42.5%–57.5%（含端点）',AMBER)
node(1.45,3.32,2.72,'初评','目标图 + 首批参照')
node(5.04,3.32,2.82,'第一次补查','全图 + 新 DDI 参照')
node(8.74,3.32,2.90,'第二次补查','中央区域 + PAD 参照')
node(12.33,3.32,2.67,'人工交接','医生复核并签署结论',AMBER)
node(5.04,5.02,3.25,'自动结案','保存判断及历次证据',GREEN)
for start,end,label in [(2.81,3.63,'灰区'),(6.45,7.29,'灰区'),(10.19,10.995,'灰区')]:
 edge((start,3.32),(end,3.32))
 ax.text((start+end)/2,3.62,label,ha='center',va='center',color=AMBER,weight='bold',fontsize=BODY,bbox=dict(boxstyle='round,pad=.19',fc='#fff0de',ec='none'))
edge((1.45,3.81),(1.45,5.02),(3.415,5.02))
edge((5.04,3.81),(5.04,4.53))
edge((8.74,3.81),(8.74,5.02),(6.665,5.02))
for x,y in [(2.42,5.26),(5.78,4.18),(7.69,5.26)]:
 tag(x,y,'灰区外',GREEN)

fig.savefig(project/'figures/fig2_review_protocol.png',dpi=300)
plt.close(fig)

# P0 comparison at fixed B/Q/V weights. P1 and P2 are held constant.
m=pd.read_csv(project/'results/single_full/module_groups.csv')
m=m[m.arm=='auc_fixed'].sort_values(['fair','skin'])
g=m[m.fair==0]
assert g.skin.tolist()==m[m.fair==1].skin.tolist()==[12,34,56]
fig,axes=comparison_axes()
for ax,prefix,title,den,lo,hi,step in [
 (axes[0],'acc','(a)  组内准确率',g.n.to_numpy(),68,84,4),
 (axes[1],'sens','(b)  恶性敏感度',g.positive.to_numpy(),30,70,10)]:
 axis_break(ax)
 ax.set_axisbelow(True)
 ax.grid(axis='y',lw=.7,color='#7891a2',alpha=.22)
 for fc,col,label in [(0,BLUE,'关闭 FairCal'),(1,GREEN,'开启 FairCal')]:
  rates=m[m.fair==fc][prefix].to_numpy()
  hits=np.rint(rates*den).astype(int)
  np.testing.assert_allclose(hits/den,rates)
  pos=np.arange(3)+(fc-.5)*.407
  ax.bar(pos,100*rates-lo,bottom=lo,width=BAR_WIDTH,color=col,label=label)
  for xx,r,h,n in zip(pos,rates,hits,den):
   ax.annotate(f'{r:.2%}',(xx,r*100),xytext=(0,5),textcoords='offset points',ha='center',va='bottom',fontsize=BODY,weight='bold',color=INK if fc==0 else GREEN)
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
