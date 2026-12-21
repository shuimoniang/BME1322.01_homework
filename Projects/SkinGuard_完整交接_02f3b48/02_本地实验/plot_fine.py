from pathlib import Path
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import pandas as pd,numpy as np
from matplotlib.colors import TwoSlopeNorm,LinearSegmentedColormap
out=Path(__file__).parent
d=pd.read_csv(out/'M2_fine.csv')
plt.rcParams.update({'font.family':'Microsoft YaHei','font.size':9,'axes.unicode_minus':False,'svg.fonttype':'path'})
fig,ax=plt.subplots(2,3,figsize=(11.2,5.7),sharex=True,sharey=True)
fig.subplots_adjust(left=.09,bottom=.17,right=.946,top=.90,hspace=.12,wspace=.22)
cm=LinearSegmentedColormap.from_list('effect',['#b55532','#fffefe','#28718c'])
for j,(key,label,scale) in enumerate([('accuracy','准确率变化（百分点）',100),('fn','减少的漏诊（例）',-1),('worst','最低组灵敏度变化（百分点）',100)]):
 vals=[]
 for f in [1,0]:
  a=d[d.FairCal==f].pivot(index='V_pct',columns='Q_pct',values=key).to_numpy()
  vals.append((a-a[:,0:1])*scale)
 lim=max(np.abs(v).max() for v in vals)
 for i,v in enumerate(vals):
  a=ax[i,j]
  im=a.imshow(v,origin='lower',extent=(-.25,30.25,-.25,30.25),aspect='auto',interpolation='nearest',cmap=cm,vmin=-lim,vmax=lim)
  a.scatter(5,15,s=46,facecolors='none',edgecolors='#162832',lw=1.25)
  a.set_xticks(range(0,31,5));a.set_yticks(range(0,31,5));a.tick_params(length=2)
  for sp in a.spines.values():sp.set_color('#89949f');sp.set_linewidth(.55)
  if not i:a.set_title(label,pad=9)
  if not j:a.set_ylabel(('开启 FairCal' if not i else '关闭 FairCal')+'\nV 权重（%）')
  if i:a.set_xlabel('Q 权重（%）')
 fig.colorbar(im,ax=ax[:,j],fraction=.04,pad=.025,shrink=.85)
fig.text(.5,.04,'每一行与相同 V 下的 Q = 0 比较。蓝色表示改善，橙色表示下降。圆圈标记 Q = 5%、V = 15%。各列色标独立。',ha='center')
fig.savefig(out/'Q_effect.png',dpi=300)
fig.savefig(out/'Q_effect.svg')
fig.savefig(out/'Q_preview.png',dpi=100)

