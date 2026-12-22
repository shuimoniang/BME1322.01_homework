"""Generate print figures and an offline 3D explorer from aggregate tables."""
from pathlib import Path
import argparse
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.colors import Normalize
import numpy as np
import pandas as pd

out=Path(__file__).resolve().parent
parser=argparse.ArgumentParser()
parser.add_argument('--interactive',action='store_true')
parser.add_argument('--visual',type=Path,default=out.parent/'visual_base')
parser.add_argument('--development',type=Path,default=out.parents[1]/'single_full'/'development_grid.csv')
parser.add_argument('--locks',type=Path,default=out.parents[1]/'single_full'/'development_locks.csv')
args=parser.parse_args()
import runpy
globals().update({k:v for k,v in runpy.run_path(str(Path(__file__).with_name('paper_style.py'))).items() if k.isupper()})
def save(fig,name):
 for ext in ['png','svg']:fig.savefig(out/(name+'.'+ext),dpi=300,facecolor='white',metadata={'Date':None} if ext=='svg' else None)

 svg=out/(name+'.svg')
 svg.write_text('\n'.join(line.rstrip() for line in svg.read_text(encoding='utf8').splitlines())+'\n',encoding='utf8')
 (out.parents[2]/"figures"/(name+".png")).write_bytes((out/(name+".png")).read_bytes())
 plt.close(fig)

grid=pd.read_csv(args.development)
assert set(['fair','B_pct','Q_pct','V_pct','fn_mean','fp_mean'])<=set(grid.columns)
assert len(grid)==2*20301
assert all(len(t)==20301 for _,t in grid.groupby('fair'))
assert np.allclose(grid[['B_pct','Q_pct','V_pct']].sum(axis=1),100)
locks=pd.read_csv(args.locks).query("arm == 'auc_fixed'")
assert set(['fair','B_pct','Q_pct','V_pct'])<=set(locks.columns)
assert set(locks.fair.unique())=={0,1}
tables={int(f):grid[grid.fair==f].copy() for f in (0,1)}
lo=float(grid.auc_mean.min());hi=float(grid.auc_mean.max())
assert lo < hi and locks.groupby('fair').size().eq(5).all()
fig=plt.figure(figsize=(14,6))
for j,fair in enumerate((0,1)):
 t=tables[fair]
 ax=fig.add_axes([.032+j*.45,.035,.434,.92]);ax.set_aspect('equal');ax.axis('off')
 q=t.Q_pct.to_numpy()/100;v=t.V_pct.to_numpy()/100;h=np.sqrt(3)/2
 z=ax.scatter(q+.5*v,h*v,c=t.auc_mean,norm=Normalize(lo,hi),s=8,marker='h',cmap=RAMP,linewidths=0,rasterized=True)
 if fair:
  fixed=locks.loc[locks.fair==1,['B_pct','Q_pct','V_pct']].drop_duplicates()
  assert len(fixed)==1
  b0,q0,v0=fixed.iloc[0]/100
  x0,y0=q0+.5*v0,h*v0
  ax.scatter(x0,y0,marker='o',facecolor=AMBER,edgecolor='white',s=110,linewidth=1.5,zorder=6)
  ax.annotate('AUROC 最高点',xy=(x0,y0),xytext=(.53,.275),fontsize=BODY,weight='bold',ha='center',
              color=INK,va='center',bbox=dict(fc='white',ec='none',pad=2),
              arrowprops=dict(arrowstyle='-',color='white',lw=1.6,shrinkB=6),zorder=5)
 for u in np.arange(.2,1,.2):
  for xx,yy in [([u/2,1-u/2],[h*u,h*u]),([u,.5+.5*u],[0,h*(1-u)]),([1-u,.5*(1-u)],[0,h*(1-u)])]:
   ax.plot(xx,yy,color='white',lw=.55,alpha=.55)
  ax.text(u,-.038,str(round(u*100)),ha='center',va='top',fontsize=LABEL)
  ax.text(u/2-.025,h*u,str(round((1-u)*100)),ha='right',va='center',fontsize=LABEL)
  ax.text(1-u/2+.025,h*u,str(round(u*100)),ha='left',va='center',fontsize=LABEL)
 ax.plot([0,1,.5,0],[0,0,h,0],lw=.9,color=INK)
 ax.text(.5,h+.045,'FairCal '+('开' if fair else '关')+'（顶点 V=100%）',ha='center',weight='bold',fontsize=TITLE)
 ax.text(0,-.105,'B 100%',ha='center',weight='bold');ax.text(1,-.105,'Q 100%',ha='center',weight='bold')
 ax.text(.5,-.13,'Q：左 → 右',ha='center',fontsize=LABEL)
 ax.text(.10,.52,'B：上 → 下',rotation=60,ha='right',va='center',fontsize=LABEL)
 ax.text(.90,.52,'V：下 → 上',rotation=-60,ha='left',va='center',fontsize=LABEL)
 ax.set(xlim=(-.09,1.09),ylim=(-.17,1))
cb=fig.colorbar(z,cax=fig.add_axes([.933,.224,.012,.475]));cb.ax.set_title('平均\nAUROC',fontsize=LABEL,pad=10)
save(fig,'weights_triangle')
s=pd.read_csv(args.visual/'selection_trace.csv.gz')
fig,ax=plt.subplots(figsize=(14,5.35));fig.subplots_adjust(left=.09,right=.79,bottom=.16,top=.88)
for (fold,t),color in zip(s[s.kind=='fixed'].groupby('fold'),[GREEN,INK,'#3b9890',BLUE,'#809ab1']):
 x=t.w12*100;y=t.logloss-t.logloss.min();i=y.idxmin()
 ax.plot(x,y,color=color,ls=dict(cv1="-",cv2="--",cv3="-.",cv4="-",cv5=":")[fold],lw=1.75,label=fold.upper())
 ax.scatter(x.loc[i],0,color=color,s=10,clip_on=False,zorder=4)
ax.set_title('固定融合权重的五折对数损失',loc='left',pad=12);ax.grid(alpha=.16);ax.set_xlim(-1,101);ax.set_xlabel('ResNet50 权重 (%)     /     ViT 取剩余权重',labelpad=10);ax.set_ylabel('对数损失增量');ax.legend(title='验证折次',loc='upper left',bbox_to_anchor=(1.01,1),frameon=False)
save(fig,'fixed_weights')
if not args.interactive: raise SystemExit(0)
import plotly.graph_objects as go
fig=go.Figure()
for j,(fair,t) in enumerate(tables.items()):
 fig.add_trace(go.Scatter3d(x=t.Q_pct,y=t.V_pct,z=t.auc_mean,mode='markers',name='FairCal '+('开' if fair else '关'),visible=j==0,
 marker=dict(size=2.5,color=t.auc_mean,colorscale='Viridis',cmin=lo,cmax=hi,colorbar=dict(title='平均 AUROC',len=.7)),
 customdata=t[['B_pct','fp_mean','auc_mean']].to_numpy(),
 hovertemplate='B %{customdata[0]}% · Q %{x}% · V %{y}%<br>开发集平均 AUROC %{customdata[2]:.4f}<br>开发集平均误报 %{customdata[1]:.2f}<extra></extra>'))
fig.update_layout(title='三路权重与五折开发集 AUROC',font=dict(family='Microsoft YaHei, sans-serif',color=INK),margin=dict(l=12,r=20,b=52,t=112),template='plotly_white',
 scene=dict(xaxis_title='近邻 Q (%)',yaxis_title='图文 V (%)',zaxis_title='平均 AUROC',aspectratio=dict(x=1,y=1,z=.7),uirevision='camera'),
 updatemenus=[dict(type='buttons',direction='right',x=0,y=1.10,xanchor='left',buttons=[dict(label='FairCal '+('开' if f else '关'),method='update',args=[{'visible':[i==j for i in range(2)]}]) for j,f in enumerate(tables)])],
 annotations=[dict(text='每个面板含 20,301 个开发集权重组合，颜色和高度表示五折平均 AUROC。',showarrow=False,x=.5,y=-.05,xref='paper',yref='paper')])
fig.write_html(out/'weights_3d.html',include_plotlyjs=True,config={'displaylogo':False,'scrollZoom':True})
print([(f,t.auc_mean.min(),t.auc_mean.max()) for f,t in tables.items()])
