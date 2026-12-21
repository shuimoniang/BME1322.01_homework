"""Generate print figures and an offline 3D explorer from aggregate tables."""
from pathlib import Path
import argparse
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.colors import Normalize
from matplotlib.ticker import PercentFormatter
import numpy as np
import pandas as pd
import plotly.graph_objects as go

out=Path(__file__).resolve().parent
parser=argparse.ArgumentParser()
parser.add_argument('--interactive',action='store_true')
parser.add_argument('--joint',type=Path,default=out.parent/'joint')
parser.add_argument('--visual',type=Path,default=out.parent/'visual_base')
args=parser.parse_args()
import runpy
globals().update({k:v for k,v in runpy.run_path(str(Path(__file__).with_name('paper_style.py'))).items() if k.isupper()})
def save(fig,name):
 for ext in ['png','svg']:fig.savefig(out/(name+'.'+ext),dpi=300,facecolor='white',metadata={'Date':None} if ext=='svg' else None)

 (out.parents[2]/"figures"/(name+".png")).write_bytes((out/(name+".png")).read_bytes())
 plt.close(fig)
tables={}
for f in (0,1):
 for arm,label in [('single','单图')]:
  t=pd.read_csv(args.joint/f'{arm}_fair{f}_coarse.csv')
  assert len(t)==5151 and (t.V_bp+t.Q_min+t.B_min==10000).all()
  tables[label+' · FairCal '+('开' if f else '关')]=t
fig=plt.figure(figsize=(14,6))
for j,(lab,t) in enumerate(list(tables.items())[:2]):
 ax=fig.add_axes([.032+j*.45,.035,.434,.92]);ax.set_aspect('equal');ax.axis('off')
 q=t.Q_min.values/10000;v=t.V_bp.values/10000;h=np.sqrt(3)/2
 z=ax.scatter(q+.5*v,h*v,c=t.correct/60*100,norm=Normalize(40,75),s=31,marker='h',cmap=RAMP,linewidths=0,rasterized=True)
 for u in np.arange(.2,1,.2):
  for xx,yy in [([u/2,1-u/2],[h*u,h*u]),([u,.5+.5*u],[0,h*(1-u)]),([1-u,.5*(1-u)],[0,h*(1-u)])]:
   ax.plot(xx,yy,color='white',lw=.55,alpha=.55)
  ax.text(u,-.048,str(round(u*100)),ha='center',fontsize=LABEL)
  ax.text(u/2-.022,h*u,str(round(u*100)),ha='right',fontsize=LABEL)
 ax.plot([0,1,.5,0],[0,0,h,0],lw=.9,color=INK)
 ax.text(.5,h+.045,lab.split(' · ')[1]+'   /   V 100%',ha='center',weight='bold',fontsize=TITLE)
 ax.text(0,-.05,'B 100%',ha='center',weight='bold');ax.text(1,-.05,'Q 100%',ha='center',weight='bold')
 ax.set(xlim=(-.09,1.09),ylim=(-.082,1))
cb=fig.colorbar(z,cax=fig.add_axes([.933,.224,.012,.475]),ticks=range(40,76,5));cb.ax.set_title('准确率\n(%)',fontsize=LABEL,pad=10)
save(fig,'weights_triangle')
s=pd.read_csv(args.visual/'selection_trace.csv.gz')
fig,ax=plt.subplots(figsize=(14,5.35));fig.subplots_adjust(left=.09,right=.79,bottom=.16,top=.88)
for (fold,t),color in zip(s[s.kind=='fixed'].groupby('fold'),[GREEN,INK,'#3b9890',BLUE,'#809ab1']):
 x=t.w12*100;y=t.logloss-t.logloss.min();i=y.idxmin()
 ax.plot(x,y,color=color,ls=dict(cv1="-",cv2="--",cv3="-.",cv4="-",cv5=":")[fold],lw=1.75,label=f'{fold.upper()}    {x.loc[i]:.0f}% / {100-x.loc[i]:.0f}%')
 ax.scatter(x.loc[i],0,color=color,s=10,clip_on=False,zorder=4)
ax.set_title('固定融合权重的五折对数损失',loc='left',pad=12);ax.grid(alpha=.16);ax.set_xlim(-1,101);ax.set_xlabel('ResNet50 权重 (%)     /     ViT 取剩余权重',labelpad=10);ax.set_ylabel('对数损失增量');ax.legend(title='各折 ResNet50 / ViT',loc='upper left',bbox_to_anchor=(1.01,1),frameon=False)
save(fig,'fixed_weights')
if not args.interactive: raise SystemExit(0)
fig=go.Figure()
for j,(label,t) in enumerate(tables.items()):
 fig.add_trace(go.Scatter3d(x=t.Q_min/100,y=t.V_bp/100,z=t.correct/60*100,mode='markers',name=label,visible=j==0,
 marker=dict(size=3.2,color=t.fn,colorscale='Cividis',cmin=0,cmax=30,colorbar=dict(title='漏诊数',len=.7)),
 customdata=t[['B_min','correct','fn','fp','fn12','fn34','fn56']].to_numpy()/np.array([100,1,1,1,1,1,1]),
 hovertemplate='B %{customdata[0]}% · Q %{x}% · V %{y}%<br>判对 %{customdata[1]}/60 · 准确率 %{z:.1f}%<br>漏诊 %{customdata[2]} · 误报 %{customdata[3]}<br>浅 / 中 / 深组漏诊 %{customdata[4]} / %{customdata[5]} / %{customdata[6]}<extra></extra>'))
fig.update_layout(title='三路权重与初评结果  |  60 例探索',font=dict(family='Microsoft YaHei, sans-serif',color=INK),margin=dict(l=12,r=20,b=52,t=112),template='plotly_white',
 scene=dict(xaxis_title='近邻 Q (%)',yaxis_title='图文 V (%)',zaxis_title='准确率 (%)',zaxis=dict(range=[30,80]),aspectratio=dict(x=1,y=1,z=.7),uirevision='camera'),
 updatemenus=[dict(type='buttons',direction='right',x=0,y=1.10,xanchor='left',buttons=[dict(label=k,method='update',args=[{'visible':[i==j for i in range(2)]}]) for j,k in enumerate(tables)])],
 annotations=[dict(text='拖动旋转，悬停查值。B = 100% − Q − V。每组 5,151 个粗扫点，未用 E 集锁定部署权重。',showarrow=False,x=.5,y=-.05,xref='paper',yref='paper')])
fig.write_html(out/'weights_3d.html',include_plotlyjs=True,config={'displaylogo':False,'scrollZoom':True})
print([(k,t.correct.min(),t.correct.max()) for k,t in tables.items()])



