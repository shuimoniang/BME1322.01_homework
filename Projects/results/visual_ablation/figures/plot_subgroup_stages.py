"""Matched malignant cases, counted cumulatively through each actual stop."""
from pathlib import Path
import csv
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from paper_style import INK, BLUE, GREEN, AMBER, BODY, TITLE
project = Path(__file__).resolve().parents[3]
with (project/'results/matched_malignant_stages.csv').open() as stream:
    g = next(r for r in csv.DictReader(stream) if r['group']=='56')
n = int(g['malignant'])
keys = ['resnet_platt','vit_platt','auc_fixed','after1','after2']
counts = [int(g[k]) for k in keys]
fig, ax = plt.subplots(figsize=(12,3.75))
fig.subplots_adjust(left=.07, right=.98, bottom=.17, top=.80)
ax.set_axisbelow(True)
ax.grid(axis='y', color='#7891a2', alpha=.2)
x = [0,1,2.45,3.45,4.45]
ax.bar(x, counts, width=.49, color=[BLUE,BLUE,GREEN,GREEN,GREEN])
top=max(15, ((max(counts)+8)//5)*5)
ax.set(ylim=(0,top), yticks=range(0,top+1,5),ylabel='检出例数')
ax.set_xticks(x, ['ResNet50','ViT-B/16','初评','第一次补查后','第二次补查后'])
ax.tick_params(axis='x',length=0,pad=7)
ax.axvline(1.73, color=BLUE, linestyle='--',linewidth=1)
ax.set_title(f'深肤色组自动结案的 {n} 例恶性病变',loc='left',pad=15,fontsize=TITLE)
for i,(xx,c) in enumerate(zip(x,counts)):
    ax.text(xx,c+.7,f'{c}/{n}',color=BLUE if i<2 else GREEN,weight='bold',ha='center',fontsize=BODY)
    if i>2:
        change=c-counts[i-1]
        ax.text(xx-.5,counts[i-1]+1.3,f'{change:+d} 例'.replace('-','−') if change else '持平',color=AMBER,ha='center',fontsize=BODY,weight='bold')
fig.savefig(project/'figures/figB1_malignant_stages.png',dpi=300)
plt.close(fig)
