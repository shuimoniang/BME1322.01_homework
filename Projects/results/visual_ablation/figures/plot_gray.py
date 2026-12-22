"""Plot workload and accuracy from aggregate, threshold-centered replay."""
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from paper_style import BLUE, GREEN, AMBER, LABEL

folder = Path(__file__).resolve().parents[2]/'single_full'
d = pd.read_csv(folder/'gray_scan.csv')
width = d.width_pp
pick = d.loc[d.reported.eq(1)].iloc[0]
peak = d.loc[d.provisional_acc.idxmax()]
fig, (a,b) = plt.subplots(1,2,figsize=(14,4.9))
fig.subplots_adjust(left=.061, right=.982, top=.75, bottom=.17, wspace=.19)
for ax in (a,b):
    ax.set_xlim(-1,101)
    ax.set_xticks(np.arange(0,101,10))
    ax.set_xlabel('灰区总宽（百分点）',labelpad=7)
    ax.grid(axis='y')
    ax.set_axisbelow(True)
    ax.axvline(pick.width_pp, ls=':', color=AMBER, lw=1.3)
    ax.tick_params(length=3)
a.set_title('(a)  补查和人工交接占全队列的比例',loc='left',pad=44)
b.set_title('(b)  自动结案与全队列暂判的准确率',loc='left',pad=44)
a.set_ylim(-2,105)
a.set_yticks(range(0,101,20),[f'{i}%' for i in range(0,101,20)])
a.plot(width,d.review_rate*100,'o-',color=GREEN,label='进入补查',lw=2,ms=4)
a.plot(width,d.handoff/651*100,'s-',color=BLUE,label='转交医生',lw=2,ms=3.5)
a.annotate(f'补查 {pick.review_rate:.2%}（{pick.p1:.0f} 例）',
           (pick.width_pp,pick.review_rate*100),xytext=(32,58),
           arrowprops=dict(arrowstyle='->',color=AMBER),color=AMBER,weight='bold',fontsize=LABEL)
b.set_ylim(74,94)
b.set_yticks(range(75,94,3),[f'{i}%' for i in range(75,94,3)])
b.plot(width,d.auto_acc*100,'o-',color=GREEN,label='自动结案（分母随灰区变化）',lw=2,ms=4)
b.plot(width,d.provisional_acc*100,'s--',color=BLUE,label='全队列暂判（651 例）',lw=1.8,ms=3.5)
b.annotate(f'总宽 {pick.width_pp:.0f}，自动结案 {pick.auto_acc:.2%}',
           (pick.width_pp,pick.auto_acc*100),xytext=(18,91.5),color=AMBER,weight='bold',
           arrowprops=dict(arrowstyle='->',color=AMBER),fontsize=LABEL)
b.annotate(f'暂判最高 {peak.provisional_acc:.2%}',(peak.width_pp,peak.provisional_acc*100),
           xytext=(32,75.8),color=BLUE,weight='bold',fontsize=LABEL,
           arrowprops=dict(arrowstyle='->',color=BLUE))
for ax in (a,b):
    ax.legend(loc='lower left',bbox_to_anchor=(0,1.01),ncol=2,borderaxespad=0,
              columnspacing=1.3,handlelength=1.6,fontsize=LABEL)
fig.savefig(folder/'gray_scan.png',dpi=300)
plt.close(fig)
