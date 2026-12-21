import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap
INK, BLUE, GREEN, AMBER = '#18364c', '#527898', '#08765c', '#a34f32'
TITLE, BODY, LABEL = 13, 12, 11
RAMP = LinearSegmentedColormap.from_list('score', ['#e7f0f5','#91b8d0',BLUE,'#216b79',GREEN,'#004833'])
plt.rcParams.update({
 'font.family':'sans-serif','font.sans-serif':['Microsoft YaHei','SimHei','Noto Sans CJK SC','DejaVu Sans'],
 'font.size':BODY,'text.color':INK,'axes.labelcolor':INK,'axes.titlecolor':INK,
 'axes.labelsize':BODY,'axes.titlesize':TITLE,'axes.titleweight':'bold',
 'xtick.color':INK,'ytick.color':INK,'xtick.labelsize':LABEL,'ytick.labelsize':LABEL,
 'legend.fontsize':LABEL,'legend.title_fontsize':BODY,'legend.frameon':False,
 'axes.spines.top':False,'axes.spines.right':False,'axes.edgecolor':'#8298a8',
 'axes.linewidth':.85,'axes.unicode_minus':False,'grid.color':'#7891a2','grid.alpha':.2,
 'figure.facecolor':'white','axes.facecolor':'white','savefig.facecolor':'white',
 'savefig.dpi':300,'svg.fonttype':'path','svg.hashsalt':'skinguard'})
