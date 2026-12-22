"""Generate IEEE/MICCAI publication-grade figures (300 DPI, white bg, orthogonal routing, minimal palette)."""
import csv
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.lines import Line2D
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch, Patch, Rectangle
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
FIG_DIR = ROOT / "figures"

import runpy
globals().update({k:v for k,v in runpy.run_path(str(ROOT/'results/visual_ablation/figures/paper_style.py')).items() if k.isupper()})
DARK=INK
TOOL_EDGE=BLUE
OUR_COL=GREEN
OUR_SOFT='#def3eb'
WARN_COL=AMBER

def rect_box(ax, x, y, w, h, title, sub, fc="#e8f1f8", ec="#4B5563", lw=1.0, ls="-", title_col=DARK):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0,rounding_size=0.005", facecolor=fc, edgecolor=ec, linewidth=lw, linestyle=ls, zorder=2))
    cx = x + w / 2
    ax.text(cx, y + h * 0.67, title, ha="center", va="center", fontsize=TITLE, fontweight="bold", color=title_col, zorder=3)
    ax.text(cx, y + h * 0.28, sub, ha="center", va="center", fontsize=LABEL, color=DARK, zorder=3)


def ortho_arrow(ax, pts, col="#374151", lw=1.1, ls="-"):
    """Draw 90-degree orthogonal polyline ending with an arrowhead on the last segment."""
    xs, ys = zip(*pts)
    if len(pts) > 2:
        ax.plot(xs[:-1], ys[:-1], color=col, linewidth=lw, linestyle=ls, solid_capstyle="butt", zorder=1)
    ax.add_patch(FancyArrowPatch(
        pts[-2], pts[-1], arrowstyle="-|>,head_length=4.5,head_width=2.6",
        color=col, linewidth=lw, linestyle=ls, shrinkA=0, shrinkB=0, zorder=2,
    ))


def make_fig1():
    with (ROOT / "results/single_full/development_grid.csv").open(encoding="utf-8-sig", newline="") as stream:
        peak = max((r for r in csv.DictReader(stream) if int(r["fair"]) == 1), key=lambda r: float(r["auc_mean"]))
    fusion = " + ".join(f"{float(peak[k]):g}% {label}" for k, label in (("B_pct", "B"), ("Q_pct", "Q"), ("V_pct", "V")))
    fig, ax = plt.subplots(figsize=(16, 6.8), dpi=300)
    fig.subplots_adjust(left=.01, right=.99, top=.98, bottom=.02)
    ax.set(xlim=(0, 1), ylim=(0, 1))
    ax.axis("off")

    rect_box(ax, .02, .43, .13, .16, "目标病例", "临床照片 · 外围 ITA°", ec=TOOL_EDGE)
    rect_box(ax, .21, .74, .18, .15, "视觉分数 B", "ResNet50 / ViT-B/16\n按估计肤色调权", ec=TOOL_EDGE)
    rect_box(ax, .21, .45, .18, .15, "近邻分数 Q", "折内 2 良 2 恶\n余弦相似度差", ec=TOOL_EDGE)
    rect_box(ax, .21, .16, .18, .15, "图文分数 V", "目标图与知识卡\nLLM 判读后标定", ec=TOOL_EDGE)
    rect_box(ax, .44, .45, .17, .15, "固定权重融合", fusion, fc=OUR_SOFT, ec=OUR_COL, lw=1.3, title_col=OUR_COL)
    rect_box(ax, .66, .45, .15, .15, "FairCal 校准", "按估计肤色校准\n工作点映射至 50%", fc=OUR_SOFT, ec=OUR_COL, lw=1.3, title_col=OUR_COL)
    rect_box(ax, .85, .72, .13, .15, "自动结案", "记录分数与证据", fc=OUR_SOFT, ec=OUR_COL, title_col=OUR_COL)
    rect_box(ax, .85, .42, .13, .17, "分轮补查", "灰区内补充证据\n决策分以 50% 分类", fc="#fff0de", ec=WARN_COL, title_col=WARN_COL)
    rect_box(ax, .85, .12, .13, .15, "人工交接", "持续灰区时\n由医生复核", fc="#fff0de", ec=WARN_COL, title_col=WARN_COL)
    rect_box(ax, .52, .13, .28, .16, "补查证据", "第一次补查：全图与 DDI 参照\n第二次补查：中央区域与 PAD 参照", fc="#fff0de", ec=WARN_COL, title_col=WARN_COL)

    for y in (.815, .525, .235):
        ortho_arrow(ax, [(.15,.51),(.18,.51),(.18,y),(.21,y)], TOOL_EDGE)
        ortho_arrow(ax, [(.39,y),(.415,y),(.415,.525),(.44,.525)], TOOL_EDGE)
    ortho_arrow(ax, [(.61,.525),(.66,.525)], OUR_COL)
    ortho_arrow(ax, [(.81,.525),(.83,.525),(.83,.795),(.85,.795)], OUR_COL)
    ortho_arrow(ax, [(.81,.525),(.85,.525)], WARN_COL)
    ax.text(.84,.635,"灰区外",ha="left",fontsize=LABEL,color=OUR_COL)
    ax.text(.83,.48,"灰区内",ha="center",va="top",fontsize=LABEL,color=WARN_COL)
    ortho_arrow(ax, [(.66,.29),(.66,.36),(.875,.36),(.875,.42)], WARN_COL)
    ortho_arrow(ax, [(.915,.59),(.915,.65),(.915,.72)], OUR_COL)
    ortho_arrow(ax, [(.915,.42),(.915,.27)], WARN_COL, ls="--")
    ax.text(.924,.343,"两轮后\n仍在灰区",ha="left",va="center",fontsize=LABEL,color=WARN_COL)
    ax.text(.94,.655,"退出灰区",ha="left",fontsize=LABEL,color=OUR_COL)
    fig.savefig(FIG_DIR / "fig1_architecture.png", dpi=300, facecolor="white")
    plt.close(fig)


def main():
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    import runpy
    make_fig1()
    runpy.run_path(str(ROOT / "results/visual_ablation/figures/plot_main.py"))


if __name__ == "__main__":
    main()
