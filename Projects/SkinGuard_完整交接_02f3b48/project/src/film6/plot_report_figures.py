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
    fig, ax = plt.subplots(figsize=(14, 5.7), dpi=300)
    fig.subplots_adjust(left=.008,right=.992,top=1,bottom=.01)
    ax.set_ylim(0,.93)
    ax.set_xlim(0, 1)

    ax.axis("off")

    # Col 1: x=0.01..0.18 (cx=0.095), y=0.45..0.67 (cy=0.56)
    rect_box(ax, 0.01, 0.45, 0.17, 0.22, "输入与肤色感知", "外围 ITA° · 双模型特征", ec=TOOL_EDGE, lw=1.1)

    # Col 2: x=0.22..0.43 (cx=0.325), y centers 0.80, 0.56, 0.32
    rect_box(ax, 0.22, 0.71, 0.21, 0.18, "双模型动态调权", "按估计肤色 50%±5% · 标定 B", ec=TOOL_EDGE, lw=1.0)
    rect_box(ax, 0.22, 0.47, 0.21, 0.18, "相似病例参考分数", "两良两恶 · 余弦差映射 Q", ec=TOOL_EDGE, lw=1.0)
    rect_box(ax, 0.22, 0.23, 0.21, 0.18, "图文判读（独立探索）", "目标图 + 知识卡 → V", ls="--", ec=TOOL_EDGE, lw=1.0)

    # Col 3 Top: x=0.48..0.69 (cx=0.585), y=0.47..0.65 (cy=0.56) -> Core innovation box
    rect_box(ax, 0.48, 0.47, 0.21, 0.18, "规则融合与 FairCal", "0.95B+0.05Q · 估计肤色校准",
             fc=OUR_SOFT, ec=OUR_COL, lw=1.4, title_col=OUR_COL)

    # Col 3 Bot: x=0.48..0.69 (cx=0.585), y=0.23..0.39 (cy=0.31)
    rect_box(ax, 0.48, 0.23, 0.21, 0.16, "灰区判定", "概率 35%–65% 触发补查", fc="#fff0de", ec=WARN_COL, lw=1.1, title_col=WARN_COL)

    # Feedback box: x=0.25..0.65, y=0.03..0.14
    rect_box(ax, 0.25, 0.012, 0.40, 0.128, "分轮补查", "全图 + 新 DDI 参照 → 中央区域 + PAD 参照", ec=TOOL_EDGE, lw=1.0)

    # Col 4 Top: x=0.79..0.99, y=0.57..0.75 (cy=0.66)
    rect_box(ax, 0.79, 0.57, 0.20, 0.18, "自动结案 v1", "保存判断和逐轮证据", fc=OUR_SOFT, ec=OUR_COL, lw=1.3, title_col=OUR_COL)

    # Col 4 Bot: x=0.79..0.99, y=0.23..0.39 (cy=0.31)
    rect_box(ax, 0.79, 0.23, 0.20, 0.16, "转交医生 v2", "医生复核并签署结论", fc="#fff0de", ec=WARN_COL, lw=1.2, ls="--", title_col=WARN_COL)

    # Orthogonal lines (midpoint-to-midpoint)
    # Col 1 -> Col 2
    ortho_arrow(ax, [(0.18, 0.56), (0.20, 0.56), (0.20, 0.80), (0.22, 0.80)], TOOL_EDGE)
    ortho_arrow(ax, [(0.18, 0.56), (0.22, 0.56)], TOOL_EDGE)
    ortho_arrow(ax, [(0.18, 0.56), (0.20, 0.56), (0.20, 0.32), (0.22, 0.32)], TOOL_EDGE)

    # Col 2 -> Col 3 Top
    ortho_arrow(ax, [(0.43, 0.80), (0.455, 0.80), (0.455, 0.56), (0.48, 0.56)], TOOL_EDGE)
    ortho_arrow(ax, [(0.43, 0.56), (0.48, 0.56)], TOOL_EDGE)

    # Col 3 Top -> Col 4 Top + short label (wide 0.10 gap)
    ortho_arrow(ax, [(0.69, 0.36), (0.718, 0.36), (0.718, 0.66), (0.79, 0.66)], OUR_COL, lw=1.3)
    ax.text(0.74, 0.685, "离开区间", ha="center", va="bottom", fontsize=LABEL, fontweight="bold", color=OUR_COL)

    # Col 3 Top -> Col 3 Bot + short label
    ortho_arrow(ax, [(0.585, 0.47), (0.585, 0.39)], WARN_COL, lw=1.2)
    ax.text(0.593, 0.43, "初评概率", ha="left", va="center", fontsize=LABEL, color=WARN_COL)

    # Col 3 Bot -> Col 4 Bot + short label (wide 0.10 gap)
    ortho_arrow(ax, [(0.69, 0.31), (0.79, 0.31)], WARN_COL, lw=1.2, ls="--")
    ax.text(0.74, 0.245, "到限转交", ha="center", va="bottom", fontsize=LABEL, color=WARN_COL)

    # Col 3 Bot -> Feedback -> Middle Fusion column (x=0.455 -> 0.48, 0.56)
    ortho_arrow(ax, [(0.585, 0.23), (0.585, 0.14)], TOOL_EDGE, lw=1.1)
    ortho_arrow(ax, [(0.455, 0.14), (0.455, 0.31), (0.48, 0.31)], TOOL_EDGE, lw=1.1)
    ax.text(0.448, 0.185, "补查概率", ha="right", va="center", fontsize=LABEL, color=INK)

    out_path = FIG_DIR / "fig1_architecture.png"
    fig.savefig(out_path, dpi=300)
    plt.close(fig)
    print(f"Saved {out_path}")


def main():
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    import runpy
    make_fig1()
    runpy.run_path(str(ROOT / "results/visual_ablation/figures/plot_main.py"))


if __name__ == "__main__":
    main()

