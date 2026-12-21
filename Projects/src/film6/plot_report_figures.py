"""Generate IEEE/MICCAI publication-grade figures (300 DPI, white bg, orthogonal routing, minimal palette)."""
import csv
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.lines import Line2D
from matplotlib.patches import FancyArrowPatch, Patch, Rectangle
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
SCAN_DIR = ROOT / ".runtime" / "experiments" / "p0_neighbor_scan_20261217"
AUDIT_JSON = ROOT / "phase11" / "pilot_cv1" / "audit.json"
STATS_JSON = Path(r"D:\大三上\医学统计与数据分析\project\outputs\ddi\tables\stats_results.json")
FIG_DIR = ROOT / "submission_v6" / "project" / "figures"

# Publication palette (strictly aligned)
EXTRA_COL = "#BDBDBD"
EXTRA_EDGE = "#757575"
TOOL_COL = "#6B8EAD"
TOOL_EDGE = "#3E5C76"
OUR_COL = "#0B6E4F"
OUR_SOFT = "#EDF6F3"
WARN_COL = "#B85D43"
DARK = "#1F2937"
AXIS_COL = "#374151"
GRID_COL = "#CBD5E1"

plt.rcParams.update({
    "font.family": "sans-serif",
    "font.sans-serif": ["Microsoft YaHei", "SimHei", "Arial", "Helvetica"],
    "font.size": 9.0,
    "text.color": DARK,
    "axes.labelsize": 10.0,
    "axes.labelcolor": DARK,
    "axes.linewidth": 0.9,
    "axes.edgecolor": AXIS_COL,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.axisbelow": True,
    "axes.unicode_minus": False,
    "xtick.labelsize": 9.0,
    "ytick.labelsize": 9.0,
    "xtick.color": DARK,
    "ytick.color": DARK,
    "xtick.direction": "out",
    "ytick.direction": "out",
    "xtick.major.size": 3.5,
    "ytick.major.size": 3.5,
    "xtick.major.width": 0.8,
    "ytick.major.width": 0.8,
    "grid.color": GRID_COL,
    "grid.linestyle": "--",
    "grid.linewidth": 0.6,
    "grid.alpha": 0.45,
    "legend.frameon": False,
    "figure.facecolor": "white",
    "savefig.facecolor": "white",
    "savefig.dpi": 300,
})


def load_data():
    with (SCAN_DIR / "scale_summary.csv").open(encoding="utf-8-sig") as f:
        summary = {r["arm"]: r for r in csv.DictReader(f)}
    with (SCAN_DIR / "scale_groups.csv").open(encoding="utf-8-sig") as f:
        groups = {f"{r['arm']}_{r['group']}": r for r in csv.DictReader(f)}
    audit = json.loads(AUDIT_JSON.read_text(encoding="utf-8"))
    stats = json.loads(STATS_JSON.read_text(encoding="utf-8"))
    return summary, groups, audit, stats


def rect_box(ax, x, y, w, h, title, sub, fc="white", ec="#4B5563", lw=1.0, ls="-", title_col=DARK):
    ax.add_patch(Rectangle((x, y), w, h, facecolor=fc, edgecolor=ec, linewidth=lw, linestyle=ls, zorder=2))
    cx = x + w / 2
    ax.text(cx, y + h * 0.64, title, ha="center", va="center", fontsize=9.5, fontweight="bold", color=title_col, zorder=3)
    ax.text(cx, y + h * 0.30, sub, ha="center", va="center", fontsize=8.5, color=DARK, zorder=3)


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
    fig, ax = plt.subplots(figsize=(11.4, 4.4), dpi=300)
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.axis("off")

    # Col 1: x=0.01..0.18 (cx=0.095), y=0.45..0.67 (cy=0.56)
    rect_box(ax, 0.01, 0.45, 0.17, 0.22, "输入与肤色感知", "外围 ITA° · 双模型四视角", ec=TOOL_EDGE, lw=1.1)

    # Col 2: x=0.22..0.43 (cx=0.325), y centers 0.80, 0.56, 0.32
    rect_box(ax, 0.22, 0.71, 0.21, 0.18, "动态微调双模型", "按估计肤色 50%±5% · 标定 B", ec=TOOL_EDGE, lw=1.0)
    rect_box(ax, 0.22, 0.47, 0.21, 0.18, "相似病例参考分数", "折内 2良2恶余弦差映射 Q", ec=TOOL_EDGE, lw=1.0)
    rect_box(ax, 0.22, 0.23, 0.21, 0.18, "形态资料与受控文字", "形态卡片检索 · 核验 2% 微调", ec=TOOL_EDGE, lw=1.0)

    # Col 3 Top: x=0.48..0.69 (cx=0.585), y=0.47..0.65 (cy=0.56) -> Core innovation box
    rect_box(ax, 0.48, 0.47, 0.21, 0.18, "规则融合与 FairCal", "0.95B+0.05Q · 估计肤色校准",
             fc=OUR_SOFT, ec=OUR_COL, lw=1.4, title_col=OUR_COL)

    # Col 3 Bot: x=0.48..0.69 (cx=0.585), y=0.23..0.39 (cy=0.31)
    rect_box(ax, 0.48, 0.23, 0.21, 0.16, "低置信区间判定", "概率 35%–65% 触发再取证", ec=WARN_COL, lw=1.1, title_col=WARN_COL)

    # Feedback box: x=0.25..0.65, y=0.03..0.14
    rect_box(ax, 0.25, 0.03, 0.40, 0.11, "渐进式闭环再取证", "第 2 轮 BiomedCLIP+DDI → 第 3 轮中央区+PAD", ec=TOOL_EDGE, lw=1.0)

    # Col 4 Top: x=0.79..0.99, y=0.57..0.75 (cy=0.66)
    rect_box(ax, 0.79, 0.57, 0.20, 0.18, "自动结案 v1", "离开区间 · 自动结案 609/651", ec=OUR_COL, lw=1.3, title_col=OUR_COL)

    # Col 4 Bot: x=0.79..0.99, y=0.23..0.39 (cy=0.31)
    rect_box(ax, 0.79, 0.23, 0.20, 0.16, "转交医生 v2", "三轮未收敛 · 医生纠偏存 v2", ec=WARN_COL, lw=1.2, ls="--", title_col=WARN_COL)

    # Orthogonal lines (midpoint-to-midpoint)
    # Col 1 -> Col 2
    ortho_arrow(ax, [(0.18, 0.56), (0.20, 0.56), (0.20, 0.80), (0.22, 0.80)], TOOL_EDGE)
    ortho_arrow(ax, [(0.18, 0.56), (0.22, 0.56)], TOOL_EDGE)
    ortho_arrow(ax, [(0.18, 0.56), (0.20, 0.56), (0.20, 0.32), (0.22, 0.32)], TOOL_EDGE)

    # Col 2 -> Col 3 Top
    ortho_arrow(ax, [(0.43, 0.80), (0.455, 0.80), (0.455, 0.56), (0.48, 0.56)], TOOL_EDGE)
    ortho_arrow(ax, [(0.43, 0.56), (0.48, 0.56)], TOOL_EDGE)
    ortho_arrow(ax, [(0.43, 0.32), (0.455, 0.32), (0.455, 0.56), (0.48, 0.56)], TOOL_EDGE)

    # Col 3 Top -> Col 4 Top + short label (wide 0.10 gap)
    ortho_arrow(ax, [(0.69, 0.56), (0.74, 0.56), (0.74, 0.66), (0.79, 0.66)], OUR_COL, lw=1.3)
    ax.text(0.74, 0.685, "离开区间", ha="center", va="bottom", fontsize=8.5, fontweight="bold", color=OUR_COL)

    # Col 3 Top -> Col 3 Bot + short label
    ortho_arrow(ax, [(0.585, 0.47), (0.585, 0.39)], WARN_COL, lw=1.2)
    ax.text(0.593, 0.43, "落入区间", ha="left", va="center", fontsize=8.5, color=WARN_COL)

    # Col 3 Bot -> Col 4 Bot + short label (wide 0.10 gap)
    ortho_arrow(ax, [(0.69, 0.31), (0.79, 0.31)], WARN_COL, lw=1.2, ls="--")
    ax.text(0.74, 0.335, "三轮未收敛", ha="center", va="bottom", fontsize=8.3, color=WARN_COL)

    # Col 3 Bot -> Feedback -> Middle Fusion column (x=0.455 -> 0.48, 0.56)
    ortho_arrow(ax, [(0.585, 0.23), (0.585, 0.14)], TOOL_EDGE, lw=1.1)
    ortho_arrow(ax, [(0.455, 0.14), (0.455, 0.56), (0.48, 0.56)], TOOL_EDGE, lw=1.1)
    ax.text(0.448, 0.185, "重估概率", ha="right", va="center", fontsize=8.5, color=TOOL_EDGE)

    out_path = FIG_DIR / "fig1_architecture.png"
    fig.savefig(out_path, dpi=300, bbox_inches="tight", pad_inches=0.08)
    plt.close(fig)
    print(f"Saved {out_path}")


def make_fig2(summary, groups, stats):
    res = summary["resnet_0"]
    vit = summary["vit_0"]
    cho = summary["chosen_5"]
    cdir = groups["chosen_5_direct"]

    models = [
        ("M1 (RGB+HSV+LR)", stats["metrics"]["M1"]["Overall"]["auc"]["point"],
         (stats["metrics"]["M1"]["Overall"]["tp"] + stats["metrics"]["M1"]["Overall"]["tn"]) / 651 * 100, "extra"),
        ("M2 (+对比度+LR)", stats["metrics"]["M2"]["Overall"]["auc"]["point"],
         (stats["metrics"]["M2"]["Overall"]["tp"] + stats["metrics"]["M2"]["Overall"]["tn"]) / 651 * 100, "extra"),
        ("M3a (+对比度+RF)", stats["metrics"]["M3a"]["Overall"]["auc"]["point"],
         (stats["metrics"]["M3a"]["Overall"]["tp"] + stats["metrics"]["M3a"]["Overall"]["tn"]) / 651 * 100, "extra"),
        ("M3b (+对比度+SVM)", stats["metrics"]["M3b"]["Overall"]["auc"]["point"],
         (stats["metrics"]["M3b"]["Overall"]["tp"] + stats["metrics"]["M3b"]["Overall"]["tn"]) / 651 * 100, "extra"),
        ("ResNet50 (工具)", float(res["auc"]), float(res["accuracy"]) * 100, "tool"),
        ("ViT-B/16 (工具)", float(vit["auc"]), float(vit["accuracy"]) * 100, "tool"),
        ("SkinGuard", float(cho["auc"]), int(cho["finished_correct"]) / int(cho["finished"]) * 100, "our"),
    ]

    fig = plt.figure(figsize=(10.6, 4.1), dpi=300)
    gs_left = fig.add_gridspec(1, 2, left=0.155, right=0.595, top=0.88, bottom=0.19, wspace=0.12)
    ax_auc = fig.add_subplot(gs_left[0, 0])
    ax_acc = fig.add_subplot(gs_left[0, 1])

    y_pos = np.arange(len(models))[::-1]
    colors = [EXTRA_COL if t == "extra" else (TOOL_COL if t == "tool" else OUR_COL) for _, _, _, t in models]
    edges = [EXTRA_EDGE if t == "extra" else (TOOL_EDGE if t == "tool" else OUR_COL) for _, _, _, t in models]
    lws = [0.8 if t != "our" else 1.4 for _, _, _, t in models]

    for ax in (ax_auc, ax_acc):
        ax.grid(axis="x", alpha=0.25, zorder=0)
        ax.axhline(2.5, color="#D1D5DB", linestyle="--", linewidth=0.75, zorder=1)
        ax.axhline(0.5, color="#D1D5DB", linestyle="--", linewidth=0.75, zorder=1)

    aucs = [m[1] for m in models]
    accs = [m[2] for m in models]

    ax_auc.barh(y_pos, aucs, height=0.58, color=colors, edgecolor=edges, linewidth=lws, zorder=2)
    ax_acc.barh(y_pos, accs, height=0.58, color=colors, edgecolor=edges, linewidth=lws, zorder=2)

    ax_auc.set_yticks(y_pos, [m[0] for m in models], fontsize=9.0)
    ax_auc.get_yticklabels()[6].set_fontweight("bold")
    ax_auc.get_yticklabels()[6].set_color(OUR_COL)
    ax_auc.set_xlim(0.50, 0.82)
    ax_auc.set_xticks([0.5, 0.6, 0.7, 0.8])
    ax_auc.set_xlabel("AUROC", fontsize=10.0)
    ax_auc.set_ylim(-0.55, 6.55)

    ax_acc.set_yticks(y_pos, [])
    ax_acc.tick_params(axis="y", left=False)
    ax_acc.spines["left"].set_visible(False)
    ax_acc.set_xlim(55, 96)
    ax_acc.set_xticks([60, 70, 80, 90])
    ax_acc.set_xlabel("准确率 (%)", fontsize=10.0)
    ax_acc.set_ylim(-0.55, 6.55)

    for idx, (name, auc_v, acc_v, kind) in enumerate(models):
        yp = y_pos[idx]
        is_our = kind == "our"
        txt_col = OUR_COL if is_our else DARK
        fw = "bold" if is_our else "normal"
        ax_auc.text(auc_v + 0.008, yp, f"{auc_v:.4f}", va="center", ha="left", fontsize=8.5, fontweight=fw, color=txt_col)
        acc_lbl = f"{acc_v:.1f}% (n=609)" if is_our else f"{acc_v:.1f}%"
        ax_acc.text(acc_v + 0.8, yp, acc_lbl, va="center", ha="left", fontsize=8.5, fontweight=fw, color=txt_col)

    # Single-line borderless legend centered above (a)
    leg_a = [
        Patch(facecolor=EXTRA_COL, edgecolor=EXTRA_EDGE, label="额外基线 (M1–M3b)"),
        Patch(facecolor=TOOL_COL, edgecolor=TOOL_EDGE, label="工具模型 (ResNet50, ViT)"),
        Patch(facecolor=OUR_COL, edgecolor=OUR_COL, label="SkinGuard"),
    ]
    fig.legend(handles=leg_a, loc="upper center", bbox_to_anchor=(0.375, 0.985), ncol=3, fontsize=9.0, handlelength=1.2, columnspacing=1.0)
    fig.text(0.375, 0.03, "(a) DDI 651 例模型性能对比", ha="center", va="center", fontsize=10.0, fontweight="bold", color=DARK)

    # Panel (b): Tight 2x2 Confusion Matrix heatmap (n=535)
    ax_cm = fig.add_axes([0.695, 0.21, 0.255, 0.65])
    mat = np.array([[int(cdir["tn"]), int(cdir["fp"])], [int(cdir["fn"]), int(cdir["tp"])]])
    cmap = LinearSegmentedColormap.from_list("teal_seq", ["#F4F8F7", "#9CD0C0", "#2C8569", OUR_COL])
    ax_cm.imshow(mat, cmap=cmap, vmin=0, vmax=max(mat.ravel()) * 1.05, aspect="equal")

    ax_cm.set_xticks([0, 1], ["良性", "恶性"], fontsize=9.0)
    ax_cm.set_yticks([0, 1], ["良性", "恶性"], fontsize=9.0)
    ax_cm.set_xlabel("模型预测", fontsize=10.0, labelpad=6)
    ax_cm.set_ylabel("病理真值", fontsize=10.0, labelpad=6)
    for sp in ("top", "right", "bottom", "left"):
        ax_cm.spines[sp].set_visible(True)
        ax_cm.spines[sp].set_color(AXIS_COL)
        ax_cm.spines[sp].set_linewidth(0.8)

    # Thin white separators between cells
    ax_cm.axhline(0.5, color="white", linewidth=1.6)
    ax_cm.axvline(0.5, color="white", linewidth=1.6)

    n_dir = int(cdir["n"])
    for i in range(2):
        for j in range(2):
            v = mat[i, j]
            fg = "white" if v > mat.max() * 0.55 else DARK
            ax_cm.text(j, i, f"{v}\n({v / n_dir:.1%})", ha="center", va="center",
                       fontsize=9.5, fontweight="bold", color=fg, linespacing=1.25)

    fig.text(0.822, 0.03, "(b) 初评直接结案混淆矩阵 (n=535)", ha="center", va="center", fontsize=10.0, fontweight="bold", color=DARK)

    out_path = FIG_DIR / "fig2_baseline_comparison.png"
    fig.savefig(out_path, dpi=300, bbox_inches="tight", pad_inches=0.08)
    plt.close(fig)
    print(f"Saved {out_path}")


def make_fig3(summary, groups, audit):
    cho = summary["chosen_5"]
    cdir = groups["chosen_5_direct"]
    cexit = groups["chosen_5_exit"]
    cpend = groups["chosen_5_pending"]

    fig = plt.figure(figsize=(10.8, 4.1), dpi=300)

    # Panel (a): Clean orthogonal flowchart (no outer border, no heavy fill)
    ax1 = fig.add_axes([0.01, 0.14, 0.49, 0.80])
    ax1.set_xlim(0, 1)
    ax1.set_ylim(0, 1)
    ax1.axis("off")

    rect_box(ax1, 0.31, 0.80, 0.38, 0.16, "总队列", f"n = {cho['n']}", ec="#4B5563", lw=1.0)
    rect_box(ax1, 0.02, 0.50, 0.38, 0.17, "直接结案", f"n = {cdir['n']} ({int(cdir['n'])/int(cho['n']):.1%})", ec=OUR_COL, lw=1.4, title_col=OUR_COL)
    rect_box(ax1, 0.54, 0.50, 0.42, 0.17, "低置信再取证", f"n = {cho['gray']} ({int(cho['gray'])/int(cho['n']):.1%})", ec="#4B5563", lw=1.0)
    rect_box(ax1, 0.30, 0.21, 0.34, 0.17, "再取证收敛", f"n = {cexit['n']}/{cho['gray']} ({int(cexit['n'])/int(cho['gray']):.1%})", ec=TOOL_EDGE, lw=1.1, title_col=TOOL_EDGE)
    rect_box(ax1, 0.67, 0.21, 0.32, 0.17, "转交医生 (v2)", f"n = {cpend['n']}/{cho['gray']} ({int(cpend['n'])/int(cho['gray']):.1%})", ec=WARN_COL, lw=1.2, ls="--", title_col=WARN_COL)
    rect_box(ax1, 0.115, 0.01, 0.46, 0.13, "自动结案合计", f"n = {cho['finished']} ({int(cho['finished'])/int(cho['n']):.1%})", ec=OUR_COL, lw=1.4, title_col=OUR_COL)

    # Strictly 90-degree orthogonal arrows
    ortho_arrow(ax1, [(0.50, 0.80), (0.50, 0.735), (0.21, 0.735), (0.21, 0.67)], OUR_COL, 1.2)
    ortho_arrow(ax1, [(0.50, 0.80), (0.50, 0.735), (0.75, 0.735), (0.75, 0.67)], "#4B5563", 1.1)

    ax1.plot([0.75, 0.75], [0.50, 0.44], color="#4B5563", linewidth=1.1, zorder=1)
    ortho_arrow(ax1, [(0.75, 0.44), (0.47, 0.44), (0.47, 0.38)], TOOL_EDGE, 1.1)
    ortho_arrow(ax1, [(0.75, 0.44), (0.83, 0.44), (0.83, 0.38)], WARN_COL, 1.1, ls="--")

    ortho_arrow(ax1, [(0.21, 0.50), (0.21, 0.14)], OUR_COL, 1.2)
    ortho_arrow(ax1, [(0.47, 0.21), (0.47, 0.14)], OUR_COL, 1.2)

    fig.text(0.255, 0.03, "(a) DDI 651 例闭环决策分流", ha="center", va="center", fontsize=10.0, fontweight="bold", color=DARK)

    # Panel (b): Compact horizontal lollipop chart
    ax2 = fig.add_axes([0.655, 0.20, 0.320, 0.66])
    fault_labels = [
        ("target_identity", "目标身份错配"),
        ("duplicate_ref", "参照病例重复"),
        ("foreign_ref", "越界参照泄漏"),
        ("ab_missing", "A/B 选项缺失"),
        ("report_mismatch", "报告引用矛盾"),
    ]
    y_pos = np.arange(len(fault_labels) + 2)[::-1]
    labels = [lbl for _, lbl in fault_labels] + ["正常对照 (n=20)", "v1 覆写 (n=20)"]

    det_vals = [audit["detected"][k] / 4 * 100 for k, _ in fault_labels]
    rep_vals = [audit["repaired"][k] / 4 * 100 for k, _ in fault_labels]

    ax2.grid(axis="x", alpha=0.25, zorder=0)
    # Lollipop stems and markers
    for idx, (k, _) in enumerate(fault_labels):
        yp = y_pos[idx]
        ax2.hlines(yp + 0.14, 0, det_vals[idx], color=TOOL_COL, linewidth=1.4, zorder=2)
        ax2.hlines(yp - 0.14, 0, rep_vals[idx], color=OUR_COL, linewidth=1.4, zorder=2)
        ax2.plot(det_vals[idx], yp + 0.14, "o", color=TOOL_COL, mec=TOOL_EDGE, markersize=5.2, zorder=3)
        ax2.plot(rep_vals[idx], yp - 0.14, "D", color=OUR_COL, mec=OUR_COL, markersize=4.8, zorder=3)
        ax2.text(106, yp, f"{audit['detected'][k]}/4, {audit['repaired'][k]}/4", va="center", ha="left", fontsize=8.5, fontweight="bold", color=OUR_COL)

    # Normal control & v1 overwrite at 0%
    for yp, cnt_s in ((y_pos[5], f"{audit['normal_fp']}/{audit['normal']}"), (y_pos[6], f"{audit['v1_overwritten']}/{audit['injected']}")):
        ax2.plot(0, yp, "s", color=WARN_COL, markersize=5.5, zorder=3)
        ax2.text(6, yp, f"{cnt_s} (0.0%)", va="center", ha="left", fontsize=8.5, fontweight="bold", color=WARN_COL)

    ax2.set_yticks(y_pos, labels, fontsize=9.0)
    ax2.set_xlim(-4, 134)
    ax2.set_xticks([0, 25, 50, 75, 100])
    ax2.set_ylim(-0.6, 6.6)
    ax2.set_xlabel("比例 (%)", fontsize=10.0)

    leg_b = [
        Line2D([0], [0], marker="o", color=TOOL_COL, markeredgecolor=TOOL_EDGE, lw=1.4, ms=5.5, label="检出率"),
        Line2D([0], [0], marker="D", color=OUR_COL, markeredgecolor=OUR_COL, lw=1.4, ms=5.0, label="修复率"),
        Line2D([0], [0], marker="s", color="none", markerfacecolor=WARN_COL, markeredgecolor=WARN_COL, ms=5.5, label="误报 / 覆写"),
    ]
    ax2.legend(handles=leg_b, loc="lower center", bbox_to_anchor=(0.45, 1.02), ncol=3, fontsize=9.0, handlelength=1.4, columnspacing=1.0)
    fig.text(0.815, 0.03, "(b) 可控缺陷注入与正常对照审计", ha="center", va="center", fontsize=10.0, fontweight="bold", color=DARK)

    out_path = FIG_DIR / "fig3_closed_loop_flow.png"
    fig.savefig(out_path, dpi=300, bbox_inches="tight", pad_inches=0.08)
    plt.close(fig)
    print(f"Saved {out_path}")


def make_fig4():
    fig, ax = plt.subplots(figsize=(7.6, 3.9), dpi=300)

    # Low-confidence band 35%-65%
    ax.axhspan(35, 65, color=WARN_COL, alpha=0.10, zorder=0)
    ax.axhline(35, color=WARN_COL, linestyle=":", linewidth=1.0, alpha=0.75, zorder=1)
    ax.axhline(65, color=WARN_COL, linestyle=":", linewidth=1.0, alpha=0.75, zorder=1)
    ax.text(2.96, 62.5, "低置信区间 (35%–65%)", ha="right", va="top", fontsize=8.8, color=WARN_COL, fontweight="bold")

    ax.grid(axis="y", alpha=0.25, zorder=0)

    # Case 1: DDI_315 (light skin, direct benign lipoma, 8.8%)
    ax.plot([1], [8.8], marker="o", markersize=7.5, color=OUR_COL, linestyle="None",
            label="DDI_315（浅色 · 脂肪瘤 · 直接结案）", zorder=4)
    ax.text(1.06, 8.8, "8.8% (直接结案)", ha="left", va="center", fontsize=8.8, fontweight="bold", color=OUR_COL)

    # Case 2: DDI_140 (dark skin, acrochordon, 59.6 -> 39.4 -> 28.6)
    x2, y2 = [1, 2, 3], [59.6, 39.4, 28.6]
    ax.plot(x2, y2, marker="s", markersize=6.2, color=TOOL_COL, mec=TOOL_EDGE, linewidth=2.0,
            label="DDI_140（深色 · 皮赘 · 再取证收敛）", zorder=3)
    ax.text(1.0, 59.6 - 2.6, "59.6%", ha="center", va="top", fontsize=8.8, fontweight="bold", color=TOOL_EDGE)
    ax.text(2.0, 39.4 + 4.0, "39.4%", ha="center", va="bottom", fontsize=8.8, fontweight="bold", color=TOOL_EDGE)
    ax.text(2.96, 28.6 - 2.6, "28.6% (收敛退出)", ha="right", va="top", fontsize=8.8, fontweight="bold", color=TOOL_EDGE)

    # Case 3: DDI_479 (medium skin, epidermal cyst, 43.0 -> 38.9 -> 49.5)
    x3, y3 = [1, 2, 3], [43.0, 38.9, 49.5]
    ax.plot(x3, y3, marker="D", markersize=6.0, color=WARN_COL, linestyle="--", linewidth=2.0,
            label="DDI_479（中等 · 表皮样囊肿 · 转交 v2）", zorder=3)
    ax.text(1.0, 43.0 + 2.4, "43.0%", ha="center", va="bottom", fontsize=8.8, fontweight="bold", color=WARN_COL)
    ax.text(2.06, 33.8, "38.9%", ha="left", va="top", fontsize=8.8, fontweight="bold", color=WARN_COL)
    ax.text(2.96, 49.5 + 2.4, "49.5% (转交 v2)", ha="right", va="bottom", fontsize=8.8, fontweight="bold", color=WARN_COL)

    ax.set_xticks([1, 2, 3], ["第 1 轮（初评）", "第 2 轮（DDI+BiomedCLIP）", "第 3 轮（PAD+中央区）"], fontsize=9.0)
    ax.set_xlim(0.75, 3.12)
    ax.set_ylim(0, 78)
    ax.set_yticks([0, 20, 35, 50, 65, 80])
    ax.set_ylabel("恶性概率 (%)", fontsize=10.0)

    ax.legend(loc="upper left", bbox_to_anchor=(0.0, 1.15), ncol=1, fontsize=8.8, handlelength=1.8)

    out_path = FIG_DIR / "fig4_case_trajectories.png"
    fig.savefig(out_path, dpi=300, bbox_inches="tight", pad_inches=0.08)
    plt.close(fig)
    print(f"Saved {out_path}")


def main():
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    summary, groups, audit, stats = load_data()
    make_fig1()
    make_fig2(summary, groups, stats)
    make_fig3(summary, groups, audit)
    make_fig4()


if __name__ == "__main__":
    main()
