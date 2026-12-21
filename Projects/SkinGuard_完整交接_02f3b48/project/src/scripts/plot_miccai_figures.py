"""Plot only sealed predictions from the strict protocol; no test-label threshold fitting."""

import argparse
import hashlib
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.ticker import MaxNLocator, PercentFormatter

PROJECT = Path(__file__).resolve().parents[1]
LABELS = {
    "ResNet50_Raw_P0": "ResNet-50",
    "ViT_Raw_P0": "ViT-B/16",
    "Equal_Heads": "Equal weights",
    "Numeric_Stack": "Visual stack",
    "Numeric_Stack_kNN": "Stack + kNN",
    "Numeric_Stack_FairCal": "Stack + FairCal",
    "VLM_CaseRAG": "VLM Case-RAG",
    "Fusion_Num_VLM": "Fusion",
    "Fusion_Num_VLM_FairCal": "Fusion + FairCal",
    "Fusion_SoftGate_pDark": "SoftGate",
    "Selective_VLM_UncertainOrDark": "Selective (sim.)",
}


def figure(folder):
    spec = json.loads((folder / "manifest.json").read_text(encoding="utf-8"))
    for name in ("summary.csv", "skin_groups.csv"):
        if hashlib.sha256((folder / name).read_bytes()).hexdigest() != spec["files"][name]:
            raise ValueError("Metrics changed after export")
    summary = pd.read_csv(folder / "summary.csv").set_index("arm")
    strat = pd.read_csv(folder / "skin_groups.csv", dtype={"group": str})
    strata = strat[strat.strata == "skin"]
    arms = [k for k in LABELS if k in summary.index]
    if summary.k.nunique() != 1 or summary.initial_fn.nunique() != 1 or not len(arms):
        raise ValueError("Inconsistent cohorts or budgets")
    main = spec["main"]
    base = summary.loc[main]
    ys = np.arange(len(arms))
    colors = ["#08786E" if a == main else "#506882" for a in arms]
    plt.rcParams.update(
        {
            "font.family": "DejaVu Sans",
            "font.size": 10,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.spines.left": False,
            "axes.spines.bottom": False,
            "axes.labelcolor": "#25465A",
            "xtick.color": "#415867",
            "ytick.color": "#142F40",
        }
    )
    fig, (left, right) = plt.subplots(
        1, 2, figsize=(11.5, max(4.9, len(arms) * 0.43 + 1.85)), gridspec_kw=dict(width_ratios=[1, 1.4])
    )
    fig.subplots_adjust(left=0.19, right=0.96, bottom=0.17, top=0.77, wspace=0.17)
    title = "Single-batch holdout" if len(spec["runs"]) == 1 else "Five nested validation folds"
    if spec.get("scope") == "pilot_cv1":
        title = "First outer fold · exploratory pilot"
    fig.text(
        0.035,
        0.922,
        title + "   /   " + ("multimodal" if spec["mode"] == "full" else "visual baselines only"),
        weight="bold",
        size=17,
        color="#113349",
    )
    fig.text(
        0.035,
        0.86,
        f"DDI   ·   n = {spec['n']}   ·   {int(base.initial_negative)} initial negatives   ·   "
        f"{int(base.initial_fn)} missed positives   ·   {int(base.k)} additional reviews",
        color="#526878",
        size=11,
    )
    for ax in (left, right):
        ax.set_ylim(len(arms) - 0.45, -0.55)
        ax.set_axisbelow(True)
        ax.xaxis.grid(True, color="#E0E8EE")
        ax.tick_params(length=0, pad=7)
    left.set_yticks(ys, [LABELS[k] for k in arms])
    for tick in left.get_yticklabels():
        if tick.get_text() == LABELS[main]:
            tick.set_weight("bold")
            tick.set_color("#08786E")
    right.set_yticks([])
    size = summary.loc[arms, "captured_fn"].max()
    left.barh(ys, summary.loc[arms, "captured_fn"], height=0.54, color=colors)
    for y, k in zip(ys, arms):
        h = summary.loc[k, "captured_fn"]
        left.text(h + max(size, 1) * 0.03, y, str(int(h)), va="center", weight="bold", color=colors[y])
    left.set_xlim(0, max(1, size) * 1.23)
    left.xaxis.set_major_locator(MaxNLocator(integer=True, nbins=5))
    left.set_title("Missed positives selected", loc="left", weight="bold", pad=10)
    right.set_title("Sensitivity at locked thresholds", loc="left", weight="bold", pad=10)
    for offset, group, color in zip(
        [-0.17, 0, 0.17], ["12", "34", "56"], ["#1669A3", "#B45B0B", "#7C5398"]
    ):
        sub = strata[strata.group == group].set_index("arm").loc[arms]
        right.scatter(
            sub.sensitivity,
            ys + offset,
            s=35,
            color=color,
            label=f"{group[0]}–{group[1]} (positive n={int(sub.malignant.iloc[0])})",
        )
    right.set_xlim(0, 1.02)
    right.xaxis.set_major_formatter(PercentFormatter(1, decimals=0))
    right.legend(
        loc="upper center",
        bbox_to_anchor=(0.5, -0.09),
        frameon=False,
        ncol=3,
        fontsize=8.2,
        columnspacing=0.9,
        handletextpad=0.25,
    )
    fig.text(
        0.035,
        0.035,
        "Research evaluation   /   Selection indicates a review opportunity. Diagnosis remains unverified.",
        fontsize=9,
        color="#526878",
    )
    fig.savefig(folder / "locked_comparison.png", dpi=190, facecolor="white")
    plt.close(fig)
    receipt = {
        name: hashlib.sha256((folder / name).read_bytes()).hexdigest()
        for name in ("manifest.json", "locked_comparison.png")
    }
    (folder / "plot_receipt.json").write_text(json.dumps(receipt, sort_keys=True), encoding="utf8")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--mode", choices=("local", "full"), default="local")
    args = parser.parse_args()
    for group in ["cv_metrics", "holdout_metrics"]:
        figure(PROJECT / ".runtime" / "phase11" / args.mode / group)
