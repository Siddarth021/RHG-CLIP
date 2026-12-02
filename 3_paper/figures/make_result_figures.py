#!/usr/bin/env python3
"""
make_result_figures.py
======================
Builds the data-driven figures for the RHG-CLIP paper directly from
VERIFIED_METRICS.json (which is itself recomputed from the per-seed
eval_summary.json files).  No number in any figure is typed by hand.

Palette: slots 1/2/7/3 of the validated categorical palette, assigned by entity
(never by rank).  Validated with the dataviz validator:
    worst adjacent CVD dE 24.7, worst adjacent normal-vision dE 32.8.
The one sub-3:1 contrast slot (#1baf7a) is relieved by legend labels and by the
full data tables that accompany every figure in the paper.

Outputs (300 dpi PNG):
    fig_accuracy_curves.png   accuracy vs. session, 3 small multiples
    fig_forgetting.png        performance drop (dPD) grouped bars
    fig_ablation.png          Table V ablation, written only when data exists
"""
from __future__ import annotations

import json
import os
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import Patch
from matplotlib.ticker import MultipleLocator

HERE = os.path.dirname(os.path.abspath(__file__))
METRICS = os.path.join(HERE, "..", "..", "5_results_and_evidence", "VERIFIED_METRICS.json")
ABLATION = "/home/aidslab/Desktop/Madhu_codes/FSCIL/FSCIL_working/new_experiments/exp1H_v5_unified/results_ttest/ablation_all_datasets.json"

# ---------------------------------------------------------------- style
# Colors assigned by entity, in fixed order. Never cycled, never by rank.
C_OURS = "#2a78d6"   # slot 1  blue    - RHG-CLIP (ours)
C_PAPER = "#eb6834"  # slot 2  orange  - ACHG-CLIP as published
C_REPRO = "#6250d6"  # slot 7  violet  - ACHG-CLIP, our reproduction
C_CPE = "#1baf7a"    # slot 3  aqua    - CPE-CLIP

INK = "#0b0b0b"
INK2 = "#52514e"
INK3 = "#8a8984"
GRID = "#e3e2de"

plt.rcParams.update({
    "font.family": "serif",
    "font.serif": ["Nimbus Roman", "Times New Roman", "DejaVu Serif"],
    "font.size": 7.2,
    "axes.labelsize": 7.6,
    "axes.titlesize": 8.0,
    "legend.fontsize": 7.0,
    "xtick.labelsize": 6.8,
    "ytick.labelsize": 6.8,
    "axes.edgecolor": INK3,
    "axes.linewidth": 0.6,
    "text.color": INK,
    "axes.labelcolor": INK,
    "xtick.color": INK2,
    "ytick.color": INK2,
    "figure.dpi": 300,
    "savefig.dpi": 300,
    "savefig.bbox": "tight",
    "savefig.pad_inches": 0.02,
})

DS_TITLE = {"cifar100": "CIFAR-100", "miniimagenet": "miniImageNet", "cub200": "CUB-200-2011"}


def recessive_axes(ax):
    """Grid and spines stay in the background; data sits on top."""
    ax.set_axisbelow(True)
    ax.yaxis.grid(True, color=GRID, linewidth=0.5)
    ax.xaxis.grid(False)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color(INK3)


def load(path, what):
    if not os.path.exists(path):
        print(f"[skip] {what}: {path} not found")
        return None
    with open(path) as fh:
        return json.load(fh)


# ---------------------------------------------------------------- Fig: accuracy curves
def fig_accuracy_curves(report):
    """Change-over-time -> lines. One panel per dataset (small multiples), one y-axis each."""
    datasets = ["cifar100", "miniimagenet", "cub200"]
    fig, axes = plt.subplots(1, 3, figsize=(7.16, 2.18))

    series = [
        ("RHG-CLIP (ours)", C_OURS, "o", 2.0, 1.0),
        ("ACHG-CLIP (reproduced)", C_REPRO, "^", 1.5, 0.95),
        ("CPE-CLIP [30]", C_CPE, "D", 1.5, 0.95),
    ]

    for ax, ds in zip(axes, datasets):
        e = report["datasets"][ds]
        x = np.arange(e["num_sessions"])

        data = {
            "RHG-CLIP (ours)": e["improved"]["session_mean"],
            "ACHG-CLIP (reproduced)": e["reproduced"]["session_mean"],
            "CPE-CLIP [30]": e["paper_cpe_clip"],
        }
        # +/-1 SD band for our model, the only series with a seed distribution
        sd = np.array(e["improved"]["session_std"], dtype=float)
        mu = np.array(data["RHG-CLIP (ours)"], dtype=float)
        ax.fill_between(x, mu - sd, mu + sd, color=C_OURS, alpha=0.16, linewidth=0, zorder=2)
        rm = np.array(data["ACHG-CLIP (reproduced)"], dtype=float)
        rs = np.array(e["reproduced"]["session_std"], dtype=float)
        ax.fill_between(x, rm - rs, rm + rs, color=C_REPRO, alpha=0.16, linewidth=0, zorder=2)

        for label, color, marker, lw, alpha in series:
            y = np.array(data[label], dtype=float)
            ax.plot(x, y, color=color, linewidth=lw, alpha=alpha, zorder=4,
                    marker=marker, markersize=3.0, markeredgecolor="white",
                    markeredgewidth=0.45, label=label,
                    clip_on=False)

        recessive_axes(ax)
        ax.set_title(DS_TITLE[ds], color=INK, pad=4)
        ax.set_xticks(x)
        ax.set_xlim(-0.3, e["num_sessions"] - 0.7)
        ax.xaxis.set_major_locator(MultipleLocator(2 if e["num_sessions"] > 9 else 1))
        lo = min(min(v) for v in data.values())
        hi = max(max(v) for v in data.values())
        pad = (hi - lo) * 0.10
        ax.set_ylim(lo - pad, hi + pad)

    axes[0].set_ylabel("top-1 accuracy (%)")
    # One shared x label, so the three panels do not repeat it into the legend.
    fig.supxlabel("incremental session", fontsize=7.6, color=INK, y=0.045)

    # Legend always present for >=2 series; placed once, below the row.
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", ncol=3, frameon=False,
               bbox_to_anchor=(0.5, -0.14), handlelength=1.9, columnspacing=1.4,
               labelcolor=INK2)
    fig.subplots_adjust(bottom=0.20, wspace=0.26)

    out = os.path.join(HERE, "fig_accuracy_curves.png")
    fig.savefig(out)
    plt.close(fig)
    print(f"[ok] {out}")


# ---------------------------------------------------------------- Fig: forgetting
def fig_forgetting(report):
    """Magnitude comparison -> grouped bars, anchored at zero."""
    datasets = ["cifar100", "miniimagenet", "cub200"]
    groups = [
        ("CPE-CLIP [30]", C_CPE),
        ("ACHG-CLIP (repr.)", C_REPRO),
        ("RHG-CLIP (ours)", C_OURS),
    ]

    vals = {g: [] for g, _ in groups}
    for ds in datasets:
        e = report["datasets"][ds]
        cpe = e["paper_cpe_clip"]
        vals["CPE-CLIP [30]"].append(cpe[0] - cpe[-1])
        vals["ACHG-CLIP (repr.)"].append(e["reproduced"]["performance_drop"]["mean"])
        vals["RHG-CLIP (ours)"].append(e["improved"]["performance_drop"]["mean"])

    fig, ax = plt.subplots(figsize=(3.45, 2.05))
    n = len(groups)
    width = 0.24
    xs = np.arange(len(datasets))

    for i, (label, color) in enumerate(groups):
        off = (i - (n - 1) / 2) * (width + 0.016)   # 2px-equivalent surface gap
        bars = ax.bar(xs + off, vals[label], width=width, color=color, label=label,
                      linewidth=0, zorder=3)
        # Direct labels: selective -> only our model, the series the figure argues about.
        if label == "RHG-CLIP (ours)":
            for b, v in zip(bars, vals[label]):
                ax.text(b.get_x() + b.get_width() / 2, v + 0.35, f"{v:.1f}",
                        ha="center", va="bottom", fontsize=6.4, color=INK)

    recessive_axes(ax)
    ax.set_ylabel(r"$\Delta$PD (%)  $\downarrow$ lower is better")
    ax.set_xticks(xs)
    ax.set_xticklabels([DS_TITLE[d] for d in datasets])
    # Headroom so the legend never sits on top of the tallest bars.
    ax.set_ylim(0, max(max(v) for v in vals.values()) * 1.46)
    ax.legend(frameon=False, ncol=2, loc="upper left", handlelength=1.2,
              handleheight=0.9, columnspacing=1.0, labelcolor=INK2,
              borderpad=0.1, labelspacing=0.3)

    out = os.path.join(HERE, "fig_forgetting.png")
    fig.savefig(out)
    plt.close(fig)
    print(f"[ok] {out}")


# ---------------------------------------------------------------- Fig: ablation
def fig_ablation(abl):
    """Table V ablation. Only drawn for cells that actually completed."""
    # Read the cells live rather than from the sweep's combined JSON, which is
    # only written once the whole sweep finishes.
    import importlib.util
    spec = importlib.util.spec_from_file_location(
        "_abl", os.path.join(HERE, "make_ablation_table.py"))
    _abl = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(_abl)
    res = _abl.load_cells().get("improved", {})
    cfgs = [("base", "neither"), ("acga_only", "+ACGA"),
            ("hgnec_only", "+HGN-EC"), ("full", "both (full)")]
    datasets = [d for d in ("cifar100", "miniimagenet", "cub200")
                if res.get(d) and all(res[d].get(c) for c, _ in cfgs)]
    if not datasets:
        print("[skip] fig_ablation: no dataset has all four cells yet")
        return

    # Sequential job (one ordered factor: how much of the model is switched on)
    # -> one hue, light to dark. Never a rainbow.
    ramp = ["#bcd4f2", "#7eaee4", "#4a8ddb", "#1f5fab"]

    fig, ax = plt.subplots(figsize=(3.45, 2.05))
    xs = np.arange(len(datasets))
    width = 0.19
    for i, ((cid, clabel), color) in enumerate(zip(cfgs, ramp)):
        y = [res[d][cid]["mean_accuracy"] for d in datasets]
        off = (i - 1.5) * (width + 0.016)
        bars = ax.bar(xs + off, y, width=width, color=color, label=clabel,
                      linewidth=0, zorder=3)
        if cid == "full":
            for b, v in zip(bars, y):
                ax.text(b.get_x() + b.get_width() / 2, v + 0.3, f"{v:.1f}",
                        ha="center", va="bottom", fontsize=6.4, color=INK)

    recessive_axes(ax)
    ax.set_ylabel(r"mean accuracy $\bar{A}$ (%)")
    ax.set_xticks(xs)
    ax.set_xticklabels([DS_TITLE[d] for d in datasets])
    lo = min(res[d][c]["mean_accuracy"] for d in datasets for c, _ in cfgs)
    hi = max(res[d][c]["mean_accuracy"] for d in datasets for c, _ in cfgs)
    ax.set_ylim(max(0, lo - (hi - lo) * 0.45), hi + (hi - lo) * 0.28)
    ax.legend(frameon=False, ncol=2, loc="upper right", handlelength=1.2,
              handleheight=0.9, columnspacing=1.0, labelcolor=INK2,
              borderpad=0.1, labelspacing=0.3, title=None)

    out = os.path.join(HERE, "fig_ablation.png")
    fig.savefig(out)
    plt.close(fig)
    print(f"[ok] {out}  (datasets: {', '.join(datasets)})")


def main():
    report = load(METRICS, "verified metrics")
    if report is None:
        return 1
    fig_accuracy_curves(report)
    fig_forgetting(report)
    return 0


if __name__ == "__main__":
    sys.exit(main())
