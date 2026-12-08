#!/usr/bin/env python3
"""
Paper figure combining B6 (node detection) and B5 (staging error decomposition), read from a results folder of
analyze.py (no recomputation).

  (a) node detection sensitivity by GT node long axis      (b) false-positive nodes per patient
  (c) T-stage error decomposition                          (d) N-stage error decomposition

  python combined_figure.py --results out/results_ours_ep057 --ours_label "End-to-end (baseline)"
Output: <results>/fig_nodes_staging.{pdf,png}
"""
import argparse
from pathlib import Path

import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
MAIN = ["ours", "team1", "team2"]
COL = {"ours": "#2f6fbf", "team1": "#c9651e", "team2": "#9c3f8f"}
INK, MUTED, GRID = "#1f1f1e", "#6b6b68", "#e4e3df"
SIZES = ["<10 mm", "10–20 mm", "20–30 mm", ">30 mm"]
CATS = ["Correct", "Correct despite mask", "T3↔T4 (not decidable from size)", "Classifier error (mask adequate)",
        "Segmentation-induced"]
SHADE = {"Correct": "#d9d8d3", "Correct despite mask": "#ecebe7", "T3↔T4 (not decidable from size)": "#b9b7b0",
         "Classifier error (mask adequate)": "#5b5a56", "Segmentation-induced": "#1f1f1e"}
mpl.rcParams.update({"font.family": "sans-serif", "font.sans-serif": ["Arial", "Helvetica", "DejaVu Sans"],
                     "font.size": 6.5, "axes.titlesize": 7, "axes.edgecolor": MUTED, "axes.linewidth": 0.5,
                     "xtick.color": MUTED, "ytick.color": MUTED, "axes.labelcolor": INK, "pdf.fonttype": 42,
                     "ps.fonttype": 42, "legend.frameon": False})


def style(ax, grid="y"):
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    ax.tick_params(length=2, width=0.5)
    if grid:
        ax.grid(axis=grid, color=GRID, lw=0.5, zorder=0)
        ax.set_axisbelow(True)


def panel_label(ax, t):
    ax.text(-0.12, 1.06, t, transform=ax.transAxes, fontsize=8, fontweight="bold", va="bottom", ha="left")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--results", default=str(HERE / "out" / "results_ours_ep057"))
    ap.add_argument("--ours_label", default="End-to-end (baseline)")
    args = ap.parse_args()
    R = Path(args.results)
    LAB = {"ours": args.ours_label, "team1": "1st place", "team2": "2nd place"}
    S = pd.read_csv(R / "B6_node_sensitivity.csv")
    FP = pd.read_csv(R / "B6_false_positive_nodes.csv").set_index("method")
    D = pd.read_csv(R / "B5_error_decomposition.csv")

    fig = plt.figure(figsize=(7.2, 3.9))
    gs = fig.add_gridspec(2, 2, width_ratios=[1.45, 1], height_ratios=[1, 0.8], hspace=0.75, wspace=0.3)

    # (a) sensitivity by node size
    ax = fig.add_subplot(gs[0, 0])
    x = np.arange(len(SIZES))
    nn = S[S.method == "ours"].set_index("size").n_nodes
    for j, m in enumerate(MAIN):
        s = S[(S.method == m) & S["size"].isin(SIZES)].set_index("size").reindex(SIZES)
        ax.errorbar(x + (j - 1) * 0.1, s.sensitivity, yerr=[s.sensitivity - s.lo, s.hi - s.sensitivity], fmt="-o",
                    ms=3.5, lw=1.2, color=COL[m], elinewidth=0.7, capsize=0, label=LAB[m], zorder=3)
    ax.set_xticks(x)
    ax.set_xticklabels([f"{l}\n(n={int(nn[l])})" for l in SIZES], fontsize=6)
    ax.set_ylim(0, 1.02)
    ax.set_ylabel("Node detection sensitivity")
    ax.set_xlabel("Ground-truth node long axis")
    ax.legend(fontsize=6, loc="lower right")
    style(ax)
    panel_label(ax, "a")

    # (b) false-positive nodes per patient
    ax = fig.add_subplot(gs[0, 1])
    for j, m in enumerate(MAIN):
        r = FP.loc[m]
        ax.bar(j, r.fp_per_patient, 0.6, color=COL[m], alpha=0.35, zorder=2)
        ax.bar(j, r.fp10_per_patient, 0.6, color=COL[m], zorder=3)
        ax.text(j, r.fp_per_patient + 0.05, f"{r.fp_per_patient:.2f}", ha="center", va="bottom", fontsize=6, color=INK)
    ax.set_xticks(range(3))
    ax.set_xticklabels([f"{LAB[m].split(' (')[0]}\nN0 with FP:\n{int(FP.loc[m].n0_with_fp)}/{int(FP.loc[m].n0)}"
                        for m in MAIN], fontsize=5.8)
    ax.set_ylabel("False-positive nodes / patient")
    ax.set_ylim(0, max(FP.fp_per_patient) * 1.18)
    ax.text(0.98, 0.98, "light: all\ndark: long axis ≥10 mm", transform=ax.transAxes, ha="right", va="top",
            fontsize=5.5, color=MUTED)
    style(ax)
    panel_label(ax, "b")

    # (c, d) error decomposition
    for c, (stage, lab) in enumerate((("T", "c"), ("N", "d"))):
        ax = fig.add_subplot(gs[1, c])
        for j, m in enumerate(MAIN):
            left = 0
            for k in CATS:
                v = D[(D.method == m) & (D.stage == stage) & (D.category == k)].pct.sum()
                if v == 0:
                    continue
                ax.barh(j, v, left=left, color=SHADE[k], edgecolor="white", lw=0.8, height=0.62,
                        label=k if (j == 0 and c == 0) else None)
                if v >= 3:  # label every segment so each bar visibly sums to 100
                    ax.text(left + v / 2, j, f"{v:.0f}", ha="center", va="center", fontsize=5.5 if v >= 8 else 4.8,
                            color="white" if k in CATS[3:] else INK)
                left += v
        ax.set_yticks(range(3))
        ax.set_yticklabels([LAB[m] for m in MAIN] if c == 0 else [], fontsize=6)  # same rows as (c)
        ax.invert_yaxis()
        ax.set_xlim(0, 100)
        ax.set_xlabel("% of test patients (n = 281)")
        ax.set_title(f"{stage}-stage errors", fontsize=7)
        style(ax, None)
        panel_label(ax, lab)
    h, l = fig.axes[2].get_legend_handles_labels()
    fig.legend(h, l, ncol=3, fontsize=5.8, loc="lower center", bbox_to_anchor=(0.5, -0.07))
    for ext in ("pdf", "png"):
        fig.savefig(R / f"fig_nodes_staging.{ext}", dpi=400, bbox_inches="tight", facecolor="white")
    print(f"wrote {R / 'fig_nodes_staging'}.pdf/.png")


if __name__ == "__main__":
    main()
