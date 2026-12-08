#!/usr/bin/env python3
"""
Paper figure: original EHR TN vs regenerated TN, one confusion matrix per stage (rows) and split (columns).

  rows of each matrix   = original (recorded EHR) stage
  columns               = regenerated stage (AJCC 7th, mask-consistent)
  cell text             = count, with the row percentage underneath
  cell shade            = row percentage (single-hue sequential scale, so splits of different size compare)
  outlined diagonal     = unchanged labels

Input : clinical_tnm_sources.csv (from build_clinical_table.py)
Output: figures/tn_confusion.{pdf,png}, figures/tn_confusion_pooled{,_styled}.{pdf,png}, tables/tn_confusion_counts.csv
Patients with a missing original or regenerated stage are left out of that stage's matrix (counted in the title).
"""
from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.colors import LinearSegmentedColormap

HERE = Path(__file__).resolve().parent
LEVELS = {"T": ["T0", "T1", "T2", "T3", "T4"], "N": ["N0", "N1", "N2", "N3"]}
SPLITS = [("train", "Training"), ("val", "Validation"), ("test", "Test")]

# single-hue sequential blue ramp (white -> 700); lightest end recedes to the page for ~0 %
CMAP = LinearSegmentedColormap.from_list(
    "seq_blue", ["#ffffff", "#cde2fb", "#9ec5f4", "#6da7ec", "#3987e5", "#256abf", "#184f95", "#0d366b"])
INK, INK_MUTED, DIAG = "#1f1f1e", "#6b6b68", "#1f1f1e"

mpl.rcParams.update({
    "font.family": "sans-serif", "font.sans-serif": ["Arial", "Helvetica", "DejaVu Sans"],
    "font.size": 7, "axes.titlesize": 7.5, "axes.labelsize": 7, "xtick.labelsize": 7, "ytick.labelsize": 7,
    "axes.edgecolor": INK_MUTED, "axes.linewidth": 0.5, "pdf.fonttype": 42, "ps.fonttype": 42,
})


def matrix(df, stage):
    a, b = df[f"{stage}_ehr"], df[f"{stage}_regen"]
    ok = a.notna() & b.notna()
    lv = LEVELS[stage]
    cm = pd.crosstab(pd.Categorical(a[ok], lv), pd.Categorical(b[ok], lv), dropna=False).reindex(
        index=lv, columns=lv, fill_value=0)
    return cm, int((~ok).sum())


def draw(ax, cm, title, show_ylabel, show_xlabel):
    counts = cm.values.astype(float)
    rows = counts.sum(1, keepdims=True)
    pct = np.divide(counts, rows, out=np.zeros_like(counts), where=rows > 0) * 100
    ax.imshow(pct, cmap=CMAP, vmin=0, vmax=100, aspect="equal")
    k = len(cm)
    # 2px-style surface gaps between cells
    for i in range(k + 1):
        ax.axhline(i - 0.5, color="white", lw=1.2)
        ax.axvline(i - 0.5, color="white", lw=1.2)
    for i in range(k):
        if rows[i, 0] > 0:  # no outline for a stage nobody has
            ax.add_patch(plt.Rectangle((i - 0.5, i - 0.5), 1, 1, fill=False, ec=DIAG, lw=0.9, zorder=3))
        for j in range(k):
            n = int(counts[i, j])
            if rows[i, 0] == 0:
                continue
            dark = pct[i, j] >= 55
            c_main = "white" if dark else INK
            c_sub = "white" if dark else INK_MUTED
            if n == 0:
                ax.text(j, i, "·", ha="center", va="center", color="#b5b4b0", fontsize=7)
                continue
            ax.text(j, i - 0.15, f"{n}", ha="center", va="center", color=c_main, fontsize=7, fontweight="bold")
            ptxt = "<1%" if pct[i, j] < 0.5 else f"{pct[i, j]:.0f}%"
            ax.text(j, i + 0.25, ptxt, ha="center", va="center", color=c_sub, fontsize=5.5)
    ax.set_xticks(range(k), cm.columns)
    ax.set_yticks(range(k), cm.index)
    ax.tick_params(length=0, pad=2)
    for s in ax.spines.values():
        s.set_visible(False)
    if show_ylabel:
        ax.set_ylabel("Original (EHR)")
    if show_xlabel:
        ax.set_xlabel("Regenerated")
    ax.set_title(title, loc="center", pad=4, color=INK)


def title_for(name, cm, n_missing):
    n = int(cm.values.sum())
    changed = n - int(np.trace(cm.values))
    t = f"{name}  n={n}\n{changed} changed ({100 * changed / n:.1f}%)"
    return t + (f", {n_missing} missing" if n_missing else "")


def figure(df, panels, out_stem, ncols):
    stages = ["T", "N"]
    fig, axes = plt.subplots(2, ncols, figsize=(2.3 * ncols + 0.4, 4.9), constrained_layout=True)
    axes = np.atleast_2d(axes).reshape(2, ncols)
    for r, stage in enumerate(stages):
        for c, (key, name) in enumerate(panels):
            sub = df if key == "all" else df[df.split == key]
            cm, miss = matrix(sub, stage)
            title = f"{stage}-stage" + (f" · {name}" if key != "all" else "")
            draw(axes[r, c], cm, title, c == 0, r == 1)
    sm = mpl.cm.ScalarMappable(cmap=CMAP, norm=mpl.colors.Normalize(0, 100))
    cb = fig.colorbar(sm, ax=axes, shrink=0.45, aspect=22, pad=0.02)
    cb.set_label("Row percentage (share of original stage)", color=INK)
    cb.outline.set_visible(False)
    cb.ax.tick_params(length=0)
    for ext in ["pdf", "png"]:
        fig.savefig(f"{out_stem}.{ext}", dpi=400, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    print(f"wrote {out_stem}.pdf/.png")


def figure_horizontal(df, out_stem, width=3.5):
    """Pooled T and N side by side (single-column paper); equal cell size via width ratios 5:4."""
    fig = plt.figure(figsize=(width, 2.25))
    gs = fig.add_gridspec(2, 2, width_ratios=[len(LEVELS["T"]), len(LEVELS["N"])], height_ratios=[1, 0.045],
                          wspace=0.28, hspace=0.62)
    for c, stage in enumerate(["T", "N"]):
        ax = fig.add_subplot(gs[0, c])
        cm, _ = matrix(df, stage)
        draw(ax, cm, f"{stage}-stage", c == 0, True)
        ax.set_anchor("N")  # top-align the 5x5 and 4x4 matrices so the titles line up
    cax = fig.add_subplot(gs[1, :])
    sm = mpl.cm.ScalarMappable(cmap=CMAP, norm=mpl.colors.Normalize(0, 100))
    cb = fig.colorbar(sm, cax=cax, orientation="horizontal")
    cb.set_label("Row percentage (share of original stage)", color=INK, fontsize=6.5)
    cb.outline.set_visible(False)
    cb.ax.tick_params(length=0, labelsize=6)
    for ext in ["pdf", "png"]:
        fig.savefig(f"{out_stem}.{ext}", dpi=400, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    print(f"wrote {out_stem}.pdf/.png")


# ---- paper style (card layout, shared palette; same as the LOCO funnel figure)
FS = dict(ink="#1B2A41", muted="#667085", card="#F5F7FA", edge="#E1E6EE", gray="#9AA5B5", blue="#4C78A8")
CMAP_FS = LinearSegmentedColormap.from_list("fs_blue", ["#FFFFFF", "#DCE6F0", "#9DB6D3", FS["blue"], "#2C4A6E",
                                                         FS["ink"]])


def draw_styled(ax, cm, title, letter, note=""):
    counts = cm.values.astype(float)
    rows = counts.sum(1, keepdims=True)
    pct = np.divide(counts, rows, out=np.zeros_like(counts), where=rows > 0) * 100
    ax.imshow(pct, cmap=CMAP_FS, vmin=0, vmax=100, aspect="equal")
    k = len(cm)
    for i in range(k + 1):
        ax.axhline(i - 0.5, color=FS["card"], lw=1.6)
        ax.axvline(i - 0.5, color=FS["card"], lw=1.6)
    for i in range(k):
        if rows[i, 0] == 0:
            continue
        ax.add_patch(plt.Rectangle((i - 0.47, i - 0.47), 0.94, 0.94, fill=False, ec=FS["ink"], lw=0.9, zorder=3))
        for j in range(k):
            n = int(counts[i, j])
            dark = pct[i, j] >= 40
            if n == 0:
                ax.text(j, i, "·", ha="center", va="center", color=FS["gray"], fontsize=7)
                continue
            ax.text(j, i - 0.15, f"{n}", ha="center", va="center", color="white" if dark else FS["ink"],
                    fontsize=6.8, fontweight="bold")
            ptxt = "<1%" if pct[i, j] < 0.5 else f"{pct[i, j]:.0f}%"
            ax.text(j, i + 0.25, ptxt, ha="center", va="center", color="#E6ECF3" if dark else FS["muted"],
                    fontsize=5.3)
    ax.set_xticks(range(k), cm.columns)
    ax.set_yticks(range(k), cm.index)
    ax.tick_params(length=0, pad=2, colors=FS["muted"], labelsize=6.5)
    for s_ in ax.spines.values():
        s_.set_visible(False)
    ax.set_ylabel("Original (EHR)", color=FS["ink"], fontsize=6.8)
    ax.set_xlabel("Regenerated", color=FS["ink"], fontsize=6.8)
    ax.set_title(f"$\\bf{{{letter}}}$   {title}", loc="left", pad=13 if note else 5, color=FS["ink"], fontsize=7.5)
    if note:
        ax.text(0, 1.025, note, transform=ax.transAxes, ha="left", va="bottom", color=FS["muted"], fontsize=5.8)


def figure_styled(df, out_stem, width=3.6):
    """Pooled T and N side by side, card layout (rounded #F5F7FA cards, #E1E6EE edge) and the shared palette."""
    fig = plt.figure(figsize=(width, 2.45))
    gs = fig.add_gridspec(2, 2, width_ratios=[len(LEVELS["T"]), len(LEVELS["N"])], height_ratios=[1, 0.04],
                          wspace=0.55, hspace=0.75, left=0.12, right=0.98, top=0.86, bottom=0.12)
    axes = []
    for c, (stage, letter) in enumerate((("T", "a"), ("N", "b"))):
        ax = fig.add_subplot(gs[0, c])
        cm, _ = matrix(df, stage)
        n = int(cm.values.sum())
        changed = n - int(np.trace(cm.values))
        draw_styled(ax, cm, f"{stage} stage", letter, f"{100 * changed / n:.0f}% relabelled")
        ax.set_anchor("N")
        axes.append(ax)
    fig.canvas.draw()
    pos = [a.get_position() for a in axes]
    y0, y1 = min(p.y0 for p in pos), max(p.y1 for p in pos)
    for p in pos:  # equal-height cards; fixed margins for tick labels, axis labels and title
        fig.patches.append(mpl.patches.FancyBboxPatch(
            (p.x0 - 0.105, y0 - 0.15), p.width + 0.125, (y1 - y0) + 0.15 + 0.125,
            boxstyle="round,pad=0,rounding_size=0.02", transform=fig.transFigure, fc=FS["card"], ec=FS["edge"],
            lw=0.6, zorder=-10))
    cax = fig.add_subplot(gs[1, :])
    sm = mpl.cm.ScalarMappable(cmap=CMAP_FS, norm=mpl.colors.Normalize(0, 100))
    cb = fig.colorbar(sm, cax=cax, orientation="horizontal")
    cb.set_label("Row percentage (share of original stage)", color=FS["ink"], fontsize=6.3)
    cb.outline.set_visible(False)
    cb.ax.tick_params(length=0, labelsize=5.8, colors=FS["muted"])
    for ext in ["pdf", "png"]:
        fig.savefig(f"{out_stem}.{ext}", dpi=400, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    print(f"wrote {out_stem}.pdf/.png")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--table", default=str(HERE / "clinical_tnm_sources.csv"))
    ap.add_argument("--out_dir", default=str(HERE / "figures"))
    args = ap.parse_args()
    df = pd.read_csv(args.table)
    out = Path(args.out_dir)
    out.mkdir(parents=True, exist_ok=True)

    figure(df, SPLITS, out / "tn_confusion", ncols=3)
    figure(df, [("all", "All splits")], out / "tn_confusion_pooled_vertical", ncols=1)
    figure_horizontal(df, out / "tn_confusion_pooled")
    figure_styled(df, out / "tn_confusion_pooled_styled")

    rows = []
    for key, name in SPLITS + [("all", "All")]:
        sub = df if key == "all" else df[df.split == key]
        for stage in "TN":
            cm, miss = matrix(sub, stage)
            for o in cm.index:
                for g in cm.columns:
                    rows.append(dict(split=key, stage=stage, original=o, regenerated=g, count=int(cm.loc[o, g])))
    (HERE / "tables").mkdir(exist_ok=True)
    pd.DataFrame(rows).to_csv(HERE / "tables" / "tn_confusion_counts.csv", index=False)
    print(f"wrote {HERE / 'tables' / 'tn_confusion_counts.csv'}")


if __name__ == "__main__":
    main()
