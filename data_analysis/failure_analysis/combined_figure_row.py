#!/usr/bin/env python3
"""
One-row, card-styled version of fig_nodes_staging (combined_figure.py), without the false-positive panel:

  [a node detection sensitivity by GT node long axis]  [b T-stage errors | c N-stage errors]

Same inputs (analyze.py results folder); the original fig_nodes_staging is not touched.
  python combined_figure_row.py [--results out/results_ours_ep057]
Output: <results>/fig_nodes_staging_row.{pdf,png}
"""
import argparse
from pathlib import Path

import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
MAIN = ["ours", "team1", "team2"]
FS = dict(ink="#1B2A41", muted="#667085", card="#F5F7FA", edge="#E1E6EE", gray="#9AA5B5", grid="#E1E6EE")
COL = {"ours": "#4C78A8", "team1": "#E8833A", "team2": "#1B2A41"}
LAB = {"ours": "End-to-end", "team1": "1st place", "team2": "2nd place"}
SIZES = ["<10 mm", "10–20 mm", "20–30 mm", ">30 mm"]
CATS = ["Correct", "Correct despite mask", "T3↔T4 (not decidable from size)", "Classifier error (mask adequate)",
        "Segmentation-induced"]
SHADE = dict(zip(CATS, ["#2A9D8F", "#8AB17D", "#C9D1DC", "#E9C46A", "#E76F51"]))
TXT = dict(zip(CATS, ["white", FS["ink"], FS["ink"], FS["ink"], "white"]))
mpl.rcParams.update({"font.family": "sans-serif", "font.sans-serif": ["Arial", "Helvetica", "DejaVu Sans"],
                     "font.size": 6.2, "axes.edgecolor": FS["gray"], "axes.linewidth": 0.5,
                     "xtick.color": FS["muted"], "ytick.color": FS["muted"], "axes.labelcolor": FS["ink"],
                     "pdf.fonttype": 42, "ps.fonttype": 42, "legend.frameon": False})


def card(fig, x, y, w, h):
    W, H = fig.get_size_inches()
    fig.patches.append(mpl.patches.FancyBboxPatch(
        (x / W, y / H), w / W, h / H, boxstyle="round,pad=0,rounding_size=0.012", transform=fig.transFigure,
        fc=FS["card"], ec=FS["edge"], lw=0.6, zorder=-10))


def axes_in(fig, x, y, w, h):
    W, H = fig.get_size_inches()
    ax = fig.add_axes([x / W, y / H, w / W, h / H])
    ax.set_facecolor(FS["card"])
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    ax.tick_params(length=2, width=0.5, labelsize=5.8)
    return ax


def ftext(fig, x, y, s, **kw):
    W, H = fig.get_size_inches()
    return fig.text(x / W, y / H, s, **kw)


def title(fig, x, y, letter, text):
    ftext(fig, x, y, f"$\\bf{{{letter}}}$   {text}", ha="left", va="top", fontsize=7.2, color=FS["ink"])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--results", default=str(HERE / "out" / "results_ours_ep057"))
    args = ap.parse_args()
    R = Path(args.results)
    S = pd.read_csv(R / "B6_node_sensitivity.csv")
    D = pd.read_csv(R / "B5_error_decomposition.csv")

    W, H = 7.2, 2.05
    m, gap = 0.04, 0.08
    aw = 2.3                                    # card a width
    fig = plt.figure(figsize=(W, H))
    y0, ch = m, H - 2 * m

    # ---- a: sensitivity by node size
    card(fig, m, y0, aw, ch)
    title(fig, m + 0.08, y0 + ch - 0.05, "a", "Node detection")
    ax = axes_in(fig, m + 0.42, y0 + 0.42, aw - 0.42 - 0.1, ch - 0.42 - 0.3)
    x = np.arange(len(SIZES))
    nn = S[S.method == "ours"].set_index("size").n_nodes
    for j, k in enumerate(MAIN):
        s = S[(S.method == k) & S["size"].isin(SIZES)].set_index("size").reindex(SIZES)
        ax.errorbar(x + (j - 1) * 0.09, s.sensitivity, yerr=[s.sensitivity - s.lo, s.hi - s.sensitivity],
                    fmt="-o", ms=2.8, lw=1.0, color=COL[k], elinewidth=0.6, capsize=0, label=LAB[k], zorder=3)
    ax.set_xticks(x)
    ax.set_xticklabels([f"{l}\n(n={int(nn[l])})" for l in SIZES], fontsize=5.4)
    ax.set_ylim(0, 1.02)
    ax.set_xlim(-0.35, len(SIZES) - 0.65)
    ax.grid(axis="y", color=FS["grid"], lw=0.5, zorder=0)
    ax.set_axisbelow(True)
    ax.set_ylabel("Sensitivity", fontsize=6.2, labelpad=2)
    ax.set_xlabel("Ground-truth node long axis", fontsize=6.2, labelpad=2)
    ax.legend(fontsize=5.6, loc="lower right", handlelength=1.4, labelcolor=FS["ink"])

    # ---- b, c: error decomposition (one card)
    bx = m + aw + gap
    bw = W - m - bx
    card(fig, bx, y0, bw, ch)
    lab_w, inner, pad_r = 0.55, 0.24, 0.12
    pw = (bw - lab_w - inner - pad_r) / 2
    leg_h = 0.3                                  # category legend at the bottom of the card
    ay, ah = y0 + leg_h + 0.27, ch - leg_h - 0.27 - 0.3
    for c, (stage, letter) in enumerate((("T", "b"), ("N", "c"))):
        x0 = bx + lab_w + c * (pw + inner)
        title(fig, x0 - (lab_w - 0.08 if c == 0 else 0), y0 + ch - 0.05, letter, f"{stage}-stage errors")
        ax = axes_in(fig, x0, ay, pw, ah)
        for j, k in enumerate(MAIN):
            left = 0
            for cat in CATS:
                v = D[(D.method == k) & (D.stage == stage) & (D.category == cat)].pct.sum()
                if v == 0:
                    continue
                ax.barh(j, v, left=left, color=SHADE[cat], edgecolor=FS["card"], lw=0.8, height=0.64)
                if v >= 4:
                    ax.text(left + v / 2, j, f"{v:.0f}", ha="center", va="center", fontsize=5.3 if v >= 8 else 4.6,
                            color=TXT[cat])
                left += v
        ax.set_yticks(range(3))
        ax.set_yticklabels([LAB[k] for k in MAIN] if c == 0 else [], fontsize=6, color=FS["ink"])
        ax.tick_params(axis="y", length=0)
        ax.spines["left"].set_visible(False)
        ax.invert_yaxis()
        ax.set_xlim(0, 100)
        ax.set_xticks([0, 25, 50, 75, 100])
        ax.set_xlabel("% of test patients (n = 281)", fontsize=6.2, labelpad=2)
    hs = [mpl.patches.Patch(color=SHADE[c], label=c) for c in CATS]
    fig.legend(handles=hs, ncol=3, fontsize=5.5, loc="center", labelcolor=FS["ink"], handlelength=1.0,
               handletextpad=0.4, columnspacing=1.0, borderaxespad=0,
               bbox_to_anchor=((bx + bw / 2) / W, (y0 + leg_h / 2 + 0.01) / H))

    out = R / "fig_nodes_staging_row"
    for ext in ("pdf", "png"):
        fig.savefig(f"{out}.{ext}", dpi=400, facecolor="white")
    plt.close(fig)
    print(f"wrote {out}.pdf/.png  ({W} x {H} in)")


if __name__ == "__main__":
    main()
