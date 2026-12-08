#!/usr/bin/env python3
"""
Paper figure (full width): EHR vs regenerated TN confusion + inter-annotator example, one aligned layout.

  top row    : [a T confusion] [b N confusion] [c 3D delineations of both annotators]   (equal card heights)
  second row : [d node long axes vs the N cut-offs, both annotators]                    (full width)
  bottom line: colour bar of a/b (left), structure legend of c/d (right)

Everything is placed in inches, so card edges line up exactly (no LaTeX subfigure alignment needed).
Reuses the drawing code of plot_tn_confusion.py (draw_styled) and plot_annotation_diff.py (node_strip,
crop_render, paper palette). Needs the paper renders annotation_diff/<case>_<annotator>_3d_paper.png
(slurm_annotation_diff). Plotting only (no rendering), so it runs in seconds.

  python combined_tn_annotation.py [--case CHB-005] [--cell 0.28]
Output: figures/tn_confusion_annotation_<case>.{pdf,png}
"""
from __future__ import annotations

import argparse

import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

import plot_annotation_diff as A
import plot_tn_confusion as T

A.use_paper_style()
FS = T.FS


def card(fig, x0, y0, w, h):
    """Rounded card in inches."""
    W, H = fig.get_size_inches()
    fig.patches.append(mpl.patches.FancyBboxPatch(
        (x0 / W, y0 / H), w / W, h / H, boxstyle="round,pad=0,rounding_size=0.012", transform=fig.transFigure,
        fc=FS["card"], ec=FS["edge"], lw=0.6, zorder=-10))


def axes_in(fig, x0, y0, w, h):
    W, H = fig.get_size_inches()
    return fig.add_axes([x0 / W, y0 / H, w / W, h / H])


def title_in(fig, x, y, letter, text, fs=7.2):
    W, H = fig.get_size_inches()
    fig.text(x / W, y / H, f"$\\bf{{{letter}}}$   {text}", ha="left", va="top", fontsize=fs, color=FS["ink"])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--case", default="CHB-005")
    ap.add_argument("--table", default=str(T.HERE / "clinical_tnm_sources.csv"))
    ap.add_argument("--cell", type=float, default=0.28, help="confusion cell size (in); sets the top-row height")
    args = ap.parse_args()
    c = args.cell
    W = 7.2
    m, gap = 0.04, 0.08                          # outer margin, gap between cards
    pad_l, pad_t, pad_b, pad_r = 0.5, 0.3, 0.42, 0.1   # inside a confusion card: y labels, title, x labels
    top_h = pad_t + 5 * c + pad_b                # card height of the top row
    d_h = 0.82                                   # card d height
    foot = 0.42                                  # colour bar / legend line
    H = m + top_h + gap + d_h + foot
    fig = plt.figure(figsize=(W, H))

    # ---- a, b: confusion matrices (same cell size, top-aligned)
    df = pd.read_csv(args.table)
    y_top0 = H - m - top_h                      # bottom of the top-row cards
    x = m
    for stage, letter in (("T", "a"), ("N", "b")):
        k = len(T.LEVELS[stage])
        w = pad_l + k * c + pad_r
        card(fig, x, y_top0, w, top_h)
        ax = axes_in(fig, x + pad_l, y_top0 + pad_b + (5 - k) * c, k * c, k * c)
        cm, _ = T.matrix(df, stage)
        n = int(cm.values.sum())
        changed = n - int(np.trace(cm.values))
        T.draw_styled(ax, cm, "", letter)
        ax.set_title("", loc="left")  # the card carries the title
        ax.tick_params(labelsize=6)
        ax.set_ylabel("Original (EHR)", fontsize=6.4, color=FS["ink"], labelpad=1)
        ax.set_xlabel("Regenerated", fontsize=6.4, color=FS["ink"], labelpad=1)
        for t in ax.texts:  # cell text: a little smaller for the compact cells
            t.set_fontsize(6.2 if t.get_fontweight() == "bold" else 4.9)
        title_in(fig, x + 0.1, H - m - 0.07, letter, f"{stage} stage")
        W_, H_ = fig.get_size_inches()
        fig.text((x + w - 0.1) / W_, (H - m - 0.09) / H_, f"{100 * changed / n:.0f}% relabelled", ha="right",
                 va="top", fontsize=5.6, color=FS["muted"])
        x += w + gap

    # ---- c: 3D delineations of both annotators
    st = pd.read_csv(A.WORK / "stages.csv")
    rc = pd.read_csv(A.WORK / "rois.csv")
    sc, rcc = st[st.case == args.case], rc[rc.case == args.case]
    cw = W - m - x
    card(fig, x, y_top0, cw, top_h)
    title_in(fig, x + 0.1, H - m - 0.07, "c", f"{args.case}: two annotators")
    cap_h = 0.36
    half = (cw - 0.2) / 2
    for i, ann in enumerate(["annotator1", "annotator2"]):
        ax = axes_in(fig, x + 0.1 + i * half, y_top0 + cap_h, half, top_h - pad_t - cap_h - 0.02)
        ax.imshow(A.crop_render(A.WORK / f"{args.case}_{ann}_3d_paper.png"))
        ax.set_axis_off()
        s_ = sc[sc.annotator == ann].iloc[0]
        t = s_.T_rule.replace("T3 or T4", "T3/T4")
        ax.text(0.5, -0.02, f"{A.ANN_NAME[ann]}: {s_.n_nodes_roi} nodes", transform=ax.transAxes, ha="center",
                va="top", fontsize=6.0, color=FS["ink"])
        ax.text(0.5, -0.11, f"→ {t} {s_.N_rule_per_roi}", transform=ax.transAxes, ha="center", va="top",
                fontsize=6.0, fontweight="bold",
                color=A.C_NODE["gt60"] if s_.N_rule_per_roi == "N3" else FS["ink"])
        ax.text(0.03 if i == 0 else 0.97, 0.02, "R" if i == 0 else "L", transform=ax.transAxes,
                ha="left" if i == 0 else "right", fontsize=5.5, color=FS["muted"])

    # ---- d: node long axes vs the N cut-offs (full width)
    y_d0 = foot
    card(fig, m, y_d0, W - 2 * m, d_h)
    title_in(fig, m + 0.1, y_d0 + d_h - 0.07, "d", "N rule applied to each annotator's nodes")
    ax = axes_in(fig, m + 1.15, y_d0 + 0.3, W - 2 * m - 1.15 - 0.45, d_h - 0.3 - 0.2)
    ax.set_facecolor(FS["card"])
    A.node_strip(ax, sc, rcc, fs=6.0)
    ax.set_xlim(0, max(100, rcc.long_axis_mm.max() * 1.1))

    # ---- footer: colour bar (a, b) and structure legend (c, d)
    cax = axes_in(fig, m + 0.5, 0.2, 2.6, 0.06)
    cb = fig.colorbar(mpl.cm.ScalarMappable(cmap=T.CMAP_FS, norm=mpl.colors.Normalize(0, 100)), cax=cax,
                      orientation="horizontal")
    cb.outline.set_visible(False)
    cb.ax.tick_params(length=0, labelsize=5.4, colors=FS["muted"], pad=1)
    cb.set_label("a, b: row % (share of original stage)", fontsize=5.6, color=FS["ink"], labelpad=1)
    cax.xaxis.set_label_position("top")
    handles = [mpl.patches.Patch(color=A.C_GTVP, label="GTVp")] + \
              [mpl.patches.Patch(color=A.C_NODE[k], label=A.NODE_LABEL[k]) for k in ["le30", "30to60", "gt60"]]
    fig.legend(handles=handles, loc="center left", bbox_to_anchor=((m + 3.55) / W, 0.24 / H), ncol=4,
               frameon=False, fontsize=5.8, handlelength=1.0, handletextpad=0.4, columnspacing=1.0,
               labelcolor=FS["ink"])

    out = T.HERE / "figures" / f"tn_confusion_annotation_{args.case}"
    for ext in ["pdf", "png"]:
        fig.savefig(f"{out}.{ext}", dpi=400, facecolor="white")
    plt.close(fig)
    print(f"wrote {out}.pdf/.png  ({W:.1f} x {H:.2f} in)")


if __name__ == "__main__":
    main()
