#!/usr/bin/env python3
"""
One qualitative figure per task, end-to-end (ep57) vs the two top modular teams, same drawing style as C10
(case_figure.py). Each figure has two rows: one case where the modular pipelines win, one where end-to-end wins.

  segmentation  modular better : CHUB-027  (GTVp Dice 0.40 vs 0.89/0.92, GTVn 0.04 vs 0.74/0.71)
                end-to-end better: USZ-076 (C10 row a; both teams segment the wrong structure as primary)
  N staging     modular right  : USZ-053   (all masks Dice ~0.85; ours' own mask implies N3, classifier says N2)
                end-to-end right: USZ-065  (C10 row e; every mask implies N2, node 52-59 mm; ours says N3)

  python task_figures.py --preset v2       # or v1, v2_ext (4 rows); --seg/--stage "title|PatientID|kind" ...
  python task_figures.py --seg CHUB-027 USZ-076 --stage USZ-053 USZ-065
Output: out/results_ours_ep057/fig_task_{segmentation,staging}.{pdf,png}
"""
from __future__ import annotations

import argparse
import textwrap

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

import case_figure as C
from scipy.ndimage import label as cc_label

OURS = "ours_ep057"
METHODS = [OURS, "team1", "team2"]
NAME = {OURS: "End-to-end", "team1": "1st place (modular)", "team2": "2nd place (modular)"}
OK, BAD = "✓", "✗"


def focus(kind, img):
    """kind: 'primary' / 'node' (largest GT structure) or 'pred_node:<method>' (largest predicted node component,
    for node-negative patients with false-positive nodes)."""
    gt = img["gt"]

    def best(mask):
        z = int(mask.sum((1, 2)).argmax())
        yx = np.argwhere(mask[z]).mean(0)
        return z, int(yx[0]), int(yx[1])
    if kind.startswith("pred_node:"):
        cc, n = cc_label(img["masks"][kind.split(":", 1)[1]] == 2)
        if n:
            return best(cc == int(np.bincount(cc.ravel())[1:].argmax()) + 1)
        kind = "primary"
    return best(gt == 1) if kind == "primary" else best(gt == 2)


def half_width(img, z, cy, cx, sp, lab):
    """Half field of view (px): 55 mm, enlarged so the focused structure fits with a 10 mm margin."""
    half = int(round(55 / sp))
    yx = np.argwhere(img["gt"][z] == lab)
    if len(yx):
        ext = np.abs(yx - [cy, cx]).max() + int(round(10 / sp))
        half = max(half, int(ext))
    return half


def seg_text(pid, P, W):
    p = P.loc[pid]
    lines = [(f"GT {p.T_true} {p.N_true} · GTVp {p.gtvp_ml:.1f} ml · GTVn {p.gtvn_ml:.1f} ml "
              f"({int(p.gt_n_nodes)} node{'s' if p.gt_n_nodes != 1 else ''})", C.INK, "normal")]
    for m in METHODS:
        w = W[m].loc[pid]
        dn = "–" if np.isnan(w.d_GTVn) else f"{w.d_GTVn:.2f}"
        nml = w.GTVn_pred * p.vox_ml
        lines.append((f"{NAME[m]}: Dice GTVp {w.d_GTVp:.2f} · GTVn {dn}", C.COL[m], "bold"))
        lines.append((f"   predicted GTVn {nml:.1f} ml in {int(w.pred_n_nodes)} component"
                      f"{'s' if w.pred_n_nodes != 1 else ''} → N {w.N_pred}", C.COL[m], "normal"))
    return lines


def stage_text(pid, P, W):
    p = P.loc[pid]
    gsize = "no nodes" if np.isnan(p.gt_node_max_long_mm) else f"largest node {p.gt_node_max_long_mm:.0f} mm"
    lines = [(f"GT {p.N_true} · {gsize}", C.INK, "normal")]
    for m in METHODS:
        w = W[m].loc[pid]
        mark = OK if w.N_pred == p.N_true else BAD
        lines.append((f"{NAME[m]}: predicted {w.N_pred} {mark}", C.COL[m], "bold"))
        size = ("no nodes" if not w.pred_n_nodes or np.isnan(w.pred_node_max_long_mm)
                else f"largest node {w.pred_node_max_long_mm:.0f} mm")
        dn = "" if np.isnan(w.d_GTVn) else f" · Dice GTVn {w.d_GTVn:.2f}"
        lines.append((f"   own mask: {w.pred_N_rule} ({size}){dn}", C.COL[m], "normal"))
    return lines


def draw(rows, P, W, text_fn, out, caption):
    n = len(rows)
    fig, axes = plt.subplots(n, 5, figsize=(7.2, 1.5 * n), gridspec_kw={"width_ratios": [1, 1, 1, 1, 1.35]})
    axes = np.atleast_2d(axes)
    for r, (title, pid, kind) in enumerate(rows):
        img = C.load_case(pid, METHODS)
        z, cy, cx = focus(kind, img)
        sp = img["sp"][0]
        half = half_width(img, z, cy, cx, sp, 1 if kind == "primary" else 2)
        ys, xs = slice(max(cy - half, 0), cy + half), slice(max(cx - half, 0), cx + half)
        ct = np.clip((img["ct"][z, ys, xs] - (40 - 200)) / 400, 0, 1)
        gt = img["gt"][z, ys, xs]
        for c in range(4):
            ax = axes[r, c]
            ax.imshow(ct, cmap="gray", vmin=0, vmax=1, interpolation="bilinear")
            if c == 0:
                pet = img["pet"][z, ys, xs]
                hi = np.percentile(img["pet"][z], 99.7) or 1
                ax.imshow(np.ma.masked_less(pet / hi, 0.15), cmap="inferno", vmin=0, vmax=1, alpha=0.55,
                          interpolation="bilinear")
                C.contour(ax, gt == 1, "white", 0.9)
                C.contour(ax, gt == 2, "white", 0.9, (0, (2, 1)))
            else:
                m = METHODS[c - 1]
                pr = img["masks"][m][z, ys, xs]
                C.contour(ax, gt == 1, "white", 0.5)
                C.contour(ax, gt == 2, "white", 0.5, (0, (2, 1)))
                C.contour(ax, pr == 1, C.COL[m], 1.1)
                C.contour(ax, pr == 2, C.COL[m], 1.1, (0, (2, 1)))
            ax.set_xticks([]); ax.set_yticks([])
            for s in ax.spines.values():
                s.set_visible(False)
            if r == 0:
                ax.set_title("PET/CT · ground truth" if c == 0 else NAME[METHODS[c - 1]], fontsize=6.3,
                             color=C.INK if c == 0 else C.COL[METHODS[c - 1]])
        axes[r, 0].plot([4, 4 + 20 / sp], [ct.shape[0] - 5] * 2, color="white", lw=1.2)
        axes[r, 0].set_ylabel(f"({'abcdefghij'[r]}) {pid}", fontsize=6, color=C.INK, labelpad=2)
        ax = axes[r, 4]
        ax.axis("off")
        lines = [(title, C.INK, "bold")] + text_fn(pid, P, W)
        step = 0.82 / max(len(lines) - 1, 1) if len(lines) > 5 else 0.16
        for i, (t, col, fw) in enumerate(lines):
            ax.text(0.0, 0.95 - i * step, t, transform=ax.transAxes, fontsize=5.4, color=col, fontweight=fw,
                    va="top")
    fig.subplots_adjust(wspace=0.03, hspace=0.06)
    y0 = axes[-1, 0].get_position().y0
    fig.text(0.125, y0 - 0.02, "\n".join(textwrap.wrap(caption, 165)), fontsize=5.3, color=C.MUTED, va="top")
    for ext in ("pdf", "png"):
        fig.savefig(out.with_suffix(f".{ext}"), dpi=400, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    print(f"wrote {out}.pdf/.png")


SEG_V1 = [("Segmentation: modular pipelines better", "CHUB-027", "primary"),
          ("Segmentation: end-to-end better", "USZ-076", "primary")]
STAGE_V1 = [("N staging: modular pipelines right", "USZ-053", "node"),
            ("N staging: end-to-end right", "USZ-065", "node")]


SEG_V2 = [("Modular better: false-positive node removed", "CHUB-083", "pred_node:ours_ep057"),
          ("End-to-end better: 1st place outputs no GTVn", "CHUB-039", "node")]
SEG_V2_EXT = [SEG_V2[0],
              ("Modular better: end-to-end splits primary into GTVp + GTVn", "CHUN-025", "pred_node:ours_ep057"),
              SEG_V2[1],
              ("End-to-end better: modular pipelines mislabel the primary", "USZ-076", "primary")]
STAGE_V2 = [("Modular right: end-to-end labels part of the node as GTVp", "CHUB-030", "node"),
            ("End-to-end right: modular N0 although the node is visible", "CHUB-060", "node")]
STAGE_V2_EXT = [STAGE_V2[0],
                ("Modular right: end-to-end under-segments the N3 node", "USZ-079", "node"),
                STAGE_V2[1],
                ("End-to-end right: node just above the 60 mm N3 cut-off", "USZ-065", "node")]
PRESETS = {"v1": (SEG_V1, STAGE_V1), "v2": (SEG_V2, STAGE_V2), "v2_ext": (SEG_V2_EXT, STAGE_V2_EXT)}


def parse(rows):
    """'title|PatientID|kind' strings -> tuples."""
    return [tuple(r.split("|")) for r in rows]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seg", nargs="+", help="'title|PatientID|kind' rows (kind: primary, node, pred_node:<method>)")
    ap.add_argument("--stage", nargs="+", help="same format as --seg")
    ap.add_argument("--preset", default="v2", choices=list(PRESETS), help="named case sets (ignored rows given)")
    ap.add_argument("--tag", default=None, help="suffix of the output files (default: _<preset>)")
    args = ap.parse_args()
    P, W, _, _ = C.tables(OURS)
    out = C.OUT / "results_ours_ep057"
    out.mkdir(parents=True, exist_ok=True)
    base = ("White: ground truth; colour: prediction; solid = GTVp, dashed = GTVn. Bar = 20 mm; field of view "
            "≥110 mm.")
    seg = parse(args.seg) if args.seg else PRESETS[args.preset][0]
    stage = parse(args.stage) if args.stage else PRESETS[args.preset][1]
    args.tag = f"_{args.preset}" if args.tag is None else args.tag
    draw(seg, P, W, seg_text, out / f"fig_task_segmentation{args.tag}",
         base + " Axial slice through the largest structure that shows the difference (ground-truth primary or "
                "node, or the largest predicted node in node-negative patients).")
    draw(stage, P, W, stage_text, out / f"fig_task_staging{args.tag}",
         base + " Axial slice with the largest ground-truth node (largest predicted node in node-negative "
                "patients). \"Own mask\" = N implied by applying the challenge N rule to that method's predicted mask.")


if __name__ == "__main__":
    main()
