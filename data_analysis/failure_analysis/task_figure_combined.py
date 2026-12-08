#!/usr/bin/env python3
"""
Compact paper figure: the v2 segmentation and N-staging cases of task_figures.py in one card layout
(palette of the other paper figures). The old fig_task_{segmentation,staging}_v2 files are left untouched.

  [a Segmentation card]  [b N staging card]       each: 2 cases x (PET/CT·GT | End-to-end | 1st | 2nd)
  The per-method numbers sit directly under each panel instead of a separate text column.

Crops are cached in out/results_ours_ep057/task_combined_crops.npz (first run reads the 4 volumes, later runs
only plot; --recache to rebuild).
  python task_figure_combined.py
Output: out/results_ours_ep057/fig_task_combined_v2.{pdf,png}
"""
from __future__ import annotations

import argparse

import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.lines import Line2D

import case_figure as C
import task_figures as TF

FS = dict(ink="#1B2A41", muted="#667085", card="#F5F7FA", edge="#E1E6EE", gray="#9AA5B5")
OURS = TF.OURS
METHODS = TF.METHODS
COL = C.COL
HEAD = {OURS: "End-to-end", "team1": "1st place", "team2": "2nd place"}
OK, BAD = "✓", "✗"
# --palette style: contours in the shared style (radiologist = lime, AI = cyan, same for every method),
# text in ink, correct / wrong N in the tier teal / coral. --palette method: one colour per method (as in
# fig_nodes_staging).
STYLE = dict(gt="#B8F23C", ai="#19D3F3", ok="#2A9D8F", bad="#E76F51")
PAL = {"mode": "method"}

SEG = [("Modular better: no false-positive node", "CHUB-083", "pred_node:ours_ep057"),
       ("End-to-end better: 1st place misses all nodes", "CHUB-039", "node")]
STAGE = [("Modular right: end-to-end labels part of the node GTVp", "CHUB-030", "node"),
         ("End-to-end right: modular N0 despite a visible node", "CHUB-060", "node")]


# ------------------------------------------------------------------------------------------- data
def crop(pid, kind):
    img = C.load_case(pid, METHODS)
    z, cy, cx = TF.focus(kind, img)
    sp = img["sp"][0]
    half = TF.half_width(img, z, cy, cx, sp, 1 if kind == "primary" else 2)
    ys, xs = slice(max(cy - half, 0), cy + half), slice(max(cx - half, 0), cx + half)
    d = dict(ct=np.clip((img["ct"][z, ys, xs] - (40 - 200)) / 400, 0, 1), gt=img["gt"][z, ys, xs],
             sp=np.float32(sp))
    hi = np.percentile(img["pet"][z], 99.7) or 1
    d["pet"] = img["pet"][z, ys, xs] / hi
    for m in METHODS:
        d[m] = img["masks"][m][z, ys, xs]
    return d


def load_crops(path, recache):
    rows = SEG + STAGE
    if path.exists() and not recache:
        f = np.load(path)
        return {pid: {k.split("|", 1)[1]: f[k] for k in f.files if k.startswith(pid + "|")} for _, pid, _ in rows}
    out, flat = {}, {}
    for _, pid, kind in rows:
        out[pid] = crop(pid, kind)
        flat.update({f"{pid}|{k}": v for k, v in out[pid].items()})
    np.savez_compressed(path, **flat)
    return out


# ------------------------------------------------------------------------------------------- text
def seg_lines(pid, P, W):
    """[(line1, line2)] for the GT panel + each method; short."""
    p = P.loc[pid]
    nn = int(p.gt_n_nodes)
    res = [(f"{p.T_true} {p.N_true}", f"{nn} node{'s' if nn != 1 else ''}")]
    for m in METHODS:
        w = W[m].loc[pid]
        dn = "–" if np.isnan(w.d_GTVn) else f"{w.d_GTVn:.2f}"
        k = int(w.pred_n_nodes)
        res.append((f"{w.d_GTVp:.2f} / {dn}", f"{k} node{'s' if k != 1 else ''} → {w.N_pred}"))
    return res


def stage_lines(pid, P, W):
    p = P.loc[pid]
    size = "no nodes" if np.isnan(p.gt_node_max_long_mm) else f"{p.gt_node_max_long_mm:.0f} mm"
    res = [(f"{p.N_true}", size)]
    for m in METHODS:
        w = W[m].loc[pid]
        mark = OK if w.N_pred == p.N_true else BAD
        sz = ("no nodes" if not w.pred_n_nodes or np.isnan(w.pred_node_max_long_mm)
              else f"{w.pred_node_max_long_mm:.0f} mm")
        res.append((f"{w.N_pred} {mark}", f"mask {w.pred_N_rule} · {sz}"))
    return res


# ------------------------------------------------------------------------------------------- layout
def inch_axes(fig, x, y, w, h):
    W, H = fig.get_size_inches()
    return fig.add_axes([x / W, y / H, w / W, h / H])


def card(fig, x, y, w, h):
    W, H = fig.get_size_inches()
    fig.patches.append(mpl.patches.FancyBboxPatch(
        (x / W, y / H), w / W, h / H, boxstyle="round,pad=0,rounding_size=0.012", transform=fig.transFigure,
        fc=FS["card"], ec=FS["edge"], lw=0.6, zorder=-10))


def ftext(fig, x, y, s, **kw):
    W, H = fig.get_size_inches()
    return fig.text(x / W, y / H, s, **kw)


def panel(ax, d, c):
    ax.imshow(d["ct"], cmap="gray", vmin=0, vmax=1, interpolation="bilinear")
    gt = d["gt"]
    if c == 0:
        ax.imshow(np.ma.masked_less(d["pet"], 0.15), cmap="inferno", vmin=0, vmax=1, alpha=0.55,
                  interpolation="bilinear")
        gc = STYLE["gt"] if PAL["mode"] == "style" else "white"
        C.contour(ax, gt == 1, gc, 0.8)
        C.contour(ax, gt == 2, gc, 0.8, (0, (2, 1)))
        sp = float(d["sp"])
        ax.plot([4, 4 + 20 / sp], [gt.shape[0] - 5] * 2, color="white", lw=1.0, solid_capstyle="butt")
    else:
        m = METHODS[c - 1]
        sty = PAL["mode"] == "style"
        gc, pc = (STYLE["gt"], STYLE["ai"]) if sty else ("white", COL[m])
        C.contour(ax, gt == 1, gc, 0.5 if sty else 0.45)
        C.contour(ax, gt == 2, gc, 0.5 if sty else 0.45, (0, (2, 1)))
        C.contour(ax, d[m] == 1, pc, 0.9)
        C.contour(ax, d[m] == 2, pc, 0.9, (0, (2, 1)))
    ax.set_xticks([]); ax.set_yticks([])
    for s in ax.spines.values():
        s.set_visible(False)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--recache", action="store_true")
    ap.add_argument("--img", type=float, default=0.80, help="image panel size (in)")
    ap.add_argument("--palette", default="method", choices=["method", "style"])
    args = ap.parse_args()
    PAL["mode"] = args.palette
    sty = args.palette == "style"
    out_dir = C.OUT / "results_ours_ep057"
    crops = load_crops(out_dir / "task_combined_crops.npz", args.recache)
    P, W, _, _ = C.tables(OURS)

    s = args.img
    m, gap = 0.04, 0.08
    g = 0.03                                     # gap between image panels
    lab_w, pad_r = 0.17, 0.06                    # row label (patient id), right padding
    head_h, colh = 0.2, 0.13                     # card title, column-name line
    rt_h, txt_h, row_gap = 0.12, 0.22, 0.05      # row title, two text lines under panels, between rows
    cw = lab_w + 4 * s + 3 * g + pad_r
    row_h = rt_h + s + txt_h
    ch = head_h + colh + 2 * row_h + row_gap + 0.03
    foot = 0.2
    Wf = 2 * m + 2 * cw + gap
    Hf = m + ch + foot
    fig = plt.figure(figsize=(Wf, Hf))

    for k, (letter, name, rows, fn) in enumerate((("a", "Segmentation", SEG, seg_lines),
                                                   ("b", "N staging", STAGE, stage_lines))):
        x0 = m + k * (cw + gap)
        y0 = foot
        card(fig, x0, y0, cw, ch)
        top = y0 + ch
        ftext(fig, x0 + 0.08, top - 0.05, f"$\\bf{{{letter}}}$   {name}", ha="left", va="top", fontsize=7.2,
              color=FS["ink"])
        note = "Dice GTVp / GTVn" if letter == "a" else "predicted N (own-mask N)"
        ftext(fig, x0 + cw - 0.08, top - 0.07, note, ha="right", va="top", fontsize=5.4, color=FS["muted"])
        y = top - head_h
        for c in range(4):
            xc = x0 + lab_w + c * (s + g) + s / 2
            ftext(fig, xc, y - 0.01, "PET/CT · GT" if c == 0 else HEAD[METHODS[c - 1]], ha="center", va="top",
                  fontsize=5.9, color=FS["ink"] if c == 0 or sty else COL[METHODS[c - 1]],
                  fontweight="normal" if c == 0 else "bold")
        y -= colh
        for r, (title, pid, _) in enumerate(rows):
            ftext(fig, x0 + lab_w, y - 0.005, title, ha="left", va="top", fontsize=5.7, color=FS["ink"],
                  fontstyle="italic")
            yi = y - rt_h - s                    # bottom of the image row
            ftext(fig, x0 + lab_w - 0.04, yi + s / 2, pid, ha="center", va="center", rotation=90, fontsize=5.5,
                  color=FS["muted"])
            lines = fn(pid, P, W)
            for c in range(4):
                xi = x0 + lab_w + c * (s + g)
                panel(inch_axes(fig, xi, yi, s, s), crops[pid], c)
                col = FS["ink"] if c == 0 or sty else COL[METHODS[c - 1]]
                l1, l2 = lines[c]
                c1 = (STYLE["ok"] if OK in l1 else STYLE["bad"] if BAD in l1 else col) if sty else col
                ftext(fig, xi + s / 2, yi - 0.025, l1, ha="center", va="top", fontsize=5.6, color=c1,
                      fontweight="bold")
                ftext(fig, xi + s / 2, yi - 0.115, l2, ha="center", va="top", fontsize=5.0,
                      color=FS["muted"] if sty and c else col)
            y -= row_h + row_gap

    hs = [Line2D([], [], color=FS["gray"], lw=1.0, label="GTVp"),
          Line2D([], [], color=FS["gray"], lw=1.0, ls=(0, (2, 1)), label="GTVn")]
    if sty:
        hs += [Line2D([], [], color=STYLE["gt"], lw=1.4, label="ground truth"),
               Line2D([], [], color=STYLE["ai"], lw=1.4, label="prediction")]
    else:
        hs += [Line2D([], [], color="white", lw=1.4, path_effects=[mpl.patheffects.withStroke(
                   linewidth=2.2, foreground=FS["gray"])], label="ground truth"),
               Line2D([], [], color=COL[OURS], lw=1.4, label="prediction (method color)")]
    fig.legend(handles=hs, loc="center left", bbox_to_anchor=((m + 0.1) / Wf, (foot / 2) / Hf), ncol=4,
               frameon=False, fontsize=5.6, handlelength=1.8, handletextpad=0.4, columnspacing=1.2,
               labelcolor=FS["ink"])
    ftext(fig, Wf - m - 0.08, foot / 2, "bar = 20 mm", ha="right", va="center", fontsize=5.6, color=FS["muted"])

    out = out_dir / ("fig_task_combined_v2" + ("_style" if sty else ""))
    for ext in ("pdf", "png"):
        fig.savefig(f"{out}.{ext}", dpi=400, facecolor="white")
    plt.close(fig)
    print(f"wrote {out}.pdf/.png  ({Wf:.2f} x {Hf:.2f} in)")


if __name__ == "__main__":
    import matplotlib.patheffects  # noqa: F401  (Line2D path effects)
    main()
