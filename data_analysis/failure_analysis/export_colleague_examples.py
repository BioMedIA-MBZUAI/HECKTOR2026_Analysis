#!/usr/bin/env python3
"""
Export 2 clean axial examples for a colleague: CT with GTVp+GTVn, ground truth vs prediction.

Each figure is one patient, one axial slice (chosen so BOTH structures are visible), cropped
to a head-neck field of view. Two panels: Ground truth | Prediction.
"""
from __future__ import annotations

import json
from pathlib import Path

import matplotlib as mpl
import matplotlib.patheffects as pe
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import SimpleITK as sitk

import extract_cases as X

HERE = Path(__file__).resolve().parent
OUT = HERE / "out" / "colleague_examples"
METHOD = "ours"  # submitted best_challenge_ep224
FOV_MM = 120     # tight head-neck crop
PAD_MM = 12      # margin around anatomy / lesions
SCALE_MM = 20

mpl.rcParams.update({
    "font.family": "sans-serif",
    "font.sans-serif": ["DejaVu Sans", "Arial", "Helvetica"],
    "font.size": 10,
    "pdf.fonttype": 42,
})

# Distinct, print-friendly colours
C_GTVP = "#E85D04"   # orange — primary tumour
C_GTVN = "#0077B6"   # blue — nodes


def load(pid: str):
    man = {c["patient_id"]: c for c in json.loads((X.ARCHIVE / "manifest.json").read_text())["cases"]}[pid]
    gt_img = sitk.DICOMOrient(sitk.ReadImage(str(X.GT_DIR / pid / "images/head-neck-tumor-segmentation/output.mha")), "LPS")

    def on(img, interp, default, pix):
        return sitk.GetArrayFromImage(sitk.Resample(img, gt_img, sitk.Transform(), interp, default, pix))

    up = X.ARCHIVE / man["upload_dir"] / "images"
    ct = on(sitk.ReadImage(str(up / "ct" / man["ct_image_name"])), sitk.sitkLinear, -1000.0, sitk.sitkFloat32)
    d, pat, _, _ = X.METHODS[METHOD]
    pred = on(sitk.ReadImage(str(d / pat.format(pid))), sitk.sitkNearestNeighbor, 0, sitk.sitkUInt8)
    gt = sitk.GetArrayFromImage(gt_img)
    return dict(ct=ct, gt=gt, pred=pred, sp=gt_img.GetSpacing())  # sp = (x,y,z) mm


def pick_slice(gt: np.ndarray):
    """Axial slice where both GTVp and GTVn are present; maximise the smaller of the two areas."""
    p = (gt == 1).sum((1, 2))
    n = (gt == 2).sum((1, 2))
    both = np.minimum(p, n)
    if both.max() == 0:
        return None
    z = int(both.argmax())
    # crop centre = centroid of the union on that slice
    yx = np.argwhere((gt[z] == 1) | (gt[z] == 2))
    cy, cx = yx.mean(0)
    return z, int(cy), int(cx), int(p[z]), int(n[z])


def soft_tissue(ct_slice):
    # window centre 40, width 350 — typical head-neck soft tissue
    return np.clip((ct_slice - (40 - 175)) / 350, 0, 1)


def crop_box(ct_z, gt_z, sp):
    """Fixed square FOV centred on GTVp+GTVn (not the whole body — body bbox includes table/arms)."""
    sx, sy = float(sp[0]), float(sp[1])
    H, W = ct_z.shape
    les = (gt_z == 1) | (gt_z == 2)
    if les.any():
        ys, xs = np.where(les)
        cy, cx = float(ys.mean()), float(xs.mean())
    else:
        cy, cx = H / 2, W / 2
    side = int(round(FOV_MM / min(sx, sy)))
    half = side / 2
    y0 = int(round(cy - half)); y1 = y0 + side
    x0 = int(round(cx - half)); x1 = x0 + side
    if y0 < 0: y1 -= y0; y0 = 0
    if x0 < 0: x1 -= x0; x0 = 0
    if y1 > H: y0 -= y1 - H; y1 = H
    if x1 > W: x0 -= x1 - W; x1 = W
    y0, x0 = max(y0, 0), max(x0, 0)
    return slice(y0, y1), slice(x0, x1)


def contour(ax, m, color, lw=1.8, ls="-"):
    if m.any():
        ax.contour(m.astype(float), levels=[0.5], colors=[color], linewidths=lw, linestyles=[ls])


def _in_slice_labels(ax, h, w):
    """White GTVp / GTVn key only (no title, no scale bar) — panel is usable alone."""
    stroke = [pe.withStroke(linewidth=2.6, foreground="black")]
    x_line0, x_line1 = 0.78 * w, 0.96 * w
    y1, y2 = 0.05 * h, 0.11 * h
    ax.plot([x_line0, x_line1], [y1, y1], color=C_GTVP, lw=2.6, solid_capstyle="butt")
    ax.text(x_line0 - 0.02 * w, y1, "GTVp", color="white", fontsize=10, fontweight="bold",
            ha="right", va="center", path_effects=stroke)
    ax.plot([x_line0, x_line1], [y2, y2], color=C_GTVN, lw=2.6, ls=(0, (3, 1.4)), solid_capstyle="butt")
    ax.text(x_line0 - 0.02 * w, y2, "GTVn", color="white", fontsize=10, fontweight="bold",
            ha="right", va="center", path_effects=stroke)


def _render_panel(ax, ct, m, sx):
    h, w = ct.shape
    ax.imshow(ct, cmap="gray", vmin=0, vmax=1, interpolation="bilinear", aspect="equal")
    contour(ax, m == 1, C_GTVP, lw=2.2)
    contour(ax, m == 2, C_GTVN, lw=2.2, ls=(0, (3, 1.5)))
    ax.set_xticks([]); ax.set_yticks([])
    for s in ax.spines.values():
        s.set_visible(False)
    _in_slice_labels(ax, h, w)


def draw_one(pid: str, meta: dict, out_stem: Path):
    img = load(pid)
    z, cy, cx, ap, an = pick_slice(img["gt"])
    sx = img["sp"][0]
    ys, xs = crop_box(img["ct"][z], img["gt"][z], img["sp"])

    ct = soft_tissue(img["ct"][z, ys, xs])
    gt = img["gt"][z, ys, xs]
    pr = img["pred"][z, ys, xs]
    h, w = ct.shape
    # physical size keeps mm aspect; figure size ~ matches crop
    side_in = 3.4

    OUT.mkdir(parents=True, exist_ok=True)

    # side-by-side (no gap)
    fig, axes = plt.subplots(1, 2, figsize=(2 * side_in, side_in))
    fig.subplots_adjust(left=0, right=1, top=1, bottom=0, wspace=0.0)
    for ax, m in zip(axes, (gt, pr)):
        _render_panel(ax, ct, m, sx)
    for ext in ("png", "pdf"):
        fig.savefig(out_stem.with_suffix(f".{ext}"), dpi=300, bbox_inches="tight",
                    pad_inches=0, facecolor="white")
    plt.close(fig)

    # single slices (what you will send)
    for tag, m in (("gt", gt), ("pred", pr)):
        fig, ax = plt.subplots(figsize=(side_in, side_in))
        fig.subplots_adjust(left=0, right=1, top=1, bottom=0)
        _render_panel(ax, ct, m, sx)
        stem = out_stem.parent / f"{out_stem.name}_{tag}"
        fig.savefig(stem.with_suffix(".png"), dpi=300, bbox_inches="tight",
                    pad_inches=0, facecolor="white")
        fig.savefig(stem.with_suffix(".pdf"), dpi=300, bbox_inches="tight",
                    pad_inches=0, facecolor="white")
        plt.close(fig)
    print(f"wrote {out_stem}.png/.pdf (+ _gt/_pred)  crop={h}x{w}  z={z}")


def main():
    C = pd.read_csv(HERE / "out" / "cases.csv")
    P = pd.read_csv(HERE / "out" / "patients.csv")
    o = C[C.method == METHOD].copy()
    o["d_p"] = np.where(o.GTVp_gt > 0, 2 * o.GTVp_inter / (o.GTVp_gt + o.GTVp_pred).clip(lower=1), np.nan)
    o["d_n"] = np.where(o.GTVn_gt > 0, 2 * o.GTVn_inter / (o.GTVn_gt + o.GTVn_pred).clip(lower=1), np.nan)
    m = o.merge(P[["PatientID", "center", "gtvp_ml", "gtvn_ml"]], on="PatientID")

    # Prefer cases where both structures are sizeable and well segmented, and a shared axial slice exists.
    cand = m[(m.gtvp_ml >= 5) & (m.gtvn_ml >= 3) & (m.d_p >= 0.75) & (m.d_n >= 0.70)].copy()
    cand["score"] = cand.d_p + cand.d_n
    cand = cand.sort_values("score", ascending=False)

    picked = []
    for _, row in cand.iterrows():
        img = load(row.PatientID)
        sel = pick_slice(img["gt"])
        if sel is None:
            continue
        z, cy, cx, ap, an = sel
        # require a meaningful presence of both on that slice
        if ap < 40 or an < 40:
            continue
        # prefer tumour and nodes not tiny relative to crop
        picked.append(dict(row.to_dict(), z=z, cy=cy, cx=cx, ap=ap, an=an))
        if len(picked) >= 8:
            break

    if len(picked) < 2:
        raise SystemExit("Could not find 2 cases with both GTVp and GTVn on one slice")

    # diversify: prefer two different centres if possible
    chosen = [picked[0]]
    for p in picked[1:]:
        if p["center"] != chosen[0]["center"]:
            chosen.append(p)
            break
    if len(chosen) == 1:
        chosen.append(picked[1])

    clin = P.set_index("PatientID")
    print("Selected:")
    for p in chosen:
        print(f"  {p['PatientID']} ({p['center']}) Dice p={p['d_p']:.3f} n={p['d_n']:.3f} "
              f"vol p={p['gtvp_ml']:.1f}ml n={p['gtvn_ml']:.1f}ml  slice z={p['z']}")

    for i, p in enumerate(chosen, 1):
        draw_one(p["PatientID"], p, OUT / f"example_{i}_{p['PatientID']}")

    print("\n=== case info (not drawn on figures) ===")
    for p in chosen:
        r = clin.loc[p["PatientID"]]
        print(f"{p['PatientID']}:")
        print(f"  EHR T/N stage:  {r.T_ehr} / {r.N_ehr}")
        print(f"  GTVp max 3D diameter: {float(r.gt_gtvp_diam_mm):.1f} mm  (volume {float(r.gtvp_ml):.1f} ml)")
        print(f"  GTVn max long-axis:   {float(r.gt_node_max_long_mm):.1f} mm  "
              f"(largest node; {int(r.gt_n_nodes)} node(s), total volume {float(r.gtvn_ml):.1f} ml)")


if __name__ == "__main__":
    main()
