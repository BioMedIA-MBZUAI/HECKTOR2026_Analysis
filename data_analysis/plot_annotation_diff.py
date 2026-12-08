#!/usr/bin/env python3
"""
Paper figure: same patient, two annotators -> different node delineation -> different N.

One row per case:  [3D annotator 1] [3D annotator 2] [coronal CT, both annotators] [rule strip]
  CT   : coronal slice through the nodal region the annotators split most differently (soft-tissue window
         W400/L40), each drawn ROI outlined in the same size-class colour as the 3D view.
  3D   : anterior view (patient right on the left), bone from CT as faint context, GTVp in orange,
         each drawn GTVn ROI as its own surface, shaded by the size class that drives the N rule
         (<= 30 mm, 30-60 mm, > 60 mm), white silhouettes so split nodes stay visible.
  strip: GTVp max 3D diameter against the T cut-offs (20/40 mm) and every drawn node's long axis
         against the N cut-offs (30/60 mm), one row per annotator.

Run annotation_masks.py first.  Output: figures/annotation_diff.{pdf,png} and per-render PNGs.
"""
from __future__ import annotations

import re
from pathlib import Path

import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import pyvista as pv
import SimpleITK as sitk
from scipy.ndimage import gaussian_filter

from annotation_masks import SRC, rasterise

HERE = Path(__file__).resolve().parent
WORK = HERE / "annotation_diff"
FIG = HERE / "figures"
pv.OFF_SCREEN = True

INK, INK_MUTED, GRID = "#1f1f1e", "#6b6b68", "#d9d8d4"
C_GTVP = "#e07b39"
C_NODE = {"le30": "#9ec5f4", "30to60": "#3987e5", "gt60": "#0d366b"}
NODE_LABEL = {"le30": "node ≤ 30 mm", "30to60": "node 30–60 mm", "gt60": "node > 60 mm (N3)"}
C_BONE = "#a9a499"
ANN_NAME = {"annotator1": "Annotator 1", "annotator2": "Annotator 2"}

# paper style (shared palette): GTVp #4C78A8, GTVn #E8833A; node size classes as a light -> dark orange ramp
FS = dict(ink="#1B2A41", muted="#667085", card="#F5F7FA", edge="#E1E6EE", gray="#9AA5B5")
PAPER = dict(INK=FS["ink"], INK_MUTED=FS["muted"], GRID="#D5DBE4", C_GTVP="#4C78A8", C_BONE=FS["gray"],
             C_NODE={"le30": "#F4C7A1", "30to60": "#E8833A", "gt60": "#8F4413"})
RENDER_SUFFIX = ""      # "_paper" when the paper palette is active (keeps the original renders)
TRANSPARENT = False     # paper renders: transparent background so they sit on the card colour


def use_paper_style():
    global INK, INK_MUTED, GRID, C_GTVP, C_BONE, C_NODE, RENDER_SUFFIX, TRANSPARENT
    INK, INK_MUTED, GRID, C_GTVP, C_BONE = (PAPER[k] for k in ("INK", "INK_MUTED", "GRID", "C_GTVP", "C_BONE"))
    C_NODE = dict(PAPER["C_NODE"])
    RENDER_SUFFIX, TRANSPARENT = "_paper", True

mpl.rcParams.update({
    "font.family": "sans-serif", "font.sans-serif": ["Arial", "Helvetica", "DejaVu Sans"],
    "font.size": 7, "axes.titlesize": 7.5, "axes.labelsize": 7, "xtick.labelsize": 6.5, "ytick.labelsize": 7,
    "axes.edgecolor": INK_MUTED, "axes.linewidth": 0.5, "pdf.fonttype": 42, "ps.fonttype": 42,
})


def size_class(mm):
    return "gt60" if mm > 60 else ("30to60" if mm > 30 else "le30")


def grid(arr_zyx, ref, crop):
    """pyvista ImageData for a cropped (z,y,x) array in physical (LPS) coordinates."""
    z0, z1, y0, y1, x0, x1 = crop
    sub = arr_zyx[z0:z1, y0:y1, x0:x1]
    g = pv.ImageData(dimensions=(sub.shape[2], sub.shape[1], sub.shape[0]), spacing=ref.GetSpacing(),
                     origin=ref.TransformIndexToPhysicalPoint((int(x0), int(y0), int(z0))))
    g.point_data["v"] = sub.ravel(order="C").astype(np.float32)
    return g


def surface(mask_zyx, ref, crop, sigma_mm=1.2):
    sp = np.array(ref.GetSpacing())[::-1]  # z,y,x
    sm = gaussian_filter(mask_zyx.astype(np.float32), sigma=sigma_mm / sp)
    s = grid(sm, ref, crop).contour([0.5], scalars="v")
    return s.smooth_taubin(n_iter=30, pass_band=0.1) if s.n_points else s


def render(case, ann, rois, ct_arr, ref, crop, bone, roi_tab, out_png, cam):
    p = pv.Plotter(off_screen=True, window_size=(900, 1100))
    p.set_background("white")
    p.add_mesh(bone, color=C_BONE, opacity=0.22, smooth_shading=True, specular=0.0)
    for name, m in rois.items():
        if not m.any():
            continue
        row = roi_tab[(roi_tab.annotator == ann) & (roi_tab.roi == name)].iloc[0]
        col = C_GTVP if row.kind == "GTVp" else C_NODE[size_class(row.long_axis_mm)]
        s = surface(m, ref, crop)
        sil = dict(color="white", line_width=2.5) if row.kind == "GTVn" else None
        p.add_mesh(s, color=col, smooth_shading=True, specular=0.25, specular_power=20, silhouette=sil)
    p.camera_position = cam
    p.camera.zoom(1.0)
    p.screenshot(str(out_png), transparent_background=TRANSPARENT)
    p.close()


def camera_for(ref, crop):
    z0, z1, y0, y1, x0, x1 = crop
    a = np.array(ref.TransformIndexToPhysicalPoint((int(x0), int(y0), int(z0))))
    b = np.array(ref.TransformIndexToPhysicalPoint((int(x1), int(y1), int(z1))))
    c = (a + b) / 2
    ext = np.abs(b - a).max()
    # anterior view (LPS: anterior = -y), slightly from below-right is avoided; small elevation for depth
    pos = c + np.array([0.0, -2.6 * ext, 0.25 * ext])
    return [tuple(pos), tuple(c), (0, 0, 1)]


def strip(ax, st_case, roi_case, short=False, fs=7):
    anns = ["annotator1", "annotator2"]
    name = {"annotator1": "Ann. 1", "annotator2": "Ann. 2"} if short else ANN_NAME
    y_t = {a: 3.2 - i * 0.7 for i, a in enumerate(anns)}   # GTVp rows
    y_n = {a: 1.2 - i * 0.7 for i, a in enumerate(anns)}   # node rows
    xmax = max(115, roi_case.long_axis_mm.max() * 1.08, st_case.gtvp_max_diam_mm.max() * 1.08)
    # cut-off bands (drawn only across the group they belong to)
    for x, lab in [(20, "20"), (40, "40")]:
        ax.plot([x, x], [y_t["annotator2"] - 0.35, y_t["annotator1"] + 0.35], color=INK_MUTED, lw=0.6, ls=(0, (2, 2)))
        ax.text(x, y_t["annotator1"] + 0.42, lab, ha="center", va="bottom", fontsize=5.5, color=INK_MUTED)
    for x, lab in [(30, "30"), (60, "60")]:
        ax.plot([x, x], [y_n["annotator2"] - 0.35, y_n["annotator1"] + 0.35], color=INK_MUTED, lw=0.6, ls=(0, (2, 2)))
        ax.text(x, y_n["annotator1"] + 0.42, lab, ha="center", va="bottom", fontsize=5.5, color=INK_MUTED)
    for a in anns:
        s = st_case[st_case.annotator == a].iloc[0]
        ax.axhline(y_t[a], color=GRID, lw=0.5, zorder=0)
        ax.axhline(y_n[a], color=GRID, lw=0.5, zorder=0)
        ax.scatter([s.gtvp_max_diam_mm], [y_t[a]], s=34, color=C_GTVP, ec="white", lw=0.8, zorder=3)
        nodes = roi_case[(roi_case.annotator == a) & (roi_case.kind == "GTVn")].sort_values("long_axis_mm")
        cols = [C_NODE[size_class(v)] for v in nodes.long_axis_mm]
        ax.scatter(nodes.long_axis_mm, np.full(len(nodes), y_n[a]), s=34, color=cols, ec="white", lw=0.8, zorder=3)
        tr = ax.get_yaxis_transform()
        ax.text(1.03, y_t[a], f"{s.T_rule.replace('T3 or T4', 'T3/T4')}", transform=tr, ha="left", va="center",
                fontsize=fs, fontweight="bold", color=INK)
        ax.text(1.03, y_n[a], f"{s.N_rule_per_roi}", transform=tr, ha="left", va="center", fontsize=fs,
                fontweight="bold", color=C_NODE["gt60"] if s.N_rule_per_roi == "N3" else INK)
    ax.set_yticks([y_t[a] for a in anns] + [y_n[a] for a in anns],
                  [f"{name[a]}" for a in anns] + [f"{name[a]} ({int((roi_case[(roi_case.annotator == a)].kind == 'GTVn').sum())})"
                                                       for a in anns])
    ax.text(-0.02, (y_t["annotator1"] + y_t["annotator2"]) / 2 + 0.75, "GTVp max diameter", transform=ax.get_yaxis_transform(),
            ha="right", va="bottom", fontsize=6.5, color=INK_MUTED, style="italic")
    ax.text(-0.02, (y_n["annotator1"] + y_n["annotator2"]) / 2 + 0.75, "Node long axes (n ROIs)",
            transform=ax.get_yaxis_transform(), ha="right", va="bottom", fontsize=6.5, color=INK_MUTED, style="italic")
    ax.set_xlim(0, xmax)
    ax.set_ylim(-0.1, 4.2)
    ax.set_xlabel("mm")
    ax.tick_params(length=0, pad=2)
    for k in ["top", "right", "left"]:
        ax.spines[k].set_visible(False)


def disputed_slice(all_rois, ref):
    """Coronal slice through the nodal region the annotators split most differently.

    Region = connected component of the union of both annotators' GTVn; pick the one with the largest
    difference in the number of ROIs each annotator drew inside it, then the coronal row (y) that cuts
    the most distinct ROIs of both annotators.
    """
    from scipy.ndimage import label as cc_label
    node = {a: {k: m for k, m in r.items() if re.match(r"gtvn", k, re.I) and m.any()} for a, r in all_rois.items()}
    union = np.any([m for r in node.values() for m in r.values()], axis=0)
    cc, n = cc_label(union)
    best = None
    for lab in range(1, n + 1):
        comp = cc == lab
        cnt = {a: sum((m & comp).any() for m in r.values()) for a, r in node.items()}
        key = (abs(cnt["annotator1"] - cnt["annotator2"]), int(comp.sum()))
        if best is None or key > best[0]:
            best = (key, comp, cnt)
    _, comp, cnt = best
    ys = np.unique(np.where(comp)[1])
    score = [sum((m[:, y, :] & comp[:, y, :]).any() for r in node.values() for m in r.values())
             + 1e-6 * comp[:, y, :].sum() for y in ys]
    y = int(ys[int(np.argmax(score))])
    zz, xx = np.where(comp[:, y, :])
    sp = ref.GetSpacing()
    mx, mz = int(22 / sp[0]), int(22 / sp[2])
    box = (max(zz.min() - mz, 0), min(zz.max() + mz, comp.shape[0] - 1),
           max(xx.min() - mx, 0), min(xx.max() + mx, comp.shape[2] - 1))
    return y, box, cnt


def ct_panel(ax, ct, ref, rois, roi_tab, y, box, title, scale_bar=False):
    """Coronal CT (soft-tissue window), patient right on the left, superior up, ROI outlines per drawn ROI."""
    from matplotlib import patheffects as pe
    from skimage.measure import find_contours
    z0, z1, x0, x1 = box
    sp = ref.GetSpacing()
    sl = ct[z0:z1 + 1, y, x0:x1 + 1].astype(float)
    ext = [0, (x1 - x0 + 1) * sp[0], 0, (z1 - z0 + 1) * sp[2]]
    ax.imshow(sl, cmap="gray", vmin=40 - 200, vmax=40 + 200, origin="lower", extent=ext, interpolation="bilinear")
    halo = [pe.withStroke(linewidth=2.0, foreground="white")]
    for name, m in rois.items():
        msl = m[z0:z1 + 1, y, x0:x1 + 1]
        if not msl.any():
            continue
        row = roi_tab[roi_tab.roi == name].iloc[0]
        col = C_GTVP if row.kind == "GTVp" else C_NODE[size_class(row.long_axis_mm)]
        for c in find_contours(np.pad(msl, 1).astype(float), 0.5):
            zc, xc = c[:, 0] - 1, c[:, 1] - 1
            ax.plot((xc + 0.5) * sp[0], (zc + 0.5) * sp[2], color=col, lw=1.1, path_effects=halo, solid_joinstyle="round")
    ax.set_xlim(ext[0], ext[1])
    ax.set_ylim(ext[2], ext[3])
    ax.set_aspect("equal")
    ax.set_xticks([])
    ax.set_yticks([])
    for k in ax.spines.values():
        k.set_visible(False)
    ax.set_title(title, color=INK, pad=2, fontsize=6.5)
    if scale_bar:
        L = 20
        ax.plot([ext[1] - 4 - L, ext[1] - 4], [4, 4], color="white", lw=1.5, solid_capstyle="butt")
        ax.text(ext[1] - 4 - L / 2, 6, f"{L} mm", color="white", ha="center", va="bottom", fontsize=5.5)


def crop_render(path, pad=12):
    """Crop a render to its content (alpha channel if transparent, else non-white pixels)."""
    img = plt.imread(path)
    fg = img[..., 3] > 0.02 if img.shape[-1] == 4 and img[..., 3].min() < 1 else img[..., :3].min(-1) < 0.99
    ys, xs = np.where(fg)
    return img[max(ys.min() - pad, 0):ys.max() + pad, max(xs.min() - pad, 0):xs.max() + pad]


def node_strip(ax, sc, rc, fs=6.0):
    """Compact rule strip: every drawn node's long axis per annotator against the N cut-offs (30/60 mm)."""
    anns = ["annotator1", "annotator2"]
    y = {"annotator1": 1.0, "annotator2": 0.0}
    xmax = max(100, rc.long_axis_mm.max() * 1.1)
    for x in (30, 60):
        ax.plot([x, x], [-0.45, 1.45], color=INK_MUTED, lw=0.6, ls=(0, (2, 2)), zorder=1)
        ax.text(x, 1.5, f"{x} mm", ha="center", va="bottom", fontsize=fs - 0.6, color=INK_MUTED)
    ax.text((60 + xmax) / 2, 1.5, "N3", ha="center", va="bottom", fontsize=fs - 0.8, color=INK_MUTED,
            style="italic")
    for a in anns:
        s_ = sc[sc.annotator == a].iloc[0]
        nodes = rc[(rc.annotator == a) & (rc.kind == "GTVn")].sort_values("long_axis_mm")
        ax.axhline(y[a], color=GRID, lw=0.6, zorder=0)
        ax.scatter(nodes.long_axis_mm, np.full(len(nodes), y[a]), s=30,
                   color=[C_NODE[size_class(v)] for v in nodes.long_axis_mm], ec="white", lw=0.7, zorder=3)
        n3 = s_.N_rule_per_roi == "N3"
        ax.text(1.02, y[a], s_.N_rule_per_roi, transform=ax.get_yaxis_transform(), ha="left", va="center",
                fontsize=fs + 0.4, fontweight="bold", color=C_NODE["gt60"] if n3 else INK)
    ax.set_yticks([y[a] for a in anns], [f"{ANN_NAME[a]} ({len(rc[(rc.annotator == a) & (rc.kind == 'GTVn')])})"
                                         for a in anns], fontsize=fs, color=INK)
    ax.set_xlim(0, xmax)
    ax.set_ylim(-0.55, 2.05)
    ax.set_xlabel("Node long axis (mm)", fontsize=fs, color=INK, labelpad=1)
    ax.tick_params(length=0, pad=2, labelsize=fs - 0.4, colors=INK_MUTED)
    ax.tick_params(axis="y", colors=INK)
    for k in ["top", "right", "left"]:
        ax.spines[k].set_visible(False)
    ax.spines["bottom"].set_color(FS["gray"])


def crop_render(path, pad=12):
    """Crop a render to its content (alpha channel if transparent, else non-white pixels)."""
    img = plt.imread(path)
    fg = img[..., 3] > 0.02 if img.shape[-1] == 4 and img[..., 3].min() < 1 else img[..., :3].min(-1) < 0.99
    ys, xs = np.where(fg)
    return img[max(ys.min() - pad, 0):ys.max() + pad, max(xs.min() - pad, 0):xs.max() + pad]


def compact_figure(case, renders, sc, rc, out_stem, letters="cd", width=3.6, height=2.75):
    """Paper version without the CT slices, sized to sit next to the TN confusion figure (3.6 in wide):
    card 1 = both annotators' 3D delineations (T and N in the captions), card 2 = node long axes vs N cut-offs."""
    fig = plt.figure(figsize=(width, height))
    gs = fig.add_gridspec(2, 2, height_ratios=[2.0, 0.55], left=0.06, right=0.94, top=0.88, bottom=0.13,
                          hspace=1.2, wspace=0.06)
    axes3d = []
    for c, ann in enumerate(["annotator1", "annotator2"]):
        ax = fig.add_subplot(gs[0, c])
        ax.imshow(crop_render(renders[(case, ann)]))
        ax.set_axis_off()
        s_ = sc[sc.annotator == ann].iloc[0]
        t = s_.T_rule.replace("T3 or T4", "T3/T4")
        ax.text(0.5, -0.03, f"{ANN_NAME[ann]}: {s_.n_nodes_roi} nodes", transform=ax.transAxes, ha="center",
                va="top", fontsize=6.0, color=INK)
        ax.text(0.5, -0.13, f"→ {t} {s_.N_rule_per_roi}", transform=ax.transAxes, ha="center", va="top",
                fontsize=6.0, color=C_NODE["gt60"] if s_.N_rule_per_roi == "N3" else INK, fontweight="bold")
        ax.text(0.0 if c == 0 else 1.0, 0.0, "R" if c == 0 else "L", transform=ax.transAxes,
                ha="left" if c == 0 else "right", fontsize=5.5, color=INK_MUTED)
        axes3d.append(ax)
    axs = fig.add_subplot(gs[1, :])
    axs.set_facecolor(FS["card"])
    gsp = gs[1, :].get_position(fig)
    axs.set_position([gsp.x0 + 0.17, gsp.y0, gsp.width - 0.2, gsp.height])  # room for the y labels
    node_strip(axs, sc, rc)
    fig.canvas.draw()
    top = max(a.get_position().y1 for a in axes3d)
    bot = min(a.get_position().y0 for a in axes3d)
    ps = axs.get_position()
    cards = [(bot - 0.115, top + 0.085), (ps.y0 - 0.115, ps.y1 + 0.12)]
    for y0, y1 in cards:
        fig.patches.append(mpl.patches.FancyBboxPatch(
            (0.02, y0), 0.96, y1 - y0, boxstyle="round,pad=0,rounding_size=0.02", transform=fig.transFigure,
            fc=FS["card"], ec=FS["edge"], lw=0.6, zorder=-10))
    fig.text(0.045, cards[0][1] - 0.018, f"$\\bf{{{letters[0]}}}$   {case}: two annotators", ha="left", va="top",
             fontsize=7.2, color=INK)
    fig.text(0.045, cards[1][1] - 0.018, f"$\\bf{{{letters[1]}}}$   N rule on each delineation", ha="left",
             va="top", fontsize=7.2, color=INK)
    handles = [mpl.patches.Patch(color=C_GTVP, label="GTVp")] + \
              [mpl.patches.Patch(color=C_NODE[k], label=NODE_LABEL[k].replace("node ", "node ")) for k in
               ["le30", "30to60", "gt60"]]
    fig.legend(handles=handles, loc="upper center", bbox_to_anchor=(0.5, cards[1][0] - 0.012), ncol=4,
               frameon=False, fontsize=5.5, handlelength=1.0, handletextpad=0.4, columnspacing=0.8, labelcolor=INK)
    for ext in ["pdf", "png"]:
        fig.savefig(f"{out_stem}.{ext}", dpi=400, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    print("wrote", f"{out_stem}.pdf/.png")


def main():
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--cases", nargs="*", default=None, help="subset, e.g. CHB-005 (default: all cases)")
    ap.add_argument("--reuse_renders", action="store_true", help="reuse existing 3D PNGs (skip pyvista rendering)")
    ap.add_argument("--paper_style", action="store_true",
                    help="shared paper palette (GTVp blue, GTVn orange ramp, cards); renders saved as *_3d_paper.png")
    ap.add_argument("--compact", action="store_true",
                    help="no CT slices: 3D renders + rule strip, 3.6 in wide (next to the TN confusion figure)")
    ap.add_argument("--letters", default="cd", help="panel letters of the compact figure")
    args = ap.parse_args()
    if args.paper_style:
        use_paper_style()
    FIG.mkdir(exist_ok=True)
    st = pd.read_csv(WORK / "stages.csv")
    roi = pd.read_csv(WORK / "rois.csv")
    cases = sorted(st.case.unique()) if not args.cases else args.cases
    stem = "annotation_diff" if not args.cases else "annotation_diff_" + "_".join(args.cases)
    stem += ("_compact" if args.compact else "") + ("_paper" if args.paper_style else "")
    renders, ctinfo = {}, {}
    for case in cases:
        ref = sitk.ReadImage(str(WORK / f"{case}_ct.nii.gz"))
        ct = sitk.GetArrayFromImage(ref)
        all_rois = {}
        for rt in sorted((SRC / f"{case}-plot").glob("RTSTRUCT*annotator*.dcm")):
            ann = re.search(r"annotator\d", rt.name).group()
            all_rois[ann] = rasterise(rt, ref)[1]
        union = np.any([m for r in all_rois.values() for m in r.values()], axis=0)
        zz, yy, xx = np.where(union)
        sp = np.array(ref.GetSpacing())
        mx, my, mz = (np.array([35, 35, 30]) / sp).astype(int)
        crop = (max(zz.min() - mz, 0), min(zz.max() + mz, ct.shape[0]),
                max(yy.min() - my, 0), min(yy.max() + my, ct.shape[1]),
                max(xx.min() - mx, 0), min(xx.max() + mx, ct.shape[2]))
        y, box, cnt = disputed_slice(all_rois, ref)
        outs = {ann: WORK / f"{case}_{ann}_3d{RENDER_SUFFIX}.png" for ann in all_rois}
        if args.reuse_renders and all(o.is_file() for o in outs.values()):
            ctinfo[case] = (ct, ref, all_rois, y, box)
            renders.update({(case, a): o for a, o in outs.items()})
            print(case, "reusing 3D renders")
            continue
        bone = grid(gaussian_filter(ct.astype(np.float32), 0.8), ref, crop).contour([300], scalars="v")
        bone = bone.connectivity("largest") if bone.n_points else bone
        bone = bone.decimate(0.6).smooth_taubin(n_iter=20, pass_band=0.1)
        cam = camera_for(ref, crop)
        ctinfo[case] = (ct, ref, all_rois, y, box)
        print(case, "coronal row", y, "ROIs in disputed region", cnt)
        for ann, rois in all_rois.items():
            out = WORK / f"{case}_{ann}_3d{RENDER_SUFFIX}.png"
            render(case, ann, rois, ct, ref, crop, bone, roi[roi.case == case], out, cam)
            renders[(case, ann)] = out
            print("rendered", out)

    if args.compact:
        for case in cases:
            compact_figure(case, renders, st[st.case == case], roi[roi.case == case],
                           FIG / (f"annotation_diff_{case}_compact" + ("_paper" if args.paper_style else "")),
                           letters=args.letters)
        return
    fig = plt.figure(figsize=(7.2, 2.6 * len(cases)), constrained_layout=True)
    gs = fig.add_gridspec(len(cases), 4, width_ratios=[1, 1, 0.62, 1.2])
    for r, case in enumerate(cases):
        sc, rc = st[st.case == case], roi[roi.case == case]
        for c, ann in enumerate(["annotator1", "annotator2"]):
            ax = fig.add_subplot(gs[r, c])
            img = plt.imread(renders[(case, ann)])
            nz = np.where(img[..., :3].min(-1).min(0) < 0.99)[0], np.where(img[..., :3].min(-1).min(1) < 0.99)[0]
            pad = 15
            img = img[max(nz[1].min() - pad, 0):nz[1].max() + pad, max(nz[0].min() - pad, 0):nz[0].max() + pad]
            ax.imshow(img)
            ax.set_axis_off()
            s = sc[sc.annotator == ann].iloc[0]
            t = s.T_rule.replace("T3 or T4", "T3/T4")
            ax.set_title(f"{ANN_NAME[ann]}\n{s.n_nodes_roi} nodes drawn → {t} {s.N_rule_per_roi}", color=INK, pad=3)
            if c == 0:
                ax.text(-0.04, 0.5, case, transform=ax.transAxes, rotation=90, ha="right", va="center",
                        fontsize=8, fontweight="bold", color=INK)
                ax.text(0.02, 0.02, "R", transform=ax.transAxes, fontsize=7, color=INK_MUTED)
                ax.text(0.98, 0.02, "L", transform=ax.transAxes, ha="right", fontsize=7, color=INK_MUTED)
        ct, ref, all_rois, y, box = ctinfo[case]
        sub = gs[r, 2].subgridspec(2, 1)
        for i, ann in enumerate(["annotator1", "annotator2"]):
            ct_panel(fig.add_subplot(sub[i]), ct, ref, all_rois[ann], rc[rc.annotator == ann], y, box,
                     f"CT · {ANN_NAME[ann]}", scale_bar=(i == 1))
        strip(fig.add_subplot(gs[r, 3]), sc, rc)
    handles = [mpl.patches.Patch(color=C_GTVP, label="GTVp")] + \
              [mpl.patches.Patch(color=C_NODE[k], label=NODE_LABEL[k]) for k in ["le30", "30to60", "gt60"]]
    fig.legend(handles=handles, loc="outside lower center", ncol=4, frameon=False, fontsize=6.5)
    for ext in ["pdf", "png"]:
        fig.savefig(FIG / f"{stem}.{ext}", dpi=400, facecolor="white")
    print("wrote", FIG / f"{stem}.pdf/.png")


if __name__ == "__main__":
    main()
