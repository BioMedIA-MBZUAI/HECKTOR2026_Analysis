#!/usr/bin/env python3
"""
C10: qualitative cases, end-to-end (ours) vs the two top modular teams.

Picks one patient per story from the per-case tables of extract_cases.py (top candidates of every story are written
to out/case_candidates.csv so other patients can be chosen with --cases), then draws, on the official GT grid:
  col 1  CT + PET overlay with the GT (orange-free neutral contours)
  col 2-4  CT with each method's prediction (method colour) and the GT (thin white)
  col 5  T / N / outcome text and per-structure Dice

Stories
  a  primary tumour: end-to-end beats both modular pipelines
  b  node-negative patient: end-to-end predicts false-positive nodes, the modular pipelines do not
  c  small nodes found by end-to-end but missed by the 1st place pipeline (aggressive FP removal)
  d  shared failure: primary tumour poorly segmented by all three
  e  N stage right with end-to-end, wrong with both modular pipelines (their own mask implies the wrong N)

  python case_figure.py                          # ours = submitted ep224
  python case_figure.py --ours ours_ep057        # another end-to-end model
  python case_figure.py --cases a:CHUB-012 c:USZ-040
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import SimpleITK as sitk
from scipy.ndimage import label as cc_label

import extract_cases as X

HERE = Path(__file__).resolve().parent
OUT = HERE / "out"
INK, MUTED = "#1f1f1e", "#6b6b68"
COL = {"ours": "#2f6fbf", "ours_ens": "#2f6fbf", "ours_ep057": "#2f6fbf", "team1": "#c9651e", "team2": "#9c3f8f"}
NAME = {"ours": "End-to-end", "ours_ens": "End-to-end (ens.)", "ours_ep057": "End-to-end (ep57)",
        "team1": "1st place", "team2": "2nd place"}
STORY = {"a": "Primary: end-to-end better", "b": "N0: end-to-end false nodes",
         "c": "Small nodes: end-to-end finds", "d": "Shared failure (primary)", "e": "N stage: end-to-end right"}
mpl.rcParams.update({"font.family": "sans-serif", "font.sans-serif": ["Arial", "Helvetica", "DejaVu Sans"],
                     "font.size": 6, "pdf.fonttype": 42, "ps.fonttype": 42})


# ------------------------------------------------------------------------------------------- selection
def tables(ours):
    P = pd.read_csv(OUT / "patients.csv").set_index("PatientID")
    C = pd.read_csv(OUT / "cases.csv")
    nodes, pn = pd.read_csv(OUT / "nodes.csv"), pd.read_csv(OUT / "pred_nodes.csv")
    W = {}
    for m in (ours, "team1", "team2"):
        c = C[C.method == m].set_index("PatientID").reindex(P.index)
        for s in ("GTVp", "GTVn"):
            den = c[f"{s}_gt"] + c[f"{s}_pred"]
            c[f"d_{s}"] = np.where(c[f"{s}_gt"] > 0, 2 * c[f"{s}_inter"] / den.clip(lower=1), np.nan)
        W[m] = c
    return P, W, nodes, pn


def candidates(P, W, nodes, pn, ours, k=5):
    o, t1, t2 = W[ours], W["team1"], W["team2"]
    N = {"N0": 0, "N1": 1, "N2": 2, "N3": 3}
    rows = []

    def add(story, ids, score, note):
        for pid in ids[:k]:
            rows.append(dict(story=story, PatientID=pid, center=P.center[pid], score=round(float(score[pid]), 3),
                             note=note))

    # a) primary: ours better than both teams (primary of at least 3 ml)
    d = o.d_GTVp - np.fmax(t1.d_GTVp, t2.d_GTVp)
    ok = (P.gtvp_ml >= 3) & d.notna()
    add("a", d[ok].sort_values(ascending=False).index, d, "GTVp Dice ours - best team")
    # b) N0 patient with our false-positive nodes >= 10 mm, none for the 1st place
    f = pn[(~pn.true_positive) & (pn.long_axis_mm >= 10)]
    big = f[f.method == ours].groupby("PatientID").long_axis_mm.max()
    clean1 = set(P.index) - set(f[f.method == "team1"].PatientID)
    # our primary must be right (Dice >= 0.5), otherwise the "false node" may just be a misplaced primary
    ids = [p for p in big.sort_values(ascending=False).index
           if P.gtvn_ml[p] == 0 and p in clean1 and o.d_GTVp[p] >= 0.5]
    add("b", ids, big.reindex(P.index), "largest false node of ours (mm)")
    # c) GT nodes 5-15 mm detected by ours, missed by the 1st place
    nd = nodes[(nodes.long_axis_mm >= 5) & (nodes.long_axis_mm < 15)]
    hit = nd[nd.method == ours].set_index(["PatientID", "node"]).detected
    miss1 = ~nd[nd.method == "team1"].set_index(["PatientID", "node"]).detected
    both = (hit & miss1.reindex(hit.index).fillna(False)).groupby(level=0).sum()
    add("c", both[both > 0].sort_values(ascending=False).index, both.reindex(P.index).fillna(0),
        "small nodes found by ours, missed by 1st")
    # d) shared primary failure
    m3 = pd.concat([o.d_GTVp, t1.d_GTVp, t2.d_GTVp], axis=1)
    ok = (P.gtvp_ml >= 3) & (m3.max(axis=1) < 0.5)
    add("d", m3.mean(axis=1)[ok].sort_values().index, m3.mean(axis=1), "mean GTVp Dice of the three")
    # e) ours N right, both teams wrong, and the teams' own masks imply the wrong N (segmentation-induced for them)
    ok = (o.N_pred == P.N_true) & (t1.N_pred != P.N_true) & (t2.N_pred != P.N_true) & (t1.pred_N_rule != P.gt_N_rule)
    add("e", P.gtvn_ml[ok].sort_values(ascending=False).index, P.gtvn_ml, "GT GTVn volume (ml)")
    return pd.DataFrame(rows)


# ------------------------------------------------------------------------------------------- images
def load_case(pid, methods):
    man = {c["patient_id"]: c for c in json.loads((X.ARCHIVE / "manifest.json").read_text())["cases"]}[pid]
    gt = sitk.DICOMOrient(sitk.ReadImage(str(X.GT_DIR / pid / "images/head-neck-tumor-segmentation/output.mha")), "LPS")

    def on(img, interp, default, pix):
        return sitk.GetArrayFromImage(sitk.Resample(img, gt, sitk.Transform(), interp, default, pix))
    up = X.ARCHIVE / man["upload_dir"] / "images"
    ct = on(sitk.ReadImage(str(up / "ct" / man["ct_image_name"])), sitk.sitkLinear, -1000.0, sitk.sitkFloat32)
    pet = on(sitk.Cast(sitk.ReadImage(str(up / "pet" / man["pet_image_name"])), sitk.sitkFloat32), sitk.sitkLinear,
             0.0, sitk.sitkFloat32)
    masks = {}
    for m in methods:
        d, pat, _, _ = X.METHODS[m]
        masks[m] = on(sitk.ReadImage(str(d / pat.format(pid))), sitk.sitkNearestNeighbor, 0, sitk.sitkUInt8)
    return dict(ct=ct, pet=pet, gt=sitk.GetArrayFromImage(gt), masks=masks, sp=gt.GetSpacing())


def focus(story, img, ours):
    """(z, y, x) of the slice / centre that tells the story."""
    gt, pred = img["gt"], img["masks"][ours]

    def best(mask):
        area = mask.sum((1, 2))
        z = int(area.argmax())
        yx = np.argwhere(mask[z]).mean(0)
        return z, int(yx[0]), int(yx[1])
    if story in ("a", "d"):
        return best(gt == 1)
    if story == "b":
        cc, n = cc_label(pred == 2)
        sizes = np.bincount(cc.ravel())[1:]
        return best(cc == (int(sizes.argmax()) + 1))
    if story == "c":
        cc, n = cc_label(gt == 2)
        t1 = img["masks"]["team1"] == 2
        cand = [(np.sum(cc == i), i) for i in range(1, n + 1)
                if ((cc == i) & (pred == 2)).any() and not ((cc == i) & t1).any()]
        lab = min(cand)[1] if cand else 1
        return best(cc == lab)
    return best(gt == 2)


def contour(ax, m, color, lw, ls="-"):
    if m.any():
        ax.contour(m.astype(float), levels=[0.5], colors=[color], linewidths=lw, linestyles=[ls])


def draw(cases, P, W, ours, out):
    methods = [ours, "team1", "team2"]
    n = len(cases)
    fig, axes = plt.subplots(n, 5, figsize=(7.2, 1.36 * n), gridspec_kw={"width_ratios": [1, 1, 1, 1, 1.15]})
    axes = np.atleast_2d(axes)
    for r, (story, pid) in enumerate(cases):
        img = load_case(pid, methods)
        z, cy, cx = focus(story, img, ours)
        half = int(round(55 / img["sp"][0]))     # 110 mm field of view
        ys = slice(max(cy - half, 0), cy + half)
        xs = slice(max(cx - half, 0), cx + half)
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
                contour(ax, gt == 1, "white", 0.9)
                contour(ax, gt == 2, "white", 0.9, (0, (2, 1)))
            else:
                m = methods[c - 1]
                pr = img["masks"][m][z, ys, xs]
                contour(ax, gt == 1, "white", 0.5)
                contour(ax, gt == 2, "white", 0.5, (0, (2, 1)))
                contour(ax, pr == 1, COL[m], 1.1)
                contour(ax, pr == 2, COL[m], 1.1, (0, (2, 1)))
            ax.set_xticks([]); ax.set_yticks([])
            for s in ax.spines.values():
                s.set_visible(False)
            if r == 0:
                ax.set_title("PET/CT · ground truth" if c == 0 else NAME[methods[c - 1]], fontsize=6.5,
                             color=INK if c == 0 else COL[methods[c - 1]])
        # 20 mm scale bar
        px = 20 / img["sp"][0]
        axes[r, 0].plot([4, 4 + px], [ct.shape[0] - 5] * 2, color="white", lw=1.2)
        axes[r, 0].set_ylabel(f"({story}) {pid}", fontsize=6, color=INK, labelpad=2)
        # text column
        ax = axes[r, 4]
        ax.axis("off")
        p = P.loc[pid]
        ev = f"relapse at {p.RFS / 365.25:.1f} y" if p.Relapse == 1 else f"no relapse ({p.RFS / 365.25:.1f} y)"
        lines = [(STORY[story], INK, "bold"), (f"GT {p.T_true} {p.N_true} · {ev}", INK, "normal")]
        for m in methods:
            w = W[m].loc[pid]
            rk = (W[m].rfs_pred < w.rfs_pred).mean()            # share of patients predicted to relapse sooner
            dn = "–" if np.isnan(w.d_GTVn) else f"{w.d_GTVn:.2f}"
            lines.append((f"{NAME[m]}: {w.T_pred} {w.N_pred} · Dice p {w.d_GTVp:.2f} n {dn} · "
                          f"risk pct {100 * (1 - rk):.0f}", COL[m], "normal"))
        for i, (t, c, fw) in enumerate(lines):
            ax.text(0.0, 0.95 - i * 0.16, t, transform=ax.transAxes, fontsize=5.4, color=c, fontweight=fw, va="top")
    fig.subplots_adjust(wspace=0.03, hspace=0.06)
    y0 = axes[-1, 0].get_position().y0
    fig.text(0.125, y0 - 0.012, "White: ground truth; colour: prediction; solid = GTVp, dashed = GTVn. Axial slice chosen to "
             "show the story; 110 mm field of view, bar = 20 mm. Risk pct = predicted-risk percentile in the test "
             "cohort (100 = highest risk).", fontsize=5.3, color=MUTED, va="top")
    for ext in ("pdf", "png"):
        fig.savefig(out.with_suffix(f".{ext}"), dpi=400, bbox_inches="tight", facecolor="white")
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ours", default="ours")
    ap.add_argument("--cases", nargs="*", default=[], help="story:PatientID overrides, e.g. a:CHUB-012")
    ap.add_argument("--stories", default="abcde")
    args = ap.parse_args()
    P, W, nodes, pn = tables(args.ours)
    cand = candidates(P, W, nodes, pn, args.ours)
    tag = "" if args.ours == "ours" else f"_{args.ours}"
    cand.to_csv(OUT / f"case_candidates{tag}.csv", index=False)
    print(cand.to_string(index=False))
    pick, used = {}, set()
    for s in args.stories:               # first candidate of each story not already used by another story
        ids = [p for p in cand[cand.story == s].PatientID if p not in used]
        if ids:
            pick[s] = ids[0]
            used.add(ids[0])
    pick.update(dict(c.split(":") for c in args.cases))
    cases = [(s, pick[s]) for s in args.stories if s in pick]
    print("\nfigure cases:", cases)
    out = OUT / "results" / f"C10_cases{tag}"
    out.parent.mkdir(parents=True, exist_ok=True)
    draw(cases, P, W, args.ours, out)
    print(f"wrote {out}.pdf/.png")


if __name__ == "__main__":
    main()
