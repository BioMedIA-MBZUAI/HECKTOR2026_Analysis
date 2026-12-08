#!/usr/bin/env python3
"""
Failure analysis, step 1: per-case / per-node extraction for our end-to-end model vs the two top modular teams.
Heavy (reads every mask once); all statistics and figures are in analyze.py.

Reference = official HECKTOR 2026 test ground truth (281 patients), final version (ground_truth_testing_updated_CHUB:
same masks as ground_truth, stored on the Grand Challenge input-CT grid; CHUB-060 relabelled T0/N0 -> T4/N1 with a mask).
Every prediction is resampled (nearest neighbour, physical space) onto the GT grid, as the official evaluation does.

Methods
  ours        submitted end-to-end checkpoint (best_challenge ep224)          masks from slurm_job_save_masks
  ours_ens    pre-specified top-5 checkpoint ensemble
  ours_ep057  best single checkpoint ON TEST (post hoc, reference only)
  team1       1st place, modular (hecktor2026-image)                       Grand Challenge outputs (pull_masks.py)
  team2       2nd place, modular (hecktor2026-inference-pipelines)

Outputs (data_analysis/failure_analysis/out/)
  patients.csv   one row per patient: official labels, GT geometry/rule features, SUVmax, clinical covariates
  cases.csv      one row per patient x method: seg voxel counts, T/N predictions, RFS prediction (higher = longer),
                 HECKTOR T/N rule applied to the PREDICTED mask (size group, N_rule), node detection counts
  nodes.csv      one row per GT node (6-connected component of GTVn, as the N rule) x method: size, detected
  pred_nodes.csv one row per predicted node component x method: size, true/false positive
"""
from __future__ import annotations

import argparse
import json
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd
import SimpleITK as sitk
from scipy.ndimage import label as cc_label
from skimage.measure import regionprops

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(ROOT / "data" / "regeneration_code"))
import ln_info_original as LN  # noqa: E402
import primary_tumor_tstage as PT  # noqa: E402

ARCHIVE = Path("/nfs-stor/shahad.hardan/testing_data_GC_archive_2026")
GT_DIR = ARCHIVE / "ground_truth_testing_updated_CHUB"
RUN = Path("/nfs-stor/shahad.hardan/runs_hecktor2026_challenge/"
           "unet_tnshallow_coxdeep_challenge_ep300_bs2_lr2e-4_160x160x224_T4c_w0.25-0.35-0.40")
TEAMS = ROOT / "other_teams" / "masks"
CLIN = ROOT / "data_analysis" / "clinical_tnm_sources.csv"

OUR_T = {0: "T1", 1: "T2", 2: "T3", 3: "T4"}   # model classes (T0 merged into T1)
OUR_N = {0: "N0", 1: "N1", 2: "N2", 3: "N3"}
METHODS = {
    # name: (mask dir, mask file pattern, prediction table, kind)
    "ours": (RUN / "test_results_masks/masks/best_challenge_ep224", "{}.mha", RUN / "test_results/predictions.csv", "ours"),
    "ours_ens": (RUN / "test_results_masks/masks/ensemble", "{}.mha", RUN / "test_results_ensemble/predictions.csv", "ours"),
    "ours_ep057": (RUN / "test_results_masks/masks/best_challenge_ep057", "{}.mha",
                   RUN / "test_results_ensemble/member_predictions/best_challenge_ep057.csv", "ours"),
    "team1": (TEAMS / "SalmaHassan73_5c020212", "{}/head-neck-tumor-segmentation.mha",
              TEAMS / "SalmaHassan73_5c020212/predictions.csv", "team"),
    "team2": (TEAMS / "MaiAShaaban_17b72464", "{}/head-neck-tumor-segmentation.mha",
              TEAMS / "MaiAShaaban_17b72464/predictions.csv", "team"),
}


# ------------------------------------------------------------------------------------- HECKTOR rules on a mask
def t_size_group(arr, sp):
    """Size part of the HECKTOR T rule (primary_tumor_tstage): T0 / T1 / T2 / T3-4 from the GTVp max 3D diameter."""
    idx = np.argwhere(arr == 1)
    if len(idx) == 0:
        return "T0", 0.0, np.nan, None
    xyz = np.column_stack([idx[:, 2] * sp[0], idx[:, 1] * sp[1], idx[:, 0] * sp[2]]).astype(np.float32)
    d3 = PT.max_3d_diameter_mm(xyz, max_points=5000)
    g = PT.suggest_t_stage(len(idx), d3)
    return ("T3-4" if g == "T3 or T4" else g), d3, idx[:, 2].mean(), idx


def nodes_of(arr, sp, size_x, x0):
    """GTVn components exactly as ln_info_original (6-connectivity), laterality on the FULL-image x index."""
    cc, n = cc_label((arr == 2).astype(np.uint8))
    rows = []
    for p in regionprops(cc):
        la, sa = LN.long_short_axes_mm_from_coords(p.coords, sp)
        rows.append(dict(label=p.label, voxels=int(p.area), long_axis_mm=la, short_axis_mm=sa,
                         side=LN.laterality_from_x_index(p.centroid[2] + x0, size_x)))
    return cc, rows


def n_rule(nodes, tumor_lat):
    """compute_n7_from_ln_features (verbatim logic used to regenerate the official N labels)."""
    if len(nodes) == 0:
        return "N0"
    la = [r["long_axis_mm"] for r in nodes]
    mx = np.nanmax(la) if np.isfinite(la).any() else np.nan
    if not np.isfinite(mx) or mx <= 0:
        return np.nan
    if mx > 60.0:
        return "N3"
    if tumor_lat in ("left", "right"):
        ipsi = any(r["side"] == tumor_lat for r in nodes)
        if len(nodes) == 1 and ipsi and mx <= 30.0:
            return "N1"
    return "N2"


def rule_features(arr, sp, size_x, x0):
    tg, d3, cx, _ = t_size_group(arr, sp)
    lat = LN.laterality_from_x_index(cx + x0, size_x) if cx is not None and np.isfinite(cx) else np.nan
    cc, nodes = nodes_of(arr, sp, size_x, x0)
    return dict(T_size=tg, gtvp_diam_mm=d3, tumor_lat=lat, n_nodes=len(nodes),
                node_max_long_mm=max([r["long_axis_mm"] for r in nodes if np.isfinite(r["long_axis_mm"])], default=np.nan),
                N_rule=n_rule(nodes, lat)), cc, nodes


# ------------------------------------------------------------------------------------- per patient
def load_on(path, ref):
    im = sitk.ReadImage(str(path))
    same = (im.GetSize() == ref.GetSize() and np.allclose(im.GetOrigin(), ref.GetOrigin(), atol=1e-3)
            and np.allclose(im.GetDirection(), ref.GetDirection(), atol=1e-4)
            and np.allclose(im.GetSpacing(), ref.GetSpacing(), atol=1e-5))
    if not same:
        im = sitk.Resample(im, ref, sitk.Transform(), sitk.sitkNearestNeighbor, 0, sitk.sitkUInt8)
    return sitk.GetArrayFromImage(im).astype(np.uint8)


def process(args):
    pid, pet_path = args
    ref = sitk.ReadImage(str(GT_DIR / pid / "images/head-neck-tumor-segmentation/output.mha"))
    sp, size_x = ref.GetSpacing(), ref.GetSize()[0]
    vox_ml = float(np.prod(sp)) / 1000
    gt = sitk.GetArrayFromImage(ref).astype(np.uint8)
    preds = {}
    for m, (d, pat, _, _) in METHODS.items():
        f = d / pat.format(pid)
        preds[m] = load_on(f, ref) if f.is_file() else None

    # crop everything to the union bounding box (+margin) to save memory; laterality uses the full-image x index
    nz = [a for a in [gt] + [p for p in preds.values() if p is not None] if a.any()]
    if nz:
        u = np.zeros(gt.shape, bool)
        for a in nz:
            u |= a > 0
        lo = np.maximum(np.argwhere(u).min(0) - 3, 0)
        hi = np.argwhere(u).max(0) + 4
    else:
        lo, hi = np.zeros(3, int), np.array(gt.shape)
    sl = tuple(slice(a, b) for a, b in zip(lo, hi))
    x0 = int(lo[2])

    pat = dict(PatientID=pid, vox_ml=vox_ml,
               gtvp_ml=float((gt == 1).sum() * vox_ml), gtvn_ml=float((gt == 2).sum() * vox_ml))
    # SUVmax inside the GT structures (PET resampled linearly onto the GT grid)
    try:
        pet = sitk.Resample(sitk.Cast(sitk.ReadImage(str(pet_path)), sitk.sitkFloat32), ref, sitk.Transform(),
                            sitk.sitkLinear, 0.0, sitk.sitkFloat32)
        pa = sitk.GetArrayFromImage(pet)
        for c, s in ((1, "gtvp"), (2, "gtvn")):
            pat[f"suvmax_{s}"] = float(pa[gt == c].max()) if (gt == c).any() else np.nan
        del pa, pet
    except Exception as e:  # noqa: BLE001
        print(f"  {pid}: PET failed ({e})", flush=True)
    gt = gt[sl]
    gfeat, gcc, gnodes = rule_features(gt, sp, size_x, x0)
    pat.update({f"gt_{k}": v for k, v in gfeat.items()})

    case_rows, node_rows, pnode_rows = [], [], []
    for m, a in preds.items():
        r = dict(PatientID=pid, method=m, mask_found=a is not None)
        if a is None:
            case_rows.append(r)
            continue
        a = a[sl]
        for c, s in ((1, "GTVp"), (2, "GTVn")):
            g, p = gt == c, a == c
            r[f"{s}_gt"], r[f"{s}_pred"], r[f"{s}_inter"] = int(g.sum()), int(p.sum()), int((g & p).sum())
        # cross-label confusion (GT node predicted as primary and vice versa)
        r["gtvn_as_gtvp"] = int(((gt == 2) & (a == 1)).sum())
        r["gtvp_as_gtvn"] = int(((gt == 1) & (a == 2)).sum())
        feat, pcc, pnodes = rule_features(a, sp, size_x, x0)
        r.update({f"pred_{k}": v for k, v in feat.items()})
        # lesion-level node detection (GT node detected = overlaps a predicted GTVn voxel)
        pn = a == 2
        det = 0
        for nd in gnodes:
            comp = gcc == nd["label"]
            ov = int((comp & pn).sum())
            node_rows.append(dict(PatientID=pid, method=m, node=nd["label"], voxels=nd["voxels"],
                                  volume_ml=nd["voxels"] * vox_ml, long_axis_mm=nd["long_axis_mm"],
                                  short_axis_mm=nd["short_axis_mm"], side=nd["side"], detected=ov > 0,
                                  overlap_voxels=ov, labelled_primary=int((comp & (a == 1)).sum())))
            det += ov > 0
        gn = gt == 2
        fp = 0
        for nd in pnodes:
            comp = pcc == nd["label"]
            tp = bool((comp & gn).any())
            pnode_rows.append(dict(PatientID=pid, method=m, node=nd["label"], voxels=nd["voxels"],
                                   volume_ml=nd["voxels"] * vox_ml, long_axis_mm=nd["long_axis_mm"],
                                   true_positive=tp, on_gt_primary=bool((comp & (gt == 1)).any())))
            fp += not tp
        r.update(gt_nodes=len(gnodes), gt_nodes_detected=det, pred_nodes_fp=fp)
        case_rows.append(r)
    return pat, case_rows, node_rows, pnode_rows


# ------------------------------------------------------------------------------------- predictions & labels
def prediction_table(pids):
    rows = []
    for m, (_, _, tab, kind) in METHODS.items():
        d = pd.read_csv(tab)
        if kind == "ours":
            d = d.set_index("PatientID")
            for pid in pids:
                x = d.loc[pid]
                rows.append(dict(PatientID=pid, method=m, T_pred=OUR_T[int(x.T_pred)], N_pred=OUR_N[int(x.N_pred)],
                                 rfs_pred=-float(x.Risk_score),  # higher = longer RFS, like the submitted outputs
                                 **{f"T_prob{c}": x.get(f"T_prob_c{c}", np.nan) for c in range(4)},
                                 **{f"N_prob{c}": x.get(f"N_prob_c{c}", np.nan) for c in range(4)}))
        else:
            d = d.set_index("case")
            for pid in pids:
                x = d.loc[pid]
                rows.append(dict(PatientID=pid, method=m, T_pred=str(x["t-stage"]).strip('"'),
                                 N_pred=str(x["n-stage"]).strip('"'), rfs_pred=float(x["recurrence-free-survival"])))
    return pd.DataFrame(rows)


def labels():
    man = json.loads((ARCHIVE / "manifest.json").read_text())["cases"]
    rows = []
    for c in man:
        pid = c["patient_id"]
        g = GT_DIR / pid
        rows.append(dict(PatientID=pid, T_true=json.loads((g / "t-stage.json").read_text()),
                         N_true=json.loads((g / "n-stage.json").read_text()),
                         RFS=float(c["labels"]["RFS"]), Relapse=int(c["labels"]["Relapse"]),
                         pet_path=str(ARCHIVE / c["upload_dir"] / "images/pet" / c["pet_image_name"])))
    lab = pd.DataFrame(rows)
    rfs = {p: float(json.loads((GT_DIR / p / "rfs.json").read_text())) for p in lab.PatientID}
    assert np.allclose(lab.RFS, lab.PatientID.map(rfs)), "manifest RFS != ground-truth rfs.json"
    clin = pd.read_csv(CLIN).set_index("PatientID")
    keep = ["center", "Age", "Gender", "HPV Status", "T_ehr", "N_ehr", "T_regen", "N_regen", "RFS", "Relapse"]
    lab = lab.join(clin[keep].rename(columns={"RFS": "RFS_clin", "Relapse": "Relapse_clin"}), on="PatientID")
    bad = lab[(lab.RFS != lab.RFS_clin) | (lab.Relapse != lab.Relapse_clin)]
    if len(bad):
        print(f"NOTE: {len(bad)} patients with official RFS/relapse != clinical table: {bad.PatientID.tolist()[:10]}")
    return lab.drop(columns=["RFS_clin", "Relapse_clin"])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--workers", type=int, default=16)
    ap.add_argument("--limit", type=int, default=0, help="smoke test: random N patients")
    ap.add_argument("--out", default=str(HERE / "out"))
    args = ap.parse_args()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)

    lab = labels()
    if args.limit:
        lab = lab.sample(args.limit, random_state=0).reset_index(drop=True)  # random subset (all centres)
    for m, (d, pat, _, _) in METHODS.items():
        miss = [p for p in lab.PatientID if not (d / pat.format(p)).is_file()]
        print(f"{m:11s} masks missing: {len(miss)} {miss[:5]}")
    preds = prediction_table(lab.PatientID.tolist())

    pats, cases, nodes, pnodes = [], [], [], []
    with ProcessPoolExecutor(args.workers) as ex:
        for i, (p, c, n, pn) in enumerate(ex.map(process, zip(lab.PatientID, lab.pet_path)), 1):
            pats.append(p); cases += c; nodes += n; pnodes += pn
            if i % 20 == 0 or i == len(lab):
                print(f"  {i}/{len(lab)}", flush=True)

    P = lab.drop(columns="pet_path").merge(pd.DataFrame(pats), on="PatientID")
    C = pd.DataFrame(cases).merge(preds, on=["PatientID", "method"], how="left")
    P.to_csv(out / "patients.csv", index=False)
    C.to_csv(out / "cases.csv", index=False)
    pd.DataFrame(nodes).to_csv(out / "nodes.csv", index=False)
    pd.DataFrame(pnodes).to_csv(out / "pred_nodes.csv", index=False)

    # sanity: the N rule on the GT mask should reproduce the official N label (it generated it)
    agree_n = (P.gt_N_rule == P.N_true).mean()
    # official T = size rule only where it is size-definitive (T0/T1/T2); "T3 or T4" keeps the EHR T (any class)
    dfn = P.gt_T_size.isin(["T0", "T1", "T2"])
    agree_t = (P.loc[dfn, "gt_T_size"] == P.loc[dfn, "T_true"]).mean()
    print(f"\nN rule on GT mask == official N: {agree_n:.3f} | size-definitive T on GT mask == official T: "
          f"{agree_t:.3f} (n={dfn.sum()})")
    for c in ("suvmax_gtvp",):
        print("SUVmax GTVp median by center (PET units differ between centers -> use within-center ranks):",
              P.groupby("center")[c].median().round(1).to_dict())
    print(f"wrote {out}/{{patients,cases,nodes,pred_nodes}}.csv  ({len(P)} patients, {len(C)} case rows)")


if __name__ == "__main__":
    main()
