#!/usr/bin/env python3
"""
Checkpoint ensemble + per-checkpoint spread on the official challenge TEST split.

PRE-SPECIFIED ensemble (decided before looking at any test result; do not change it after seeing them):
  members  = the --top_k (default 5) best_challenge_epNNN.pt snapshots with the highest VALIDATION
             challenge score (score stored in each checkpoint). No test information is used.
  seg      = mean of the members' softmax probabilities -> argmax
  T / N    = mean of the members' softmax probabilities -> argmax
  risk     = mean of the members' risk scores after z-scoring each member's scores over the test cohort
             (label-free; Cox outputs of different checkpoints are on different scales)
Each member runs its own full pipeline (its seg logits feed its own mask properties -> T/N -> risk).

Also written, as a SEPARATE, clearly labelled analysis (never used to pick a model):
  members.csv  every best_challenge snapshot, every best_legacy snapshot and last.pt evaluated alone
               on test (validation score, epoch, test metrics), to show how much test performance varies
               between checkpoints that look similar on validation.

Metrics follow the HECKTOR 2026 evaluation code (BioMedIA-MBZUAI/HECKTOR2026):
  aggregated Dice per structure (2*sum(intersection) / sum(gt + pred)), averaged over GTVp/GTVn;
  balanced accuracy for T (T0 merged into T1) and N, averaged; Harrell's C-index (higher risk = earlier);
  score = 0.25*Dice + 0.35*mean(bal.acc. T, N) + 0.40*C-index.
  Dice: GT voxels are counted in the FULL 1 mm mask (the model predicts nothing outside its crop), so there is
  no crop bias. The 1 mm grid differs from the official original grid by < 0.4 % in total GT volume.

Output: <run_dir>/test_results_ensemble/{predictions.csv, metrics.json, members.csv, member_predictions/}

--save_masks NAME ...   also write predicted masks (0 bg, 1 GTVp, 2 GTVn) on the ORIGINAL CT grid used by the official
  evaluation, for the comparison with other teams: NAME = "ensemble" and/or checkpoint files
  (e.g. best_challenge_ep224.pt). The model-grid argmax is pasted back into the 1 mm nnU-Net-raw volume (exact
  inverse of the centre ResizeWithPadOrCrop) and resampled (nearest neighbour) onto the official GT grid
  (<gt_root>/<pid>/images/head-neck-tumor-segmentation/output.mha). Written to <out_dir>/masks/<name>/<pid>.mha.
  Use with --no_spread and a separate --out_dir so the full spread table is not overwritten.

  python ensemble_challenge.py --run_dir /nfs-stor/.../runs_hecktor2026_challenge/<run_name>
"""
from __future__ import annotations

import os

os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")

import argparse
import json
import re
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

import numpy as np
import pandas as pd
import SimpleITK as sitk
import torch
from sklearn.metrics import balanced_accuracy_score
from sksurv.metrics import concordance_index_censored
from torch.utils.data import DataLoader

import ehr_prep
import run_loco as RL
from ehr_prep import FittedEHRPreprocessor, n_T_classes
from helpers_data import BatchMaskPropsExtractor
from prog_model_deep import CoxPHUnifiedDeep
from seg_model import UNet3DWithFeatures
from tn_model_deep import TNHeadUnifiedDeep

DATA_DIR = HERE.parent / "data"
W_SEG, W_TN, W_COX = 0.25, 0.35, 0.40
GT_ROOT = Path("/nfs-stor/shahad.hardan/testing_data_GC_archive_2026/ground_truth")


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--run_dir", required=True)
    p.add_argument("--ehr_csv", default=str(DATA_DIR / "ehr_combined_2026_all_regenerated.csv"))
    p.add_argument("--paths_csv", default=str(DATA_DIR / "paths_2026_all_regenerated.csv"))
    p.add_argument("--top_k", type=int, default=5, help="ensemble size (pre-specified)")
    p.add_argument("--spatial_size", type=int, nargs=3, default=[160, 160, 224])
    p.add_argument("--tn_head", choices=list(RL.TN_HEAD_PRESETS), default="shallow")
    p.add_argument("--merge_t0_into_t1", type=RL._str2bool, default=True)
    p.add_argument("--batch_size", type=int, default=2)
    p.add_argument("--num_workers", type=int, default=4)
    p.add_argument("--no_spread", action="store_true", help="skip the per-checkpoint spread analysis")
    p.add_argument("--out_dir", default=None, help="default <run_dir>/test_results_ensemble")
    p.add_argument("--smoke", action="store_true", help="CPU test: 2 snapshots + last.pt, 2 test cases")
    p.add_argument("--save_masks", nargs="*", default=[],
                   help='"ensemble" and/or checkpoint file names, e.g. best_challenge_ep224.pt best_challenge_ep057.pt')
    p.add_argument("--gt_root", default=str(GT_ROOT), help="official GT archive: defines the original CT grid")
    return p.parse_args()


# ----------------------------------------------------------------------------------------------- metrics
def official_metrics(df: pd.DataFrame) -> dict:
    m = {}
    for tag, col in (("", "_gt_voxels_full"), ("_crop", "_gt_voxels")):  # full-volume GT (main) and in-crop GT
        for s in ("GTVp", "GTVn"):
            gt = df[f"{s}{col}"] if f"{s}{col}" in df else df[f"{s}_gt_voxels"]
            den = (gt + df[f"{s}_pred_voxels"]).sum()
            m[f"dice_agg_{s}{tag}"] = float(2 * df[f"{s}_inter_voxels"].sum() / den) if den > 0 else 1.0
        m[f"dice_agg_mean{tag}"] = (m[f"dice_agg_GTVp{tag}"] + m[f"dice_agg_GTVn{tag}"]) / 2
    # leaderboard Dice (primary): mean per-patient Dice over all patients; absent in GT and prediction = 1
    for s in ("GTVp", "GTVn"):
        gt = df[f"{s}_gt_voxels_full"] if f"{s}_gt_voxels_full" in df else df[f"{s}_gt_voxels"]
        den = gt + df[f"{s}_pred_voxels"]
        m[f"dice_lb_{s}"] = float(np.where(den > 0, 2 * df[f"{s}_inter_voxels"] / den.clip(lower=1), 1.0).mean())
    m["dice_lb_mean"] = (m["dice_lb_GTVp"] + m["dice_lb_GTVn"]) / 2
    m["T_balanced_accuracy"] = float(balanced_accuracy_score(df.T_true, df.T_pred))
    m["N_balanced_accuracy"] = float(balanced_accuracy_score(df.N_true, df.N_pred))
    m["tn_balacc_mean"] = (m["T_balanced_accuracy"] + m["N_balanced_accuracy"]) / 2
    ev = df.RFS_event.astype(bool).values
    m["c_index"] = (float(concordance_index_censored(ev, df.RFS_time.values, df.Risk_score.values)[0])
                    if ev.any() else float("nan"))
    m["weighted_score_lb"] = W_SEG * m["dice_lb_mean"] + W_TN * m["tn_balacc_mean"] + W_COX * m["c_index"]  # leaderboard
    m["weighted_score"] = W_SEG * m["dice_agg_mean"] + W_TN * m["tn_balacc_mean"] + W_COX * m["c_index"]
    m["weighted_score_crop"] = W_SEG * m["dice_agg_mean_crop"] + W_TN * m["tn_balacc_mean"] + W_COX * m["c_index"]
    return m


# ----------------------------------------------------------------------------------------------- masks
def _geom(path):
    r = sitk.ImageFileReader()
    r.SetFileName(str(path))
    r.ReadImageInformation()
    return r.GetSize(), r.GetOrigin(), r.GetSpacing(), r.GetDirection()


def _axis_slices(n, t):
    """MONAI ResizeWithPadOrCrop (centre) along one axis of length n -> target t:
    (slice in the original volume, slice in the model grid)."""
    if n >= t:  # CenterSpatialCrop: start = n//2 - t//2
        s = n // 2 - t // 2
        return slice(s, s + t), slice(0, t)
    b = (t - n) // 2  # SpatialPad, symmetric
    return slice(0, n), slice(b, b + n)


def uncrop(lbl_xyz: np.ndarray, size_xyz) -> np.ndarray:
    """Model-grid labels (x, y, z) -> full 1 mm volume, returned as (z, y, x) for SimpleITK."""
    full = np.zeros(tuple(size_xyz), np.uint8)
    sl = [_axis_slices(n, t) for n, t in zip(size_xyz, lbl_xyz.shape)]
    full[tuple(a for a, _ in sl)] = lbl_xyz[tuple(b for _, b in sl)]
    return full.transpose(2, 1, 0)


def to_original_grid(lbl_xyz, ref_1mm_path, gt_path):
    size, org, spc, dirn = _geom(ref_1mm_path)
    img = sitk.GetImageFromArray(uncrop(np.asarray(lbl_xyz, np.uint8), size))
    img.SetOrigin(org); img.SetSpacing(spc); img.SetDirection(dirn)
    tsize, torg, tspc, tdir = _geom(gt_path)
    return sitk.Resample(img, tsize, sitk.Transform(), sitk.sitkNearestNeighbor, torg, tspc, tdir, 0, sitk.sitkUInt8)


def gt_path_for(gt_root, pid):
    return Path(gt_root) / pid / "images" / "head-neck-tumor-segmentation" / "output.mha"


def check_geometry(pid, seg_gt_xyz, ct_path, mask_path, gt_root):
    """Smoke check: (1) uncrop(model-grid GT) equals the 1 mm GT inside the crop; (2) the 1 mm GT resampled
    to the original grid overlaps the official GT (only interpolation loss expected)."""
    full = sitk.GetArrayFromImage(sitk.ReadImage(str(mask_path)))           # (z, y, x)
    size = full.shape[::-1]
    crop_box = uncrop(np.ones_like(seg_gt_xyz, dtype=np.uint8), size).astype(bool)
    same = bool((uncrop(seg_gt_xyz, size)[crop_box] == full[crop_box]).all())
    # full 1 mm GT through the same resampling path as the predictions -> compare with the official GT
    rs = sitk.GetArrayFromImage(to_original_grid(full.transpose(2, 1, 0), ct_path, gt_path_for(gt_root, pid)))
    g = sitk.GetArrayFromImage(sitk.ReadImage(str(gt_path_for(gt_root, pid))))
    d = {c: 2 * ((rs == c) & (g == c)).sum() / max((rs == c).sum() + (g == c).sum(), 1) for c in (1, 2)}
    print(f"  [geometry] {pid}: uncrop(model GT) == 1 mm GT inside crop: {same} | "
          f"1 mm GT -> original grid vs official GT Dice: GTVp {d[1]:.3f} GTVn {d[2]:.3f}", flush=True)
    return same


# ----------------------------------------------------------------------------------------------- models
def build_models(ds, pre, tn_head, device):
    card = [len(pre.cat_maps[c]) for c in pre.config.cat_cols]
    mp_dim = BatchMaskPropsExtractor(use_soft=False).props_dim
    seg = UNet3DWithFeatures(in_channels=2, out_channels=3).to(device)
    tn = TNHeadUnifiedDeep(agg_feat_dim=seg.agg_feat_dim, ehr_num_dim=ds.num_dim, ehr_cat_cardinalities=card,
                           mask_props_dim=mp_dim, num_T=RL.N_CLASSES["T"], num_N=RL.N_CLASSES["N"],
                           **RL.TN_HEAD_PRESETS[tn_head]).to(device)
    cox = CoxPHUnifiedDeep(agg_feat_dim=seg.agg_feat_dim, ehr_num_dim=ds.num_dim, ehr_cat_cardinalities=card,
                           mask_props_dim=mp_dim, use_tn_preds=True, num_T=RL.N_CLASSES["T"],
                           num_N=RL.N_CLASSES["N"]).to(device)
    return seg, tn, cox


def load_member(path, ds, pre, tn_head, device):
    ck = torch.load(path, map_location="cpu", weights_only=False)
    seg, tn, cox = build_models(ds, pre, tn_head, device)
    seg.load_state_dict(ck["seg_model"]); tn.load_state_dict(ck["tnm_model"]); cox.load_state_dict(ck["cox_model"])
    for m in (seg, tn, cox):
        m.eval()
    return dict(name=path.name, epoch=int(ck["epoch"]), val_score=float(ck.get("score", np.nan)),
                seg=seg, tn=tn, cox=cox)


def counts(pred_lbl, gt):
    out = {}
    for cls, s in ((1, "GTVp"), (2, "GTVn")):
        p, g = (pred_lbl == cls).float(), (gt == cls).float()
        out[s] = ((p * g).sum(dim=(1, 2, 3)).cpu().numpy(), g.sum(dim=(1, 2, 3)).cpu().numpy(),
                  p.sum(dim=(1, 2, 3)).cpu().numpy())
    return out


def rows_for(pids, batch, Tp, Np, risk, cnt):
    rows = []
    for i, pid in enumerate(pids):
        r = {"PatientID": pid,
             "T_true": int(batch["labels"]["T"][i]), "T_pred": int(Tp[i].argmax()),
             "N_true": int(batch["labels"]["N"][i]), "N_pred": int(Np[i].argmax()),
             **{f"T_prob_c{c}": float(Tp[i, c]) for c in range(Tp.shape[1])},
             **{f"N_prob_c{c}": float(Np[i, c]) for c in range(Np.shape[1])},
             "RFS_time": float(batch["labels"]["rfs_time"][i]), "RFS_event": float(batch["labels"]["rfs_event"][i]),
             "Risk_score": float(risk[i])}
        for s in ("GTVp", "GTVn"):
            inter, gt, pr = (x[i] for x in cnt[s])
            r[f"Dice_{s}"] = float((2 * inter + 1e-6) / (gt + pr + 1e-6))
            r[f"{s}_gt_voxels"], r[f"{s}_pred_voxels"], r[f"{s}_inter_voxels"] = float(gt), float(pr), float(inter)
        rows.append(r)
    return rows


@torch.no_grad()
def run(members, loader, device, mpx, save=None, ct_paths=None, mask_paths=None, gt_root=GT_ROOT, check=False):
    """One pass over the test set; returns per-member prediction frames and ensemble pieces.
    save: {name: out_dir} for "ensemble" / member names whose masks are written on the original CT grid."""
    save = save or {}

    def write(name, lbl, pids):
        if name not in save:
            return
        lbl = lbl.to(torch.uint8).cpu().numpy()
        for i, pid in enumerate(pids):
            sitk.WriteImage(to_original_grid(lbl[i], ct_paths[pid], gt_path_for(gt_root, pid)),
                            str(save[name] / f"{pid}.mha"), True)

    per = {m["name"]: [] for m in members}
    ens_rows, ens_risk_raw = [], []
    for batch in loader:
        image = batch["image"].to(device, non_blocking=True)
        gt = batch["seg_gt"].to(device, non_blocking=True).long()
        num, cat = batch["ehr_num"].to(device), batch["ehr_cat"].to(device)
        pids = list(batch["pid"])
        if check:
            for i, pid in enumerate(pids):
                assert check_geometry(pid, batch["seg_gt"][i].numpy().astype(np.uint8), ct_paths[pid],
                                      mask_paths[pid], gt_root), f"crop inverse wrong for {pid}"
        sp, sx = RL.get_spacing_from_batch(batch), RL.get_sizes_x_from_batch(batch)
        prob_sum, T_sum, N_sum, risks = None, 0, 0, []
        for m in members:
            out = m["seg"](image)
            logits, feat = out["seg_logits"], out["agg_feat"]
            props = mpx(logits, sp, sx, pids)
            tnl = m["tn"](feat, num, cat, props)
            risk = m["cox"](feat, num, cat, props, tn_logits=tnl).float().view(-1).cpu().numpy()
            Tp = torch.softmax(tnl["T"], 1).cpu().numpy()
            Np = torch.softmax(tnl["N"], 1).cpu().numpy()
            lbl = logits.argmax(1)
            per[m["name"]] += rows_for(pids, batch, Tp, Np, risk, counts(lbl, gt))
            write(m["name"], lbl, pids)
            if m.get("in_ensemble"):
                pr = torch.softmax(logits.float(), 1)
                prob_sum = pr if prob_sum is None else prob_sum + pr
                T_sum, N_sum = T_sum + Tp, N_sum + Np
                risks.append(risk)
            del out, logits, feat
        k = sum(bool(m.get("in_ensemble")) for m in members)
        lbl = prob_sum.argmax(1)
        cnt = counts(lbl, gt)
        write("ensemble", lbl, pids)
        ens_rows += rows_for(pids, batch, T_sum / k, N_sum / k, np.zeros(len(pids)), cnt)
        ens_risk_raw.append(np.stack(risks, 1))  # (batch, k)
        print(f"  {len(ens_rows)} cases", flush=True)
    return {n: pd.DataFrame(r) for n, r in per.items()}, pd.DataFrame(ens_rows), np.concatenate(ens_risk_raw, 0)


def main():
    args = parse_args()
    ehr_prep.MERGE_T0_INTO_T1 = args.merge_t0_into_t1
    RL.N_CLASSES["T"] = n_T_classes()
    run_dir = Path(args.run_dir)
    out = Path(args.out_dir) if args.out_dir else run_dir / "test_results_ensemble"
    out.mkdir(parents=True, exist_ok=True)
    if args.smoke:
        args.top_k, args.num_workers, args.batch_size = 2, 0, 1
    device = "cuda" if torch.cuda.is_available() else "cpu"

    # ---- test data exactly as run_challenge.py --eval_only builds it
    ehr, paths_df = pd.read_csv(args.ehr_csv), pd.read_csv(args.paths_csv)
    ehr["PatientID"] = ehr["PatientID"].astype(str)
    paths_df["PatientID"] = paths_df["PatientID"].astype(str)
    sp = json.loads((run_dir / "split.json").read_text())
    df_test = ehr[ehr["PatientID"].isin(sp["test_pids"])].copy()
    if args.smoke:  # one relapse + one censored case
        df_test = pd.concat([df_test[df_test.Relapse == 1].head(1), df_test[df_test.Relapse == 0].head(1)])
    pre = FittedEHRPreprocessor.load(str(run_dir / "preprocessor" / "ehr_preprocessor.pkl"))
    ds_te = RL.build_test_dataset(df_test, paths_df, pre, tuple(args.spatial_size))
    dl = DataLoader(ds_te, batch_size=args.batch_size, shuffle=False, num_workers=args.num_workers,
                    pin_memory=device == "cuda")
    mpx = BatchMaskPropsExtractor(use_soft=False)

    # ---- members
    snaps = sorted(run_dir.glob("best_challenge_ep*.pt"))
    if not snaps:
        raise SystemExit(f"no best_challenge_ep*.pt in {run_dir}")
    want = [n for n in args.save_masks if n != "ensemble"]
    for n in want:
        if not (run_dir / n).is_file():
            raise SystemExit(f"--save_masks: {run_dir / n} not found")
    paths = list(snaps)[-2:] if args.smoke else list(snaps)
    if args.smoke:
        paths += [run_dir / "last.pt"] + [run_dir / n for n in want if run_dir / n not in paths]
    elif not args.no_spread:
        paths += sorted(run_dir.glob("best_legacy_ep*.pt")) + [run_dir / "last.pt"]
    members = [load_member(p, ds_te, pre, args.tn_head, device) for p in paths if p.is_file()]
    chal = sorted([m for m in members if m["name"].startswith("best_challenge_ep")],
                  key=lambda m: m["val_score"], reverse=True)
    for m in chal[:args.top_k]:
        m["in_ensemble"] = True
    ens_names = [m["name"] for m in chal[:args.top_k]]
    print("Ensemble members (top-%d by VALIDATION challenge score):" % args.top_k)
    for m in chal[:args.top_k]:
        print(f"   {m['name']}  epoch {m['epoch']}  val score {m['val_score']:.4f}")
    if args.no_spread:
        members = [m for m in members if m.get("in_ensemble") or m["name"] in want]

    save = {}
    for n in args.save_masks:
        save[n] = out / "masks" / ("ensemble" if n == "ensemble" else Path(n).stem)
        save[n].mkdir(parents=True, exist_ok=True)
    if save:
        print("Saving masks on the original CT grid:", {k: str(v) for k, v in save.items()})
    pdd = paths_df.drop_duplicates("PatientID").set_index("PatientID")
    per, ens, risk_raw = run(members, dl, device, mpx, save=save, ct_paths=pdd.ct_path.to_dict(),
                             mask_paths=pdd.mask_path.to_dict(), gt_root=args.gt_root, check=args.smoke)

    # GT voxels in the FULL (uncropped) 1 mm mask: the model predicts nothing outside its crop, so
    # 2*sum(inter) / (sum(pred) + sum(full GT)) removes the crop bias of Dice exactly.
    mp = paths_df.drop_duplicates("PatientID").set_index("PatientID").mask_path
    full = {}
    for pid in ens.PatientID:
        a = sitk.GetArrayFromImage(sitk.ReadImage(mp[pid]))
        full[pid] = (int((a == 1).sum()), int((a == 2).sum()))
    for d in [ens] + list(per.values()):
        d["GTVp_gt_voxels_full"] = d.PatientID.map(lambda x: full[x][0])
        d["GTVn_gt_voxels_full"] = d.PatientID.map(lambda x: full[x][1])

    # ---- ensemble risk: mean of per-member z-scored risks (label-free)
    z = (risk_raw - risk_raw.mean(0, keepdims=True)) / (risk_raw.std(0, keepdims=True) + 1e-8)
    ens["Risk_score"] = z.mean(1)
    ens["Dice_Mean"] = 0.5 * (ens.Dice_GTVp + ens.Dice_GTVn)
    ens.to_csv(out / "predictions.csv", index=False)
    em = official_metrics(ens)
    (out / "metrics.json").write_text(json.dumps({
        "ensemble": "top-%d best_challenge snapshots by validation score (pre-specified)" % args.top_k,
        "members": ens_names, "seg": "mean softmax", "tn": "mean softmax",
        "risk": "mean of per-member z-scored risk over the test cohort",
        "dice": "aggregated (HECKTOR 2026); dice_agg_* = GT counted in the full 1 mm volume (crop bias removed), "
                "dice_agg_*_crop = GT inside the model crop only", **em}, indent=2))

    # ---- per-checkpoint spread (analysis only)
    (out / "member_predictions").mkdir(exist_ok=True)
    rows = []
    for m in members:
        d = per[m["name"]]
        d.to_csv(out / "member_predictions" / f"{Path(m['name']).stem}.csv", index=False)
        rows.append(dict(checkpoint=m["name"], epoch=m["epoch"], val_score=m["val_score"],
                         in_ensemble=bool(m.get("in_ensemble")),
                         submitted=(m["name"] == "best_challenge_ep%03d.pt" % chal[0]["epoch"]),
                         **official_metrics(d)))
    rows.append(dict(checkpoint="ENSEMBLE", epoch=np.nan, val_score=np.nan, in_ensemble=True, submitted=False, **em))
    tab = pd.DataFrame(rows)
    tab.to_csv(out / "members.csv", index=False)
    cols = ["checkpoint", "epoch", "val_score", "in_ensemble", "dice_lb_mean", "weighted_score_lb", "dice_agg_GTVp_crop", "dice_agg_GTVp",
            "dice_agg_GTVn_crop", "dice_agg_GTVn", "T_balanced_accuracy", "N_balanced_accuracy", "c_index",
            "weighted_score_crop", "weighted_score"]
    with pd.option_context("display.width", 220, "display.max_columns", 20):
        print("\n" + tab[cols].round(4).to_string(index=False))
    single = tab[tab.checkpoint.str.startswith("best_challenge_ep")]
    print(f"\nSingle best_challenge snapshots on test: weighted score min {single.weighted_score.min():.4f} | "
          f"median {single.weighted_score.median():.4f} | max {single.weighted_score.max():.4f}")
    print(f"Selected single checkpoint ({chal[0]['name']}, best on validation): "
          f"{tab.loc[tab.checkpoint == chal[0]['name'], 'weighted_score'].iloc[0]:.4f}")
    print(f"Pre-specified ensemble: {em['weighted_score']:.4f}")
    print(f"\nwrote {out}")


if __name__ == "__main__":
    main()
