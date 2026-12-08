#!/usr/bin/env python3
"""
Leave-one-center-out (LOCO) run of the unified multi-task pipeline on HECKTOR 2026.

One invocation = one held-out center:
  - test  : every eligible patient of --heldout_center
  - train : eligible patients of all other centers, minus a per-center val split
  - val   : --val_frac of each remaining center (used only for model selection)

Model (same as unified_case_uncertain/run_multi.py with --seg_model unet --prog_model cox_deep):
  - Segmentation : 3D UNet            (seg_model.UNet3DWithFeatures, 2 -> 3 channels: bg/GTVp/GTVn)
  - T / N staging: deep tabular+image  (tn_model_deep.TNHeadUnifiedDeep)
  - Prognosis    : deep Cox PH         (prog_model_deep.CoxPHUnifiedDeep)
  - Mask properties are extracted on the fly from the predicted segmentation
  - Multi-task loss: manual weights --lam_seg/--lam_tn/--lam_cox (default 0.25 / 0.35 / 0.40),
    or Kendall uncertainty weighting with --use_uncertainty True

Model selection (per-center validation split, every epoch, only epochs > --min_ckpt_epoch, default 50):
  two scores = w_seg*Dice + w_tn*mean(T,N balanced acc) + w_cox*C-index
    challenge : 0.25 / 0.35 / 0.40  (official HECKTOR 2026 weighting)  -> primary
    legacy    : 0.40 / 0.40 / 0.20
  Every improvement of a score is saved (weights only) as best_<score>_ep<NNN>.pt and copied to
  best_<score>.pt; last.pt (resumable) is written every epoch.

After training, best_challenge.pt and best_legacy.pt are each evaluated once on the held-out center:
  <out>/test_results/         (challenge-selected)  metrics.json, predictions.csv
  <out>/test_results_legacy/  (legacy-selected)     metrics.json, predictions.csv
Reported metrics: Dice (GTVp/GTVn), T & N accuracy / balanced-accuracy / macro-F1 / weighted-F1 /
per-class recall / confusion matrix, and RFS C-index.
"""

from __future__ import annotations

import os

os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")

import argparse
import json
import shutil
import sys
import time
import zlib
from pathlib import Path

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

import numpy as np
import pandas as pd
import torch
from lifelines.utils import concordance_index
from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    confusion_matrix,
    f1_score,
    recall_score,
)
from torch.utils.data import DataLoader

import ehr_prep
from ehr_prep import EHRPreprocessConfig, encode_N_stage, encode_T_stage, n_T_classes
from helpers_data import BatchMaskPropsExtractor
from losses_all import (
    RFSMetricAccumulator,
    TNLossConfig,
    TNMMetricsAccumulator,
    TNMMultiHeadLoss,
    class_weights_inverse_freq,
    dice_metrics,
)
from losses_uncertainty import UncertaintyLossConfig, UncertaintyWeightedLoss
from prog_model_deep import CoxPHUnifiedDeep
from seg_model import UNet3DWithFeatures
from tn_model_deep import TNHeadUnifiedDeep
from train_multi import (
    eval_one_epoch_multitask,
    get_sizes_x_from_batch,
    get_spacing_from_batch,
    train_one_epoch_multitask,
)
from unified_dataset import UnifiedHecktorDataset, build_unified_datasets

DATA_DIR = HERE.parent / "data"
DEFAULT_EHR = str(DATA_DIR / "ehr_combined_2026.csv")
DEFAULT_PATHS = str(DATA_DIR / "paths_2026.csv")
DEFAULT_OUT_ROOT = "/nfs-stor/shahad.hardan/runs_hecktor2026_loco"

# Number of classes per staging head. T: 4 (T0 merged into T1, default) or 5 -> set in main() from --merge_t0_into_t1.
N_CLASSES = {"T": 4, "N": 4}

# T/N head capacity presets (kwargs of TNHeadUnifiedDeep). "deep" = the class defaults (unchanged behaviour).
# "shallow": 1 residual tabular block, 1 gated-fusion layer, 2-layer task heads, narrower widths -> far fewer
# stacked LayerNorm/dropout layers between the input features and the logits.
TN_HEAD_PRESETS = {
    "deep": {},
    "shallow": dict(tab_emb=128, fuse_dim=256, tab_mlp_dim=256, tab_num_blocks=1,
                    fuse_num_layers=1, head_hidden=128, head_num_layers=2),
}

# Two checkpoint-selection scores, both = w_seg*mean Dice + w_tn*mean(T,N balanced acc) + w_cox*C-index
# (computed on the per-center validation split every epoch; independent of the loss weights --lam_*):
#   challenge : the official HECKTOR 2026 weighting (leaderboard "Weighted Score")  -> PRIMARY
#   legacy    : weighting used by the unified pipeline (0.4 / 0.4 / 0.2)
SCORE_WEIGHTS = {"challenge": (0.25, 0.35, 0.40), "legacy": (0.4, 0.4, 0.2)}


# --------------------------------------------------------------------------------------
# Args
# --------------------------------------------------------------------------------------
def _str2bool(v):
    if isinstance(v, bool):
        return v
    s = str(v).strip().lower()
    if s in ("true", "1", "yes", "y"):
        return True
    if s in ("false", "0", "no", "n"):
        return False
    raise argparse.ArgumentTypeError(f"Boolean value expected, got {v!r}")


def parse_args():
    p = argparse.ArgumentParser(description="HECKTOR 2026 leave-one-center-out run")
    p.add_argument("--heldout_center", required=True, help="Center used as the test set, e.g. CHUM, MDA, CHUB")
    p.add_argument("--ehr_csv", default=DEFAULT_EHR)
    p.add_argument("--paths_csv", default=DEFAULT_PATHS)
    p.add_argument("--out_root", default=DEFAULT_OUT_ROOT)
    p.add_argument("--run_name", default=None, help="Sub-folder of out_root (default: derived from hyper-params)")
    p.add_argument("--epochs", type=int, default=300)
    p.add_argument("--batch_size", type=int, default=2)
    p.add_argument("--lr", type=float, default=2e-4)
    p.add_argument("--val_frac", type=float, default=0.15, help="Fraction of each non-held-out center used for validation")
    p.add_argument("--spatial_size", type=int, nargs=3, default=[128, 128, 128])
    p.add_argument("--use_uncertainty", type=_str2bool, default=False,
                   help="Kendall uncertainty-weighted loss (default False = manual weights --lam_*)")
    p.add_argument("--lam_seg", type=float, default=0.25, help="Manual loss weight: segmentation (dice+CE)")
    p.add_argument("--lam_tn", type=float, default=0.35, help="Manual loss weight: T/N staging")
    p.add_argument("--lam_cox", type=float, default=0.40, help="Manual loss weight: prognosis (Cox)")
    p.add_argument("--merge_t0_into_t1", type=_str2bool, default=True,
                   help="True: T0 and T1 share class 0 (4 T classes, challenge-style). False: 5 T classes T0..T4")
    p.add_argument("--min_ckpt_epoch", type=int, default=50,
                   help="Checkpoints (best_<score>.pt and best_<score>_ep<N>.pt) are only saved for epochs > this value")
    p.add_argument("--tn_head", choices=list(TN_HEAD_PRESETS), default="deep",
                   help="Capacity of the T/N head: 'deep' (original, default for backward compatibility) or 'shallow'")
    p.add_argument("--val_split", choices=["center", "stratified"], default="center",
                   help="'center': random 15%% per center (original). 'stratified': per-center quota, but the patients "
                        "are drawn so the validation T and N class distributions are guaranteed valid (see --val_min_per_class)")
    p.add_argument("--val_min_per_class", type=int, default=8,
                   help="stratified split: every T and every N class needs at least this many validation patients")
    p.add_argument("--val_max_share_dev", type=float, default=0.03,
                   help="stratified split: |val class share - pool class share| must be <= this for every T and N class")
    p.add_argument("--num_workers", type=int, default=4)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--resume", action="store_true", help="Resume from last.pt if present; skip if already finished")
    p.add_argument("--eval_only", action="store_true",
                   help="Skip training. Load the latest challenge checkpoint (best_challenge.pt) and evaluate "
                        "it on the held-out center. Requires split.json from a previous training run.")
    p.add_argument("--force_eval", action="store_true",
                   help="With --eval_only, overwrite an existing test_results/metrics.json")
    p.add_argument("--wandb", action="store_true", help="Log to Weights & Biases (falls back silently if unavailable)")
    p.add_argument("--wandb_project", default="hecktor2026-loco")
    p.add_argument("--smoke", action="store_true", help="Tiny CPU-friendly run to check the code path")
    return p.parse_args()


# --------------------------------------------------------------------------------------
# Data
# --------------------------------------------------------------------------------------
def eligible_mask(df: pd.DataFrame) -> pd.Series:
    """Same rule as the unified pipeline: T-stage, N-stage and RFS must all be present."""
    t = encode_T_stage(df["T-stage"])
    n = encode_N_stage(df["N-stage"])
    return (~t.isna()) & (~n.isna()) & (~df["RFS"].isna())


def split_train_val(pool_df: pd.DataFrame, val_frac: float, seed: int):
    """
    Patient-level split stratified by center. The draw for a center depends only on
    (seed, center), so a center's val patients are identical in every LOCO fold.
    """
    train_pids, val_pids = [], []
    for center, g in pool_df.groupby("center"):
        pids = sorted(g["PatientID"].astype(str))
        rng = np.random.default_rng([seed, zlib.crc32(center.encode())])
        rng.shuffle(pids)
        n_val = int(round(len(pids) * val_frac)) if len(pids) >= 4 else 0
        if len(pids) >= 4:
            n_val = max(1, n_val)
        val_pids += pids[:n_val]
        train_pids += pids[n_val:]
    return sorted(train_pids), sorted(val_pids)


def _class_shares(y: np.ndarray, n_cls: int) -> np.ndarray:
    return np.bincount(y, minlength=n_cls) / max(len(y), 1)


def split_train_val_stratified(pool_df: pd.DataFrame, val_frac: float, seed: int, center_key: str,
                               min_per_class: int = 8, max_share_dev: float = 0.03, n_draws: int = 5000):
    """
    Patient-level split with the SAME per-center validation quotas as `split_train_val`, but the patients inside
    each center are chosen so that the validation T and N class distributions are valid:
      * every T class and every N class has >= `min_per_class` validation patients, and
      * |val share - pool share| <= `max_share_dev` for every T and N class.
    Search: `n_draws` random per-center draws (deterministic given (seed, held-out center)); the draw with the smallest
    worst-case share deviation is kept. If even the best draw is invalid the function raises (it never silently
    returns an unbalanced split). Uses only the training-pool labels (never the held-out center).
    Returns (train_pids, val_pids, info dict).
    """
    df = pool_df.copy()
    df["PatientID"] = df["PatientID"].astype(str)
    yT = encode_T_stage(df["T-stage"]).astype(int).to_numpy()
    yN = encode_N_stage(df["N-stage"]).astype(int).to_numpy()
    nT, nN = N_CLASSES["T"], N_CLASSES["N"]
    pool_T, pool_N = _class_shares(yT, nT), _class_shares(yN, nN)

    groups = []  # (indices into df, n_val) per center
    for center, g in df.reset_index(drop=True).groupby("center"):
        idx = g.index.to_numpy()
        n_val = int(round(len(idx) * val_frac)) if len(idx) >= 4 else 0
        if len(idx) >= 4:
            n_val = max(1, n_val)
        groups.append((idx, n_val))

    rng = np.random.default_rng([seed, zlib.crc32(center_key.encode()), 7])
    best = None
    for _ in range(n_draws):
        val_idx = np.concatenate([rng.permutation(idx)[:k] for idx, k in groups])
        cT = np.bincount(yT[val_idx], minlength=nT)
        cN = np.bincount(yN[val_idx], minlength=nN)
        dev = max(np.abs(cT / len(val_idx) - pool_T).max(), np.abs(cN / len(val_idx) - pool_N).max())
        ok = cT.min() >= min_per_class and cN.min() >= min_per_class and dev <= max_share_dev
        key = (not ok, dev)
        if best is None or key < best[0]:
            best = (key, val_idx.copy(), cT, cN, dev)
        if ok and dev <= 0.5 * max_share_dev:  # comfortably valid -> stop early (still deterministic)
            break
    (bad, _), val_idx, cT, cN, dev = best
    if bad:
        raise RuntimeError(
            f"No valid stratified validation split found in {n_draws} draws "
            f"(best: max share deviation {dev:.3f}, T counts {cT.tolist()}, N counts {cN.tolist()}). "
            f"Relax --val_min_per_class / --val_max_share_dev or raise --val_frac.")
    val_mask = np.zeros(len(df), dtype=bool)
    val_mask[val_idx] = True
    pids = df["PatientID"].to_numpy()
    info = {
        "val_split": "stratified", "n_val": int(val_mask.sum()), "max_share_dev": float(dev),
        "val_T_counts": cT.tolist(), "val_N_counts": cN.tolist(),
        "pool_T_shares": pool_T.round(4).tolist(), "pool_N_shares": pool_N.round(4).tolist(),
        "val_T_shares": (cT / val_mask.sum()).round(4).tolist(), "val_N_shares": (cN / val_mask.sum()).round(4).tolist(),
    }
    return sorted(pids[~val_mask]), sorted(pids[val_mask]), info


def build_test_dataset(df_test: pd.DataFrame, paths_df: pd.DataFrame, pre, spatial_size):
    """Transform the held-out center with the preprocessor fitted on the training split only."""
    cfg = pre.config
    df = df_test.copy()
    df[cfg.id_col] = df[cfg.id_col].astype(str)
    df[cfg.label_T] = encode_T_stage(df[cfg.label_T])
    df[cfg.label_N] = encode_N_stage(df[cfg.label_N])
    df = df.dropna(subset=[cfg.label_T, cfg.label_N, cfg.label_RFS]).copy()
    df[cfg.label_T] = df[cfg.label_T].astype(int)
    df[cfg.label_N] = df[cfg.label_N].astype(int)
    print(f"Held-out test set: {len(df)} patients | T counts {df[cfg.label_T].value_counts().sort_index().to_dict()}"
          f" | N counts {df[cfg.label_N].value_counts().sort_index().to_dict()}")
    X_num, X_cat, yT, yN, rfs_time, rfs_event, pids = pre.transform(df)
    return UnifiedHecktorDataset(
        X_num=X_num, X_cat=X_cat, yT=yT, yN=yN,
        rfs_time=rfs_time, rfs_event=rfs_event, pids=pids,
        paths_df=paths_df, spatial_size=tuple(spatial_size),
    )


# --------------------------------------------------------------------------------------
# Training
# --------------------------------------------------------------------------------------
def _safe_nanmean(vals):
    arr = np.asarray(vals, dtype=float)
    valid = ~np.isnan(arr)
    return float(arr[valid].mean()) if valid.any() else float("nan")


def weighted_score(dice, tn_balacc, cindex, w):
    """sum(w_i * x_i) / sum(w_i of available x_i); NaN components (e.g. undefined C-index) are skipped."""
    x = np.array([dice, tn_balacc, cindex], dtype=float)
    ok = ~np.isnan(x)
    return float((np.asarray(w)[ok] * x[ok]).sum() / np.asarray(w)[ok].sum()) if ok.any() else float("nan")


def fit(
    seg_model, tnm_model, prog_model, dl_tr, dl_va, tn_criterion,
    train_tn_acc, val_tn_acc, train_rfs_acc, val_rfs_acc,
    device, epochs, lr, out_dir: Path, mask_props_extractor, uncertainty_loss_module,
    resume: bool, use_amp: bool, wandb_run=None, loss_weights=(0.25, 0.35, 0.40),
    min_ckpt_epoch: int = 50,
):
    out_dir.mkdir(parents=True, exist_ok=True)
    last_path, log_path = out_dir / "last.pt", out_dir / "train_log.csv"

    params = list(seg_model.parameters()) + list(tnm_model.parameters()) + list(prog_model.parameters())
    if uncertainty_loss_module is not None:
        params += list(uncertainty_loss_module.parameters())
    optimizer = torch.optim.AdamW(params, lr=lr, weight_decay=1e-4)

    amp_enabled = bool(use_amp and device.startswith("cuda"))
    scaler = torch.amp.GradScaler("cuda", enabled=amp_enabled) if amp_enabled else None
    print(f"AMP (autocast + GradScaler): {'on' if amp_enabled else 'off (FP32)'}")

    warmup_steps = int(0.10 * epochs * len(dl_tr))
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs, eta_min=1e-6)

    start_epoch, global_step = 1, 0
    best = {k: {"score": -np.inf, "epoch": 0} for k in SCORE_WEIGHTS}
    log_rows = []

    if resume and last_path.is_file():
        ckpt = torch.load(last_path, map_location="cpu", weights_only=False)
        seg_model.load_state_dict(ckpt["seg_model"])
        tnm_model.load_state_dict(ckpt["tnm_model"])
        prog_model.load_state_dict(ckpt["cox_model"])
        optimizer.load_state_dict(ckpt["optimizer"])
        scheduler.load_state_dict(ckpt["scheduler"])
        if ckpt.get("scaler") is not None and scaler is not None:
            scaler.load_state_dict(ckpt["scaler"])
        if ckpt.get("uncertainty_loss_module") is not None and uncertainty_loss_module is not None:
            uncertainty_loss_module.load_state_dict(ckpt["uncertainty_loss_module"])
        start_epoch = ckpt["epoch"] + 1
        global_step = ckpt.get("global_step", 0)
        best = ckpt.get("best", best)
        if log_path.is_file():
            log_rows = pd.read_csv(log_path).to_dict("records")
        print(f"Resumed from {last_path}: finished epoch {start_epoch - 1}, continuing at {start_epoch}")

    for ep in range(start_epoch, epochs + 1):
        t0 = time.time()

        tr_losses, tr_metrics, global_step = train_one_epoch_multitask(
            seg_model=seg_model, tn_model=tnm_model, prog_model=prog_model,
            loader=dl_tr, optimizer=optimizer, tn_criterion=tn_criterion,
            tn_metrics_acc=train_tn_acc, rfs_metrics_acc=train_rfs_acc,
            device=device, scaler=scaler, use_amp=amp_enabled, grad_clip_max_norm=None,
            scheduler=None, global_step=global_step, warmup_steps=warmup_steps, base_lr=lr,
            lam_seg=loss_weights[0], lam_tn=loss_weights[1], lam_cox=loss_weights[2],
            mask_props_extractor=mask_props_extractor, epoch_num=ep,
            uncertainty_loss_module=uncertainty_loss_module, prog_model_type="cox_deep",
        )
        va_losses, va_metrics = eval_one_epoch_multitask(
            seg_model=seg_model, tn_model=tnm_model, prog_model=prog_model,
            loader=dl_va, tn_criterion=tn_criterion,
            tn_metrics_acc=val_tn_acc, rfs_metrics_acc=val_rfs_acc,
            device=device, lam_seg=loss_weights[0], lam_tn=loss_weights[1], lam_cox=loss_weights[2],
            mask_props_extractor=mask_props_extractor,
            uncertainty_loss_module=uncertainty_loss_module, prog_model_type="cox_deep",
        )

        dice_mean = va_metrics.get("dice_mean", np.nan)
        cindex = va_metrics.get("cindex", np.nan)
        tnm_score = _safe_nanmean([va_metrics.get("T_balacc", np.nan), va_metrics.get("N_balacc", np.nan)])
        scores = {k: weighted_score(dice_mean, tnm_score, cindex, w) for k, w in SCORE_WEIGHTS.items()}
        score = scores["challenge"]

        scheduler.step()

        row = {"epoch": ep, "epoch_time_sec": time.time() - t0, "val/selection_score": float(score),
               "val/score_challenge": scores["challenge"], "val/score_legacy": scores["legacy"],
               "val/tn_balacc_mean": tnm_score, "train/lr": optimizer.param_groups[0]["lr"]}
        row.update({f"train/{k}": v for k, v in tr_losses.items()})
        row.update({f"val/{k}": v for k, v in va_losses.items()})
        row.update({f"train/{k}": v for k, v in tr_metrics.items()})
        row.update({f"val/{k}": v for k, v in va_metrics.items()})
        if uncertainty_loss_module is not None:
            row.update({f"uncertainty/{k}": v for k, v in uncertainty_loss_module.get_sigmas().items()})
        # ---- log-only collapse monitor (does not influence training): number of classes the head predicts
        # at least once on the TRAIN set. 1 => the head outputs the same class for every patient.
        collapsed = []
        for head, n_cls in (("T", N_CLASSES["T"]), ("N", N_CLASSES["N"])):
            n_pred = sum(float(tr_metrics.get(f"{head}_recall_c{c}", 0.0) or 0.0) > 0.0 for c in range(n_cls))
            row[f"train/{head}_n_pred_classes"] = n_pred
            if n_pred <= 1:
                collapsed.append(head)
        row["train/head_collapsed"] = int(bool(collapsed))
        log_rows.append(row)
        pd.DataFrame(log_rows).to_csv(log_path, index=False)
        if collapsed and ep >= 20:
            print(f"    [COLLAPSE-WARNING] epoch {ep}: {'/'.join(collapsed)} head predicts a single class on the "
                  f"training set (balanced acc 0.25). Not acted upon - the run continues.", flush=True)
        if wandb_run is not None:
            wandb_run.log({k: v for k, v in row.items() if k != "epoch"}, step=ep)

        g = lambda k: va_metrics.get(k, float("nan"))
        print(
            f"Ep {ep:03d} [{row['epoch_time_sec']:.0f}s] "
            f"train L={tr_losses['loss_total']:.4f} | val L={va_losses['loss_total']:.4f} | "
            f"val dice={dice_mean:.3f} | "
            f"T acc={g('T_acc'):.3f} mF1={g('T_macroF1'):.3f} wF1={g('T_weightedF1'):.3f} | "
            f"N acc={g('N_acc'):.3f} mF1={g('N_macroF1'):.3f} wF1={g('N_weightedF1'):.3f} | "
            f"cindex={cindex:.3f} | score challenge={scores['challenge']:.3f} legacy={scores['legacy']:.3f}",
            flush=True,
        )

        # ---- best checkpoints: one per selection score, only for epoch > min_ckpt_epoch.
        # Every improvement is kept as best_<score>_ep<NNN>.pt (weights only); best_<score>.pt is a copy of the newest.
        if ep > min_ckpt_epoch:
            for k, sc in scores.items():
                sc_val = float(np.nan_to_num(sc, nan=-1.0))  # NaN -> -1 so the first eligible epoch always saves
                if sc_val > best[k]["score"]:
                    best[k] = {"score": sc_val, "epoch": ep}
                    snap = out_dir / f"best_{k}_ep{ep:03d}.pt"
                    torch.save(
                        {
                            "epoch": ep, "selection": k, "score": sc_val, "weights": list(SCORE_WEIGHTS[k]),
                            "scores": scores, "val_metrics": va_metrics,
                            "seg_model": seg_model.state_dict(),
                            "tnm_model": tnm_model.state_dict(),
                            "cox_model": prog_model.state_dict(),  # key kept for inference_unified.py compatibility
                            "uncertainty_loss_module": uncertainty_loss_module.state_dict() if uncertainty_loss_module is not None else None,
                        },
                        snap,
                    )
                    tmp = out_dir / f"best_{k}.pt.tmp"
                    shutil.copyfile(snap, tmp)
                    os.replace(tmp, out_dir / f"best_{k}.pt")
                    print(f"    * new best ({k}) score {sc_val:.4f} at epoch {ep} -> {snap.name}", flush=True)
        torch.save(
            {
                "epoch": ep, "global_step": global_step, "best": best,
                "best_score": best["challenge"]["score"], "best_epoch": best["challenge"]["epoch"],
                "seg_model": seg_model.state_dict(), "tnm_model": tnm_model.state_dict(),
                "cox_model": prog_model.state_dict(),
                "optimizer": optimizer.state_dict(), "scheduler": scheduler.state_dict(),
                "scaler": scaler.state_dict() if scaler is not None else None,
                "uncertainty_loss_module": uncertainty_loss_module.state_dict() if uncertainty_loss_module is not None else None,
                "score": float(score), "scores": scores, "val_metrics": va_metrics,
            },
            last_path,
        )
        if wandb_run is not None:
            wandb_run.summary.update({f"best_epoch_{k}": v["epoch"] for k, v in best.items()})

    return best


# --------------------------------------------------------------------------------------
# Held-out evaluation
# --------------------------------------------------------------------------------------
@torch.no_grad()
def per_case_dice(seg_logits, seg_gt, eps: float = 1e-6):
    pred = seg_logits.argmax(dim=1)
    out = {}
    for cls, name in ((1, "gtvp"), (2, "gtvn")):
        p, g = (pred == cls).float(), (seg_gt == cls).float()
        inter = (p * g).sum(dim=(1, 2, 3))
        den = p.sum(dim=(1, 2, 3)) + g.sum(dim=(1, 2, 3))
        out[name] = ((2 * inter + eps) / (den + eps)).cpu().numpy()
        out[f"{name}_gt_vox"] = g.sum(dim=(1, 2, 3)).cpu().numpy()
        out[f"{name}_pred_vox"] = p.sum(dim=(1, 2, 3)).cpu().numpy()  # for the challenge's aggregated Dice
        out[f"{name}_inter_vox"] = inter.cpu().numpy()                 # DSCagg = 2*sum(inter) / sum(gt + pred)
    return out


@torch.no_grad()
def predict(seg_model, tnm_model, prog_model, loader, device, mask_props_extractor) -> pd.DataFrame:
    seg_model.eval(); tnm_model.eval(); prog_model.eval()
    rows = []
    for batch in loader:
        image = batch["image"].to(device, non_blocking=True)
        seg_gt = batch["seg_gt"].to(device, non_blocking=True).long()
        ehr_num = batch["ehr_num"].to(device, non_blocking=True)
        ehr_cat = batch["ehr_cat"].to(device, non_blocking=True)
        pids = list(batch["pid"])

        seg_out = seg_model(image)
        seg_logits, deep_feat = seg_out["seg_logits"], seg_out["agg_feat"]
        mask_props = mask_props_extractor(
            seg_logits, get_spacing_from_batch(batch), get_sizes_x_from_batch(batch), pids
        )
        tn_logits = tnm_model(deep_feat, ehr_num, ehr_cat, mask_props)
        risk = prog_model(deep_feat, ehr_num, ehr_cat, mask_props, tn_logits=tn_logits)

        d = per_case_dice(seg_logits, seg_gt)
        T_prob = torch.softmax(tn_logits["T"], dim=1).cpu().numpy()
        N_prob = torch.softmax(tn_logits["N"], dim=1).cpu().numpy()
        for i, pid in enumerate(pids):
            rows.append({
                "PatientID": pid,
                "T_true": int(batch["labels"]["T"][i]), "T_pred": int(T_prob[i].argmax()),
                "N_true": int(batch["labels"]["N"][i]), "N_pred": int(N_prob[i].argmax()),
                **{f"T_prob_c{c}": float(T_prob[i, c]) for c in range(T_prob.shape[1])},
                **{f"N_prob_c{c}": float(N_prob[i, c]) for c in range(N_prob.shape[1])},
                "RFS_time": float(batch["labels"]["rfs_time"][i]),
                "RFS_event": float(batch["labels"]["rfs_event"][i]),
                "Risk_score": float(risk[i].float().cpu()),
                "Dice_GTVp": float(d["gtvp"][i]), "Dice_GTVn": float(d["gtvn"][i]),
                "Dice_Mean": float(0.5 * (d["gtvp"][i] + d["gtvn"][i])),
                "GTVp_gt_voxels": float(d["gtvp_gt_vox"][i]), "GTVn_gt_voxels": float(d["gtvn_gt_vox"][i]),
                "GTVp_pred_voxels": float(d["gtvp_pred_vox"][i]), "GTVn_pred_voxels": float(d["gtvn_pred_vox"][i]),
                "GTVp_inter_voxels": float(d["gtvp_inter_vox"][i]), "GTVn_inter_voxels": float(d["gtvn_inter_vox"][i]),
            })
    return pd.DataFrame(rows)


def classification_metrics(y_true, y_pred, prefix: str, n_cls: int) -> dict:
    y_true, y_pred = np.asarray(y_true, dtype=int), np.asarray(y_pred, dtype=int)
    out = {
        f"{prefix}_accuracy": float(accuracy_score(y_true, y_pred)),
        f"{prefix}_balanced_accuracy": float(balanced_accuracy_score(y_true, y_pred)),
        f"{prefix}_macro_f1": float(f1_score(y_true, y_pred, average="macro", zero_division=0)),
        f"{prefix}_weighted_f1": float(f1_score(y_true, y_pred, average="weighted", zero_division=0)),
    }
    rec = recall_score(y_true, y_pred, labels=list(range(n_cls)), average=None, zero_division=0)
    for c, r in enumerate(rec):
        out[f"{prefix}_recall_c{c}"] = float(r)
    for c in range(n_cls):
        out[f"{prefix}_support_c{c}"] = int((y_true == c).sum())
    return out


def _n_cls(pred_df: pd.DataFrame, prefix: str) -> int:
    n = sum(c.startswith(f"{prefix}_prob_c") for c in pred_df.columns)
    return n if n else N_CLASSES[prefix]


def compute_metrics(pred_df: pd.DataFrame) -> dict:
    m = {"n_patients": int(len(pred_df)), "n_events": int((pred_df["RFS_event"] == 1).sum())}

    # --- segmentation (case-level mean; "gt_present" = only cases where that class exists in the GT)
    for name, col, vox in (("gtvp", "Dice_GTVp", "GTVp_gt_voxels"), ("gtvn", "Dice_GTVn", "GTVn_gt_voxels")):
        m[f"dice_{name}"] = float(pred_df[col].mean())
        m[f"dice_{name}_std"] = float(pred_df[col].std(ddof=0))
        present = pred_df[pred_df[vox] > 0]
        m[f"dice_{name}_gt_present"] = float(present[col].mean()) if len(present) else float("nan")
        m[f"n_{name}_gt_present"] = int(len(present))
    m["dice_mean"] = float(pred_df["Dice_Mean"].mean())

    # --- T / N staging
    # class counts are inferred from the saved probability columns so summarize_loco gives the same result
    m.update(classification_metrics(pred_df["T_true"], pred_df["T_pred"], "T", _n_cls(pred_df, "T")))
    m.update(classification_metrics(pred_df["N_true"], pred_df["N_pred"], "N", _n_cls(pred_df, "N")))

    # --- prognosis
    try:
        m["c_index"] = float(concordance_index(
            pred_df["RFS_time"].values, -pred_df["Risk_score"].values, pred_df["RFS_event"].values))
    except Exception:
        m["c_index"] = float("nan")
    return m


def print_report(m: dict, pred_df: pd.DataFrame, center: str):
    print("\n" + "=" * 64)
    print(f"  HELD-OUT CENTER {center}: {m['n_patients']} patients, {m['n_events']} RFS events")
    print("=" * 64)
    print("\n--- SEGMENTATION (case-level Dice) ---")
    print(f"  GTVp: {m['dice_gtvp']:.4f} +- {m['dice_gtvp_std']:.4f}   (GT-present only: {m['dice_gtvp_gt_present']:.4f}, n={m['n_gtvp_gt_present']})")
    print(f"  GTVn: {m['dice_gtvn']:.4f} +- {m['dice_gtvn_std']:.4f}   (GT-present only: {m['dice_gtvn_gt_present']:.4f}, n={m['n_gtvn_gt_present']})")
    print(f"  Mean: {m['dice_mean']:.4f}")
    for s, y_t, y_p in (("T", "T_true", "T_pred"), ("N", "N_true", "N_pred")):
        print(f"\n--- {s}-STAGE ---")
        print(f"  Accuracy:          {m[f'{s}_accuracy']:.4f}")
        print(f"  Balanced accuracy: {m[f'{s}_balanced_accuracy']:.4f}")
        print(f"  Macro-F1:          {m[f'{s}_macro_f1']:.4f}")
        print(f"  Weighted-F1:       {m[f'{s}_weighted_f1']:.4f}")
        print("  Per-class recall:  " + "  ".join(f"c{c}={m[f'{s}_recall_c{c}']:.3f}(n={m[f'{s}_support_c{c}']})" for c in range(_n_cls(pred_df, s))))
        cm = confusion_matrix(pred_df[y_t], pred_df[y_p], labels=list(range(_n_cls(pred_df, s))))
        print("  Confusion matrix (rows=true, cols=pred):")
        for c, row in enumerate(cm):
            print(f"    true c{c}: " + " ".join(f"{v:4d}" for v in row))
    print("\n--- PROGNOSIS ---")
    print(f"  RFS C-index: {m['c_index']:.4f}")
    print("=" * 64 + "\n", flush=True)


def resolve_challenge_checkpoint(out_dir: Path) -> Path:
    """Prefer best_challenge.pt (copy of the newest improvement); else the latest best_challenge_epNNN.pt."""
    p = out_dir / "best_challenge.pt"
    if p.is_file():
        return p
    snaps = sorted(out_dir.glob("best_challenge_ep*.pt"))
    if snaps:
        return snaps[-1]
    raise FileNotFoundError(f"No challenge checkpoint in {out_dir} (looked for best_challenge.pt and best_challenge_ep*.pt)")


def evaluate_heldout(
    seg_model, tnm_model, prog_model, dl_te, device, mask_props_extractor,
    ckpt_path: Path, key: str, center: str, run_name: str, out_dir: Path,
    args, split_info, n_train: int, n_val: int, spatial_size, min_ckpt_epoch: int,
    wandb_run=None,
):
    """Load one checkpoint and write test_results/ (challenge) or test_results_legacy/."""
    rdir = (out_dir / "test_results") if key == "challenge" else (out_dir / "test_results_legacy")
    ckpt = torch.load(ckpt_path, map_location=device, weights_only=False)
    seg_model.load_state_dict(ckpt["seg_model"])
    tnm_model.load_state_dict(ckpt["tnm_model"])
    prog_model.load_state_dict(ckpt["cox_model"])
    print(f"\n##### Evaluating {center} | selection={key} | {ckpt_path.name} "
          f"(epoch {ckpt['epoch']}, val score {ckpt.get('score', float('nan')):.4f})", flush=True)

    pred_df = predict(seg_model, tnm_model, prog_model, dl_te, device, mask_props_extractor)
    metrics = compute_metrics(pred_df)
    print_report(metrics, pred_df, center)

    rdir.mkdir(parents=True, exist_ok=True)
    pred_df.to_csv(rdir / "predictions.csv", index=False)
    metrics_out = {
        "heldout_center": center, "run_name": run_name, "selection": key,
        "selection_weights": {"seg": SCORE_WEIGHTS[key][0], "tn": SCORE_WEIGHTS[key][1], "cox": SCORE_WEIGHTS[key][2]},
        "checkpoint": ckpt_path.name,
        "best_epoch": int(ckpt["epoch"]), "best_val_score": float(ckpt.get("score", float("nan"))),
        "min_ckpt_epoch": min_ckpt_epoch,
        "n_train": n_train, "n_val": n_val,
        "loss_weights": ("uncertainty" if args.use_uncertainty else
                         {"seg": args.lam_seg, "tn": args.lam_tn, "cox": args.lam_cox}),
        "spatial_size": list(spatial_size), "ehr_csv": args.ehr_csv,
        "merge_t0_into_t1": args.merge_t0_into_t1, "n_T_classes": N_CLASSES["T"],
        "tn_head": args.tn_head, "val_split": split_info,
        "confusion_T": confusion_matrix(pred_df["T_true"], pred_df["T_pred"], labels=list(range(N_CLASSES["T"]))).tolist(),
        "confusion_N": confusion_matrix(pred_df["N_true"], pred_df["N_pred"], labels=list(range(N_CLASSES["N"]))).tolist(),
        **metrics,
    }
    (rdir / "metrics.json").write_text(json.dumps(_json_clean(metrics_out), indent=2))
    print(f"Saved {rdir / 'metrics.json'} and predictions.csv")
    if wandb_run is not None:
        pre_k = "test" if key == "challenge" else "test_legacy"
        wandb_run.summary.update({f"{pre_k}/{k}": v for k, v in metrics.items()})
    return metrics


def _json_clean(o):
    if isinstance(o, dict):
        return {k: _json_clean(v) for k, v in o.items()}
    if isinstance(o, (list, tuple)):
        return [_json_clean(v) for v in o]
    if isinstance(o, (np.floating, float)):
        return None if np.isnan(o) else float(o)
    if isinstance(o, np.integer):
        return int(o)
    return o


# --------------------------------------------------------------------------------------
# Main
# --------------------------------------------------------------------------------------
def main():
    args = parse_args()
    center = args.heldout_center
    ehr_prep.MERGE_T0_INTO_T1 = args.merge_t0_into_t1
    N_CLASSES["T"] = n_T_classes()

    if args.smoke:
        args.epochs, args.num_workers = (args.epochs if args.epochs != 300 else 1), 0
        args.spatial_size = [32, 32, 32]

    run_name = args.run_name or (
        f"unet_tndeep_coxdeep_lr{args.lr}_bs{args.batch_size}_ep{args.epochs}_T{N_CLASSES['T']}c"
        + ("_uncertainty" if args.use_uncertainty else f"_w{args.lam_seg}-{args.lam_tn}-{args.lam_cox}")
    )
    out_dir = Path(args.out_root) / run_name / f"heldout_{center}"
    results_dir = out_dir / "test_results"

    if (results_dir / "metrics.json").is_file() and not args.force_eval and (args.resume or args.eval_only):
        print(f"[SKIP] {center}: {results_dir / 'metrics.json'} already exists (run finished).")
        return

    for f in (args.ehr_csv, args.paths_csv):
        if not os.path.isfile(f):
            raise FileNotFoundError(f"{f} not found. Run prepare_data.py first.")

    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"Held-out center: {center} | device: {device} | out: {out_dir}")
    print(f"Args: {vars(args)}", flush=True)

    # ---------------- cohort / split ----------------
    ehr = pd.read_csv(args.ehr_csv)
    paths_df = pd.read_csv(args.paths_csv)
    ehr["PatientID"] = ehr["PatientID"].astype(str)
    paths_df["PatientID"] = paths_df["PatientID"].astype(str)

    centers = sorted(ehr["center"].unique())
    if center not in centers:
        raise ValueError(f"Unknown center {center!r}. Available: {centers}")

    ehr = ehr[ehr["PatientID"].isin(paths_df["PatientID"])].copy()
    n_all = len(ehr)
    ehr = ehr[eligible_mask(ehr)].copy()
    print(f"Eligible patients (T, N, RFS present): {len(ehr)} / {n_all}")

    df_test = ehr[ehr["center"] == center].copy()
    df_pool = ehr[ehr["center"] != center].copy()
    if len(df_test) == 0:
        raise ValueError(f"No eligible patients in center {center}")

    split_file = out_dir / "split.json"
    split_info = {"val_split": args.val_split}
    if args.eval_only:
        if not split_file.is_file():
            raise FileNotFoundError(f"--eval_only needs {split_file} from a previous training run")
        sp = json.loads(split_file.read_text())
        train_pids, val_pids = sp["train_pids"], sp["val_pids"]
        split_info = sp.get("split_info", split_info)
    elif args.resume and split_file.is_file():
        sp = json.loads(split_file.read_text())
        train_pids, val_pids = sp["train_pids"], sp["val_pids"]
        split_info = sp.get("split_info", split_info)
    elif args.val_split == "stratified":
        train_pids, val_pids, split_info = split_train_val_stratified(
            df_pool, args.val_frac, args.seed, center_key=center,
            min_per_class=args.val_min_per_class, max_share_dev=args.val_max_share_dev)
        print(f"Stratified val split OK | val T counts {split_info['val_T_counts']} "
              f"(shares {split_info['val_T_shares']} vs pool {split_info['pool_T_shares']}) | "
              f"val N counts {split_info['val_N_counts']} "
              f"(shares {split_info['val_N_shares']} vs pool {split_info['pool_N_shares']})", flush=True)
    else:
        train_pids, val_pids = split_train_val(df_pool, args.val_frac, args.seed)

    if args.smoke:
        train_pids, val_pids = train_pids[:8], val_pids[:4]
        df_test = df_test.head(4)
    df_pool = df_pool[df_pool["PatientID"].isin(set(train_pids) | set(val_pids))]

    out_dir.mkdir(parents=True, exist_ok=True)
    split_file.write_text(json.dumps({
        "heldout_center": center, "train_pids": train_pids, "val_pids": val_pids,
        "test_pids": sorted(df_test["PatientID"]),
        "train_centers": sorted(df_pool["center"].unique()),
        "split_info": split_info,
    }, indent=2))
    print(f"Split | train: {len(train_pids)}  val: {len(val_pids)}  test({center}): {len(df_test)}", flush=True)

    cfg = EHRPreprocessConfig(
        label_T="T-stage", label_N="N-stage", label_RFS="RFS", label_Relapse="Relapse",
        num_cols=["Age"],
        cat_cols=["Gender", "Tobacco Consumption", "Alcohol Consumption",
                  "Performance Status", "HPV Status", "Treatment"],
    )
    spatial_size = tuple(args.spatial_size)

    ds_tr, ds_va, pre = build_unified_datasets(
        df_ehr=df_pool, paths_df=paths_df, preprocessor_config=cfg, seed=args.seed,
        val_frac=args.val_frac, spatial_size=spatial_size,
        train_pids=train_pids, val_pids=val_pids,
    )
    pre.save(str(out_dir / "preprocessor"))
    ds_te = build_test_dataset(df_test, paths_df, pre, spatial_size)

    pin = device == "cuda"
    dl_tr = DataLoader(ds_tr, batch_size=args.batch_size, shuffle=True, num_workers=args.num_workers, pin_memory=pin)
    dl_va = DataLoader(ds_va, batch_size=args.batch_size, shuffle=False, num_workers=args.num_workers, pin_memory=pin)
    dl_te = DataLoader(ds_te, batch_size=args.batch_size, shuffle=False, num_workers=args.num_workers, pin_memory=pin)

    # ---------------- models ----------------
    cat_cardinalities = [len(pre.cat_maps[c]) for c in pre.config.cat_cols]
    mask_props_extractor = BatchMaskPropsExtractor(use_soft=False)
    mask_props_dim = mask_props_extractor.props_dim

    seg_model = UNet3DWithFeatures(in_channels=2, out_channels=3).to(device)
    tnm_model = TNHeadUnifiedDeep(
        agg_feat_dim=seg_model.agg_feat_dim, ehr_num_dim=ds_tr.num_dim,
        ehr_cat_cardinalities=cat_cardinalities, mask_props_dim=mask_props_dim,
        num_T=N_CLASSES["T"], num_N=N_CLASSES["N"], **TN_HEAD_PRESETS[args.tn_head],
    ).to(device)
    print(f"T/N head: {args.tn_head} {TN_HEAD_PRESETS[args.tn_head]} | "
          f"{sum(p.numel() for p in tnm_model.parameters()) / 1e6:.2f}M params", flush=True)
    prog_model = CoxPHUnifiedDeep(
        agg_feat_dim=seg_model.agg_feat_dim, ehr_num_dim=ds_tr.num_dim,
        ehr_cat_cardinalities=cat_cardinalities, mask_props_dim=mask_props_dim,
        use_tn_preds=True, num_T=N_CLASSES["T"], num_N=N_CLASSES["N"],
    ).to(device)

    wT = class_weights_inverse_freq(ds_tr.yT, n_classes=N_CLASSES["T"]).to(device)
    wN = class_weights_inverse_freq(ds_tr.yN, n_classes=N_CLASSES["N"]).to(device)
    tn_criterion = TNMMultiHeadLoss(
        wT=wT, wN=wN, cfg=TNLossConfig(lamT=1.0, lamN=1.0, use_focal_TN=False, label_smoothing_TN=0.05)
    ).to(device)

    uncertainty_loss_module = None
    if args.use_uncertainty:
        uncertainty_loss_module = UncertaintyWeightedLoss(cfg=UncertaintyLossConfig(max_log_sigma=2)).to(device)
        print("Using Kendall uncertainty-weighted multi-task loss")
    else:
        print(f"Manual loss weights: seg={args.lam_seg} tn={args.lam_tn} cox={args.lam_cox} | spatial_size={spatial_size}")

    # ---------------- W&B (optional) ----------------
    wandb_run = None
    if args.wandb and not args.eval_only:
        try:
            import wandb
            wandb_run = wandb.init(
                project=args.wandb_project, name=f"{run_name}_heldout_{center}", reinit=True,
                config={**vars(args), "run_name": run_name, "n_train": len(ds_tr), "n_val": len(ds_va), "n_test": len(ds_te)},
                dir=str(out_dir),
            )
        except Exception as e:  # noqa: BLE001
            print(f"[WARN] wandb disabled: {e}")

    # ---------------- train (skipped by --eval_only) ----------------
    min_ckpt_epoch = args.min_ckpt_epoch
    if args.epochs <= min_ckpt_epoch:
        print(f"[WARN] --epochs {args.epochs} <= --min_ckpt_epoch {min_ckpt_epoch}: saving checkpoints from epoch 1")
        min_ckpt_epoch = 0
    if args.eval_only:
        print(f"[eval_only] skipping training; evaluating the latest challenge checkpoint of {center}", flush=True)
    else:
        fit(
            seg_model, tnm_model, prog_model, dl_tr, dl_va, tn_criterion,
            TNMMetricsAccumulator(), TNMMetricsAccumulator(), RFSMetricAccumulator(), RFSMetricAccumulator(),
            device=device, epochs=args.epochs, lr=args.lr, out_dir=out_dir,
            mask_props_extractor=mask_props_extractor, uncertainty_loss_module=uncertainty_loss_module,
            resume=args.resume, use_amp=True, wandb_run=wandb_run,
            loss_weights=(args.lam_seg, args.lam_tn, args.lam_cox), min_ckpt_epoch=min_ckpt_epoch,
        )

    # ---------------- held-out evaluation ----------------
    # Training path: legacy then challenge (challenge metrics.json marks the fold as finished).
    # --eval_only: challenge checkpoint only (best_challenge.pt).
    eval_keys = ("challenge",) if args.eval_only else ("legacy", "challenge")
    for key in eval_keys:
        if args.eval_only and key == "challenge":
            ckpt_path = resolve_challenge_checkpoint(out_dir)
        else:
            ckpt_path = out_dir / f"best_{key}.pt"
            if not ckpt_path.is_file():
                print(f"[WARN] {ckpt_path.name} missing - evaluating last.pt instead for '{key}'")
                ckpt_path = out_dir / "last.pt"
        evaluate_heldout(
            seg_model, tnm_model, prog_model, dl_te, device, mask_props_extractor,
            ckpt_path=ckpt_path, key=key, center=center, run_name=run_name, out_dir=out_dir,
            args=args, split_info=split_info, n_train=len(ds_tr), n_val=len(ds_va),
            spatial_size=spatial_size, min_ckpt_epoch=min_ckpt_epoch, wandb_run=wandb_run,
        )

    if wandb_run is not None:
        wandb_run.finish()


if __name__ == "__main__":
    main()
