#!/usr/bin/env python3
"""
Official HECKTOR 2026 challenge split (NOT leave-one-center-out).

Uses the `split` column in the EHR / paths tables:
  train : train the model
  val   : checkpoint selection (challenge / legacy scores)
  test  : held-out evaluation -> test_results/ and test_results_legacy/

Same model, losses, and checkpointing as run_loco.py. Defaults match the LOCO v2 settings
when launched via slurm_job_challenge (shallow T/N head, 160x160x224, weights 0.25/0.35/0.40).
"""

from __future__ import annotations

import os

os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")

import argparse
import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader

import ehr_prep
import run_loco as RL
from ehr_prep import EHRPreprocessConfig, n_T_classes
from helpers_data import BatchMaskPropsExtractor
from losses_all import (
    RFSMetricAccumulator,
    TNLossConfig,
    TNMMetricsAccumulator,
    TNMMultiHeadLoss,
    class_weights_inverse_freq,
)
from losses_uncertainty import UncertaintyLossConfig, UncertaintyWeightedLoss
from prog_model_deep import CoxPHUnifiedDeep
from seg_model import UNet3DWithFeatures
from tn_model_deep import TNHeadUnifiedDeep
from unified_dataset import build_unified_datasets

DATA_DIR = HERE.parent / "data"
DEFAULT_EHR = str(DATA_DIR / "ehr_combined_2026_all_regenerated.csv")
DEFAULT_PATHS = str(DATA_DIR / "paths_2026_all_regenerated.csv")
DEFAULT_OUT_ROOT = "/nfs-stor/shahad.hardan/runs_hecktor2026_challenge"


def parse_args():
    p = argparse.ArgumentParser(description="HECKTOR 2026 official train/val/test challenge run")
    p.add_argument("--ehr_csv", default=DEFAULT_EHR)
    p.add_argument("--paths_csv", default=DEFAULT_PATHS)
    p.add_argument("--out_root", default=DEFAULT_OUT_ROOT)
    p.add_argument("--run_name", default=None)
    p.add_argument("--epochs", type=int, default=300)
    p.add_argument("--batch_size", type=int, default=2)
    p.add_argument("--lr", type=float, default=2e-4)
    p.add_argument("--spatial_size", type=int, nargs=3, default=[160, 160, 224])
    p.add_argument("--use_uncertainty", type=RL._str2bool, default=False)
    p.add_argument("--lam_seg", type=float, default=0.25)
    p.add_argument("--lam_tn", type=float, default=0.35)
    p.add_argument("--lam_cox", type=float, default=0.40)
    p.add_argument("--merge_t0_into_t1", type=RL._str2bool, default=True)
    p.add_argument("--min_ckpt_epoch", type=int, default=50)
    p.add_argument("--tn_head", choices=list(RL.TN_HEAD_PRESETS), default="shallow")
    p.add_argument("--num_workers", type=int, default=4)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--resume", action="store_true")
    p.add_argument("--eval_only", action="store_true",
                   help="Skip training; evaluate best_challenge.pt on the EHR test split")
    p.add_argument("--force_eval", action="store_true")
    p.add_argument("--wandb", action="store_true")
    p.add_argument("--wandb_project", default="hecktor2026-challenge")
    p.add_argument("--smoke", action="store_true")
    return p.parse_args()


def main():
    args = parse_args()
    ehr_prep.MERGE_T0_INTO_T1 = args.merge_t0_into_t1
    RL.N_CLASSES["T"] = n_T_classes()

    if args.smoke:
        args.epochs, args.num_workers = (args.epochs if args.epochs != 300 else 1), 0
        args.spatial_size = [32, 32, 32]

    run_name = args.run_name or (
        f"unet_tn{args.tn_head}_coxdeep_challenge_ep{args.epochs}_bs{args.batch_size}_lr{args.lr}_"
        f"{'x'.join(map(str, args.spatial_size))}_T{RL.N_CLASSES['T']}c"
        + ("_uncertainty" if args.use_uncertainty else f"_w{args.lam_seg}-{args.lam_tn}-{args.lam_cox}")
    )
    out_dir = Path(args.out_root) / run_name
    results_dir = out_dir / "test_results"

    if (results_dir / "metrics.json").is_file() and not args.force_eval and (args.resume or args.eval_only):
        print(f"[SKIP] {results_dir / 'metrics.json'} already exists (run finished).")
        return

    for f in (args.ehr_csv, args.paths_csv):
        if not os.path.isfile(f):
            raise FileNotFoundError(f"{f} not found. Run prepare_data.py first.")

    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"Challenge split | device: {device} | out: {out_dir}")
    print(f"Args: {vars(args)}", flush=True)

    ehr = pd.read_csv(args.ehr_csv)
    paths_df = pd.read_csv(args.paths_csv)
    ehr["PatientID"] = ehr["PatientID"].astype(str)
    paths_df["PatientID"] = paths_df["PatientID"].astype(str)
    if "split" not in ehr.columns:
        raise ValueError(f"{args.ehr_csv} has no 'split' column (need train/val/test)")

    ehr = ehr[ehr["PatientID"].isin(paths_df["PatientID"])].copy()
    n_all = len(ehr)
    ehr = ehr[RL.eligible_mask(ehr)].copy()
    print(f"Eligible patients (T, N, RFS present): {len(ehr)} / {n_all}")
    print("Eligible per EHR split:", ehr["split"].value_counts().to_dict())

    split_file = out_dir / "split.json"
    if args.eval_only or (args.resume and split_file.is_file()):
        if not split_file.is_file():
            raise FileNotFoundError(f"Need {split_file} from a previous training run")
        sp = json.loads(split_file.read_text())
        train_pids, val_pids, test_pids = sp["train_pids"], sp["val_pids"], sp["test_pids"]
        split_info = sp.get("split_info", {"protocol": "challenge_ehr_split"})
    else:
        train_pids = sorted(ehr.loc[ehr["split"] == "train", "PatientID"])
        val_pids = sorted(ehr.loc[ehr["split"] == "val", "PatientID"])
        test_pids = sorted(ehr.loc[ehr["split"] == "test", "PatientID"])
        split_info = {
            "protocol": "challenge_ehr_split",
            "source": "ehr.split column (train/val/test)",
            "n_train": len(train_pids), "n_val": len(val_pids), "n_test": len(test_pids),
            "train_centers": sorted(ehr.loc[ehr["PatientID"].isin(train_pids), "center"].unique()),
            "val_centers": sorted(ehr.loc[ehr["PatientID"].isin(val_pids), "center"].unique()),
            "test_centers": sorted(ehr.loc[ehr["PatientID"].isin(test_pids), "center"].unique()),
        }

    df_test = ehr[ehr["PatientID"].isin(test_pids)].copy()
    df_pool = ehr[ehr["PatientID"].isin(set(train_pids) | set(val_pids))].copy()
    if len(train_pids) == 0 or len(val_pids) == 0 or len(df_test) == 0:
        raise ValueError(f"Empty split: train={len(train_pids)} val={len(val_pids)} test={len(df_test)}")

    if args.smoke:
        train_pids, val_pids = train_pids[:8], val_pids[:4]
        df_test = df_test.head(4)
        test_pids = sorted(df_test["PatientID"])
        df_pool = ehr[ehr["PatientID"].isin(set(train_pids) | set(val_pids))].copy()

    out_dir.mkdir(parents=True, exist_ok=True)
    split_file.write_text(json.dumps({
        "protocol": "challenge",
        "train_pids": train_pids, "val_pids": val_pids, "test_pids": test_pids,
        "split_info": split_info,
    }, indent=2))
    print(f"Split | train: {len(train_pids)}  val: {len(val_pids)}  test: {len(test_pids)}", flush=True)
    print(f"  train centers: {split_info.get('train_centers')}")
    print(f"  val centers:   {split_info.get('val_centers')}")
    print(f"  test centers:  {split_info.get('test_centers')}", flush=True)

    cfg = EHRPreprocessConfig(
        label_T="T-stage", label_N="N-stage", label_RFS="RFS", label_Relapse="Relapse",
        num_cols=["Age"],
        cat_cols=["Gender", "Tobacco Consumption", "Alcohol Consumption",
                  "Performance Status", "HPV Status", "Treatment"],
    )
    spatial_size = tuple(args.spatial_size)

    ds_tr, ds_va, pre = build_unified_datasets(
        df_ehr=df_pool, paths_df=paths_df, preprocessor_config=cfg, seed=args.seed,
        val_frac=0.0, spatial_size=spatial_size,
        train_pids=train_pids, val_pids=val_pids,
    )
    pre.save(str(out_dir / "preprocessor"))
    ds_te = RL.build_test_dataset(df_test, paths_df, pre, spatial_size)

    pin = device == "cuda"
    dl_tr = DataLoader(ds_tr, batch_size=args.batch_size, shuffle=True, num_workers=args.num_workers, pin_memory=pin)
    dl_va = DataLoader(ds_va, batch_size=args.batch_size, shuffle=False, num_workers=args.num_workers, pin_memory=pin)
    dl_te = DataLoader(ds_te, batch_size=args.batch_size, shuffle=False, num_workers=args.num_workers, pin_memory=pin)

    cat_cardinalities = [len(pre.cat_maps[c]) for c in pre.config.cat_cols]
    mask_props_extractor = BatchMaskPropsExtractor(use_soft=False)
    mask_props_dim = mask_props_extractor.props_dim

    seg_model = UNet3DWithFeatures(in_channels=2, out_channels=3).to(device)
    tnm_model = TNHeadUnifiedDeep(
        agg_feat_dim=seg_model.agg_feat_dim, ehr_num_dim=ds_tr.num_dim,
        ehr_cat_cardinalities=cat_cardinalities, mask_props_dim=mask_props_dim,
        num_T=RL.N_CLASSES["T"], num_N=RL.N_CLASSES["N"], **RL.TN_HEAD_PRESETS[args.tn_head],
    ).to(device)
    print(f"T/N head: {args.tn_head} {RL.TN_HEAD_PRESETS[args.tn_head]} | "
          f"{sum(p.numel() for p in tnm_model.parameters()) / 1e6:.2f}M params", flush=True)
    prog_model = CoxPHUnifiedDeep(
        agg_feat_dim=seg_model.agg_feat_dim, ehr_num_dim=ds_tr.num_dim,
        ehr_cat_cardinalities=cat_cardinalities, mask_props_dim=mask_props_dim,
        use_tn_preds=True, num_T=RL.N_CLASSES["T"], num_N=RL.N_CLASSES["N"],
    ).to(device)

    wT = class_weights_inverse_freq(ds_tr.yT, n_classes=RL.N_CLASSES["T"]).to(device)
    wN = class_weights_inverse_freq(ds_tr.yN, n_classes=RL.N_CLASSES["N"]).to(device)
    tn_criterion = TNMMultiHeadLoss(
        wT=wT, wN=wN, cfg=TNLossConfig(lamT=1.0, lamN=1.0, use_focal_TN=False, label_smoothing_TN=0.05)
    ).to(device)

    uncertainty_loss_module = None
    if args.use_uncertainty:
        uncertainty_loss_module = UncertaintyWeightedLoss(cfg=UncertaintyLossConfig(max_log_sigma=2)).to(device)
        print("Using Kendall uncertainty-weighted multi-task loss")
    else:
        print(f"Manual loss weights: seg={args.lam_seg} tn={args.lam_tn} cox={args.lam_cox} | spatial_size={spatial_size}")

    wandb_run = None
    if args.wandb and not args.eval_only:
        try:
            import wandb
            wandb_run = wandb.init(
                project=args.wandb_project, name=run_name, reinit=True,
                config={**vars(args), "run_name": run_name, "n_train": len(ds_tr),
                        "n_val": len(ds_va), "n_test": len(ds_te)},
                dir=str(out_dir),
            )
        except Exception as e:  # noqa: BLE001
            print(f"[WARN] wandb disabled: {e}")

    min_ckpt_epoch = args.min_ckpt_epoch
    if args.epochs <= min_ckpt_epoch:
        print(f"[WARN] --epochs {args.epochs} <= --min_ckpt_epoch {min_ckpt_epoch}: saving from epoch 1")
        min_ckpt_epoch = 0

    if args.eval_only:
        print("[eval_only] skipping training; evaluating the latest challenge checkpoint", flush=True)
    else:
        RL.fit(
            seg_model, tnm_model, prog_model, dl_tr, dl_va, tn_criterion,
            TNMMetricsAccumulator(), TNMMetricsAccumulator(), RFSMetricAccumulator(), RFSMetricAccumulator(),
            device=device, epochs=args.epochs, lr=args.lr, out_dir=out_dir,
            mask_props_extractor=mask_props_extractor, uncertainty_loss_module=uncertainty_loss_module,
            resume=args.resume, use_amp=True, wandb_run=wandb_run,
            loss_weights=(args.lam_seg, args.lam_tn, args.lam_cox), min_ckpt_epoch=min_ckpt_epoch,
        )

    eval_keys = ("challenge",) if args.eval_only else ("legacy", "challenge")
    for key in eval_keys:
        if args.eval_only and key == "challenge":
            ckpt_path = RL.resolve_challenge_checkpoint(out_dir)
        else:
            ckpt_path = out_dir / f"best_{key}.pt"
            if not ckpt_path.is_file():
                print(f"[WARN] {ckpt_path.name} missing - evaluating last.pt instead for '{key}'")
                ckpt_path = out_dir / "last.pt"
        RL.evaluate_heldout(
            seg_model, tnm_model, prog_model, dl_te, device, mask_props_extractor,
            ckpt_path=ckpt_path, key=key, center="CHALLENGE_TEST", run_name=run_name, out_dir=out_dir,
            args=args, split_info=split_info, n_train=len(ds_tr), n_val=len(ds_va),
            spatial_size=spatial_size, min_ckpt_epoch=min_ckpt_epoch, wandb_run=wandb_run,
        )

    if wandb_run is not None:
        wandb_run.finish()


if __name__ == "__main__":
    main()
