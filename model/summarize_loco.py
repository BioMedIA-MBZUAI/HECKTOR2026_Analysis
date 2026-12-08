#!/usr/bin/env python3
"""
Aggregate leave-one-center-out results of one run folder.

Reads  <run_dir>/heldout_<CENTER>/<results_subdir>/{metrics.json,predictions.csv}
         results_subdir = test_results         (checkpoint selected by the challenge score, primary)
                        = test_results_legacy  (checkpoint selected by the legacy 0.4/0.4/0.2 score)
Writes <run_dir>/loco_summary.csv   (one row per held-out center + mean/std/pooled rows)
       <run_dir>/loco_summary.txt   (readable version)
       (legacy: loco_summary_legacy.csv / .txt)
"weighted_score" = 0.25*mean Dice + 0.35*mean(T,N balanced acc) + 0.40*C-index (HECKTOR 2026 leaderboard formula).

Safe to run while some centers are still unfinished (they are listed as missing) and safe to run
from several processes at once (files are written atomically).

Rows:
  <center> : metrics on that center, model trained without it
  MEAN/STD : unweighted mean / std over the finished centers
  POOLED   : all held-out predictions concatenated, metrics recomputed (patient-weighted)
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

import numpy as np
import pandas as pd

from run_loco import compute_metrics

COLS = [
    "n_patients", "n_events", "best_epoch",
    "dice_gtvp", "dice_gtvn", "dice_mean",
    "T_accuracy", "T_balanced_accuracy", "T_macro_f1", "T_weighted_f1",
    "N_accuracy", "N_balanced_accuracy", "N_macro_f1", "N_weighted_f1",
    "c_index", "weighted_score",
]
W_SEG, W_TN, W_COX = 0.25, 0.35, 0.40


def add_weighted_score(d: dict) -> dict:
    x = np.array([d.get("dice_mean", np.nan), np.nanmean([d.get("T_balanced_accuracy", np.nan), d.get("N_balanced_accuracy", np.nan)])
                  if not (pd.isna(d.get("T_balanced_accuracy", np.nan)) and pd.isna(d.get("N_balanced_accuracy", np.nan))) else np.nan,
                  d.get("c_index", np.nan)], dtype=float)
    w = np.array([W_SEG, W_TN, W_COX]); ok = ~np.isnan(x)
    d["weighted_score"] = float((w[ok] * x[ok]).sum() / w[ok].sum()) if ok.any() else np.nan
    return d


def _atomic_write(path: Path, text: str):
    tmp = path.with_suffix(path.suffix + f".tmp{os.getpid()}")
    tmp.write_text(text)
    os.replace(tmp, path)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run_dir", required=True, help="e.g. /nfs-stor/.../runs_hecktor2026_loco/<run_name>")
    ap.add_argument("--results_subdir", default="test_results", choices=["test_results", "test_results_legacy"])
    ap.add_argument("--expected_centers", nargs="*", default=None, help="Centers expected to be finished")
    args = ap.parse_args()

    run_dir = Path(args.run_dir)
    rows, preds = [], []
    for mj in sorted(run_dir.glob(f"heldout_*/{args.results_subdir}/metrics.json")):
        m = json.loads(mj.read_text())
        m = add_weighted_score(m)
        rows.append({"center": m["heldout_center"], **{c: (np.nan if m.get(c) is None else m.get(c)) for c in COLS}})
        pf = mj.parent / "predictions.csv"
        if pf.is_file():
            p = pd.read_csv(pf)
            p.insert(0, "center", m["heldout_center"])
            preds.append(p)

    if not rows:
        print(f"No finished centers found under {run_dir}")
        return

    df = pd.DataFrame(rows).sort_values("center").reset_index(drop=True)
    metric_cols = [c for c in COLS if c not in ("n_patients", "n_events", "best_epoch")]

    mean_row = {"center": "MEAN", **{c: df[c].mean(skipna=True) for c in metric_cols}, "n_patients": df["n_patients"].sum()}
    std_row = {"center": "STD", **{c: df[c].std(skipna=True, ddof=0) for c in metric_cols}}
    out = [df, pd.DataFrame([mean_row, std_row])]

    if preds:
        pooled = add_weighted_score(compute_metrics(pd.concat(preds, ignore_index=True)))
        out.append(pd.DataFrame([{"center": "POOLED", **{c: pooled.get(c, np.nan) for c in COLS if c != "best_epoch"}}]))

    summary = pd.concat(out, ignore_index=True)[["center"] + COLS]

    expected = set(args.expected_centers or [])
    missing = sorted(expected - set(df["center"]))

    suffix = "" if args.results_subdir == "test_results" else "_legacy"
    _atomic_write(run_dir / f"loco_summary{suffix}.csv", summary.to_csv(index=False))
    txt = summary.to_string(index=False, float_format=lambda x: f"{x:.4f}")
    if missing:
        txt += f"\n\nNOT FINISHED ({len(missing)}): {' '.join(missing)}"
    _atomic_write(run_dir / f"loco_summary{suffix}.txt", txt + "\n")
    print(txt)
    print(f"\nWrote {run_dir / f'loco_summary{suffix}.csv'}")


if __name__ == "__main__":
    main()
