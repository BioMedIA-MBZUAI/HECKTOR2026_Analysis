#!/usr/bin/env python3
"""
Recompute the checkpoint-spread / ensemble table with the HECKTOR 2026 LEADERBOARD Dice (no GPU, no re-inference).

Reads <run>/test_results_ensemble/{predictions.csv, members.csv, member_predictions/*.csv} written by
model/ensemble_challenge.py and re-scores every model with model/ensemble_challenge.official_metrics, which now
reports the leaderboard Dice (mean per-patient Dice over all patients; absent in GT and prediction = 1) and the
weighted score using it (weighted_score_lb, primary), next to the aggregated-Dice versions.
Dice is on the 1 mm grid with the full-volume GT (the original-grid values of ep224 / ensemble / ep057 are in
failure_analysis/out/results*/A1_metrics.csv).

Output: tables/ensemble_members.{csv,md}
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import spearmanr

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "model"))
from ensemble_challenge import official_metrics  # noqa: E402

RUN = Path("/nfs-stor/shahad.hardan/runs_hecktor2026_challenge/"
           "unet_tnshallow_coxdeep_challenge_ep300_bs2_lr2e-4_160x160x224_T4c_w0.25-0.35-0.40/test_results_ensemble")


def main():
    old = pd.read_csv(RUN / "members.csv").set_index("checkpoint")
    rows = []
    for ck, r in old.iterrows():
        f = RUN / "predictions.csv" if ck == "ENSEMBLE" else RUN / "member_predictions" / f"{Path(ck).stem}.csv"
        m = official_metrics(pd.read_csv(f))
        rows.append(dict(checkpoint=ck, epoch=r.epoch, val_score=r.val_score, in_ensemble=r.in_ensemble,
                         submitted=r.submitted, **m))
    t = pd.DataFrame(rows)
    (HERE / "tables").mkdir(exist_ok=True)
    t.to_csv(HERE / "tables" / "ensemble_members.csv", index=False)
    show = t[["checkpoint", "val_score", "in_ensemble", "dice_lb_GTVp", "dice_lb_GTVn", "dice_lb_mean", "dice_agg_mean",
              "T_balanced_accuracy", "N_balanced_accuracy", "c_index", "weighted_score_lb", "weighted_score"]].round(4)
    single = t[t.checkpoint.str.startswith("best_challenge_ep")]
    rho, p = spearmanr(single.val_score, single.weighted_score_lb)
    sub = t[t.submitted].iloc[0]
    ens = t[t.checkpoint == "ENSEMBLE"].iloc[0]
    txt = (f"# Checkpoint spread and ensemble (test, leaderboard Dice)\n\nweighted_score_lb = leaderboard score (primary); "
           f"weighted_score = with aggregated Dice. Dice on the 1 mm grid, full-volume GT.\n\n"
           + "| " + " | ".join(show.columns) + " |\n|" + "---|" * len(show.columns) + "\n"
           + "\n".join("| " + " | ".join(str(x) for x in r) + " |" for r in show.itertuples(index=False))
           + f"\n\nSingle best_challenge snapshots: leaderboard score min {single.weighted_score_lb.min():.4f} | median "
             f"{single.weighted_score_lb.median():.4f} | max {single.weighted_score_lb.max():.4f}. Submitted "
             f"({sub.checkpoint}): {sub.weighted_score_lb:.4f}. Ensemble: {ens.weighted_score_lb:.4f}. "
             f"Spearman(validation score, test leaderboard score) = {rho:.2f} (p={p:.2f}).\n")
    (HERE / "tables" / "ensemble_members.md").write_text(txt)
    print(txt)


if __name__ == "__main__":
    main()
