#!/usr/bin/env python3
"""
Collect results/*/summary.csv into one table across runs.

Output: tables/results_all_runs.csv (every column) and tables/results_all_runs.md (paper-style view:
        test Harrell C [95% CI], paired delta vs EHR [95% CI], CV C, val C).
"""
from __future__ import annotations

import json
from pathlib import Path

import pandas as pd

HERE = Path(__file__).resolve().parent
SRC_ORDER = ["ehr", "regen", "regenT", "regenN", "rule", "pred", "none"]
SRC_NAME = {"ehr": "EHR TN", "regen": "Regenerated TN", "regenT": "Regen T + EHR N", "regenN": "EHR T + Regen N",
            "rule": "Rule-based TN", "pred": "Predicted TN", "none": "No TN"}


def run_label(cfg):
    feat = "TN only" if cfg.get("features") == "tn_only" else "Clinical + TN"
    miss = "" if cfg.get("features") == "tn_only" else f" · missing={cfg['missing']}"
    train = "" if cfg.get("train_on", "same") == "same" else f" · trained on {cfg['train_on']}"
    return feat + miss + train


def main():
    rows = []
    for d in sorted((HERE / "results").glob("*/")):
        if not (d / "summary.csv").exists():
            continue
        cfg = json.load(open(d / "config.json"))
        s = pd.read_csv(d / "summary.csv")
        s.insert(0, "run", d.name)
        s.insert(1, "run_label", run_label(cfg))
        rows.append(s)
    if not rows:
        raise SystemExit("no results/*/summary.csv found")
    res = pd.concat(rows, ignore_index=True)
    res["src_rank"] = res.source.map({s: i for i, s in enumerate(SRC_ORDER)})
    res = res.sort_values(["run_label", "model", "src_rank"]).drop(columns="src_rank")
    (HERE / "tables").mkdir(exist_ok=True)
    res.to_csv(HERE / "tables" / "results_all_runs.csv", index=False)

    f3 = lambda x: f"{x:.3f}"
    lines = []
    for lab, g in res.groupby("run_label", sort=False):
        lines += [f"\n### {lab}\n",
                  "| Model | TN source | CV C (train) | Val C | Test C [95% CI] | Test Uno C | ΔC vs EHR [95% CI] |",
                  "|---|---|---|---|---|---|---|"]
        for _, r in g.iterrows():
            delta = ("ref." if r.source == "ehr" else
                     f"{r.test_delta_vs_ehr:+.3f} [{r.test_delta_lo:+.3f}, {r.test_delta_hi:+.3f}]"
                     + (" *" if (r.test_delta_lo > 0 or r.test_delta_hi < 0) else "")) \
                if "test_delta_vs_ehr" in r and pd.notna(r.get("test_delta_vs_ehr")) else "–"
            lines.append(f"| {dict(rsf='RSF', cox='Cox', icare='ICARE').get(r.model, r.model)} | {SRC_NAME.get(r.source, r.source)} | "
                         f"{f3(r.cv_c_mean)} | {f3(r.val_harrell)} | {f3(r.test_harrell)} "
                         f"[{f3(r.test_harrell_lo)}, {f3(r.test_harrell_hi)}] | {f3(r.test_uno)} | {delta} |")
    n = res.iloc[0]
    hdr = (f"# Clinical prognosis results across runs\n\nTest n={int(n.test_n)} ({int(n.test_events)} events); "
           f"val n={int(n.val_n)} ({int(n.val_events)} events). C = Harrell's C-index for RFS. "
           "ΔC = paired bootstrap (1000 resamples) difference vs the EHR-TN model; * = 95% CI excludes 0.\n")
    (HERE / "tables" / "results_all_runs.md").write_text(hdr + "\n".join(lines) + "\n")
    print(hdr + "\n".join(lines))
    print("\nwrote", HERE / "tables" / "results_all_runs.csv", "and .md")


if __name__ == "__main__":
    main()
