#!/usr/bin/env python3
"""
Redraw the subgroup forest plot from a saved subgroup table (no recomputation), for the paper:
  - drops the "T relabelled" / "N relabelled" factors
  - labels each test centre with its development status (unseen / seen in training / validation only)

  python subgroup_forest.py --tag test_ep057        # reads tables/subgroups_test_ep057.csv
Output: figures/subgroups_<tag>_paper.{pdf,png}
"""
import argparse
from pathlib import Path

import pandas as pd

import subgroup_analysis as SA

HERE = Path(__file__).resolve().parent
STATUS = {"CHUB": "CHUB (unseen)", "USZ": "USZ (seen)", "CHUN": "CHUN (val. only)"}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tag", default="test_ep057")
    args = ap.parse_args()
    res = pd.read_csv(HERE / "tables" / f"subgroups_{args.tag}.csv")
    drop = ["T relabelled", "N relabelled"]
    for f in drop:
        SA.FACTORS.pop(f, None)
    res = res[~res.factor.isin(drop)].copy()
    c = res.factor == "Center"
    res.loc[c, "level"] = res.loc[c, "level"].map(STATUS)
    SA.FACTORS["Center"] = [STATUS[x] for x in ["CHUB", "USZ", "CHUN"]]
    overall = res[res.level == "All"].iloc[0]
    SA.forest(res, overall, HERE / "figures" / f"subgroups_{args.tag}_paper")


if __name__ == "__main__":
    main()
