#!/usr/bin/env python3
"""
Clinical-only RFS prognosis: Cox PH (ridge), Random Survival Forest and ICARE (bagged), with the TN input swapped between sources.

  (a) ehr    recorded EHR TNM                       columns T_ehr   / N_ehr
  (b) regen  regenerated radiological TNM           columns T_regen / N_regen
  (c) rule   rule-based TNM from predicted masks    columns T_rule  / N_rule
  (d) pred   model-predicted TNM                    columns T_pred  / N_pred
  regenT     regenerated T + recorded EHR N         (which label drives the difference?)
  regenN     recorded EHR T + regenerated N
--features clinical (default): clinical variables + TN.  --features tn_only: T and N only ('none' is skipped).
  (e) none   clinical variables only

Protocol (identical for every source, so differences are attributable to the TN input only):
  * official split from clinical_tnm_sources.csv: fit on train, report on val and test
  * ONE common cohort: outcome available AND T/N present in every requested source
  * hyper-parameters chosen by repeated stratified K-fold CV on train (same fold indices for all sources,
    preprocessing re-fitted inside each fold), metric = Harrell's C; then refit on all of train
  * evaluation: Harrell's C and Uno's C (tau = --uno_tau days), 95 % bootstrap CI, and the paired bootstrap
    difference vs --reference source (same resamples for all sources/models)
  * --train_on same : train and evaluate with the same source (default)
    --train_on regen: train on regenerated labels, evaluate with each source plugged in (deployment scenario)

Usage:
  python clinical_prognosis.py --sources ehr regen none --models cox rsf --n_jobs 32
"""
from __future__ import annotations

import argparse
import itertools
import json
import time
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from sklearn.model_selection import RepeatedStratifiedKFold
from sksurv.ensemble import RandomSurvivalForest
from sksurv.linear_model import CoxPHSurvivalAnalysis
from sksurv.metrics import concordance_index_censored, concordance_index_ipcw

from clinical_prep import ClinicalPreprocessor, make_y

HERE = Path(__file__).resolve().parent
SOURCES = ["ehr", "regen", "rule", "pred", "regenT", "regenN", "none"]
MIXED = {"regenT": ("regen", "ehr"), "regenN": ("ehr", "regen")}  # source -> (T from, N from)

GRIDS = {
    "cox": [{"alpha": a} for a in [1e-3, 1e-2, 0.1, 0.3, 1.0, 3.0, 10.0, 30.0, 100.0]],
    "rsf": [{"min_samples_leaf": l, "max_features": f, "max_depth": d}
            for l, f, d in itertools.product([3, 5, 10, 20, 40], ["sqrt", 0.33, 0.66, None], [None, 8])],
    # ICARE (Rebaud et al., HECKTOR 2022 winner): rho = feature-correlation pruning threshold,
    # cmin = minimum univariate C to keep a feature, max_features = feature subsampling per bagged estimator
    "icare": [{"rho": r, "cmin": c, "max_features": f}
              for r, c, f in itertools.product([0.33, 0.5, 0.66, 0.9], [0.5, 0.53, 0.56, 0.6], [0.5, 1.0])],
}


class IcareRisk:
    """BaggedIcareSurv with a guaranteed 'higher = higher risk' output.
    The orientation is fixed once on the training data (train C < 0.5 -> negate), so no test information is used."""

    def __init__(self, params, seed, n_estimators):
        from icare.survival import BaggedIcareSurvival  # icare 0.1.0; params go in via parameters_sets
        self.m = BaggedIcareSurvival(n_estimators=n_estimators, parameters_sets=[dict(params)],
                                     aggregation_method="mean", n_jobs=1, random_state=seed)
        self.sign = 1.0

    def fit(self, X, y):
        self.m.fit(X, y)
        self.sign = 1.0 if harrell(y, self.m.predict(X)) >= 0.5 else -1.0
        return self

    def predict(self, X):
        return self.sign * np.asarray(self.m.predict(X), dtype=float)


def make_model(kind, params, seed, n_estimators):
    if kind == "cox":
        return CoxPHSurvivalAnalysis(alpha=params["alpha"], ties="efron", n_iter=200)
    if kind == "icare":
        return IcareRisk(params, seed, n_estimators)
    return RandomSurvivalForest(n_estimators=n_estimators, random_state=seed, n_jobs=1, **params)


def harrell(y, risk):
    return concordance_index_censored(y["event"], y["time"], risk)[0]


def tn_cols(source):
    return (None, None) if source == "none" else (f"T_{source}", f"N_{source}")


def design(prep_args, df_fit, df_apply_list, src_fit, src_apply_list):
    """Fit preprocessing on df_fit (TN from src_fit), transform each df_apply with its own TN source."""
    tf, nf = tn_cols(src_fit)
    pp = ClinicalPreprocessor(**prep_args).fit(df_fit, df_fit.get(tf), df_fit.get(nf))
    Xs = [pp.transform(d, d.get(t), d.get(n)) for d, (t, n) in
          zip(df_apply_list, [tn_cols(s) for s in src_apply_list])]
    return pp, Xs


def cv_one(kind, params, source, fold, tr_idx, va_idx, train, prep_args, seed, n_estimators):
    dtr, dva = train.iloc[tr_idx], train.iloc[va_idx]
    _, (Xtr, Xva) = design(prep_args, dtr, [dtr, dva], source, [source, source])
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        try:
            m = make_model(kind, params, seed, n_estimators).fit(Xtr.values, make_y(dtr))
            c = harrell(make_y(dva), m.predict(Xva.values))
        except Exception as e:  # e.g. Cox not converging at tiny alpha
            print(f"[cv fail] {kind} {params} {source} fold {fold}: {e}")
            c = np.nan
    return dict(model=kind, source=source, params=json.dumps(params), fold=fold, c_index=c)


def bootstrap_idx(y, n_boot, seed):
    rng = np.random.default_rng(seed)
    out, n = [], len(y)
    while len(out) < n_boot:
        b = rng.integers(0, n, n)
        if y["event"][b].sum() >= 2:
            out.append(b)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--table", default=str(HERE / "clinical_tnm_sources.csv"))
    ap.add_argument("--sources", nargs="+", default=["ehr", "regen", "none"], choices=SOURCES)
    ap.add_argument("--models", nargs="+", default=["cox", "rsf"], choices=["cox", "rsf", "icare"])
    ap.add_argument("--train_on", default="same", choices=["same"] + SOURCES[:-1])
    ap.add_argument("--features", default="clinical", choices=["clinical", "tn_only"])
    ap.add_argument("--reference", default="ehr")
    ap.add_argument("--missing", default="grouped", choices=["grouped", "indicator", "impute"])
    ap.add_argument("--tn_encoding", default="onehot", choices=["onehot", "ordinal"])
    ap.add_argument("--merge_t0", default="true", choices=["true", "false"])
    ap.add_argument("--cv_folds", type=int, default=5)
    ap.add_argument("--cv_repeats", type=int, default=3)
    ap.add_argument("--n_estimators", type=int, default=500)
    ap.add_argument("--icare_estimators", type=int, default=100, help="bagged ICARE estimators")
    ap.add_argument("--n_boot", type=int, default=1000)
    ap.add_argument("--uno_tau", type=float, default=1825.0, help="days (5 years); clipped to follow-up")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--n_jobs", type=int, default=8)
    ap.add_argument("--out_dir", default=None)
    ap.add_argument("--quick", action="store_true", help="tiny grid / few boots, for a smoke test")
    args = ap.parse_args()

    prep_args = dict(missing=args.missing, tn_encoding=args.tn_encoding, merge_t0=args.merge_t0 == "true",
                     clinical=args.features == "clinical")
    if args.features == "tn_only":
        args.sources = [s for s in args.sources if s != "none"]
        args.missing = prep_args["missing"] = "na"  # no clinical variables -> missing-data handling is irrelevant
    tag = (f"train-{args.train_on}_{args.missing}_{args.tn_encoding}_T0{'merged' if prep_args['merge_t0'] else 'sep'}"
           + ("_tnonly" if args.features == "tn_only" else "")
           + ("" if set(args.models) <= {"cox", "rsf"} else "_" + "-".join(args.models)))  # never overwrite cox/rsf runs
    out = Path(args.out_dir or HERE / "results" / tag)
    out.mkdir(parents=True, exist_ok=True)
    if args.quick:
        GRIDS["cox"], GRIDS["rsf"], GRIDS["icare"] = GRIDS["cox"][2:5], GRIDS["rsf"][:2], GRIDS["icare"][:2]
        args.icare_estimators = 10
        args.n_boot, args.cv_repeats, args.n_estimators = 50, 1, 100

    df = pd.read_csv(args.table).set_index("PatientID")
    for s, (ts, ns) in MIXED.items():
        df[f"T_{s}"], df[f"N_{s}"] = df[f"T_{ts}"], df[f"N_{ns}"]
    needed = sorted({s for s in args.sources + ([args.train_on] if args.train_on != "same" else []) if s != "none"})
    for s in needed:
        if df[f"T_{s}"].notna().sum() == 0:
            raise SystemExit(f"source '{s}' has no data in {args.table}; rebuild it with --{s}_csv")
    keep = df.outcome_ok.astype(bool)
    for s in needed:
        keep &= df[f"T_{s}"].notna() & df[f"N_{s}"].notna()
    dropped = df[~keep]
    df = df[keep]
    cohort = df.groupby("split").agg(n=("Relapse", "size"), events=("Relapse", "sum")).astype(int)
    print(f"common cohort over sources {needed}:\n{cohort}\ndropped {len(dropped)} patients "
          f"(by split {dropped.split.value_counts().to_dict()})")
    dropped[["split", "center", "outcome_ok"] + [f"{c}_{s}" for s in needed for c in 'TN']].to_csv(
        out / "dropped_patients.csv")

    train, evals = df[df.split == "train"], {s: df[df.split == s] for s in ["val", "test"]}
    y_tr = make_y(train)
    src_fit = lambda s: s if args.train_on == "same" else ("none" if s == "none" else args.train_on)

    # ------------------------------------------------------------------ 1) hyper-parameter search (CV on train)
    rskf = RepeatedStratifiedKFold(n_splits=args.cv_folds, n_repeats=args.cv_repeats, random_state=args.seed)
    folds = list(rskf.split(np.zeros(len(train)), train.Relapse.astype(int)))
    n_est = lambda k: args.icare_estimators if k == "icare" else args.n_estimators
    jobs = [delayed(cv_one)(k, p, src_fit(s), f, tr, va, train, prep_args, args.seed, n_est(k))
            for k in args.models for s in args.sources for p in GRIDS[k] for f, (tr, va) in enumerate(folds)]
    print(f"CV: {len(jobs)} fits on {args.n_jobs} workers ...", flush=True)
    t0 = time.time()
    cv = pd.DataFrame(Parallel(n_jobs=args.n_jobs, verbose=0)(jobs))
    print(f"CV done in {time.time() - t0:.0f}s")
    cv["source_eval"] = cv.source  # with train_on!=same, CV source is the training source
    cv.to_csv(out / "cv_all_folds.csv", index=False)
    cv_sum = (cv.groupby(["model", "source", "params"]).c_index.agg(["mean", "std", "count"]).reset_index())
    cv_sum.to_csv(out / "cv_summary.csv", index=False)

    # ------------------------------------------------------------------ 2) refit on train, evaluate
    boots = {s: bootstrap_idx(make_y(d), args.n_boot, args.seed + i) for i, (s, d) in enumerate(evals.items())}
    rows, risks, coefs, boot_store = [], [], [], {}
    for kind in args.models:
        for s in args.sources:
            sf = src_fit(s)
            sub = cv_sum[(cv_sum.model == kind) & (cv_sum.source == sf)]
            best = sub.loc[sub["mean"].idxmax()]
            params = json.loads(best.params)
            pp, Xs = design(prep_args, train, [train] + list(evals.values()), sf, [sf] + [s] * len(evals))
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                m = make_model(kind, params, args.seed, n_est(kind)).fit(Xs[0].values, y_tr)
            if kind == "cox":
                coefs.append(pd.DataFrame({"model": kind, "source": s, "feature": pp.columns,
                                           "coef": m.coef_, "HR": np.exp(m.coef_)}))
            row = dict(model=kind, source=s, trained_on=sf, best_params=best.params, n_features=len(pp.columns),
                       cv_c_mean=best["mean"], cv_c_std=best["std"],
                       train_c=harrell(y_tr, m.predict(Xs[0].values)))
            for (split, d), X in zip(evals.items(), Xs[1:]):
                y, r = make_y(d), m.predict(X.values)
                risks.append(pd.DataFrame({"PatientID": d.index, "split": split, "center": d.center.values,
                                           "model": kind, "source": s, "risk": r,
                                           "RFS": d.RFS.values, "Relapse": d.Relapse.values}))
                tau = min(args.uno_tau, y["time"][y["event"]].max() if y["event"].any() else args.uno_tau,
                          y_tr["time"].max() - 1)
                bc = np.array([harrell(y[b], r[b]) for b in boots[split]])
                boot_store[(kind, s, split)] = bc
                row.update({f"{split}_n": len(d), f"{split}_events": int(y["event"].sum()),
                            f"{split}_harrell": harrell(y, r),
                            f"{split}_harrell_lo": np.nanpercentile(bc, 2.5),
                            f"{split}_harrell_hi": np.nanpercentile(bc, 97.5),
                            f"{split}_uno": concordance_index_ipcw(y_tr, y, r, tau=tau)[0],
                            f"{split}_uno_tau": tau})
            rows.append(row)
            print(f"{kind:3s} {s:5s} best={best.params} cv={best['mean']:.3f} | "
                  + " | ".join(f"{sp} C={row[f'{sp}_harrell']:.3f} [{row[f'{sp}_harrell_lo']:.3f},"
                               f"{row[f'{sp}_harrell_hi']:.3f}]" for sp in evals), flush=True)

    res = pd.DataFrame(rows)
    # paired bootstrap differences vs reference source
    if args.reference in args.sources:
        for i, r in res.iterrows():
            for split in evals:
                ref = boot_store[(r.model, args.reference, split)]
                dlt = boot_store[(r.model, r.source, split)] - ref
                res.loc[i, f"{split}_delta_vs_{args.reference}"] = np.nanmean(dlt)
                res.loc[i, f"{split}_delta_lo"] = np.nanpercentile(dlt, 2.5)
                res.loc[i, f"{split}_delta_hi"] = np.nanpercentile(dlt, 97.5)
                res.loc[i, f"{split}_p_delta_le0"] = np.mean(dlt <= 0) if r.source != args.reference else np.nan
    res.to_csv(out / "summary.csv", index=False)
    pd.concat(risks).to_csv(out / "risk_scores.csv", index=False)
    if coefs:
        pd.concat(coefs).to_csv(out / "cox_coefficients.csv", index=False)

    # per-center test C-index (point estimates only; small centers are noisy)
    rk = pd.concat(risks)
    pc = []
    for (k, s, sp, c), g in rk.groupby(["model", "source", "split", "center"]):
        if g.Relapse.sum() >= 2:
            pc.append(dict(model=k, source=s, split=sp, center=c, n=len(g), events=int(g.Relapse.sum()),
                           harrell=harrell(make_y(g), g.risk.values)))
    pd.DataFrame(pc).to_csv(out / "per_center_c_index.csv", index=False)

    json.dump({**vars(args), "prep": prep_args, "grids": GRIDS, "cohort": cohort.to_dict()},
              open(out / "config.json", "w"), indent=2, default=str)
    cols = ["model", "source", "cv_c_mean", "val_harrell", "test_harrell", "test_harrell_lo", "test_harrell_hi",
            "test_uno"] + [c for c in res.columns if c.startswith("test_delta")]
    print("\n" + res[[c for c in cols if c in res.columns]].round(3).to_string(index=False))
    print(f"\nresults in {out}")


if __name__ == "__main__":
    main()
