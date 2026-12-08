"""
Clinical-feature preprocessing for the clinical-only prognosis models.
Everything is fitted on the TRAIN split only and then applied unchanged to val/test.

Variables (HECKTOR 2026 coding; missingness is almost entirely center-determined, see README):
  Age                  numeric -> z-score (train mean/std); never missing
  Gender               0/1, never missing
  Tobacco Consumption  0/1, 34 % missing  -> 3-level: no (ref) / yes / missing
  Alcohol Consumption  0/1, 39 % missing  -> 3-level: no (ref) / yes / missing
  HPV Status           0/1, 35 % missing  -> 3-level: negative (ref) / positive / missing
  Performance Status   0..4, 36 % missing; 3 and 4 are rare (17 pts) -> 0 (ref) / 1 / >=2 / missing
  Treatment            0/1, 19 missing (MDA) -> 0 (ref) / 1 / missing
                       (all 19 also lack the outcome, so in the modelling cohort it is never missing)
  CenterID             NOT used (test centers CHUB/CHUN are unseen or barely seen in train)

missing='grouped'  (default): like 'indicator', but tobacco and alcohol share ONE flag
                    `lifestyle_missing` (= either missing). In train the two are missing together except for
                    5 MDA patients, so separate flags are near-collinear and Cox fits absurd opposite HRs
                    (6.4 vs 0.06) that then extrapolate to CHUB, where 44 test patients lack only alcohol.
missing='indicator'         : every variable gets its own missing level.
missing='impute'            : binary/ordinal vars imputed with the TRAIN mode, no indicator columns.
After building the design, any 0/1 column with < min_count positives (or negatives) in TRAIN is dropped
(rare levels cannot be estimated and only add variance); constant columns are dropped too.
NOTE: every missing flag is largely a center proxy (missingness is center-determined). Compare variants.

T / N (from the chosen source column, e.g. T_ehr / N_regen):
  T: T0 merged into T1 by default (T0 is mostly an empty-GTVp artefact of the regeneration rule and is
     absent from the recorded EHR of val/test); one-hot T2/T3/T4 with T0-1 as reference, or ordinal 0..3.
  N: one-hot N1/N2/N3 with N0 as reference, or ordinal 0..3.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import pandas as pd

BIN3 = {"Tobacco Consumption": "tobacco", "Alcohol Consumption": "alcohol", "HPV Status": "hpv",
        "Treatment": "treatment"}


def encode_T(s: pd.Series, merge_t0: bool = True) -> pd.Series:
    if merge_t0:  # 4 levels: T0-1, T2, T3, T4
        return s.map({"T0": 0, "T1": 0, "T2": 1, "T3": 2, "T4": 3})
    return s.map({"T0": 0, "T1": 1, "T2": 2, "T3": 3, "T4": 4})


def encode_N(s: pd.Series) -> pd.Series:
    return s.map({"N0": 0, "N1": 1, "N2": 2, "N3": 3})


@dataclass
class ClinicalPreprocessor:
    missing: str = "grouped"            # 'grouped' | 'indicator' | 'impute'
    min_count: int = 20
    tn_encoding: str = "onehot"         # 'onehot' | 'ordinal'
    merge_t0: bool = True
    clinical: bool = True               # False -> TN-only design (no clinical variables)
    age_mean: float = 0.0
    age_std: float = 1.0
    modes: dict = field(default_factory=dict)
    columns: list = field(default_factory=list)

    # -------- clinical part ---------------------------------------------------------------------------
    def _clinical_raw(self, df: pd.DataFrame) -> pd.DataFrame:
        X = pd.DataFrame(index=df.index)
        X["age_z"] = (df["Age"].astype(float) - self.age_mean) / self.age_std
        X["male"] = df["Gender"].astype(float)
        ps = df["Performance Status"]
        if self.missing == "impute":
            ps = ps.fillna(self.modes["Performance Status"])
        X["ps_1"] = (ps == 1).astype(float)
        X["ps_2plus"] = (ps >= 2).astype(float)
        if self.missing != "impute":
            X["ps_missing"] = ps.isna().astype(float)
        for col, short in BIN3.items():
            v = df[col]
            if self.missing == "impute":
                v = v.fillna(self.modes[col])
            X[f"{short}_1"] = (v == 1).astype(float)
            if self.missing == "indicator" or (self.missing == "grouped" and short in ("hpv", "treatment")):
                X[f"{short}_missing"] = v.isna().astype(float)
        if self.missing == "grouped":
            X["lifestyle_missing"] = (df["Tobacco Consumption"].isna() | df["Alcohol Consumption"].isna()).astype(float)
        return X

    # -------- TN part ---------------------------------------------------------------------------------
    def _tn(self, index, t: pd.Series | None, n: pd.Series | None) -> pd.DataFrame:
        X = pd.DataFrame(index=index)
        if t is not None:
            tc = encode_T(t, self.merge_t0)
            assert tc.notna().all(), "T has missing/unknown values; filter the cohort first"
            if self.tn_encoding == "ordinal":
                X["T_ord"] = tc.astype(float)
            else:
                lv = [1, 2, 3] if self.merge_t0 else [1, 2, 3, 4]
                names = ["T2", "T3", "T4"] if self.merge_t0 else ["T1", "T2", "T3", "T4"]
                for k, nm in zip(lv, names):
                    X[nm] = (tc == k).astype(float)
        if n is not None:
            nc = encode_N(n)
            assert nc.notna().all(), "N has missing/unknown values; filter the cohort first"
            if self.tn_encoding == "ordinal":
                X["N_ord"] = nc.astype(float)
            else:
                for k in [1, 2, 3]:
                    X[f"N{k}"] = (nc == k).astype(float)
        return X

    # -------- API -------------------------------------------------------------------------------------
    def fit(self, df_train: pd.DataFrame, t=None, n=None):
        self.age_mean = float(df_train["Age"].mean())
        self.age_std = float(df_train["Age"].std()) or 1.0
        self.modes = {c: float(df_train[c].mode().iloc[0]) for c in list(BIN3) + ["Performance Status"]}
        X = self._assemble(df_train, t, n, fixed_cols=False)
        def ok(c):
            v = X[c]
            if v.nunique() <= 1:
                return False
            if set(v.unique()) <= {0.0, 1.0} and min(v.sum(), len(v) - v.sum()) < self.min_count:
                return False
            return True
        self.columns = [c for c in X.columns if ok(c)]
        self.dropped = [c for c in X.columns if c not in self.columns]
        return self

    def _assemble(self, df, t, n, fixed_cols=True):
        parts = [self._clinical_raw(df)] if self.clinical else []
        if t is not None or n is not None:
            parts.append(self._tn(df.index, t, n))
        X = pd.concat(parts, axis=1)
        return X.reindex(columns=self.columns, fill_value=0.0) if fixed_cols else X

    def transform(self, df, t=None, n=None) -> pd.DataFrame:
        return self._assemble(df, t, n, fixed_cols=True)


def make_y(df: pd.DataFrame):
    from sksurv.util import Surv
    return Surv.from_arrays(event=df["Relapse"].astype(bool).values, time=df["RFS"].astype(float).values)
