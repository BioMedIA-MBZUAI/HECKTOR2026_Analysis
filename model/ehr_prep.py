"""
EHR-only preprocessing for the unified pipeline.
No precomputed mask features - those come from on-the-fly extraction.
"""

from __future__ import annotations
from typing import Dict, Any, List, Optional, Tuple
from dataclasses import dataclass, field
import pickle
import os

import numpy as np
import pandas as pd


@dataclass
class EHRPreprocessConfig:
    """Configuration for EHR-only preprocessing."""
    id_col: str = "PatientID"
    
    # Labels
    label_T: str = "T-stage"
    label_N: str = "N-stage"
    label_RFS: str = "RFS"
    label_Relapse: str = "Relapse"
    
    # Numeric EHR columns (clinical/demographic)
    num_cols: List[str] = field(default_factory=lambda: [
        "Age",
    ])
    
    # Categorical EHR columns
    cat_cols: List[str] = field(default_factory=lambda: [
        "Gender",
        "Tobacco Consumption",
        "Alcohol Consumption", 
        "Performance Status",
        "HPV Status",
        "Treatment",
    ])


def _norm_stage_str(s):
    """Normalize stage strings."""
    if pd.isna(s):
        return np.nan
    s = str(s).strip().upper()
    return s if s else np.nan


# True : T0 and T1 share class 0           -> 4 T classes (T0/T1, T2, T3, T4)  [challenge-style, default]
# False: T0=0, T1=1, T2=2, T3=3, T4=4      -> 5 T classes
# Set once at start-up by run_loco.py (--merge_t0_into_t1); the same process builds datasets and metrics.
MERGE_T0_INTO_T1 = True


def n_T_classes() -> int:
    return 4 if MERGE_T0_INTO_T1 else 5


def encode_T_stage(series: pd.Series) -> pd.Series:
    """Encode T-stage to integers. Merged (default): T0/T1->0, T2->1, T3->2, T4->3.
    Not merged: T0->0, T1->1, T2->2, T3->3, T4->4."""
    if MERGE_T0_INTO_T1:
        mapping = {
            "T0": 0, "T1": 0, "T1A": 0, "T1B": 0,
            "T2": 1, "T2A": 1, "T2B": 1,
            "T3": 2, "T3A": 2, "T3B": 2,
            "T4": 3, "T4A": 3, "T4B": 3,
        }
        return series.apply(lambda x: mapping.get(_norm_stage_str(x), np.nan))
    mapping = {
        "T0": 0,
        "T1": 1, "T1A": 1, "T1B": 1,
        "T2": 2, "T2A": 2, "T2B": 2,
        "T3": 3, "T3A": 3, "T3B": 3,
        "T4": 4, "T4A": 4, "T4B": 4,
    }
    return series.apply(lambda x: mapping.get(_norm_stage_str(x), np.nan))


def encode_N_stage(series: pd.Series) -> pd.Series:
    """Encode N-stage to integers: N0->0, N1->1, N2->2, N3->3."""
    mapping = {
        "N0": 0,
        "N1": 1, "N1A": 1, "N1B": 1,
        "N2": 2, "N2A": 2, "N2B": 2, "N2C": 2,
        "N3": 3, "N3A": 3, "N3B": 3,
    }
    return series.apply(lambda x: mapping.get(_norm_stage_str(x), np.nan))


class FittedEHRPreprocessor:
    """
    Fitted preprocessor for EHR data only.
    Stores median/mean/std for numeric cols and category mappings for categorical cols.
    """
    
    def __init__(
        self,
        config: EHRPreprocessConfig,
        num_median: Dict[str, float],
        num_mean: Dict[str, float],
        num_std: Dict[str, float],
        cat_maps: Dict[str, Dict[str, int]],
    ):
        self.config = config
        self.num_median = num_median
        self.num_mean = num_mean
        self.num_std = num_std
        self.cat_maps = cat_maps
    
    def transform(
        self,
        df: pd.DataFrame,
    ) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, List[str]]:
        """
        Transform dataframe to arrays.
        
        Returns:
            X_num: (N, F_num) float32 - numeric features
            X_cat: (N, F_cat) int64 - categorical features
            yT: (N,) int64 - T-stage labels
            yN: (N,) int64 - N-stage labels
            rfs_time: (N,) float32 - RFS time
            rfs_event: (N,) float32 - Relapse event
            pids: List[str] - patient IDs
        """
        cfg = self.config
        
        # Numeric features
        X_num_list = []
        for c in cfg.num_cols:
            if c not in df.columns:
                vals = np.full(len(df), self.num_median.get(c, 0.0))
            else:
                vals = df[c].fillna(self.num_median.get(c, 0.0)).values.astype(np.float32)
            # Z-normalize
            std = self.num_std.get(c, 1.0)
            if std == 0:
                std = 1.0
            vals = (vals - self.num_mean.get(c, 0.0)) / std
            X_num_list.append(vals)
        
        X_num = np.column_stack(X_num_list).astype(np.float32) if X_num_list else np.zeros((len(df), 0), dtype=np.float32)
        
        # Categorical features
        X_cat_list = []
        for c in cfg.cat_cols:
            mapping = self.cat_maps.get(c, {})
            unk_idx = mapping.get("UNK", 0)
            if c not in df.columns:
                encoded = np.full(len(df), unk_idx, dtype=np.int64)
            else:
                encoded = df[c].apply(lambda x: mapping.get(str(x).strip(), unk_idx)).values.astype(np.int64)
            X_cat_list.append(encoded)
        
        X_cat = np.column_stack(X_cat_list).astype(np.int64) if X_cat_list else np.zeros((len(df), 0), dtype=np.int64)
        
        # Labels
        yT = df[cfg.label_T].values.astype(np.int64)
        yN = df[cfg.label_N].values.astype(np.int64)
        
        # RFS data
        rfs_time = df[cfg.label_RFS].fillna(0).values.astype(np.float32)
        rfs_event = df[cfg.label_Relapse].fillna(0).values.astype(np.float32)
        
        # Patient IDs
        pids = df[cfg.id_col].astype(str).tolist()
        
        return X_num, X_cat, yT, yN, rfs_time, rfs_event, pids
    
    def save(self, path: str):
        """Save preprocessor to disk."""
        os.makedirs(path, exist_ok=True)
        with open(os.path.join(path, "ehr_preprocessor.pkl"), "wb") as f:
            pickle.dump(self, f)
    
    @classmethod
    def load(cls, path: str) -> "FittedEHRPreprocessor":
        """Load preprocessor from disk."""
        with open(path, "rb") as f:
            return pickle.load(f)


def fit_ehr_preprocessor(df: pd.DataFrame, cfg: EHRPreprocessConfig) -> FittedEHRPreprocessor:
    """
    Fit preprocessor on training data.
    """
    # Numeric stats
    num_median = {}
    num_mean = {}
    num_std = {}
    for c in cfg.num_cols:
        if c in df.columns:
            num_median[c] = float(df[c].median())
            num_mean[c] = float(df[c].mean())
            num_std[c] = float(df[c].std())
        else:
            num_median[c] = 0.0
            num_mean[c] = 0.0
            num_std[c] = 1.0
    
    # Categorical mappings
    cat_maps = {}
    for c in cfg.cat_cols:
        mapping = {"UNK": 0}
        idx = 1
        if c in df.columns:
            uniq = df[c].dropna().astype(str).str.strip().unique()
            for v in sorted(uniq):
                if v and v != "UNK":
                    mapping[v] = idx
                    idx += 1
        cat_maps[c] = mapping
    
    return FittedEHRPreprocessor(
        config=cfg,
        num_median=num_median,
        num_mean=num_mean,
        num_std=num_std,
        cat_maps=cat_maps,
    )


def split_by_patient(
    df: pd.DataFrame,
    id_col: str = "PatientID",
    val_frac: float = 0.15,
    seed: int = 42,
) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """Split dataframe by patient ID."""
    pids = df[id_col].unique()
    rng = np.random.default_rng(seed)
    rng.shuffle(pids)
    
    n_val = int(len(pids) * val_frac)
    val_pids = set(pids[:n_val])
    train_pids = set(pids[n_val:])
    
    train_df = df[df[id_col].isin(train_pids)].reset_index(drop=True)
    val_df = df[df[id_col].isin(val_pids)].reset_index(drop=True)
    
    return train_df, val_df


def split_by_patient_kfold(
    df: pd.DataFrame,
    id_col: str,
    fold_idx: int,
    n_folds: int,
    seed: int = 42,
) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """Split by patient ID: one fold for validation, the rest for training."""
    if not 0 <= fold_idx < n_folds:
        raise ValueError(f"fold_idx must be in [0, {n_folds}), got {fold_idx}")
    pids = df[id_col].unique()
    rng = np.random.default_rng(seed)
    rng.shuffle(pids)
    folds = np.array_split(pids, n_folds)
    val_pids = set(folds[fold_idx].tolist())
    train_pids = set(pids) - val_pids
    train_df = df[df[id_col].isin(train_pids)].reset_index(drop=True)
    val_df = df[df[id_col].isin(val_pids)].reset_index(drop=True)
    return train_df, val_df


def prepare_ehr_splits(
    df_ehr: pd.DataFrame,
    cfg: EHRPreprocessConfig,
    seed: int = 42,
    val_frac: float = 0.15,
    n_folds: Optional[int] = None,
    fold_idx: Optional[int] = None,
    train_pids: Optional[List[str]] = None,
    val_pids: Optional[List[str]] = None,
) -> Dict[str, Any]:
    """
    Prepare EHR data splits for the unified pipeline.
    
    Args:
        df_ehr: EHR dataframe with clinical data and labels
        cfg: EHR preprocessing config
        seed: Random seed for splitting
        val_frac: Validation fraction (used when n_folds is None)
        n_folds: If set, use K-fold patient splits instead of val_frac
        fold_idx: Fold index in [0, n_folds) when n_folds is set
        train_pids: Optional explicit train patient IDs (overrides n_folds/val_frac split)
        val_pids: Optional explicit val patient IDs (overrides n_folds/val_frac split)
    
    Returns:
        Dictionary with:
            - preprocessor: FittedEHRPreprocessor
            - arrays: dict with train/val arrays
            - merged_df: processed dataframe
    """
    df = df_ehr.copy()
    df[cfg.id_col] = df[cfg.id_col].astype(str)
    
    # Encode labels
    df[cfg.label_T] = encode_T_stage(df[cfg.label_T])
    df[cfg.label_N] = encode_N_stage(df[cfg.label_N])
    
    # Report missing labels
    missing_T = df[df[cfg.label_T].isna()]
    missing_N = df[df[cfg.label_N].isna()]
    missing_RFS = df[df[cfg.label_RFS].isna()]
    
    missing_any = df[df[[cfg.label_T, cfg.label_N, cfg.label_RFS]].isna().any(axis=1)]
    if not missing_any.empty:
        print(f"Patients with missing T/N/RFS labels: {len(missing_any)}")
        print(f"  Missing T: {len(missing_T)}, Missing N: {len(missing_N)}, Missing RFS: {len(missing_RFS)}")
    
    # Drop rows with missing labels
    df = df.dropna(subset=[cfg.label_T, cfg.label_N, cfg.label_RFS]).copy()
    
    # Convert to int
    df[cfg.label_T] = df[cfg.label_T].astype(int)
    df[cfg.label_N] = df[cfg.label_N].astype(int)
    
    print(f"Final dataset: {len(df)} patients")
    print(f"T counts: {df[cfg.label_T].value_counts().sort_index().to_dict()}")
    print(f"N counts: {df[cfg.label_N].value_counts().sort_index().to_dict()}")
    
    # Split
    if train_pids is not None and val_pids is not None:
        train_set = set(map(str, train_pids))
        val_set = set(map(str, val_pids))
        train_df = df[df[cfg.id_col].isin(train_set)].reset_index(drop=True)
        val_df = df[df[cfg.id_col].isin(val_set)].reset_index(drop=True)
        print(f"Manifest split: Train: {len(train_df)}, Val: {len(val_df)}")
    elif n_folds is not None:
        if fold_idx is None:
            raise ValueError("fold_idx is required when n_folds is set")
        train_df, val_df = split_by_patient_kfold(
            df, id_col=cfg.id_col, fold_idx=fold_idx, n_folds=n_folds, seed=seed
        )
        print(f"K-fold {n_folds} (fold {fold_idx} val): Train: {len(train_df)}, Val: {len(val_df)}")
    else:
        train_df, val_df = split_by_patient(df, id_col=cfg.id_col, val_frac=val_frac, seed=seed)
        print(f"Train: {len(train_df)}, Val: {len(val_df)}")
    
    # Fit preprocessor on train
    pre = fit_ehr_preprocessor(train_df, cfg)
    
    # Transform
    Xn_tr, Xc_tr, yT_tr, yN_tr, rfs_time_tr, rfs_event_tr, pid_tr = pre.transform(train_df)
    Xn_va, Xc_va, yT_va, yN_va, rfs_time_va, rfs_event_va, pid_va = pre.transform(val_df)
    
    return {
        "preprocessor": pre,
        "merged_df": df,
        "arrays": {
            "train": (Xn_tr, Xc_tr, yT_tr, yN_tr, rfs_time_tr, rfs_event_tr, pid_tr),
            "val": (Xn_va, Xc_va, yT_va, yN_va, rfs_time_va, rfs_event_va, pid_va),
        },
    }
