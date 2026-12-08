"""
Shared T-stage regeneration logic (mask-derived T-stage), used for train / val / test.

The measurement and the size rule are NOT re-implemented here, they come from
primary_tumor_tstage.py (unchanged):
    compute_row_for_mask()        GTVp (label 1) max 3D diameter in mm -> t_stage_suggest
    t_stage_ehr_suggest_flag()    correct_match / needs_revision

    GTVp absent  -> T0 | <= 20 mm -> T1 | 20-40 mm -> T2 | > 40 mm -> "T3 or T4" (size cannot split T3/T4)

This module adds:
    resolve_t_stage()      the revision rule previously in prepare_data_for_archive_gt_validation.py
                           (that file is now *_old.py, which is why update_testing_tstage_reg.py failed to import it)
    extract_tstage_table() parallel version of the per-patient extraction
    transition_summary()   EHR -> regenerated transition matrix + per-center changes
"""

from __future__ import annotations

from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd
from tqdm import tqdm

from primary_tumor_tstage import compute_row_for_mask, t_stage_ehr_suggest_flag

ID_COL = "PatientID"
T_COL = "T-stage"
T_CLASSES = ["T0", "T1", "T2", "T3", "T4"]


def resolve_t_stage(original, tstage_row):
    """
    Revision rule used for validation and testing:
      - keep the EHR T-stage if the mask suggestion matches it
      - revise to T0 / T1 / T2 when they disagree and the suggestion is size-definitive
      - keep the EHR T-stage when the suggestion is "T3 or T4"
      - a missing EHR T-stage stays missing
    """
    if pd.isna(original):
        return original
    if tstage_row is None or tstage_row.get("t_stage_match_flag") != "needs_revision":
        return original

    suggest = str(tstage_row["t_stage_suggest"]).strip()
    if not suggest or suggest.lower() == "nan":
        return original
    if "T3" in suggest or "T4" in suggest:
        return original
    if any(stage in suggest for stage in ("T0", "T1", "T2")):
        return suggest
    return original


def _worker(item):
    pid, mask_path = item
    return compute_row_for_mask(pid, mask_path)


def extract_tstage_table(
    pid_to_mask: dict[str, Path | str | None],
    t_stage_by_id: dict[str, str],
    workers: int = 8,
    desc: str = "Primary tumor + T-stage",
) -> pd.DataFrame:
    """Same table as the validation / testing scripts (PatientID, t_stage_ehr, ..., t_stage_suggest, t_stage_match_flag)."""
    items = []
    for pid in sorted(pid_to_mask):
        p = pid_to_mask[pid]
        items.append((pid, str(p) if p is not None and Path(p).is_file() else None))

    if workers <= 1:
        rows = [_worker(it) for it in tqdm(items, desc=desc)]
    else:
        with ProcessPoolExecutor(max_workers=workers) as ex:
            rows = list(tqdm(ex.map(_worker, items, chunksize=4), total=len(items), desc=desc))

    for row in rows:
        row["t_stage_ehr"] = t_stage_by_id.get(row["PatientID"], np.nan)
    feat = pd.DataFrame(rows)
    feat["t_stage_match_flag"] = [
        t_stage_ehr_suggest_flag(e, s) for e, s in zip(feat["t_stage_ehr"], feat["t_stage_suggest"])
    ]

    first = [ID_COL, "t_stage_ehr"]
    tail = ["t_stage_suggest", "t_stage_match_flag"]
    middle = [c for c in feat.columns if c not in first + tail]
    return feat[first + middle + tail]


def normalize_t_stage(series: pd.Series) -> pd.Series:
    return series.astype(str).str.strip().str.upper().replace({"NAN": np.nan, "": np.nan})


def transition_summary(df_orig: pd.DataFrame, df_updated: pd.DataFrame, title: str) -> str:
    """df_orig / df_updated: same PatientIDs, T-stage column = EHR / regenerated."""
    L = ["=" * 70, f"{title} — T-STAGE TRANSITION SUMMARY",
         f"Original: {T_COL} (EHR)  |  Updated: {T_COL} (mask-regenerated)", "=" * 70]

    orig = normalize_t_stage(df_orig[T_COL])
    upd = normalize_t_stage(df_updated[T_COL])

    L.append("\n--- Class counts ---")
    for label, s in (("EHR (original)", orig), ("Regenerated", upd)):
        counts = s.value_counts().reindex(T_CLASSES, fill_value=0)
        L.append(f"\n{label}:")
        L += [f"  {c}: {counts[c]}" for c in T_CLASSES]
        L.append(f"  Total non-null: {s.notna().sum()}")

    both = orig.notna() & upd.notna()
    cmp_df = pd.DataFrame({
        ID_COL: df_orig.loc[both, ID_COL].values,
        "_orig": orig[both].values, "_upd": upd[both].values,
    })
    n = len(cmp_df)
    same = int((cmp_df["_orig"] == cmp_df["_upd"]).sum())
    L += ["\n--- Agreement (cases with both labels) ---",
          f"  Unchanged: {same} ({100 * same / max(n, 1):.1f}%)",
          f"  Changed:   {n - same} ({100 * (n - same) / max(n, 1):.1f}%)"]

    L += ["\n--- Transition matrix (EHR -> regenerated) ---", "Rows = EHR, Cols = regenerated"]
    trans = pd.crosstab(cmp_df["_orig"], cmp_df["_upd"], margins=True, margins_name="Total")
    classes = [c for c in T_CLASSES if c in trans.index or c in trans.columns]
    L.append(trans.reindex(index=classes + ["Total"], columns=classes + ["Total"], fill_value=0).to_string())

    L.append("\n--- Notable transitions (count > 0) ---")
    for a in T_CLASSES:
        for b in T_CLASSES:
            if a != b:
                c = int(((cmp_df["_orig"] == a) & (cmp_df["_upd"] == b)).sum())
                if c:
                    L.append(f"  {a} -> {b}: {c}")

    changed = cmp_df[cmp_df["_orig"] != cmp_df["_upd"]].copy()
    if len(changed):
        changed["center"] = changed[ID_COL].str.split("-").str[0]
        allc = cmp_df.assign(center=cmp_df[ID_COL].str.split("-").str[0])
        L.append("\n--- Changed cases per center ---")
        per = pd.DataFrame({"n": allc.groupby("center").size(), "changed": changed.groupby("center").size()}).fillna(0)
        per["changed"] = per["changed"].astype(int)
        per["changed_%"] = (100 * per["changed"] / per["n"]).round(1)
        L.append(per.to_string())

        L.append("\n--- Changed case IDs ---")
        for _, r in changed.sort_values(["_orig", "_upd", ID_COL]).iterrows():
            L.append(f"  {r[ID_COL]}: {r['_orig']} -> {r['_upd']}")
    return "\n".join(L)
