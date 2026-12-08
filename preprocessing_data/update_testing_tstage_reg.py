"""
Update T-stage in HECKTOR_2026_testing_data_reg.csv using mask-derived tumor size.

Uses primary tumor feature extraction from primary_tumor_tstage.py on ground-truth
masks in testing_data_GC_archive, then applies the same revision rule as
prepare_data_for_archive_gt_validation.resolve_t_stage:

  - Keep original T-stage when mask suggestion matches EHR (correct_match)
  - Revise to T0/T1/T2 when suggestion disagrees and is size-definitive
  - Keep original when suggestion is "T3 or T4" (size cannot separate T3 vs T4)

Original HECKTOR_2026_testing_data.csv is never modified. N-stage values already
present in the reg file are preserved.
"""

from pathlib import Path

import numpy as np
import pandas as pd
from tqdm import tqdm

# resolve_t_stage now lives in tstage_rules.py (prepare_data_for_archive_gt_validation.py was renamed *_old.py)
from tstage_rules import resolve_t_stage
from primary_tumor_tstage import compute_row_for_mask, t_stage_ehr_suggest_flag

DIR = Path(__file__).resolve().parent
EHR_ORIG_PATH = DIR / "HECKTOR_2026_testing_data.csv"
EHR_REG_PATH = DIR / "HECKTOR_2026_testing_data_reg.csv"
GT_ROOT = DIR / "testing_data_GC_archive" / "ground_truth"
MASK_REL = Path("images/head-neck-tumor-segmentation/output.mha")

OUT_TSTAGE_CSV = DIR / "primary_tumor_testing_tstage.csv"
OUT_SUMMARY = DIR / "testing_tstage_transitions_summary.txt"

ID_COL = "PatientID"
T_COL = "T-stage"
T_CLASSES = ["T0", "T1", "T2", "T3", "T4"]


def mask_path_for_patient(patient_id: str) -> Path:
    return GT_ROOT / patient_id / MASK_REL


def extract_tumor_tstage(patient_ids: list[str], t_stage_by_id: dict[str, str]) -> pd.DataFrame:
    rows = []
    for pid in tqdm(sorted(patient_ids), desc="Extracting primary tumor + T-stage"):
        mask_path = mask_path_for_patient(pid)
        row = compute_row_for_mask(pid, str(mask_path) if mask_path.is_file() else None)
        row["t_stage_ehr"] = t_stage_by_id.get(pid, np.nan)
        rows.append(row)

    feat_df = pd.DataFrame(rows)
    feat_df["t_stage_match_flag"] = [
        t_stage_ehr_suggest_flag(e, s)
        for e, s in zip(feat_df["t_stage_ehr"], feat_df["t_stage_suggest"])
    ]

    first = ["PatientID", "t_stage_ehr"]
    tail_names = ("t_stage_suggest", "t_stage_match_flag")
    middle = [c for c in feat_df.columns if c not in first and c not in tail_names]
    return feat_df[first + middle + list(tail_names)]


def normalize_t_stage(series: pd.Series) -> pd.Series:
    return series.astype(str).str.strip().str.upper().replace({"NAN": np.nan, "": np.nan})


def build_transition_summary(df_orig: pd.DataFrame, df_updated: pd.DataFrame) -> str:
    lines = []
    lines.append("=" * 70)
    lines.append("HECKTOR 2026 TESTING — T-STAGE TRANSITION SUMMARY")
    lines.append(f"Original column: {T_COL} (EHR)  |  Updated: {T_COL} (mask-revised)")
    lines.append("=" * 70)

    orig = normalize_t_stage(df_orig[T_COL])
    updated = normalize_t_stage(df_updated[T_COL])

    lines.append("\n--- Class counts ---")
    for label, series in [("EHR (original)", orig), ("Updated (reg file)", updated)]:
        counts = series.value_counts().reindex(T_CLASSES, fill_value=0)
        lines.append(f"\n{label}:")
        for c in T_CLASSES:
            lines.append(f"  {c}: {counts[c]}")
        lines.append(f"  Total non-null: {series.notna().sum()}")

    both = orig.notna() & updated.notna()
    compare = pd.DataFrame({
        ID_COL: df_orig.loc[both, ID_COL].values,
        "_orig": orig[both].values,
        "_updated": updated[both].values,
    })
    n_compare = len(compare)

    same = (compare["_orig"] == compare["_updated"]).sum()
    changed = n_compare - same

    lines.append("\n--- Agreement (cases with both labels) ---")
    lines.append(f"  Unchanged: {same} ({100 * same / n_compare:.1f}%)")
    lines.append(f"  Changed:   {changed} ({100 * changed / n_compare:.1f}%)")

    lines.append("\n--- Transition matrix (EHR → updated) ---")
    lines.append("Rows = EHR, Cols = updated")
    trans = pd.crosstab(compare["_orig"], compare["_updated"], margins=True, margins_name="Total")
    all_classes = [c for c in T_CLASSES if c in trans.index or c in trans.columns]
    trans = trans.reindex(index=all_classes + ["Total"], columns=all_classes + ["Total"], fill_value=0)
    lines.append(trans.to_string())

    lines.append("\n--- Notable transitions (count > 0) ---")
    for orig_c in T_CLASSES:
        for upd_c in T_CLASSES:
            if orig_c != upd_c:
                cnt = ((compare["_orig"] == orig_c) & (compare["_updated"] == upd_c)).sum()
                if cnt > 0:
                    lines.append(f"  {orig_c} → {upd_c}: {cnt}")

    if changed > 0:
        changed_df = compare[compare["_orig"] != compare["_updated"]].sort_values(
            ["_orig", "_updated", ID_COL]
        )
        lines.append("\n--- Changed case IDs ---")
        for _, row in changed_df.iterrows():
            lines.append(f"  {row[ID_COL]}: {row['_orig']} → {row['_updated']}")

    return "\n".join(lines)


def main() -> None:
    ehr_orig = pd.read_csv(EHR_ORIG_PATH)
    ehr_reg = pd.read_csv(EHR_REG_PATH)
    ehr_orig[ID_COL] = ehr_orig[ID_COL].astype(str).str.strip()
    ehr_reg[ID_COL] = ehr_reg[ID_COL].astype(str).str.strip()

    if list(ehr_orig.columns) != list(ehr_reg.columns):
        raise ValueError("Original and reg EHR files must have the same columns")

    patient_ids = ehr_orig[ID_COL].tolist()
    t_stage_by_id = dict(zip(ehr_orig[ID_COL], ehr_orig[T_COL]))

    tstage_df = extract_tumor_tstage(patient_ids, t_stage_by_id)
    tstage_df.to_csv(OUT_TSTAGE_CSV, index=False)
    print(f"Saved tumor/T-stage features: {OUT_TSTAGE_CSV} (n={len(tstage_df)})")

    tstage_by_id = tstage_df.set_index(ID_COL)
    revised_t_stage: dict[str, str] = {}
    revised_ids: list[str] = []

    for _, row in ehr_orig.iterrows():
        pid = row[ID_COL]
        original_t = row[T_COL]
        tstage_row = tstage_by_id.loc[pid] if pid in tstage_by_id.index else None
        updated_t = resolve_t_stage(str(original_t) if pd.notna(original_t) else original_t, tstage_row)
        revised_t_stage[pid] = updated_t
        if str(updated_t) != str(original_t):
            revised_ids.append(pid)

    out_df = ehr_reg.copy()
    out_df[T_COL] = out_df[ID_COL].map(revised_t_stage)

    summary = build_transition_summary(ehr_orig, out_df)
    OUT_SUMMARY.write_text(summary)
    print(f"Saved summary: {OUT_SUMMARY}")

    out_df.to_csv(EHR_REG_PATH, index=False)
    print(f"Updated T-stage in: {EHR_REG_PATH} (n={len(out_df)})")
    print(f"Revised T-stage for {len(revised_ids)} cases")

    print("\n" + summary)


if __name__ == "__main__":
    main()
