"""
Compute mask-derived N-stage (N-stage_reg) for HECKTOR 2026 testing cases.

Uses LN feature extraction from ln_info_original.py on ground-truth masks in
testing_data_GC_archive, then applies the same AJCC7 N-stage logic as
regenerate_new_labels.py. Writes a new EHR CSV with N-stage_reg added (original
N-stage column is preserved) and prints a transition summary.
"""

from pathlib import Path

import numpy as np
import pandas as pd
from tqdm import tqdm

from ln_info_original import _compute_ln_row
from regenerate_new_labels import compute_n7_from_ln_features

DIR = Path(__file__).resolve().parent
EHR_PATH = DIR / "HECKTOR_2026_testing_data.csv"
GT_ROOT = DIR / "testing_data_GC_archive" / "ground_truth"
MASK_REL = Path("images/head-neck-tumor-segmentation/output.mha")

OUT_LN_CSV = DIR / "lymph_node_features_testing.csv"
OUT_EHR_CSV = DIR / "HECKTOR_2026_testing_data_reg.csv"
OUT_SUMMARY = DIR / "testing_nstage_transitions_summary.txt"

N_CLASSES = ["N0", "N1", "N2", "N3"]
N_COL = "N-stage"
REG_COL = "N-stage_reg"
ID_COL = "PatientID"


def mask_path_for_patient(patient_id: str) -> Path:
    return GT_ROOT / patient_id / MASK_REL


def extract_ln_features(patient_ids: list[str]) -> pd.DataFrame:
    rows = []
    missing_masks = []
    for pid in tqdm(sorted(patient_ids), desc="Extracting LN features"):
        fpath = mask_path_for_patient(pid)
        if not fpath.is_file():
            missing_masks.append(pid)
            continue
        rows.append(_compute_ln_row(pid, str(fpath)))

    if missing_masks:
        print(f"Warning: {len(missing_masks)} patients missing masks: {missing_masks[:5]}...")

    return pd.DataFrame(rows)


def normalize_n_stage(series: pd.Series) -> pd.Series:
    return series.astype(str).str.strip().replace({"nan": np.nan, "": np.nan})


def build_transition_summary(df: pd.DataFrame) -> str:
    lines = []
    lines.append("=" * 70)
    lines.append("HECKTOR 2026 TESTING — N-STAGE TRANSITION SUMMARY")
    lines.append(f"Original column: {N_COL} (EHR)  |  Regenerated: {REG_COL} (from masks)")
    lines.append("=" * 70)

    lines.append("\n--- Class counts ---")
    for label, col in [("EHR (original)", N_COL), ("Mask-derived (reg)", REG_COL)]:
        counts = normalize_n_stage(df[col]).value_counts().reindex(N_CLASSES, fill_value=0)
        lines.append(f"\n{label}:")
        for c in N_CLASSES:
            lines.append(f"  {c}: {counts[c]}")
        lines.append(f"  Total non-null: {normalize_n_stage(df[col]).notna().sum()}")

    orig = normalize_n_stage(df[N_COL])
    reg = normalize_n_stage(df[REG_COL])

    both = orig.notna() & reg.notna()
    only_orig = orig.notna() & reg.isna()
    only_reg = orig.isna() & reg.notna()
    neither = orig.isna() & reg.isna()

    lines.append("\n--- Coverage ---")
    lines.append(f"  Both stages available: {both.sum()}")
    lines.append(f"  EHR only (no mask N-stage): {only_orig.sum()}")
    lines.append(f"  Mask only (missing EHR N-stage): {only_reg.sum()}")
    lines.append(f"  Neither: {neither.sum()}")

    compare = df.loc[both].copy()
    compare["_orig"] = orig[both]
    compare["_reg"] = reg[both]
    n_compare = len(compare)

    same = (compare["_orig"] == compare["_reg"]).sum()
    changed = n_compare - same

    lines.append("\n--- Agreement (cases with both labels) ---")
    lines.append(f"  Unchanged: {same} ({100 * same / n_compare:.1f}%)")
    lines.append(f"  Changed:   {changed} ({100 * changed / n_compare:.1f}%)")

    lines.append("\n--- Transition matrix (EHR → mask-derived) ---")
    lines.append("Rows = EHR, Cols = mask-derived")
    trans = pd.crosstab(compare["_orig"], compare["_reg"], margins=True, margins_name="Total")
    all_classes = [c for c in N_CLASSES if c in trans.index or c in trans.columns]
    trans = trans.reindex(index=all_classes + ["Total"], columns=all_classes + ["Total"], fill_value=0)
    lines.append(trans.to_string())

    lines.append("\n--- Notable transitions (count > 0) ---")
    for orig_c in N_CLASSES:
        for reg_c in N_CLASSES:
            if orig_c != reg_c:
                cnt = ((compare["_orig"] == orig_c) & (compare["_reg"] == reg_c)).sum()
                if cnt > 0:
                    lines.append(f"  {orig_c} → {reg_c}: {cnt}")

    if changed > 0:
        changed_df = compare[compare["_orig"] != compare["_reg"]][[ID_COL, "_orig", "_reg"]]
        changed_df = changed_df.rename(columns={"_orig": N_COL, "_reg": REG_COL})
        lines.append("\n--- Changed case IDs ---")
        for _, row in changed_df.sort_values([N_COL, REG_COL, ID_COL]).iterrows():
            lines.append(f"  {row[ID_COL]}: {row[N_COL]} → {row[REG_COL]}")

    return "\n".join(lines)


def main():
    ehr = pd.read_csv(EHR_PATH)
    ehr[ID_COL] = ehr[ID_COL].astype(str).str.strip()
    patient_ids = ehr[ID_COL].tolist()

    ln_df = extract_ln_features(patient_ids)
    ln_df.to_csv(OUT_LN_CSV, index=False)
    print(f"Saved LN features: {OUT_LN_CSV} (n={len(ln_df)})")

    merged = ehr.merge(ln_df, on=ID_COL, how="left")
    merged[REG_COL] = merged.apply(compute_n7_from_ln_features, axis=1)

    # Build the transition summary while both original and mask-derived N-stage
    # are available (merged has N_COL + REG_COL + LN feature columns).
    summary = build_transition_summary(merged)
    OUT_SUMMARY.write_text(summary)
    print(f"Saved summary: {OUT_SUMMARY}")

    # Output file mirrors the original EHR schema exactly. The N-stage column is
    # replaced with the mask-derived value, falling back to the original EHR
    # value where the mask could not produce one (keeps existing labels intact).
    out_df = ehr.copy()
    out_df[N_COL] = merged[REG_COL].where(merged[REG_COL].notna(), out_df[N_COL])
    out_df = out_df[list(ehr.columns)]
    out_df.to_csv(OUT_EHR_CSV, index=False)
    print(f"Saved updated EHR: {OUT_EHR_CSV} (n={len(out_df)}, columns={list(out_df.columns)})")

    print("\n" + summary)


if __name__ == "__main__":
    main()
