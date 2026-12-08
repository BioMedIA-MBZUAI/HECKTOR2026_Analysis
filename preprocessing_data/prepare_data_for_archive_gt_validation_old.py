#!/usr/bin/env python3
"""Prepare HECKTOR validation cases for Grand Challenge archive upload + ground truth."""

from __future__ import annotations

import json
import shutil
import tarfile
from pathlib import Path

import pandas as pd

VALIDATION_CSV = Path("/home/shahadhardan/HECKTOR2026_data/HECKTOR_2026_validation_data.csv")
TSTAGE_CSV = Path("/home/shahadhardan/HECKTOR2026_data/primary_tumor_validation_tstage.csv")
MHA_DIR = Path("/home/shahadhardan/HECKTOR_2026_TEST/mha")
OUTPUT_ROOT = Path("/home/shahadhardan/HECKTOR2026_data/validation_data_GC_archive")

UPLOAD_ROOT = OUTPUT_ROOT / "upload_to_archive" / "interf0"
GROUND_TRUTH_ROOT = OUTPUT_ROOT / "ground_truth"

EHR_COLUMNS = [
    "CenterID",
    "Age",
    "Gender",
    "Tobacco Consumption",
    "Alcohol Consumption",
    "Performance Status",
    "HPV Status",
    "Treatment",
]


def _json_value(v):
    if pd.isna(v):
        return None
    if isinstance(v, (pd.Timestamp,)):
        return str(v)
    if isinstance(v, float) and v == int(v):
        return int(v)
    return v


def row_to_ehr(row: pd.Series) -> dict:
    """Build EHR JSON, omitting columns with null/missing values."""
    ehr = {}
    for col in EHR_COLUMNS:
        value = _json_value(row.get(col))
        if value is not None:
            ehr[col] = value
    return ehr


def resolve_mha_id(patient_id: str) -> str:
    """Map CSV PatientID to on-disk MHA folder name (CHUN-001 -> CHUN-01)."""
    center, number = patient_id.split("-", 1)
    if center == "CHUN":
        return f"{center}-{int(number):02d}"
    return patient_id


def resolve_mha_dir(patient_id: str) -> Path:
    mha_id = resolve_mha_id(patient_id)
    patient_dir = MHA_DIR / mha_id
    if not patient_dir.is_dir():
        raise FileNotFoundError(f"Missing MHA directory for {patient_id}: {patient_dir}")
    return patient_dir


def resolve_t_stage(original: str, tstage_row: pd.Series | None) -> str:
    """Apply revised T-stage labels when suggested stage is T0, T1, or T2."""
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


def copy_mha(src: Path, dst: Path) -> None:
    dst.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(src, dst)


def write_json(path: Path, content) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w") as f:
        json.dump(content, f, indent=4, allow_nan=False)


def main() -> None:
    if OUTPUT_ROOT.exists():
        shutil.rmtree(OUTPUT_ROOT)
    OUTPUT_ROOT.mkdir(parents=True)

    df = pd.read_csv(VALIDATION_CSV).set_index("PatientID", drop=False)
    tstage_df = pd.read_csv(TSTAGE_CSV).set_index("PatientID", drop=False)

    patient_ids = df["PatientID"].astype(str).tolist()
    manifest = {"dataset": "validation", "cases": []}
    revised_t_stage: list[str] = []
    t_stage_by_patient: dict[str, str] = {}

    for case_idx, patient_id in enumerate(patient_ids):
        case_name = f"case{case_idx}"
        row = df.loc[patient_id]
        mha_id = resolve_mha_id(patient_id)
        patient_mha_dir = resolve_mha_dir(patient_id)

        ct_src = patient_mha_dir / f"{mha_id}__CT.mha"
        pet_src = patient_mha_dir / f"{mha_id}__PT.mha"
        seg_src = patient_mha_dir / f"{mha_id}.mha"
        for src, label in [(ct_src, "CT"), (pet_src, "PET"), (seg_src, "segmentation")]:
            if not src.is_file():
                raise FileNotFoundError(f"Missing {label} for {patient_id}: {src}")

        tstage_row = tstage_df.loc[patient_id] if patient_id in tstage_df.index else None
        original_t_stage = str(row["T-stage"])
        t_stage = resolve_t_stage(original_t_stage, tstage_row)
        t_stage_by_patient[patient_id] = t_stage
        if t_stage != original_t_stage:
            revised_t_stage.append(patient_id)

        case_upload = UPLOAD_ROOT / case_name
        copy_mha(ct_src, case_upload / "images" / "ct" / f"{patient_id}__CT.mha")
        copy_mha(pet_src, case_upload / "images" / "pet" / f"{patient_id}__PT.mha")
        write_json(case_upload / "ehr.json", row_to_ehr(row))

        gt_case = GROUND_TRUTH_ROOT / patient_id
        write_json(gt_case / "t-stage.json", t_stage)
        write_json(gt_case / "n-stage.json", str(row["N-stage"]))
        write_json(gt_case / "rfs.json", float(row["RFS"]))
        copy_mha(
            seg_src,
            gt_case / "images" / "head-neck-tumor-segmentation" / "output.mha",
        )

        manifest["cases"].append(
            {
                "case_folder": case_name,
                "patient_id": patient_id,
                "upload_dir": str(case_upload.relative_to(OUTPUT_ROOT)),
                "ground_truth_dir": str(gt_case.relative_to(OUTPUT_ROOT)),
                "ct_image_name": f"{patient_id}__CT.mha",
                "pet_image_name": f"{patient_id}__PT.mha",
                "labels": {
                    "T-stage": t_stage,
                    "N-stage": str(row["N-stage"]),
                    "RFS": _json_value(row["RFS"]),
                    "Relapse": _json_value(row.get("Relapse")),
                },
            }
        )

    ehr_labels = pd.read_csv(VALIDATION_CSV)
    ehr_labels["T-stage"] = ehr_labels["PatientID"].astype(str).map(t_stage_by_patient)
    ehr_labels.to_csv(GROUND_TRUTH_ROOT / "ehr_labels.csv", index=False)
    write_json(OUTPUT_ROOT / "manifest.json", manifest)

    tarball = OUTPUT_ROOT / "ground_truth.tar.gz"
    with tarfile.open(tarball, "w:gz") as tar:
        for path in sorted(GROUND_TRUTH_ROOT.rglob("*")):
            if path.is_file():
                tar.add(path, arcname=path.relative_to(GROUND_TRUTH_ROOT))

    print(f"Prepared {len(patient_ids)} validation cases")
    print(f"Revised T-stage for {len(revised_t_stage)} cases: {revised_t_stage}")
    print(f"Wrote archive cases to: {UPLOAD_ROOT}")
    print(f"Wrote ground truth to: {GROUND_TRUTH_ROOT}")
    print(f"Wrote ground truth tarball: {tarball}")


if __name__ == "__main__":
    main()
