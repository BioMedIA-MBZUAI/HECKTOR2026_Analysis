#!/usr/bin/env python3
"""Update testing archive ground-truth labels from HECKTOR_2026_testing_data_reg.csv.

Updates per-case t-stage.json / n-stage.json, ground_truth/ehr_labels.csv,
manifest.json case labels, and rebuilds ground_truth.tar.gz. Images are not
touched.
"""

from __future__ import annotations

import json
import tarfile
from pathlib import Path

import pandas as pd

DIR = Path(__file__).resolve().parent
REG_CSV = DIR / "HECKTOR_2026_testing_data_reg.csv"
OUTPUT_ROOT = DIR / "testing_data_GC_archive"
GROUND_TRUTH_ROOT = OUTPUT_ROOT / "ground_truth"
MANIFEST_PATH = OUTPUT_ROOT / "manifest.json"
TARBALL_PATH = OUTPUT_ROOT / "ground_truth.tar.gz"


def _json_value(v):
    if pd.isna(v):
        return None
    if isinstance(v, float) and v == int(v):
        return int(v)
    return v


def write_json(path: Path, content) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w") as f:
        json.dump(content, f, indent=4, allow_nan=False)


def rebuild_tarball() -> None:
    with tarfile.open(TARBALL_PATH, "w:gz") as tar:
        for path in sorted(GROUND_TRUTH_ROOT.rglob("*")):
            if path.is_file():
                tar.add(path, arcname=path.relative_to(GROUND_TRUTH_ROOT))


def main() -> None:
    if not OUTPUT_ROOT.is_dir():
        raise FileNotFoundError(f"Archive not found: {OUTPUT_ROOT}")
    if not MANIFEST_PATH.is_file():
        raise FileNotFoundError(f"Manifest not found: {MANIFEST_PATH}")

    df = pd.read_csv(REG_CSV)
    df["PatientID"] = df["PatientID"].astype(str).str.strip()
    labels_by_id = df.set_index("PatientID")

    missing_dirs: list[str] = []
    t_updated = 0
    n_updated = 0

    rfs_updated = 0
    for patient_id, row in labels_by_id.iterrows():
        gt_case = GROUND_TRUTH_ROOT / patient_id
        if not gt_case.is_dir():
            missing_dirs.append(patient_id)
            continue

        t_val = _json_value(row["T-stage"])
        n_val = _json_value(row["N-stage"])
        rfs_val = float(row["RFS"])

        write_json(gt_case / "t-stage.json", t_val)
        write_json(gt_case / "n-stage.json", n_val)
        write_json(gt_case / "rfs.json", rfs_val)
        t_updated += 1
        n_updated += 1
        rfs_updated += 1

    if missing_dirs:
        raise FileNotFoundError(
            f"Missing ground-truth directories for {len(missing_dirs)} patients: "
            f"{missing_dirs[:5]}..."
        )

    df.to_csv(GROUND_TRUTH_ROOT / "ehr_labels.csv", index=False)

    with open(MANIFEST_PATH) as f:
        manifest = json.load(f)

    manifest_t_changed = 0
    manifest_n_changed = 0
    for case in manifest.get("cases", []):
        patient_id = str(case["patient_id"])
        if patient_id not in labels_by_id.index:
            continue
        row = labels_by_id.loc[patient_id]
        labels = case.setdefault("labels", {})
        old_t = labels.get("T-stage")
        old_n = labels.get("N-stage")
        new_t = _json_value(row["T-stage"])
        new_n = _json_value(row["N-stage"])
        labels["T-stage"] = new_t
        labels["N-stage"] = new_n
        labels["RFS"] = _json_value(row["RFS"])
        labels["Relapse"] = _json_value(row.get("Relapse"))
        if old_t != new_t:
            manifest_t_changed += 1
        if old_n != new_n:
            manifest_n_changed += 1

    write_json(MANIFEST_PATH, manifest)
    rebuild_tarball()

    print(f"Updated ground truth for {t_updated} cases from {REG_CSV.name}")
    print(f"  t-stage.json / n-stage.json / rfs.json written under {GROUND_TRUTH_ROOT}")
    print(f"  ehr_labels.csv rewritten")
    print(f"  manifest.json: {manifest_t_changed} T-stage, {manifest_n_changed} N-stage label changes")
    print(f"  rebuilt {TARBALL_PATH}")


if __name__ == "__main__":
    main()
