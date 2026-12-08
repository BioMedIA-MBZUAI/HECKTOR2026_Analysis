#!/usr/bin/env python3
"""
Build the two tables used by the leave-one-center-out (LOCO) experiments.

1) ehr_combined_2026.csv
   The three EHR files (training / validation / testing) concatenated, with extra columns:
     - split     : original HECKTOR 2026 split the patient came from: train | val | test
                   (kept for reference only; LOCO ignores it and splits by center)
     - center    : center name = PatientID prefix (e.g. CHUM, MDA, CHUB)
     - eligible  : True if T-stage, N-stage and RFS are all present (the same rule the
                   unified pipeline applies before training: patients missing any are dropped)

2) paths_2026.csv
   PatientID, ct_path, pet_path, mask_path, split  -> files in the preprocessed nnUNet dataset
     train        -> imagesTr / labelsTr
     val + test   -> imagesTs / labelsTs

Usage:
    python prepare_data.py          # T-stage: training = original EHR, val/test = previously regenerated

    # all three splits mask-regenerated (see data/README.md)
    python prepare_data.py \\
        --train_ehr data/tstage_regeneration/HECKTOR_2026_training_data_reg.csv \\
        --original_train_ehr /nfs-stor/shahad.hardan/HECKTOR_2026_Training_Data/HECKTOR_2026_training_data.csv \\
        --ehr_out_name ehr_combined_2026_all_regenerated.csv \\
        --paths_out_name paths_2026_all_regenerated.csv \\
        --tstage_provenance all_mask_regenerated
"""

from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd

from ehr_prep import encode_N_stage, encode_T_stage

TRAIN_EHR = "/nfs-stor/shahad.hardan/HECKTOR_2026_Training_Data/HECKTOR_2026_training_data.csv"
VAL_EHR = "/nfs-stor/shahad.hardan/validation_data_GC_archive/ground_truth/ehr_labels.csv"
TEST_EHR = "/nfs-stor/shahad.hardan/testing_data_GC_archive_2026/ground_truth/ehr_labels.csv"
NNUNET_DS = "/nfs-stor/shahad.hardan/nnUNet_raw/Dataset710_HECKTOR2026_Tumor"
OUT_DIR = "/home/shahad.hardan/HECKTOR_2026_MIDL/data"


def load_ehr(path: str, split: str) -> pd.DataFrame:
    df = pd.read_csv(path)
    df["PatientID"] = df["PatientID"].astype(str).str.strip()
    df.insert(1, "split", split)
    return df


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--train_ehr", default=TRAIN_EHR)
    ap.add_argument("--val_ehr", default=VAL_EHR)
    ap.add_argument("--test_ehr", default=TEST_EHR)
    ap.add_argument("--nnunet_ds", default=NNUNET_DS)
    ap.add_argument("--out_dir", default=OUT_DIR)
    ap.add_argument("--ehr_out_name", default="ehr_combined_2026.csv",
                    help="Output EHR file name inside --out_dir")
    ap.add_argument("--paths_out_name", default="paths_2026.csv",
                    help="Output paths file name inside --out_dir")
    ap.add_argument("--original_train_ehr", default=None,
                    help="Optional: original (un-regenerated) training EHR. Adds a 'T-stage_original' column "
                         "(train rows only; val/test pre-revision labels are not available -> NaN).")
    ap.add_argument("--tstage_provenance", default="original_train+regenerated_val_test",
                    help="Free-text label stored in the 'tstage_provenance' column (e.g. 'all_mask_regenerated')")
    args = ap.parse_args()

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    # ---------------- EHR ----------------
    parts = [
        load_ehr(args.train_ehr, "train"),
        load_ehr(args.val_ehr, "val"),
        load_ehr(args.test_ehr, "test"),
    ]
    cols0 = list(parts[0].columns)
    for name, p in zip(("train", "val", "test"), parts):
        if list(p.columns) != cols0:
            raise ValueError(f"{name} EHR columns differ from training EHR: {list(p.columns)} vs {cols0}")
    ehr = pd.concat(parts, ignore_index=True)

    dup = ehr["PatientID"][ehr["PatientID"].duplicated()].tolist()
    if dup:
        raise ValueError(f"Duplicate PatientIDs across EHR files: {dup[:10]}")

    ehr.insert(2, "center", ehr["PatientID"].str.split("-").str[0])
    ehr["tstage_provenance"] = args.tstage_provenance
    if args.original_train_ehr:
        orig = pd.read_csv(args.original_train_ehr)
        orig["PatientID"] = orig["PatientID"].astype(str).str.strip()
        ehr["T-stage_original"] = ehr["PatientID"].map(dict(zip(orig["PatientID"], orig["T-stage"])))

    t = encode_T_stage(ehr["T-stage"])
    n = encode_N_stage(ehr["N-stage"])
    ehr["eligible"] = (~t.isna()) & (~n.isna()) & (~ehr["RFS"].isna())

    # CenterID must map 1:1 to the PatientID prefix, otherwise "center" is not trustworthy.
    mapping = ehr.groupby("center")["CenterID"].nunique()
    if (mapping > 1).any():
        raise ValueError(f"A center prefix maps to several CenterIDs:\n{mapping[mapping > 1]}")

    # ---------------- paths ----------------
    ds = Path(args.nnunet_ds)
    rows, missing = [], []
    for pid, split in zip(ehr["PatientID"], ehr["split"]):
        img_dir, lab_dir = ("imagesTr", "labelsTr") if split == "train" else ("imagesTs", "labelsTs")
        ct = ds / img_dir / f"{pid}_0000.nii.gz"
        pet = ds / img_dir / f"{pid}_0001.nii.gz"
        mask = ds / lab_dir / f"{pid}.nii.gz"
        if not (ct.exists() and pet.exists() and mask.exists()):
            missing.append(pid)
            continue
        rows.append(
            {"PatientID": pid, "ct_path": str(ct), "pet_path": str(pet), "mask_path": str(mask), "split": split}
        )
    paths = pd.DataFrame(rows)

    if missing:
        print(f"[WARN] {len(missing)} EHR patients without complete images/masks (dropped): {missing[:10]}")

    # Patients with files but no EHR row
    on_disk = set()
    for d in ("imagesTr", "imagesTs"):
        on_disk |= {p.name.split("_")[0] for p in (ds / d).glob("*_0000.nii.gz")}
    no_ehr = sorted(on_disk - set(ehr["PatientID"]))
    if no_ehr:
        print(f"[WARN] {len(no_ehr)} cases on disk without EHR row: {no_ehr[:10]}")

    ehr = ehr[ehr["PatientID"].isin(paths["PatientID"])].reset_index(drop=True)

    ehr_out = out_dir / args.ehr_out_name
    paths_out = out_dir / args.paths_out_name
    ehr.to_csv(ehr_out, index=False)
    paths.to_csv(paths_out, index=False)

    # ---------------- report ----------------
    print(f"\nWrote {ehr_out}  ({len(ehr)} patients)")
    print(f"Wrote {paths_out}  ({len(paths)} patients)\n")
    print("Patients per original split:", ehr["split"].value_counts().to_dict())
    summary = (
        ehr.groupby("center")
        .agg(
            CenterID=("CenterID", "first"),
            n=("PatientID", "size"),
            eligible=("eligible", "sum"),
            events=("Relapse", lambda s: int((s == 1).sum())),
            from_train=("split", lambda s: int((s == "train").sum())),
            from_val=("split", lambda s: int((s == "val").sum())),
            from_test=("split", lambda s: int((s == "test").sum())),
        )
        .reset_index()
    )
    print("\nPer-center summary (each row = one LOCO held-out run):")
    print(summary.to_string(index=False))
    print(f"\nCenters ({len(summary)}): {' '.join(summary['center'])}")
    print(f"Eligible patients (T, N, RFS all present): {int(ehr['eligible'].sum())} / {len(ehr)}")


if __name__ == "__main__":
    main()
