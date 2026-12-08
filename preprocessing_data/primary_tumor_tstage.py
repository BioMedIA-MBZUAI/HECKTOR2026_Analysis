"""
Primary tumor size from label masks + suggested T stage (oropharynx-style size only).

Computes tumor_max_diameter_3d_mm and tumor_max_diameter_axial_mm using the same
approach as full_pipeline/data/primary_tumor.py (subsampled max pairwise distance).

T stage suggestion uses greatest dimension = tumor_max_diameter_3d_mm (mm):
  - No tumor voxels -> T0
  - <= 20 mm (2 cm) -> T1
  - > 20 mm and <= 40 mm (between 2 and 4 cm) -> T2
  - > 40 mm -> "T3 or T4" (size alone; T4 requires invasion criteria not in masks)

Validation cohort: set USE_EHR_COHORT = True to restrict to PatientIDs in EHR_CSV.
Output keeps only PatientID, t_stage_ehr (from EHR), computed tumor fields, t_stage_suggest,
and t_stage_match_flag (correct_match vs needs_revision; T3/T4 EHR matches "T3 or T4").
Not the full clinical table. Masks are resolved
under MASK_SEARCH_DIRS with extensions .nii.gz, .mha, .nii (and optional *_fused).

Directory mode: USE_EHR_COHORT = False scans LABELS_DIR for the same extensions.
"""
import os
import re
import numpy as np
import pandas as pd
import SimpleITK as sitk
from tqdm import tqdm
from scipy.spatial.distance import pdist

# --- cohort: validation from EHR CSV ---
USE_EHR_COHORT = True
EHR_CSV = "/home/shahadhardan/HECKTOR2026_data/NoCHUBsubset_HECKTOR_2026_testing_data.csv"
EHR_T_STAGE_COL = "T-stage"
MASK_SEARCH_DIRS = [
    # "/home/shahadhardan/Masks_mha_testing",
    "/home/shahadhardan/nnUNet_raw/Dataset700_HECKTOR_Tumor/labelsTs",
]
OUT_CSV = "/home/shahadhardan/HECKTOR2026_data/primary_tumor_testing_tstage_resampled.csv"

# --- directory-only mode (USE_EHR_COHORT = False) ---
LABELS_DIR = "/home/shahadhardan/HECKTOR2026_data/New_MDA_Masks"
OUT_CSV_DIR_MODE = "/home/shahadhardan/HECKTOR2026_data/primary_tumor_testing_tstage.csv"

TUMOR_LABEL = 1
T1_MAX_MM = 20.0
T2_MAX_MM = 40.0

# Resolve masks in this order (first hit wins)
_MASK_EXTENSIONS = (".nii.gz", ".mha", ".nii")
_MASK_STEM_SUFFIXES = ("", "_fused")  # e.g. CHB-001.nii.gz or CHB-001_fused.nii.gz


def sample_coords(coords_xyz, max_points=5000, seed=0):
    n = coords_xyz.shape[0]
    if n <= max_points:
        return coords_xyz
    rng = np.random.default_rng(seed)
    idx = rng.choice(n, size=max_points, replace=False)
    return coords_xyz[idx]


def max_3d_diameter_mm(coords_xyz, max_points=5000):
    if coords_xyz.shape[0] < 2:
        return np.nan
    pts = sample_coords(coords_xyz, max_points=max_points)
    return float(pdist(pts, metric="euclidean").max())


def max_axial_diameter_mm(phys_coords_xyz, max_points_per_slice=2000):
    """
    Max 2D diameter across axial slices (physical x,y per distinct z layer).
    """
    if phys_coords_xyz.shape[0] < 2:
        return np.nan

    z_vals = phys_coords_xyz[:, 2]
    z_key = np.round(z_vals, 3)

    max_d = 0.0
    for z in np.unique(z_key):
        pts = phys_coords_xyz[z_key == z][:, :2]
        if pts.shape[0] < 2:
            continue
        pts = sample_coords(pts, max_points=max_points_per_slice, seed=0)
        d = pdist(pts, metric="euclidean").max()
        if d > max_d:
            max_d = d

    return float(max_d) if max_d > 0 else np.nan


def laterality_from_centroid_index(centroid_x_idx, size_x, eps_vox=2.0):
    mid = (size_x - 1) / 2.0
    if centroid_x_idx < mid - eps_vox:
        return "left"
    if centroid_x_idx > mid + eps_vox:
        return "right"
    return "midline"


def suggest_t_stage(tumor_voxels, greatest_dimension_mm):
    """
    Oropharynx T size categories only (greatest dimension from 3D mask).
    """
    if tumor_voxels == 0:
        return "T0"
    if greatest_dimension_mm is None or not np.isfinite(greatest_dimension_mm):
        return np.nan
    d = float(greatest_dimension_mm)
    if d <= T1_MAX_MM:
        return "T1"
    if d <= T2_MAX_MM:
        return "T2"
    return "T3 or T4"


def t_stage_ehr_suggest_flag(t_ehr, t_suggest):
    """
    Compare EHR T-stage to size-based t_stage_suggest.

    Returns:
      "correct_match" if aligned, "needs_revision" if not, np.nan if either side is missing.

    T3/T4: EHR T3 or T4 matches suggestion "T3 or T4" (size cannot separate T3 vs T4).
    """
    if pd.isna(t_suggest):
        return np.nan
    if pd.isna(t_ehr):
        return np.nan

    sug = str(t_suggest).strip()
    ehr = str(t_ehr).strip().upper()

    if sug == "T3 or T4":
        if ehr in ("T3", "T4"):
            return "correct_match"
        return "needs_revision"

    if sug.upper() == ehr:
        return "correct_match"
    return "needs_revision"


def resolve_mask_path(pid, search_dirs):
    """
    Find a segmentation file for PatientID. Tries each directory, then stem variants
    (pid, pid_fused), then extensions .nii.gz, .mha, .nii.
    """
    pid = str(pid).strip()
    for d in search_dirs:
        if not d or not os.path.isdir(d):
            continue
        for suf in _MASK_STEM_SUFFIXES:
            stem = f"{pid}{suf}"
            for ext in _MASK_EXTENSIONS:
                p = os.path.join(d, stem + ext)
                if os.path.isfile(p):
                    return p
    return None


def _patient_id_from_stem(stem):
    m = re.match(r"(.+?)_fused$", stem)
    return m.group(1) if m else stem


def _stem_from_filename(fn):
    """Filename without extension: supports .nii.gz, .mha, .nii"""
    if fn.endswith(".nii.gz"):
        return fn[: -len(".nii.gz")]
    if fn.endswith(".mha"):
        return fn[: -len(".mha")]
    if fn.endswith(".nii"):
        return fn[: -len(".nii")]
    return None


def list_label_files(label_dir):
    """(stem, full_path) for supported mask formats in label_dir."""
    out = []
    for fn in sorted(os.listdir(label_dir)):
        stem = _stem_from_filename(fn)
        if stem is None:
            continue
        out.append((stem, os.path.join(label_dir, fn)))
    return out


def missing_mask_row(pid):
    """No segmentation file found for this PatientID."""
    return {
        "PatientID": pid,
        # "tumor_voxels": np.nan,
        "tumor_volume_mm3": np.nan,
        "tumor_max_diameter_3d_mm": np.nan,
        "tumor_max_diameter_axial_mm": np.nan,
        # "tumor_centroid_x_mm": np.nan,
        # "tumor_centroid_y_mm": np.nan,
        # "tumor_centroid_z_mm": np.nan,
        "tumor_laterality": np.nan,
        "t_stage_suggest": np.nan,
    }


def empty_tumor_row(pid, mask_path):
    """Mask loaded but no voxels with TUMOR_LABEL -> clinical no primary on mask (T0 by size rule)."""
    return {
        "PatientID": pid,
        # "tumor_voxels": 0,
        "tumor_volume_mm3": 0.0,
        "tumor_max_diameter_3d_mm": np.nan,
        "tumor_max_diameter_axial_mm": np.nan,
        # "tumor_centroid_x_mm": np.nan,
        # "tumor_centroid_y_mm": np.nan,
        # "tumor_centroid_z_mm": np.nan,
        "tumor_laterality": np.nan,
        "t_stage_suggest": "T0",
    }


def compute_row_for_mask(pid, mask_path):
    """If mask_path is None or missing file, returns missing_mask_row."""
    if mask_path is None or not os.path.isfile(mask_path):
        return missing_mask_row(pid)

    img = sitk.ReadImage(mask_path)
    arr = sitk.GetArrayFromImage(img)
    spacing = img.GetSpacing()
    voxel_vol = float(spacing[0] * spacing[1] * spacing[2])

    tumor_mask = arr == TUMOR_LABEL
    tumor_vox = int(tumor_mask.sum())

    if tumor_vox == 0:
        return empty_tumor_row(pid, mask_path)

    idx_zyx = np.argwhere(tumor_mask)
    centroid_zyx = idx_zyx.mean(axis=0)
    centroid_xyz_idx = np.array([centroid_zyx[2], centroid_zyx[1], centroid_zyx[0]])

    phys_coords_xyz = np.column_stack([
        idx_zyx[:, 2] * spacing[0],
        idx_zyx[:, 1] * spacing[1],
        idx_zyx[:, 0] * spacing[2],
    ]).astype(np.float32)

    centroid_xyz_mm = phys_coords_xyz.mean(axis=0)
    d3 = max_3d_diameter_mm(phys_coords_xyz, max_points=5000)
    dax = max_axial_diameter_mm(phys_coords_xyz, max_points_per_slice=2000)

    size_x = img.GetSize()[0]
    lat = laterality_from_centroid_index(centroid_xyz_idx[0], size_x, eps_vox=2.0)

    return {
        "PatientID": pid,
        # "tumor_voxels": tumor_vox,
        "tumor_volume_mm3": float(tumor_vox * voxel_vol),
        "tumor_max_diameter_3d_mm": d3,
        "tumor_max_diameter_axial_mm": dax,
        # "tumor_centroid_x_mm": float(centroid_xyz_mm[0]),
        # "tumor_centroid_y_mm": float(centroid_xyz_mm[1]),
        # "tumor_centroid_z_mm": float(centroid_xyz_mm[2]),
        "tumor_laterality": lat,
        "t_stage_suggest": suggest_t_stage(tumor_vox, d3),
    }


def run_validation_cohort():
    if not os.path.isfile(EHR_CSV):
        raise FileNotFoundError(f"EHR_CSV not found: {EHR_CSV}")
    ehr = pd.read_csv(EHR_CSV)
    if "PatientID" not in ehr.columns:
        raise ValueError("EHR CSV must contain PatientID")
    if EHR_T_STAGE_COL not in ehr.columns:
        raise ValueError(f"EHR CSV must contain column {EHR_T_STAGE_COL!r}")

    ehr = ehr.copy()
    ehr["PatientID"] = ehr["PatientID"].astype(str).str.strip()

    feat_rows = []
    for _, erow in tqdm(ehr.iterrows(), total=len(ehr), desc="Validation primary tumor + T"):
        pid = erow["PatientID"]
        mask_path = resolve_mask_path(pid, MASK_SEARCH_DIRS)
        row = compute_row_for_mask(pid, mask_path)
        row["t_stage_ehr"] = erow[EHR_T_STAGE_COL]
        feat_rows.append(row)

    feat_df = pd.DataFrame(feat_rows)
    feat_df["t_stage_match_flag"] = [
        t_stage_ehr_suggest_flag(e, s)
        for e, s in zip(feat_df["t_stage_ehr"], feat_df["t_stage_suggest"])
    ]

    first = ["PatientID", "t_stage_ehr"]
    tail_names = ("t_stage_suggest", "t_stage_match_flag")
    middle = [
        c
        for c in feat_df.columns
        if c not in first and c not in tail_names
    ]
    col_order = first + middle + list(tail_names)
    out = feat_df[col_order]
    out.to_csv(OUT_CSV, index=False)
    n_miss = feat_df["PatientID"].isna().sum()
    print(f"Saved: {OUT_CSV} (n={len(out)}), masks missing: {int(n_miss)}")


def run_directory_mode():
    if not os.path.isdir(LABELS_DIR):
        raise FileNotFoundError(f"LABELS_DIR does not exist: {LABELS_DIR}")
    rows = []
    for stem, fpath in tqdm(list_label_files(LABELS_DIR), desc="Primary tumor + T"):
        pid = _patient_id_from_stem(stem)
        row = compute_row_for_mask(pid, fpath)
        rows.append(row)
    df = pd.DataFrame(rows).sort_values("PatientID").reset_index(drop=True)
    df.to_csv(OUT_CSV_DIR_MODE, index=False)
    print(f"Saved: {OUT_CSV_DIR_MODE} (n={len(df)})")


def main():
    if USE_EHR_COHORT:
        run_validation_cohort()
    else:
        run_directory_mode()


if __name__ == "__main__":
    main()
