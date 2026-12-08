import os
import re
import numpy as np
import pandas as pd
import SimpleITK as sitk
from tqdm import tqdm
from scipy.ndimage import label as cc_label
from skimage.measure import regionprops
from scipy.spatial.distance import pdist

TRAIN_LABELS_DIR = "/home/shahadhardan/HECKTOR2026_data/New_MDA_Masks"
OUT_TRAIN_CSV   = "/home/shahadhardan/HECKTOR2026_data/lymph_node_features_mda_new.csv"

TUMOR_LABEL = 1
LN_LABEL    = 2


def sample_coords(coords_xyz, max_points=4000, seed=0):
    n = coords_xyz.shape[0]
    if n <= max_points:
        return coords_xyz
    rng = np.random.default_rng(seed)
    idx = rng.choice(n, size=max_points, replace=False)
    return coords_xyz[idx]

def max_3d_diameter_mm(coords_xyz, max_points=4000):
    if coords_xyz.shape[0] < 2:
        return np.nan
    pts = sample_coords(coords_xyz, max_points=max_points)
    return float(pdist(pts, metric="euclidean").max())

def laterality_from_x_index(x_idx, size_x, eps_vox=2.0):
    mid = (size_x - 1) / 2.0
    if x_idx < mid - eps_vox:
        return "left"
    elif x_idx > mid + eps_vox:
        return "right"
    else:
        return "midline"

def long_short_axes_mm_from_coords(coords_zyx, spacing_xyz):
    """
    coords_zyx: (N,3) voxel indices in (z,y,x)
    spacing_xyz: (sx,sy,sz) in mm

    Returns:
      long_axis_mm: largest extent along principal axis
      short_axis_mm: second largest extent orthogonal to long axis
    """
    if coords_zyx.shape[0] < 5:   # too few voxels -> unstable geometry
        return np.nan, np.nan

    sx, sy, sz = spacing_xyz

    # convert to physical coords (x,y,z) in mm
    pts = np.column_stack([
        coords_zyx[:, 2] * sx,
        coords_zyx[:, 1] * sy,
        coords_zyx[:, 0] * sz,
    ]).astype(np.float64)

    pts -= pts.mean(axis=0, keepdims=True)

    # PCA via covariance eigen-decomposition
    C = np.cov(pts, rowvar=False)
    evals, evecs = np.linalg.eigh(C)
    order = np.argsort(evals)[::-1]
    evecs = evecs[:, order]

    # project points onto principal axes and take extent (max-min)
    proj = pts @ evecs
    extents = np.ptp(proj, axis=0)  # length along each PCA axis

    long_axis = float(extents[0])
    short_axis = float(extents[1])  # second-largest extent (orthogonal to long)

    return long_axis, short_axis


def _compute_ln_row(pid, mask_path):
    """Compute LN features for one patient from a label mask path. use_c6=False ignores C6 (e.g. when not using fused masks)."""
    img = sitk.ReadImage(mask_path)
    arr = sitk.GetArrayFromImage(img)  # z,y,x
    spacing = img.GetSpacing()         # x,y,z
    voxel_vol = float(spacing[0] * spacing[1] * spacing[2])
    size_x = img.GetSize()[0]

    tumor_mask = (arr == TUMOR_LABEL)
    ln_mask = (arr == LN_LABEL)

    if tumor_mask.any():
        t_zyx = np.argwhere(tumor_mask)
        t_centroid_x = t_zyx[:, 2].mean()
        tumor_lat = laterality_from_x_index(t_centroid_x, size_x)
    else:
        tumor_lat = np.nan

    ln_cc, n_ln = cc_label(ln_mask.astype(np.uint8))

    if n_ln == 0:
        return {
            "PatientID": pid,
            "ln_count": 0,
            "ln_total_volume_mm3": 0.0,
            "ln_max_volume_mm3": np.nan,
            "ln_max_short_axis_mm": np.nan,
            "ln_max_long_axis_mm": np.nan,
            "ln_max_diameter_3d_mm": np.nan,
            "ln_any_ipsilateral": 0,
            "ln_any_contralateral": 0,
            "ln_any_bilateral": 0,
            "tumor_laterality": tumor_lat,
            "ln_any_left": 0,
            "ln_any_right": 0,
        }

    props = regionprops(ln_cc)
    volumes = []
    short_axes = []
    long_axes = []
    diam3ds = []
    lats = []

    for p in props:
        v_mm3 = float(p.area * voxel_vol)
        volumes.append(v_mm3)
        coords_zyx = p.coords
        la, sa = long_short_axes_mm_from_coords(coords_zyx, spacing)
        long_axes.append(la)
        short_axes.append(sa)
        zc, yc, xc = p.centroid
        ln_lat = laterality_from_x_index(xc, size_x)
        lats.append(ln_lat)
        coords_xyz_mm = np.column_stack([
            coords_zyx[:, 2] * spacing[0],
            coords_zyx[:, 1] * spacing[1],
            coords_zyx[:, 0] * spacing[2],
        ]).astype(np.float32)
        diam3ds.append(max_3d_diameter_mm(coords_xyz_mm, max_points=3000))

    any_left = int(any(l == "left" for l in lats))
    any_right = int(any(l == "right" for l in lats))
    if tumor_lat in {"left", "right"}:
        any_ipsi = int(any(l == tumor_lat for l in lats))
        any_contra = int(any((l in {"left", "right"}) and (l != tumor_lat) for l in lats))
    else:
        any_ipsi, any_contra = np.nan, np.nan

    return {
        "PatientID": pid,
        "tumor_laterality": tumor_lat,
        "ln_count": int(n_ln),
        "ln_total_volume_mm3": float(np.sum(volumes)),
        "ln_max_volume_mm3": float(np.max(volumes)) if volumes else np.nan,
        "ln_max_short_axis_mm": float(np.nanmax(short_axes)) if short_axes else np.nan,
        "ln_max_long_axis_mm": float(np.nanmax(long_axes)) if long_axes else np.nan,
        "ln_max_diameter_3d_mm": float(np.nanmax(diam3ds)) if diam3ds else np.nan,
        "ln_any_left": any_left,
        "ln_any_right": any_right,
        "ln_any_bilateral": int(any_left and any_right),
        "ln_any_ipsilateral": any_ipsi,
        "ln_any_contralateral": any_contra,
    }


def _ids_from_label_dir(label_dir):
    """Return set of patient IDs (filename without .nii.gz) from a labels directory."""
    ids = set()
    for fn in os.listdir(label_dir):
        ids.add(fn)
    return ids



def main():
    ids_in_train_labels = _ids_from_label_dir(TRAIN_LABELS_DIR)
    print(f"Train: {len(ids_in_train_labels)} IDs in {TRAIN_LABELS_DIR}")

    train_rows = []
    for pid in tqdm(sorted(ids_in_train_labels), desc="Train"):
        fpath = os.path.join(TRAIN_LABELS_DIR, f"{pid}")
        train_rows.append(_compute_ln_row(pid, fpath))

    if train_rows:
        new_train_df = pd.DataFrame(train_rows)
        new_train_df.to_csv(OUT_TRAIN_CSV, index=False)
        print(f"Saved {OUT_TRAIN_CSV} (n={len(new_train_df)}, added {len(train_rows)})")


if __name__ == "__main__":
    main()

