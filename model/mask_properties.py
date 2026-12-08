"""
Compute primary tumor and lymph node features from a fused mask.
This module provides functions to extract radiomic-style geometric features
from segmentation masks, either from files or directly from numpy arrays.
"""

import os
import re
import numpy as np
import pandas as pd
import SimpleITK as sitk
from typing import Dict, List, Optional, Tuple, Union

from scipy.spatial.distance import pdist
from scipy.ndimage import binary_erosion
from scipy.ndimage import label as cc_label
from scipy.spatial import cKDTree
from skimage.measure import regionprops


# ============================================================================
# LABEL DEFINITIONS
# ============================================================================
TUMOR_LABEL = 1
LN_LABEL = 2
ORG_LABELS = {
    "mindist_oropharynx": 10,
    "mindist_hypopharynx": 11,
    "mindist_nasopharynx": 12,
}
C6_LABEL = 13  # vertebrae C6
LN_AXIS_MIN_VOXELS = 5  # skip tiny LN components for axis/diameter geometry


# ============================================================================
# MASK FUSION (from fuse_masks.py logic)
# ============================================================================
TS_STRUCTURES = {
    "oropharynx.nii.gz": 10,
    "hypopharynx.nii.gz": 11,
    "nasopharynx.nii.gz": 12,
    "vertebrae_C6.nii.gz": 13,
}


def resample_to_ref(img: sitk.Image, ref: sitk.Image) -> sitk.Image:
    """Resample image to match reference geometry."""
    return sitk.Resample(
        img,
        ref,
        sitk.Transform(),
        sitk.sitkNearestNeighbor,
        0,
        sitk.sitkUInt8,
    )


def fuse_masks_from_files(
    orig_mask_path: str,
    ts_head_dir: Optional[str] = None,
    ts_total_dir: Optional[str] = None,
) -> Tuple[np.ndarray, sitk.Image]:
    """
    Fuse original segmentation mask with TotalSegmentator organ masks.
    
    Args:
        orig_mask_path: Path to original mask (with tumor=1, LN=2)
        ts_head_dir: Path to TotalSegmentator head_glands_cavities results
        ts_total_dir: Path to TotalSegmentator total results (for vertebrae)
    
    Returns:
        Tuple of (fused_array, reference_image)
    """
    orig = sitk.ReadImage(orig_mask_path)
    orig_arr = sitk.GetArrayFromImage(orig)
    
    fused = np.zeros_like(orig_arr, dtype=np.uint8)
    fused[orig_arr == 1] = TUMOR_LABEL   # primary tumor
    fused[orig_arr == 2] = LN_LABEL      # lymph nodes
    
    # Fuse TotalSegmentator organs if directories provided
    if ts_head_dir or ts_total_dir:
        for fname, label in TS_STRUCTURES.items():
            if fname == "vertebrae_C6.nii.gz":
                ts_dir = ts_total_dir
            else:
                ts_dir = ts_head_dir
            
            if ts_dir is None:
                continue
                
            fpath = os.path.join(ts_dir, fname)
            if not os.path.exists(fpath):
                continue
            
            ts_img = sitk.ReadImage(fpath)
            if ts_img.GetSize() != orig.GetSize():
                ts_img = resample_to_ref(ts_img, orig)
            
            ts_arr = sitk.GetArrayFromImage(ts_img)
            fused[ts_arr > 0] = label
    
    return fused, orig


def fuse_masks_from_arrays(
    tumor_mask: np.ndarray,
    ln_mask: np.ndarray,
    organ_masks: Optional[Dict[str, np.ndarray]] = None,
) -> np.ndarray:
    """
    Fuse masks from numpy arrays directly (e.g., from batch predictions).
    
    Args:
        tumor_mask: Binary mask for primary tumor (z, y, x)
        ln_mask: Binary mask for lymph nodes (z, y, x)
        organ_masks: Optional dict mapping organ names to binary masks
    
    Returns:
        Fused label array
    """
    fused = np.zeros_like(tumor_mask, dtype=np.uint8)
    fused[tumor_mask > 0] = TUMOR_LABEL
    fused[ln_mask > 0] = LN_LABEL
    
    if organ_masks:
        label_map = {
            "oropharynx": 10,
            "hypopharynx": 11,
            "nasopharynx": 12,
            "vertebrae_C6": 13,
        }
        for name, mask in organ_masks.items():
            if name in label_map:
                fused[mask > 0] = label_map[name]
    
    return fused


# ============================================================================
# HELPER FUNCTIONS (from primary_tumor.py and ln_info.py)
# ============================================================================

def sample_coords(coords_xyz: np.ndarray, max_points: int = 5000, seed: int = 0) -> np.ndarray:
    """Subsample coordinates for faster computation."""
    n = coords_xyz.shape[0]
    if n <= max_points:
        return coords_xyz
    rng = np.random.default_rng(seed)
    idx = rng.choice(n, size=max_points, replace=False)
    return coords_xyz[idx]


def max_3d_diameter_mm(coords_xyz: np.ndarray, max_points: int = 5000) -> float:
    """Compute max 3D diameter by subsampling points then taking max pairwise distance."""
    if coords_xyz.shape[0] < 2:
        return np.nan
    pts = sample_coords(coords_xyz, max_points=max_points)
    return float(pdist(pts, metric="euclidean").max())


def max_axial_diameter_mm(phys_coords_xyz: np.ndarray, max_points_per_slice: int = 2000) -> float:
    """Max 2D diameter across axial slices."""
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


def laterality_from_centroid_index(centroid_x_idx: float, size_x: int, eps_vox: float = 2.0) -> str:
    """Determine laterality from centroid position."""
    mid = (size_x - 1) / 2.0
    if centroid_x_idx < mid - eps_vox:
        return "left"
    elif centroid_x_idx > mid + eps_vox:
        return "right"
    else:
        return "midline"


def surface_mask(mask: np.ndarray) -> np.ndarray:
    """Get 1-voxel thick surface of a mask."""
    er = binary_erosion(mask, iterations=1)
    return mask & (~er)


def min_surface_distance_mm(
    tum_mask: np.ndarray, 
    org_mask: np.ndarray, 
    spacing_xyz: Tuple[float, float, float]
) -> float:
    """Compute minimum surface-to-surface distance between two masks."""
    if not tum_mask.any() or not org_mask.any():
        return np.nan
    
    tum_s = surface_mask(tum_mask)
    org_s = surface_mask(org_mask)
    
    tz, ty, tx = np.where(tum_s)
    oz, oy, ox = np.where(org_s)
    
    sx, sy, sz = spacing_xyz
    tum_pts = np.column_stack([tx*sx, ty*sy, tz*sz]).astype(np.float32)
    org_pts = np.column_stack([ox*sx, oy*sy, oz*sz]).astype(np.float32)
    
    tree = cKDTree(org_pts)
    dists, _ = tree.query(tum_pts, k=1, workers=-1)
    return float(dists.min())


def long_short_axes_mm_from_coords(
    coords_zyx: np.ndarray, 
    spacing_xyz: Tuple[float, float, float]
) -> Tuple[float, float]:
    """Compute long and short axes from voxel coordinates using PCA."""
    if coords_zyx.shape[0] < 5:
        return np.nan, np.nan
    
    sx, sy, sz = spacing_xyz
    pts = np.column_stack([
        coords_zyx[:, 2] * sx,
        coords_zyx[:, 1] * sy,
        coords_zyx[:, 0] * sz,
    ]).astype(np.float64)
    
    pts -= pts.mean(axis=0, keepdims=True)
    
    C = np.cov(pts, rowvar=False)
    evals, evecs = np.linalg.eigh(C)
    order = np.argsort(evals)[::-1]
    evecs = evecs[:, order]
    
    proj = pts @ evecs
    extents = np.ptp(proj, axis=0)
    
    return float(extents[0]), float(extents[1])


# ============================================================================
# PRIMARY TUMOR FEATURE EXTRACTION
# ============================================================================

def compute_primary_tumor_features(
    fused_arr: np.ndarray,
    spacing_xyz: Tuple[float, float, float],
    size_x: int,
    patient_id: str = "unknown",
) -> Dict:
    """
    Compute primary tumor features from a fused mask array.
    
    Args:
        fused_arr: Fused label array (z, y, x) with TUMOR_LABEL=1
        spacing_xyz: Voxel spacing in mm (x, y, z)
        size_x: Image size in x dimension (for laterality)
        patient_id: Patient identifier
    
    Returns:
        Dictionary of primary tumor features
    """
    voxel_vol = float(spacing_xyz[0] * spacing_xyz[1] * spacing_xyz[2])
    tumor_mask = (fused_arr == TUMOR_LABEL)
    tumor_vox = int(tumor_mask.sum())
    
    # No tumor case
    if tumor_vox == 0:
        row = {
            "PatientID": patient_id,
            "tumor_voxels": 0,
            "tumor_volume_mm3": np.nan,
            "tumor_max_diameter_3d_mm": np.nan,
            "tumor_max_diameter_axial_mm": np.nan,
            "tumor_centroid_x_mm": np.nan,
            "tumor_centroid_y_mm": np.nan,
            "tumor_centroid_z_mm": np.nan,
            "tumor_laterality": np.nan,
        }
        for k in ORG_LABELS:
            row[k] = np.nan
        return row
    
    # Centroid computation
    idx_zyx = np.argwhere(tumor_mask)
    centroid_zyx = idx_zyx.mean(axis=0)
    centroid_xyz_idx = np.array([centroid_zyx[2], centroid_zyx[1], centroid_zyx[0]])
    
    # Physical coordinates
    phys_coords_xyz = np.column_stack([
        idx_zyx[:, 2] * spacing_xyz[0],
        idx_zyx[:, 1] * spacing_xyz[1],
        idx_zyx[:, 0] * spacing_xyz[2],
    ]).astype(np.float32)
    
    centroid_xyz_mm = phys_coords_xyz.mean(axis=0)
    
    # Diameters
    d3 = max_3d_diameter_mm(phys_coords_xyz, max_points=5000)
    dax = max_axial_diameter_mm(phys_coords_xyz, max_points_per_slice=2000)
    
    # Minimum distances to organs
    min_dist = {}
    for key, lab in ORG_LABELS.items():
        org_mask = (fused_arr == lab)
        min_dist[key] = min_surface_distance_mm(
            tum_mask=tumor_mask, org_mask=org_mask, spacing_xyz=spacing_xyz
        )
    
    # Laterality
    lat = laterality_from_centroid_index(centroid_xyz_idx[0], size_x, eps_vox=2.0)
    
    return {
        "PatientID": patient_id,
        "tumor_voxels": tumor_vox,
        "tumor_volume_mm3": tumor_vox * voxel_vol,
        "tumor_max_diameter_3d_mm": d3,
        "tumor_max_diameter_axial_mm": dax,
        "tumor_centroid_x_mm": float(centroid_xyz_mm[0]),
        "tumor_centroid_y_mm": float(centroid_xyz_mm[1]),
        "tumor_centroid_z_mm": float(centroid_xyz_mm[2]),
        "tumor_laterality": lat,
        **min_dist,
    }


# ============================================================================
# LYMPH NODE FEATURE EXTRACTION
# ============================================================================

def compute_lymph_node_features(
    fused_arr: np.ndarray,
    spacing_xyz: Tuple[float, float, float],
    size_x: int,
    patient_id: str = "unknown",
) -> Dict:
    """
    Compute lymph node features from a fused mask array.
    
    Args:
        fused_arr: Fused label array (z, y, x) with LN_LABEL=2
        spacing_xyz: Voxel spacing in mm (x, y, z)
        size_x: Image size in x dimension (for laterality)
        patient_id: Patient identifier
    
    Returns:
        Dictionary of lymph node features
    """
    voxel_vol = float(spacing_xyz[0] * spacing_xyz[1] * spacing_xyz[2])
    
    tumor_mask = (fused_arr == TUMOR_LABEL)
    ln_mask = (fused_arr == LN_LABEL)
    
    # Tumor laterality (for ipsi/contra)
    if tumor_mask.any():
        t_zyx = np.argwhere(tumor_mask)
        t_centroid_x = t_zyx[:, 2].mean()
        tumor_lat = laterality_from_centroid_index(t_centroid_x, size_x)
    else:
        tumor_lat = np.nan
    
    # Connected components for LN instances
    ln_cc, n_ln = cc_label(ln_mask.astype(np.uint8))
    
    # No LN case
    if n_ln == 0:
        return {
            "PatientID": patient_id,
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
            "ln_any_below_C6": np.nan if C6_LABEL is None else 0,
        }
    
    props = regionprops(ln_cc)
    
    volumes = []
    short_axes = []
    long_axes = []
    diam3ds = []
    lats = []
    below_c6_flags = []
    
    # Check for C6 reference
    if C6_LABEL is not None and np.any(fused_arr == C6_LABEL):
        c6_zyx = np.argwhere(fused_arr == C6_LABEL)
        c6_z_ref = c6_zyx[:, 0].mean()
    else:
        c6_z_ref = None
    
    for p in props:
        v_mm3 = float(p.area * voxel_vol)
        volumes.append(v_mm3)
        
        coords_zyx = p.coords
        if coords_zyx.shape[0] >= LN_AXIS_MIN_VOXELS:
            la, sa = long_short_axes_mm_from_coords(coords_zyx, spacing_xyz)
            long_axes.append(la)
            short_axes.append(sa)

            coords_xyz_mm = np.column_stack([
                coords_zyx[:, 2] * spacing_xyz[0],
                coords_zyx[:, 1] * spacing_xyz[1],
                coords_zyx[:, 0] * spacing_xyz[2],
            ]).astype(np.float32)
            diam3ds.append(max_3d_diameter_mm(coords_xyz_mm, max_points=3000))
        else:
            # Keep placeholders so aggregation logic can consistently filter invalid values.
            long_axes.append(np.nan)
            short_axes.append(np.nan)
            diam3ds.append(np.nan)
        
        zc, yc, xc = p.centroid
        ln_lat = laterality_from_centroid_index(xc, size_x)
        lats.append(ln_lat)
        
        if c6_z_ref is None:
            below_c6_flags.append(np.nan)
        else:
            below_c6_flags.append(int(zc > c6_z_ref))
    
    # Laterality aggregation
    any_left = int(any(l == "left" for l in lats))
    any_right = int(any(l == "right" for l in lats))
    
    if tumor_lat in {"left", "right"}:
        any_ipsi = int(any(l == tumor_lat for l in lats))
        any_contra = int(any((l in {"left", "right"}) and (l != tumor_lat) for l in lats))
    else:
        any_ipsi, any_contra = np.nan, np.nan
    
    valid_short_axes = [v for v in short_axes if np.isfinite(v)]
    valid_long_axes = [v for v in long_axes if np.isfinite(v)]
    valid_diam3ds = [v for v in diam3ds if np.isfinite(v)]

    return {
        "PatientID": patient_id,
        "tumor_laterality": tumor_lat,
        "ln_count": int(n_ln),
        "ln_total_volume_mm3": float(np.sum(volumes)),
        "ln_max_volume_mm3": float(np.max(volumes)) if volumes else np.nan,
        "ln_max_short_axis_mm": float(np.max(valid_short_axes)) if valid_short_axes else np.nan,
        "ln_max_long_axis_mm": float(np.max(valid_long_axes)) if valid_long_axes else np.nan,
        "ln_max_diameter_3d_mm": float(np.max(valid_diam3ds)) if valid_diam3ds else np.nan,
        "ln_any_left": any_left,
        "ln_any_right": any_right,
        "ln_any_bilateral": int(any_left and any_right),
        "ln_any_ipsilateral": any_ipsi,
        "ln_any_contralateral": any_contra,
        "ln_any_below_C6": (int(any(b == 1 for b in below_c6_flags)) if c6_z_ref is not None else np.nan),
    }


def compute_lymph_node_features_fast(
    fused_arr: np.ndarray,
    spacing_xyz: Tuple[float, float, float],
    size_x: int,
    patient_id: str = "unknown",
    max_geom_components: int = 50,
) -> Dict:
    """
    Same output as compute_lymph_node_features (for the keys used by the models), but vectorised so that
    cost does not blow up when a prediction has hundreds of thousands of tiny components (untrained network).

    - count / volumes / laterality: exact, computed for ALL components with bincount (no regionprops objects).
    - long/short axes and 3D diameter (PCA / pdist, expensive): computed for the `max_geom_components` LARGEST
      components with >= LN_AXIS_MIN_VOXELS voxels. Identical to the original whenever there are no more than
      that many such components (always the case for realistic segmentations).
    - The C6 reference label (13) is never present in predictions, so ln_any_below_C6 is NaN, as in the original.
    """
    voxel_vol = float(spacing_xyz[0] * spacing_xyz[1] * spacing_xyz[2])

    tumor_mask = (fused_arr == TUMOR_LABEL)
    ln_mask = (fused_arr == LN_LABEL)

    if tumor_mask.any():
        t_zyx = np.argwhere(tumor_mask)
        tumor_lat = laterality_from_centroid_index(t_zyx[:, 2].mean(), size_x)
    else:
        tumor_lat = np.nan

    ln_cc, n_ln = cc_label(ln_mask.astype(np.uint8))
    if n_ln == 0:
        return {
            "PatientID": patient_id, "ln_count": 0, "ln_total_volume_mm3": 0.0, "ln_max_volume_mm3": np.nan,
            "ln_max_short_axis_mm": np.nan, "ln_max_long_axis_mm": np.nan, "ln_max_diameter_3d_mm": np.nan,
            "ln_any_ipsilateral": 0, "ln_any_contralateral": 0, "ln_any_bilateral": 0,
            "tumor_laterality": tumor_lat,
            "ln_any_below_C6": np.nan if C6_LABEL is None else 0,
        }

    # per-component voxel counts and mean x index (axis 2), one pass over the LN voxels
    nz = np.nonzero(ln_mask)
    lab = ln_cc[nz]
    sizes = np.bincount(lab, minlength=n_ln + 1)[1:]
    xc = np.bincount(lab, weights=nz[2].astype(np.float64), minlength=n_ln + 1)[1:] / sizes

    mid = (size_x - 1) / 2.0
    is_left = xc < mid - 2.0
    is_right = xc > mid + 2.0
    any_left, any_right = int(is_left.any()), int(is_right.any())
    if tumor_lat in {"left", "right"}:
        same = is_left if tumor_lat == "left" else is_right
        other = is_right if tumor_lat == "left" else is_left
        any_ipsi, any_contra = int(same.any()), int(other.any())
    else:
        any_ipsi, any_contra = np.nan, np.nan

    # geometry for the largest eligible components only
    elig = np.nonzero(sizes >= LN_AXIS_MIN_VOXELS)[0]
    if len(elig) > max_geom_components:
        elig = elig[np.argsort(sizes[elig])[::-1][:max_geom_components]]
    long_axes, short_axes, diam3ds = [], [], []
    for k in np.sort(elig):
        coords_zyx = np.argwhere(ln_cc == (k + 1))
        la, sa = long_short_axes_mm_from_coords(coords_zyx, spacing_xyz)
        long_axes.append(la)
        short_axes.append(sa)
        coords_xyz_mm = np.column_stack([
            coords_zyx[:, 2] * spacing_xyz[0],
            coords_zyx[:, 1] * spacing_xyz[1],
            coords_zyx[:, 0] * spacing_xyz[2],
        ]).astype(np.float32)
        diam3ds.append(max_3d_diameter_mm(coords_xyz_mm, max_points=3000))

    valid_short = [v for v in short_axes if np.isfinite(v)]
    valid_long = [v for v in long_axes if np.isfinite(v)]
    valid_d3 = [v for v in diam3ds if np.isfinite(v)]

    return {
        "PatientID": patient_id,
        "tumor_laterality": tumor_lat,
        "ln_count": int(n_ln),
        "ln_total_volume_mm3": float(sizes.sum() * voxel_vol),
        "ln_max_volume_mm3": float(sizes.max() * voxel_vol),
        "ln_max_short_axis_mm": float(np.max(valid_short)) if valid_short else np.nan,
        "ln_max_long_axis_mm": float(np.max(valid_long)) if valid_long else np.nan,
        "ln_max_diameter_3d_mm": float(np.max(valid_d3)) if valid_d3 else np.nan,
        "ln_any_left": any_left,
        "ln_any_right": any_right,
        "ln_any_bilateral": int(any_left and any_right),
        "ln_any_ipsilateral": any_ipsi,
        "ln_any_contralateral": any_contra,
        "ln_any_below_C6": np.nan,
    }


# ============================================================================
# MAIN INTERFACE: COMPUTE ALL FEATURES FROM BATCH
# ============================================================================

def compute_batch_features(
    masks: Union[np.ndarray, List[np.ndarray]],
    spacings: Union[Tuple[float, float, float], List[Tuple[float, float, float]]],
    sizes_x: Union[int, List[int]],
    patient_ids: Optional[List[str]] = None,
) -> pd.DataFrame:
    """
    Compute primary tumor and lymph node features for a batch of masks.
    
    Args:
        masks: Single fused mask array or list of fused mask arrays (z, y, x)
               Labels: tumor=1, LN=2, oropharynx=10, hypopharynx=11, nasopharynx=12, C6=13
        spacings: Single spacing tuple (x, y, z) or list of spacings
        sizes_x: Single x-dimension size or list of sizes
        patient_ids: Optional list of patient IDs (defaults to idx_0, idx_1, ...)
    
    Returns:
        DataFrame with combined primary tumor and lymph node features
    """
    # Handle single mask case
    masks_list: List[np.ndarray]
    if isinstance(masks, np.ndarray):
        if masks.ndim == 3:
            masks_list = [masks]
        else:
            raise ValueError(f"Expected 3D mask array, got {masks.ndim}D")
    else:
        masks_list = masks
    spacings_list: List[Tuple[float, float, float]]
    if isinstance(spacings, tuple) and len(spacings) == 3:
        spacings_list = [spacings] * len(masks_list)  # type: ignore
    else:
        spacings_list = spacings  # type: ignore
    
    sizes_list: List[int]
    if isinstance(sizes_x, int):
        sizes_list = [sizes_x] * len(masks_list)
    else:
        sizes_list = sizes_x
    
    pids_list: List[str]
    if patient_ids is None:
        pids_list = [f"idx_{i}" for i in range(len(masks_list))]
    else:
        pids_list = patient_ids
    
    rows = []
    for i, (mask, spacing, size_x, pid) in enumerate(zip(masks_list, spacings_list, sizes_list, pids_list)):
        # Compute features
        tumor_feats = compute_primary_tumor_features(mask, spacing, size_x, pid)
        ln_feats = compute_lymph_node_features(mask, spacing, size_x, pid)
        
        # Merge features (avoid duplicate PatientID and tumor_laterality)
        combined = {**tumor_feats}
        for k, v in ln_feats.items():
            if k not in combined:
                combined[k] = v
        
        rows.append(combined)
    
    return pd.DataFrame(rows)


def compute_features_from_file(
    mask_path: str,
    patient_id: Optional[str] = None,
    ts_head_dir: Optional[str] = None,
    ts_total_dir: Optional[str] = None,
) -> pd.DataFrame:
    """
    Compute features from a mask file (with optional TotalSegmentator fusion).
    
    Args:
        mask_path: Path to segmentation mask file
        patient_id: Patient ID (extracted from filename if not provided)
        ts_head_dir: Optional path to TotalSegmentator head results
        ts_total_dir: Optional path to TotalSegmentator total results
    
    Returns:
        DataFrame with features for this patient
    """
    # Extract patient ID from filename if not provided
    pid: str
    if patient_id is None:
        fn = os.path.basename(mask_path)
        m = re.match(r"(.+?)(?:_fused)?\.nii(\.gz)?$", fn)
        pid = m.group(1) if m else os.path.splitext(os.path.splitext(fn)[0])[0]
    else:
        pid = patient_id
    
    # Fuse masks
    fused_arr, ref_img = fuse_masks_from_files(mask_path, ts_head_dir, ts_total_dir)
    
    # Get image properties
    spacing = ref_img.GetSpacing()  # (x, y, z)
    size_x = ref_img.GetSize()[0]
    
    return compute_batch_features(
        masks=[fused_arr],
        spacings=[spacing],
        sizes_x=[size_x],
        patient_ids=[pid],
    )


# ============================================================================
# CONVENIENCE FUNCTION FOR INTEGRATION WITH TRAINING PIPELINE
# ============================================================================

def extract_features_from_prediction(
    pred_mask: np.ndarray,
    spacing_xyz: Tuple[float, float, float],
    patient_id: str = "pred",
    organ_masks: Optional[Dict[str, np.ndarray]] = None,
) -> pd.DataFrame:
    """
    Extract features from a model prediction mask.
    
    This is the main entry point for integrating with the training pipeline.
    Call this from your batch processing code after getting segmentation predictions.
    
    Args:
        pred_mask: Prediction mask array (z, y, x) with tumor=1, LN=2
        spacing_xyz: Voxel spacing (x, y, z) in mm
        patient_id: Patient identifier
        organ_masks: Optional dict of organ masks for distance features
                     Keys: "oropharynx", "hypopharynx", "nasopharynx", "vertebrae_C6"
    
    Returns:
        DataFrame with one row containing all features
    
    Example:
        >>> # In your batch processing loop:
        >>> pred = model(batch)  # Get prediction
        >>> pred_np = pred.cpu().numpy()
        >>> tumor_mask = (pred_np == 1)
        >>> ln_mask = (pred_np == 2)
        >>> 
        >>> # Fuse into single label array
        >>> from mask_properties import extract_features_from_prediction
        >>> features_df = extract_features_from_prediction(
        ...     pred_mask=pred_np,
        ...     spacing_xyz=(1.0, 1.0, 2.0),
        ...     patient_id="CHUM-001",
        ... )
    """
    # Get size_x from mask shape (mask is z, y, x)
    size_x = pred_mask.shape[2]
    
    # If pred_mask is already labeled (tumor=1, ln=2), use directly
    # Otherwise, fuse from separate masks if organ_masks provided
    if organ_masks:
        tumor_mask = (pred_mask == TUMOR_LABEL)
        ln_mask = (pred_mask == LN_LABEL)
        fused = fuse_masks_from_arrays(tumor_mask, ln_mask, organ_masks)
    else:
        fused = pred_mask
    
    return compute_batch_features(
        masks=[fused],
        spacings=[spacing_xyz],
        sizes_x=[size_x],
        patient_ids=[patient_id],
    )
