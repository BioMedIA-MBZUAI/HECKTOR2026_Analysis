#!/usr/bin/env python3
"""
Preprocess HECKTOR 2026 (defaced, raw) CT/PET/labels into nnUNet raw format.

Pipeline follows resample_hecktor_for_nnunet.py / resample_hecktor_preprocessing_report.md:
  1) CT–PET physical FOV intersection
  2) Resample CT & PET to 1 mm isotropic (B-spline)
  3) Resample label to the same geometry (nearest-neighbor)
  4) Crop fixed H&N ROI 200×200×310 from PET-derived center
  5) Crop label with the same ROI
  6) Write nnUNet files: {pid}_0000.nii.gz (CT), {pid}_0001.nii.gz (PET), {pid}.nii.gz (label)
     into imagesTr/labelsTr (train) or imagesTs/labelsTs (val+test)

Sources
-------
- Training (NIfTI):  HECKTOR_2026_Training_Data/{pid}/{pid}__CT.nii.gz, __PT.nii.gz, {pid}.nii.gz
- Validation (MHA):  validation_data_GC_archive upload_to_archive + ground_truth (via manifest)
- Testing (MHA):     testing_data_GC_archive_2026 upload_to_archive;
                     non-CHUB GT from ground_truth, CHUB GT from ground_truth_testing_updated

Output layout (same as Dataset700):
  - train        → imagesTr / labelsTr
  - val + test   → imagesTs / labelsTs
"""

from __future__ import annotations

import argparse
import json
import traceback
import warnings
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

import numpy as np
import SimpleITK as sitk
from skimage.measure import label as cc_label


# ---------------------------------------------------------------------------
# Defaults
# ---------------------------------------------------------------------------
DEFAULT_TRAIN_DIR = Path("/nfs-stor/shahad.hardan/HECKTOR_2026_Training_Data")
DEFAULT_VAL_DIR = Path(
    "/nfs-stor/shahad.hardan/HECKTOR2026_data/validation_data_GC_archive"
)
DEFAULT_TEST_DIR = Path("/nfs-stor/shahad.hardan/testing_data_GC_archive_2026")
DEFAULT_CHUB_GT_DIR = Path("/nfs-stor/shahad.hardan/ground_truth_testing_updated")
DEFAULT_OUT_DIR = Path(
    "/nfs-stor/shahad.hardan/nnUNet_raw/Dataset710_HECKTOR2026_Tumor"
)

SPACING = (1.0, 1.0, 1.0)
CROP_BOX_SIZE = (200, 200, 310)
Z_TOP_FRACTION = 0.75
Z_SCORE_THRESHOLD = 1.0


# ---------------------------------------------------------------------------
# Geometry helpers (same pipeline as resample_hecktor_for_nnunet.py, with
# direction-aware physical bounds so flipped PET axes e.g. CHUB work).
# ---------------------------------------------------------------------------
def image_physical_bounds(img: sitk.Image) -> tuple[np.ndarray, np.ndarray]:
    """Axis-aligned physical min/max from all 8 corners (handles non-identity direction)."""
    size = img.GetSize()
    corners = [
        img.TransformContinuousIndexToPhysicalPoint((float(i), float(j), float(k)))
        for i in (0, size[0])
        for j in (0, size[1])
        for k in (0, size[2])
    ]
    corners = np.asarray(corners, dtype=np.float64)
    return corners.min(axis=0), corners.max(axis=0)


def get_bounding_boxes(ct_sitk: sitk.Image, pet_sitk: sitk.Image) -> np.ndarray:
    """Physical-space intersection of CT and PET FOVs."""
    ct_min, ct_max = image_physical_bounds(ct_sitk)
    pet_min, pet_max = image_physical_bounds(pet_sitk)
    bb_min = np.maximum(ct_min, pet_min)
    bb_max = np.minimum(ct_max, pet_max)
    if np.any(bb_max <= bb_min):
        raise ValueError(
            f"CT/PET FOVs do not overlap: bb_min={bb_min}, bb_max={bb_max}"
        )
    return np.concatenate([bb_min, bb_max], axis=0)


def resample_images(
    ct_path: Path | str, pet_path: Path | str, spacing=SPACING
):
    """Resample CT & PET to intersection FOV at isotropic spacing (B-spline)."""
    resampler = sitk.ResampleImageFilter()
    resampler.SetOutputDirection([1, 0, 0, 0, 1, 0, 0, 0, 1])
    resampler.SetOutputSpacing(list(spacing))

    ct = sitk.ReadImage(str(ct_path))
    pt = sitk.ReadImage(str(pet_path))
    bb = get_bounding_boxes(ct, pt)

    size = np.round((bb[3:] - bb[:3]) / np.array(spacing)).astype(int)
    if np.any(size <= 0):
        raise ValueError(f"Invalid resample size {size} from bb={bb}")
    resampler.SetOutputOrigin(bb[:3].tolist())
    resampler.SetSize([int(k) for k in size])
    resampler.SetInterpolator(sitk.sitkBSpline)

    ct_res = resampler.Execute(ct)
    pt_res = resampler.Execute(pt)
    return ct_res, pt_res, bb


def resample_label_like_ct_and_pet(
    label_path: Path | str, bb: np.ndarray, spacing=SPACING
) -> sitk.Image:
    """Resample label to the same intersection FOV/spacing (nearest-neighbor)."""
    lab = sitk.ReadImage(str(label_path))

    resampler = sitk.ResampleImageFilter()
    resampler.SetOutputDirection([1, 0, 0, 0, 1, 0, 0, 0, 1])
    resampler.SetOutputSpacing(list(spacing))
    resampler.SetOutputOrigin(bb[:3].tolist())

    size = np.round((bb[3:] - bb[:3]) / np.array(spacing)).astype(int)
    resampler.SetSize([int(k) for k in size])
    resampler.SetInterpolator(sitk.sitkNearestNeighbor)
    return resampler.Execute(lab)


def get_roi_center(
    pet_xyz: np.ndarray,
    z_top_fraction: float = Z_TOP_FRACTION,
    z_score_threshold: float = Z_SCORE_THRESHOLD,
) -> np.ndarray:
    """
    Center of the largest high-intensity PET region in the upper part of the scan.
    pet_xyz: array in (x, y, z) order.
    """
    image_shape_voxels = np.array(pet_xyz.shape)
    crop_z_start = int(z_top_fraction * image_shape_voxels[2])
    top_of_scan = pet_xyz[..., crop_z_start:]

    mask = ((top_of_scan - top_of_scan.mean()) / (top_of_scan.std() + 1e-8)) > (
        z_score_threshold
    )

    if not mask.any():
        warnings.warn(
            "No high-intensity region found. Using geometric center of the upper scan region."
        )
        center_in_top = (np.array(top_of_scan.shape) / 2).astype(int)
    else:
        labeled_mask, num_features = cc_label(mask, return_num=True, connectivity=3)
        if num_features > 0:
            component_sizes = np.bincount(labeled_mask.ravel())[1:]
            largest_component_label = int(np.argmax(component_sizes) + 1)
            largest_component_mask = labeled_mask == largest_component_label
            comp_idx = np.argwhere(largest_component_mask)
        else:
            comp_idx = np.argwhere(mask)
        center_in_top = np.mean(comp_idx, axis=0)

    center_full_image = center_in_top + np.array([0, 0, crop_z_start])
    return center_full_image.astype(int)


def crop_neck_region_sitk(
    ct_sitk: sitk.Image,
    pet_sitk: sitk.Image,
    crop_box_size=CROP_BOX_SIZE,
    z_top_fraction: float = Z_TOP_FRACTION,
    z_score_threshold: float = Z_SCORE_THRESHOLD,
):
    pet_np_zyx = sitk.GetArrayFromImage(pet_sitk)  # [z, y, x]
    pet_np_xyz = np.transpose(pet_np_zyx, (2, 1, 0))  # [x, y, z]

    crop_box_size = np.asarray(crop_box_size, dtype=int)
    center = get_roi_center(
        pet_np_xyz,
        z_top_fraction=z_top_fraction,
        z_score_threshold=z_score_threshold,
    )

    img_shape = np.asarray(pet_np_xyz.shape)
    box_start = np.clip(center - crop_box_size // 2, 0, img_shape)
    box_end = np.clip(box_start + crop_box_size, 0, img_shape)
    box_start = np.maximum(box_end - crop_box_size, 0)

    index = [int(i) for i in box_start]
    size = [int(e - s) for s, e in zip(box_start, box_end)]

    ct_crop = sitk.RegionOfInterest(ct_sitk, size=size, index=index)
    pet_crop = sitk.RegionOfInterest(pet_sitk, size=size, index=index)
    return ct_crop, pet_crop, box_start, box_end


def crop_label_like_ct_pet(
    label_resampled: sitk.Image, box_start, box_end
) -> sitk.Image:
    index = [int(i) for i in box_start]
    size = [int(e - s) for s, e in zip(box_start, box_end)]
    return sitk.RegionOfInterest(label_resampled, size=size, index=index)


# ---------------------------------------------------------------------------
# Case discovery
# ---------------------------------------------------------------------------
def discover_training_cases(train_dir: Path) -> list[dict]:
    cases = []
    for case_dir in sorted(train_dir.iterdir()):
        if not case_dir.is_dir():
            continue
        pid = case_dir.name
        ct = case_dir / f"{pid}__CT.nii.gz"
        pet = case_dir / f"{pid}__PT.nii.gz"
        lab = case_dir / f"{pid}.nii.gz"
        if not (ct.exists() and pet.exists() and lab.exists()):
            print(f"[WARN] training {pid}: missing CT/PT/label — skip")
            continue
        cases.append(
            {
                "pid": pid,
                "split": "train",
                "ct": str(ct),
                "pet": str(pet),
                "label": str(lab),
            }
        )
    return cases


def _resolve_upload_ct_pet(archive_root: Path, entry: dict) -> tuple[Path, Path]:
    """Locate CT/PET mha from manifest entry (upload_to_archive tree)."""
    upload_dir = archive_root / entry["upload_dir"]
    ct_name = entry["ct_image_name"]
    pet_name = entry["pet_image_name"]

    candidates_ct = [
        upload_dir / "images" / "ct" / ct_name,
        upload_dir / ct_name,
    ]
    candidates_pet = [
        upload_dir / "images" / "pet" / pet_name,
        upload_dir / pet_name,
    ]

    ct_path = next((p for p in candidates_ct if p.exists()), None)
    pet_path = next((p for p in candidates_pet if p.exists()), None)
    if ct_path is None or pet_path is None:
        raise FileNotFoundError(
            f"CT/PET not found for {entry['patient_id']} under {upload_dir}"
        )
    return ct_path, pet_path


def _resolve_gt_label(gt_root: Path, pid: str) -> Path:
    """Locate segmentation mha under a ground_truth patient folder."""
    candidates = [
        gt_root
        / pid
        / "images"
        / "head-neck-tumor-segmentation"
        / "output.mha",
        gt_root / pid / f"{pid}.mha",
        gt_root / pid / f"{pid}.nii.gz",
        gt_root / f"{pid}.mha",
        gt_root / f"{pid}.nii.gz",
    ]
    for p in candidates:
        if p.exists():
            return p
    raise FileNotFoundError(f"GT label not found for {pid} under {gt_root}")


def discover_validation_cases(val_dir: Path) -> list[dict]:
    manifest = json.loads((val_dir / "manifest.json").read_text())
    cases = []
    for entry in manifest["cases"]:
        pid = entry["patient_id"]
        try:
            ct, pet = _resolve_upload_ct_pet(val_dir, entry)
            lab = _resolve_gt_label(val_dir / "ground_truth", pid)
        except FileNotFoundError as e:
            print(f"[WARN] validation {pid}: {e} — skip")
            continue
        cases.append(
            {
                "pid": pid,
                "split": "val",
                "ct": str(ct),
                "pet": str(pet),
                "label": str(lab),
            }
        )
    return cases


def discover_testing_cases(test_dir: Path, chub_gt_dir: Path) -> list[dict]:
    """
    Testing CT/PET from upload_to_archive.
    Labels: non-CHUB from ground_truth; CHUB from ground_truth_testing_updated.
    """
    manifest = json.loads((test_dir / "manifest.json").read_text())
    cases = []
    for entry in manifest["cases"]:
        pid = entry["patient_id"]
        try:
            ct, pet = _resolve_upload_ct_pet(test_dir, entry)
            if pid.startswith("CHUB"):
                lab = _resolve_gt_label(chub_gt_dir, pid)
            else:
                lab = _resolve_gt_label(test_dir / "ground_truth", pid)
        except FileNotFoundError as e:
            print(f"[WARN] testing {pid}: {e} — skip")
            continue
        cases.append(
            {
                "pid": pid,
                "split": "test",
                "ct": str(ct),
                "pet": str(pet),
                "label": str(lab),
            }
        )
    return cases


# ---------------------------------------------------------------------------
# Per-case processing
# ---------------------------------------------------------------------------
def process_one_case(
    case: dict,
    images_tr: str,
    labels_tr: str,
    images_ts: str,
    labels_ts: str,
    overwrite: bool,
):
    """Worker-safe: paths as strings, returns (pid, status, message).

    train → imagesTr/labelsTr; val and test → imagesTs/labelsTs.
    """
    pid = case["pid"]
    if case["split"] == "train":
        images_dir = Path(images_tr)
        labels_dir = Path(labels_tr)
    else:
        images_dir = Path(images_ts)
        labels_dir = Path(labels_ts)

    ct_dst = images_dir / f"{pid}_0000.nii.gz"
    pet_dst = images_dir / f"{pid}_0001.nii.gz"
    lab_dst = labels_dir / f"{pid}.nii.gz"

    if (
        not overwrite
        and ct_dst.exists()
        and pet_dst.exists()
        and lab_dst.exists()
    ):
        return pid, "skip", "already exists"

    try:
        ct_res, pet_res, bb = resample_images(case["ct"], case["pet"])
        lab_res = resample_label_like_ct_and_pet(case["label"], bb)

        ct_crop, pet_crop, box_start, box_end = crop_neck_region_sitk(
            ct_res,
            pet_res,
            crop_box_size=CROP_BOX_SIZE,
            z_top_fraction=Z_TOP_FRACTION,
            z_score_threshold=Z_SCORE_THRESHOLD,
        )
        lab_crop = crop_label_like_ct_pet(lab_res, box_start, box_end)

        sitk.WriteImage(ct_crop, str(ct_dst), useCompression=True)
        sitk.WriteImage(pet_crop, str(pet_dst), useCompression=True)
        sitk.WriteImage(lab_crop, str(lab_dst), useCompression=True)
        return pid, "ok", case["split"]
    except Exception as e:
        return pid, "error", f"{e}\n{traceback.format_exc()}"


def write_dataset_json(out_dir: Path, num_training: int):
    dataset_json = {
        "channel_names": {"0": "CT", "1": "PET"},
        "labels": {
            "background": 0,
            "GTVp": 1,
            "GTVn": 2,
        },
        "numTraining": num_training,
        "file_ending": ".nii.gz",
    }
    out_path = out_dir / "dataset.json"
    out_path.write_text(json.dumps(dataset_json, indent=4) + "\n")
    return out_path


def write_splits_json(out_dir: Path, cases: list[dict]):
    splits = {"train": [], "val": [], "test": []}
    for c in cases:
        splits[c["split"]].append(c["pid"])
    out_path = out_dir / "case_splits.json"
    out_path.write_text(json.dumps(splits, indent=2) + "\n")
    return out_path


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------
def parse_args():
    p = argparse.ArgumentParser(
        description="Preprocess HECKTOR 2026 data for nnUNet (Dataset710)."
    )
    p.add_argument("--train-dir", type=Path, default=DEFAULT_TRAIN_DIR)
    p.add_argument("--val-dir", type=Path, default=DEFAULT_VAL_DIR)
    p.add_argument("--test-dir", type=Path, default=DEFAULT_TEST_DIR)
    p.add_argument("--chub-gt-dir", type=Path, default=DEFAULT_CHUB_GT_DIR)
    p.add_argument("--out-dir", type=Path, default=DEFAULT_OUT_DIR)
    p.add_argument(
        "--splits",
        nargs="+",
        default=["train", "val", "test"],
        choices=["train", "val", "test"],
        help="Which splits to process (default: all).",
    )
    p.add_argument("--num-workers", type=int, default=8)
    p.add_argument(
        "--overwrite",
        action="store_true",
        help="Reprocess even if output files already exist.",
    )
    p.add_argument(
        "--max-cases",
        type=int,
        default=None,
        help="Optional cap for smoke-testing.",
    )
    p.add_argument(
        "--prefix",
        nargs="+",
        default=None,
        help="Only process patient IDs starting with these prefixes (e.g. CHUB).",
    )
    return p.parse_args()


def main():
    args = parse_args()
    out_dir = args.out_dir
    images_tr = out_dir / "imagesTr"
    labels_tr = out_dir / "labelsTr"
    images_ts = out_dir / "imagesTs"
    labels_ts = out_dir / "labelsTs"
    for d in (images_tr, labels_tr, images_ts, labels_ts):
        d.mkdir(parents=True, exist_ok=True)

    cases: list[dict] = []
    if "train" in args.splits:
        train_cases = discover_training_cases(args.train_dir)
        print(f"Discovered {len(train_cases)} training cases → imagesTr")
        cases.extend(train_cases)
    if "val" in args.splits:
        val_cases = discover_validation_cases(args.val_dir)
        print(f"Discovered {len(val_cases)} validation cases → imagesTs")
        cases.extend(val_cases)
    if "test" in args.splits:
        test_cases = discover_testing_cases(args.test_dir, args.chub_gt_dir)
        print(f"Discovered {len(test_cases)} testing cases → imagesTs")
        cases.extend(test_cases)

    # Deduplicate by pid (prefer first occurrence: train > val > test order above)
    seen = set()
    unique_cases = []
    for c in cases:
        if c["pid"] in seen:
            print(f"[WARN] duplicate pid {c['pid']} ({c['split']}) — keep first")
            continue
        seen.add(c["pid"])
        unique_cases.append(c)
    cases = unique_cases

    if args.prefix:
        prefixes = tuple(args.prefix)
        before = len(cases)
        cases = [c for c in cases if c["pid"].startswith(prefixes)]
        print(f"Filtered to prefix {list(prefixes)}: {before} → {len(cases)}")

    if args.max_cases is not None:
        cases = cases[: args.max_cases]
        print(f"Capped to max-cases={args.max_cases}")

    write_splits_json(out_dir, cases)
    print(f"Total cases to process: {len(cases)}")
    print(f"Output: {out_dir}")

    n_ok = n_skip = n_err = 0
    errors = []
    worker_args = (
        str(images_tr),
        str(labels_tr),
        str(images_ts),
        str(labels_ts),
        args.overwrite,
    )

    if args.num_workers <= 1:
        for i, case in enumerate(cases, 1):
            pid, status, msg = process_one_case(case, *worker_args)
            if status == "ok":
                n_ok += 1
                print(f"[{i}/{len(cases)}] OK {pid} ({msg})")
            elif status == "skip":
                n_skip += 1
                print(f"[{i}/{len(cases)}] SKIP {pid}")
            else:
                n_err += 1
                errors.append((pid, msg))
                print(f"[{i}/{len(cases)}] ERROR {pid}: {msg.splitlines()[0]}")
    else:
        with ProcessPoolExecutor(max_workers=args.num_workers) as ex:
            futures = {
                ex.submit(process_one_case, case, *worker_args): case
                for case in cases
            }
            for i, fut in enumerate(as_completed(futures), 1):
                pid, status, msg = fut.result()
                if status == "ok":
                    n_ok += 1
                    print(f"[{i}/{len(cases)}] OK {pid} ({msg})")
                elif status == "skip":
                    n_skip += 1
                    print(f"[{i}/{len(cases)}] SKIP {pid}")
                else:
                    n_err += 1
                    errors.append((pid, msg))
                    print(f"[{i}/{len(cases)}] ERROR {pid}: {msg.splitlines()[0]}")

    # Count completed files for dataset.json (nnUNet numTraining = imagesTr only)
    train_ids = {p.name.split("_")[0] for p in images_tr.glob("*_0000.nii.gz")}
    test_ids = {p.name.split("_")[0] for p in images_ts.glob("*_0000.nii.gz")}
    json_path = write_dataset_json(out_dir, num_training=len(train_ids))

    print("\n=== Summary ===")
    print(f"ok={n_ok}  skip={n_skip}  error={n_err}")
    print(f"imagesTr cases (train): {len(train_ids)}")
    print(f"imagesTs cases (val+test): {len(test_ids)}")
    print(f"Wrote {json_path}")
    if errors:
        err_log = out_dir / "preprocess_errors.txt"
        with err_log.open("w") as f:
            for pid, msg in errors:
                f.write(f"==== {pid} ====\n{msg}\n\n")
        print(f"Errors logged to {err_log}")


if __name__ == "__main__":
    main()
