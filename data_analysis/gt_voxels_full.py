#!/usr/bin/env python3
"""
Ground-truth voxel counts needed to undo the crop bias of our Dice (no GPU, no re-inference).

The model sees a centre crop (160x160x224) of the 200x200x310 (1 mm) nnU-Net-raw volumes, so GT voxels outside
the crop are not counted as misses in predictions.csv. The model predicts nothing outside the crop, hence the
exact full-volume aggregated Dice on the 1 mm grid is

    DSCagg = 2 * sum(intersection) / ( sum(pred) + sum(GT in the FULL 1 mm volume) )

Writes tables/gt_voxels_full.csv with, per patient:
  GTVp_gt_voxels_full, GTVn_gt_voxels_full    GT voxels in the full 1 mm mask (mask_path of paths_2026_all_regenerated)
  GTVp_official_mm3, GTVn_official_mm3        GT volume on the ORIGINAL grid used by the official evaluation
                                              (val/test archives only), to quantify the remaining 1 mm-vs-original
                                              grid difference.
"""
from __future__ import annotations

from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd
import SimpleITK as sitk

HERE = Path(__file__).resolve().parent
PATHS = HERE.parent / "data" / "paths_2026_all_regenerated.csv"
ARCHIVES = [Path("/nfs-stor/shahad.hardan/testing_data_GC_archive_2026/ground_truth"),
            Path("/nfs-stor/shahad.hardan/validation_data_GC_archive/ground_truth")]


def count(args):
    pid, mask_path = args
    out = {"PatientID": pid}
    m = sitk.ReadImage(mask_path)
    a = sitk.GetArrayFromImage(m)
    out["GTVp_gt_voxels_full"], out["GTVn_gt_voxels_full"] = int((a == 1).sum()), int((a == 2).sum())
    out["mm3_per_voxel"] = float(np.prod(m.GetSpacing()))
    for root in ARCHIVES:
        f = root / pid / "images" / "head-neck-tumor-segmentation" / "output.mha"
        if f.is_file():
            im = sitk.ReadImage(str(f))
            b = sitk.GetArrayFromImage(im)
            v = float(np.prod(im.GetSpacing()))
            out["GTVp_official_mm3"], out["GTVn_official_mm3"] = float((b == 1).sum() * v), float((b == 2).sum() * v)
            break
    return out


def main():
    p = pd.read_csv(PATHS).drop_duplicates("PatientID")
    with ProcessPoolExecutor(16) as ex:
        rows = list(ex.map(count, zip(p.PatientID.astype(str), p.mask_path), chunksize=8))
    d = pd.DataFrame(rows)
    (HERE / "tables").mkdir(exist_ok=True)
    d.to_csv(HERE / "tables" / "gt_voxels_full.csv", index=False)
    print(f"wrote {HERE / 'tables' / 'gt_voxels_full.csv'} ({len(d)} patients)")
    o = d.dropna(subset=["GTVp_official_mm3"])
    for s in ("GTVp", "GTVn"):
        a, b = o[f"{s}_gt_voxels_full"] * o.mm3_per_voxel, o[f"{s}_official_mm3"]
        rel = (a.sum() - b.sum()) / b.sum()
        print(f"{s}: total GT volume 1 mm grid vs official grid ({len(o)} val/test patients): {100 * rel:+.2f} % "
              f"| per-patient median |diff| {100 * np.nanmedian(np.abs(a - b) / b.replace(0, np.nan)):.2f} %")


if __name__ == "__main__":
    main()
