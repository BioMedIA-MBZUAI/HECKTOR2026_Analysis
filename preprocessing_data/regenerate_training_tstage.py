#!/usr/bin/env python3
"""
Regenerate the T-stage of the HECKTOR 2026 TRAINING set from the ground-truth GTVp masks.

Same procedure that was applied to validation and testing:
  1. primary_tumor_tstage.compute_row_for_mask  -> GTVp max 3D diameter (mm) -> t_stage_suggest
  2. tstage_rules.resolve_t_stage               -> keep EHR T-stage unless the mask disagrees AND is
                                                   size-definitive (T0/T1/T2); "T3 or T4" never overrides
Masks are the ORIGINAL ones (HECKTOR_2026_Training_Data/<pid>/<pid>.nii.gz, native spacing), not the
resampled / cropped nnUNet copies, so diameters are not affected by the 200x200x310 crop.

The original training EHR is never modified. Outputs (in --out_dir):
  HECKTOR_2026_training_data_reg.csv        training EHR, same columns, T-stage regenerated
  primary_tumor_training_tstage.csv         per-patient tumor size + suggestion (same schema as val/test)
  training_tstage_changes.csv               only the patients whose T-stage changed
  training_tstage_transitions_summary.txt   class counts, transition matrix, per-center changes

Diagnostic (--check_exact_diameter, on by default): the existing diameter is the max pairwise distance of
<= 5000 randomly sampled voxels, which slightly underestimates the true diameter. For patients whose
sampled diameter is within +-10% of the 20 / 40 mm cut-offs, the exact diameter (convex hull) is computed and
the number of patients whose size category would differ is reported. Labels still use the sampled value so
training stays consistent with validation / testing.
"""

from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd
import SimpleITK as sitk
from scipy.spatial import ConvexHull
from scipy.spatial.distance import pdist
from tqdm import tqdm

from primary_tumor_tstage import T1_MAX_MM, T2_MAX_MM, TUMOR_LABEL, suggest_t_stage
from tstage_rules import ID_COL, T_COL, extract_tstage_table, resolve_t_stage, transition_summary

TRAIN_DIR = Path("/nfs-stor/shahad.hardan/HECKTOR_2026_Training_Data")
TRAIN_EHR = TRAIN_DIR / "HECKTOR_2026_training_data.csv"
OUT_DIR = Path("/home/shahad.hardan/HECKTOR_2026_MIDL/data/tstage_regeneration")


def exact_max_diameter_mm(mask_path: str) -> float:
    """Exact max pairwise distance between GTVp voxel centres (physical mm), via the convex hull."""
    img = sitk.ReadImage(mask_path)
    idx = np.argwhere(sitk.GetArrayFromImage(img) == TUMOR_LABEL)  # (z, y, x)
    if len(idx) < 2:
        return float("nan")
    sp = img.GetSpacing()
    pts = np.column_stack([idx[:, 2] * sp[0], idx[:, 1] * sp[1], idx[:, 0] * sp[2]]).astype(np.float64)
    try:
        pts = pts[ConvexHull(pts).vertices]
    except Exception:  # degenerate (flat / collinear) -> fall back to all points (small in that case)
        pass
    return float(pdist(pts).max())


def _exact_worker(item):
    pid, path = item
    return pid, exact_max_diameter_mm(path)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--train_dir", type=Path, default=TRAIN_DIR)
    ap.add_argument("--train_ehr", type=Path, default=TRAIN_EHR)
    ap.add_argument("--out_dir", type=Path, default=OUT_DIR)
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--no_check_exact_diameter", action="store_true")
    args = ap.parse_args()
    args.out_dir.mkdir(parents=True, exist_ok=True)

    ehr = pd.read_csv(args.train_ehr)
    ehr[ID_COL] = ehr[ID_COL].astype(str).str.strip()
    t_by_id = dict(zip(ehr[ID_COL], ehr[T_COL]))
    pid_to_mask = {pid: args.train_dir / pid / f"{pid}.nii.gz" for pid in ehr[ID_COL]}

    # ---- 1) mask-derived tumor size + suggestion
    feat = extract_tstage_table(pid_to_mask, t_by_id, workers=args.workers, desc="Training: primary tumor + T-stage")
    feat.to_csv(args.out_dir / "primary_tumor_training_tstage.csv", index=False)
    n_missing = int(feat["tumor_volume_mm3"].isna().sum())
    if n_missing:
        print(f"[WARN] {n_missing} patients without a readable mask (T-stage left unchanged)")

    # ---- 2) revision rule
    feat_by_id = feat.set_index(ID_COL)
    regenerated = {}
    for pid, orig in zip(ehr[ID_COL], ehr[T_COL]):
        row = feat_by_id.loc[pid] if pid in feat_by_id.index else None
        regenerated[pid] = resolve_t_stage(orig, row)

    out = ehr.copy()
    out[T_COL] = out[ID_COL].map(regenerated)
    out.to_csv(args.out_dir / "HECKTOR_2026_training_data_reg.csv", index=False)

    # ---- 3) audit
    changed = pd.DataFrame({
        ID_COL: ehr[ID_COL], "T_original": ehr[T_COL], "T_regenerated": out[T_COL],
    })
    changed = changed[(changed["T_original"].astype(str) != changed["T_regenerated"].astype(str))]
    changed = changed.merge(
        feat[[ID_COL, "tumor_volume_mm3", "tumor_max_diameter_3d_mm", "t_stage_suggest"]], on=ID_COL, how="left"
    )
    changed.to_csv(args.out_dir / "training_tstage_changes.csv", index=False)

    summary = transition_summary(ehr, out, "HECKTOR 2026 TRAINING")

    # ---- 4) sensitivity of the labels to the sampled diameter
    if not args.no_check_exact_diameter:
        d3 = feat.set_index(ID_COL)["tumor_max_diameter_3d_mm"]
        near = [
            pid for pid, d in d3.items()
            if np.isfinite(d) and (abs(d - T1_MAX_MM) <= 0.1 * T1_MAX_MM or abs(d - T2_MAX_MM) <= 0.1 * T2_MAX_MM)
        ]
        items = [(pid, str(pid_to_mask[pid])) for pid in near]
        with ProcessPoolExecutor(max_workers=args.workers) as ex:
            exact = dict(tqdm(ex.map(_exact_worker, items, chunksize=2), total=len(items), desc="Exact diameter (near cut-offs)"))

        flips = []
        for pid, d_ex in exact.items():
            s_sampled = feat_by_id.loc[pid, "t_stage_suggest"]
            s_exact = suggest_t_stage(1, d_ex)
            if str(s_sampled) != str(s_exact):
                flips.append((pid, d3[pid], d_ex, s_sampled, s_exact))
        lines = ["", "-" * 70, "SENSITIVITY: sampled (<=5000 voxels) vs exact (convex hull) max diameter",
                 f"Patients within +-10% of the {T1_MAX_MM:.0f}/{T2_MAX_MM:.0f} mm cut-offs checked: {len(near)}",
                 f"Size category would change with the exact diameter: {len(flips)}"]
        for pid, ds_, de_, a, b in sorted(flips):
            lines.append(f"  {pid}: sampled {ds_:.1f} mm ({a}) vs exact {de_:.1f} mm ({b})")
        summary += "\n" + "\n".join(lines)

    (args.out_dir / "training_tstage_transitions_summary.txt").write_text(summary + "\n")
    print("\n" + summary)
    print(f"\nWrote outputs to {args.out_dir}")
    print(f"Revised T-stage for {len(changed)} / {len(ehr)} training patients")


if __name__ == "__main__":
    main()
