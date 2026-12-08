#!/usr/bin/env python3
"""
Check that the T-stage in an EHR table is consistent with the ground-truth masks under the regeneration rule.

For a table whose T-stage has been regenerated, re-applying the rule must change nothing
("would_change" == 0). Used to verify the already-regenerated validation / testing tables and the new
training table.

Examples
--------
# validation
python check_tstage_consistency.py --name validation \
    --ehr_csv /nfs-stor/shahad.hardan/validation_data_GC_archive/ground_truth/ehr_labels.csv \
    --mask_template "/nfs-stor/shahad.hardan/validation_data_GC_archive/ground_truth/{pid}/images/head-neck-tumor-segmentation/output.mha"

# training (regenerated)
python check_tstage_consistency.py --name training_regenerated \
    --ehr_csv /home/shahad.hardan/HECKTOR_2026_MIDL/data/tstage_regeneration/HECKTOR_2026_training_data_reg.csv \
    --mask_template "/nfs-stor/shahad.hardan/HECKTOR_2026_Training_Data/{pid}/{pid}.nii.gz"
"""

from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd

from tstage_rules import ID_COL, T_COL, extract_tstage_table, resolve_t_stage


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--ehr_csv", required=True)
    ap.add_argument("--mask_template", required=True, help="Path with {pid}")
    ap.add_argument("--name", default="dataset")
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--out_dir", type=Path, default=None, help="If set, write <name>_consistency.csv / .txt here")
    args = ap.parse_args()

    ehr = pd.read_csv(args.ehr_csv)
    ehr[ID_COL] = ehr[ID_COL].astype(str).str.strip()
    pid_to_mask = {pid: args.mask_template.format(pid=pid) for pid in ehr[ID_COL]}
    feat = extract_tstage_table(pid_to_mask, dict(zip(ehr[ID_COL], ehr[T_COL])), workers=args.workers,
                                desc=f"{args.name}: primary tumor + T-stage")

    fb = feat.set_index(ID_COL)
    new_t = {pid: resolve_t_stage(t, fb.loc[pid]) for pid, t in zip(ehr[ID_COL], ehr[T_COL])}
    feat["t_stage_if_regenerated"] = feat[ID_COL].map(new_t)
    feat["would_change"] = feat["t_stage_ehr"].astype(str) != feat["t_stage_if_regenerated"].astype(str)
    mismatch = feat["t_stage_match_flag"] == "needs_revision"
    kept = mismatch & ~feat["would_change"]

    lines = [
        f"T-stage consistency vs masks: {args.name}",
        f"  EHR: {args.ehr_csv}",
        f"  patients: {len(feat)} | masks missing: {int(feat['tumor_volume_mm3'].isna().sum())}",
        f"  correct_match: {int((feat['t_stage_match_flag'] == 'correct_match').sum())}",
        f"  needs_revision (size disagrees with EHR): {int(mismatch.sum())}",
        f"    -> would be changed by the rule : {int(feat['would_change'].sum())}   (0 expected for a regenerated table)",
        f"    -> kept by the rule (suggestion 'T3 or T4', size cannot separate): {int(kept.sum())}",
        f"  no flag (T-stage or mask missing): {int(feat['t_stage_match_flag'].isna().sum())}",
    ]
    if feat["would_change"].any():
        lines.append("  Cases the rule would still change:")
        for _, r in feat[feat["would_change"]].iterrows():
            lines.append(f"    {r[ID_COL]}: {r['t_stage_ehr']} -> {r['t_stage_if_regenerated']} "
                         f"(d3={r['tumor_max_diameter_3d_mm']:.1f} mm, suggest {r['t_stage_suggest']})")
    txt = "\n".join(lines)
    print(txt)

    if args.out_dir:
        args.out_dir.mkdir(parents=True, exist_ok=True)
        feat.to_csv(args.out_dir / f"{args.name}_consistency.csv", index=False)
        (args.out_dir / f"{args.name}_consistency.txt").write_text(txt + "\n")


if __name__ == "__main__":
    main()
