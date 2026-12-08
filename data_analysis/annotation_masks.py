#!/usr/bin/env python3
"""
Rasterise the two annotators' RTSTRUCTs for the inter-annotator cases in data/annotation_diff/ and
compute the T/N each delineation implies, using the *exact* regeneration code in data/regeneration_code/
(primary_tumor_tstage.compute_row_for_mask and ln_info_original._compute_ln_row) and the N rule
compute_n7_from_ln_features (copied verbatim from updating_editions.ipynb).

Output (data_analysis/annotation_diff/):
  <case>_ct.nii.gz, <case>_<annotator>_mask.nii.gz (1 = GTVp, 2 = GTVn), stages.csv,
  nodes.csv (connected components = what the HECKTOR rule counts), rois.csv (one row per drawn ROI)
N is reported twice: N_rule (connected components, as used for the HECKTOR regeneration) and N_rule_per_roi
(each drawn GTVn ROI counted as one node, i.e. how the annotator separated the nodes).
"""
from __future__ import annotations

import glob
import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pydicom
import SimpleITK as sitk
from scipy.ndimage import label as cc_label
from skimage.draw import polygon
from skimage.measure import regionprops

HERE = Path(__file__).resolve().parent
SRC = HERE.parent / "data" / "annotation_diff"
OUT = HERE / "annotation_diff"
sys.path.insert(0, str(HERE.parent / "data" / "regeneration_code"))
import ln_info_original as LN  # noqa: E402
import primary_tumor_tstage as PT  # noqa: E402


def compute_n7_from_ln_features(row):  # verbatim logic from updating_editions.ipynb
    ln_count = row.get("ln_count", np.nan)
    if pd.isna(ln_count):
        return np.nan
    ln_count = int(ln_count)
    if ln_count == 0:
        return "N0"
    max_dim = row.get("ln_max_long_axis_mm", np.nan)
    if pd.isna(max_dim) or max_dim <= 0:
        max_dim = row.get("ln_max_diameter_3d_mm", np.nan)
    if pd.isna(max_dim) or max_dim <= 0:
        return np.nan
    if max_dim > 60.0:
        return "N3"
    tumor_lat = row.get("tumor_laterality", np.nan)
    any_ipsi = row.get("ln_any_ipsilateral", np.nan)
    if str(tumor_lat).lower() in {"left", "right"}:
        try:
            any_ipsi = int(any_ipsi)
        except Exception:
            any_ipsi = 0
        if (ln_count == 1) and (any_ipsi == 1) and (max_dim <= 30.0):
            return "N1"
    return "N2"


def load_ct(case_dir: Path) -> sitk.Image:
    series = [d for d in case_dir.glob("Series*") if len(list(d.glob("*.dcm"))) > 1]
    if series:
        r = sitk.ImageSeriesReader()
        r.SetFileNames(r.GetGDCMSeriesFileNames(str(series[0])))
        return r.Execute()
    return sitk.ReadImage(str(next(case_dir.glob("*_0000.nii.gz"))))  # CT channel


def rasterise(rt_path: Path, ref: sitk.Image) -> tuple[np.ndarray, dict]:
    ds = pydicom.dcmread(str(rt_path))
    names = {r.ROINumber: r.ROIName for r in ds.StructureSetROISequence}
    nz, ny, nx = sitk.GetArrayViewFromImage(ref).shape
    lab = np.zeros((nz, ny, nx), np.uint8)
    roi_masks = {}
    for rc in ds.ROIContourSequence:
        name = names[rc.ReferencedROINumber]
        m = np.zeros_like(lab, bool)
        for c in getattr(rc, "ContourSequence", []):
            pts = np.asarray(c.ContourData, float).reshape(-1, 3)
            idx = np.array([ref.TransformPhysicalPointToContinuousIndex(p.tolist()) for p in pts])
            k = int(round(idx[:, 2].mean()))
            if not 0 <= k < nz:
                raise ValueError(f"{rt_path.name}:{name} contour at slice {k} outside image (nz={nz})")
            rr, cc = polygon(idx[:, 1], idx[:, 0], shape=(ny, nx))
            sl = np.zeros((ny, nx), bool)
            sl[rr, cc] = True
            m[k] ^= sl  # parity fill -> holes handled
        roi_masks[name] = m
    for name, m in roi_masks.items():
        if re.match(r"gtvn", name, re.I):
            lab[m & (lab == 0)] = 2
    for name, m in roi_masks.items():  # GTVp wins overlaps, as in the label maps
        if re.match(r"gtv[tp]", name, re.I):
            lab[m] = 1
    return lab, roi_masks


def node_table(lab: np.ndarray, ref: sitk.Image) -> pd.DataFrame:
    sp = ref.GetSpacing()
    cc, n = cc_label(lab == 2)
    rows = []
    for p in regionprops(cc):
        la, sa = LN.long_short_axes_mm_from_coords(p.coords, sp)
        z, y, x = p.centroid
        phys = ref.TransformContinuousIndexToPhysicalPoint((float(x), float(y), float(z)))
        rows.append(dict(node=p.label, voxels=int(p.area), volume_ml=p.area * np.prod(sp) / 1000,
                         long_axis_mm=la, short_axis_mm=sa,
                         side=LN.laterality_from_x_index(x, lab.shape[2]),
                         cx=phys[0], cy=phys[1], cz=phys[2]))
    return pd.DataFrame(rows)


def roi_table(rois: dict, lab: np.ndarray, ref: sitk.Image) -> pd.DataFrame:
    """One row per delineated ROI (instance-level view: each GTVn ROI = one node, as the annotator drew it)."""
    sp = ref.GetSpacing()
    rows = []
    for name, m in rois.items():
        if not m.any():
            continue
        c = np.argwhere(m)
        la, sa = LN.long_short_axes_mm_from_coords(c, sp)
        z, y, x = c.mean(0)
        kind = "GTVn" if re.match(r"gtvn", name, re.I) else "GTVp"
        d3 = PT.max_3d_diameter_mm(c[:, ::-1] * np.array(sp), max_points=5000) if kind == "GTVp" else np.nan
        rows.append(dict(roi=name, kind=kind, voxels=len(c), volume_ml=len(c) * np.prod(sp) / 1000,
                         long_axis_mm=la, max_diam_3d_mm=d3, side=LN.laterality_from_x_index(x, lab.shape[2])))
    return pd.DataFrame(rows)


def n_from_rois(rt: pd.DataFrame, tumor_lat) -> str:
    """Same N rule, but counting/sizing each GTVn ROI as one node instead of connected components."""
    nodes = rt[rt.kind == "GTVn"]
    lat = tumor_lat if tumor_lat in ("left", "right") else None
    return compute_n7_from_ln_features(dict(
        ln_count=len(nodes), ln_max_long_axis_mm=nodes.long_axis_mm.max() if len(nodes) else np.nan,
        tumor_laterality=tumor_lat, ln_any_ipsilateral=int(lat is not None and (nodes.side == lat).any())))


def main():
    OUT.mkdir(exist_ok=True)
    clin = pd.read_csv(HERE / "clinical_tnm_sources.csv").set_index("PatientID")
    stage_rows, node_rows, roi_rows = [], [], []
    for case_dir in sorted(SRC.glob("*-plot")):
        case = case_dir.name.replace("-plot", "")
        ct = load_ct(case_dir)
        sitk.WriteImage(ct, str(OUT / f"{case}_ct.nii.gz"))
        for rt in sorted(case_dir.glob("RTSTRUCT*annotator*.dcm")):
            ann = re.search(r"(annotator\d)", rt.name).group(1)
            lab, rois = rasterise(rt, ct)
            img = sitk.GetImageFromArray(lab)
            img.CopyInformation(ct)
            mpath = OUT / f"{case}_{ann}_mask.nii.gz"
            sitk.WriteImage(img, str(mpath))
            t = PT.compute_row_for_mask(case, str(mpath))
            ln = LN._compute_ln_row(case, str(mpath))
            n_stage = compute_n7_from_ln_features(ln)
            nodes = node_table(lab, ct)
            rt_tab = roi_table(rois, lab, ct)
            rt_tab.insert(0, "annotator", ann)
            rt_tab.insert(0, "case", case)
            roi_rows.append(rt_tab)
            nodes.insert(0, "annotator", ann)
            nodes.insert(0, "case", case)
            node_rows.append(nodes)
            stage_rows.append(dict(
                case=case, annotator=ann, rtstruct=rt.name,
                n_gtvn_rois=sum(bool(re.match(r"gtvn", k, re.I)) for k in rois),
                gtvp_ml=t["tumor_volume_mm3"] / 1000, gtvp_max_diam_mm=t["tumor_max_diameter_3d_mm"],
                tumor_laterality=ln["tumor_laterality"], ln_count=ln["ln_count"],
                ln_max_long_axis_mm=ln["ln_max_long_axis_mm"], ln_any_ipsilateral=ln["ln_any_ipsilateral"],
                ln_any_contralateral=ln["ln_any_contralateral"],
                T_rule=t["t_stage_suggest"], N_rule=n_stage,
                n_nodes_roi=int((rt_tab.kind == "GTVn").sum()),
                max_node_roi_mm=rt_tab.loc[rt_tab.kind == "GTVn", "long_axis_mm"].max(),
                N_rule_per_roi=n_from_rois(rt_tab, ln["tumor_laterality"]),
                T_ehr=clin.at[case, "T_ehr"] if case in clin.index else np.nan,
                N_ehr=clin.at[case, "N_ehr"] if case in clin.index else np.nan,
                T_regen=clin.at[case, "T_regen"] if case in clin.index else np.nan,
                N_regen=clin.at[case, "N_regen"] if case in clin.index else np.nan))
    st = pd.DataFrame(stage_rows)
    st.to_csv(OUT / "stages.csv", index=False)
    pd.concat(node_rows).to_csv(OUT / "nodes.csv", index=False)
    pd.concat(roi_rows).to_csv(OUT / "rois.csv", index=False)
    with pd.option_context("display.width", 250, "display.max_columns", 30):
        print(st.drop(columns="rtstruct").round(1))
        print(pd.concat(node_rows)[["case", "annotator", "node", "volume_ml", "long_axis_mm", "side"]].round(1))


if __name__ == "__main__":
    main()
