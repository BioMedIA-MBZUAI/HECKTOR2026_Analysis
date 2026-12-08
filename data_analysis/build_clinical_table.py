#!/usr/bin/env python3
"""
Build ONE patient-level table with the clinical variables, the outcome and every TN source side by side.

Output: data_analysis/clinical_tnm_sources.csv  (1113 rows, official train/val/test split)
        data_analysis/tables/build_report.txt   (all provenance checks; fails loudly if an assumption breaks)

Where the labels live (verified 2026-11-14, see README.md §1):

  (a) ORIGINAL EHR TNM  -> T_ehr, N_ehr   (as recorded by each center; mixed AJCC 7th/8th editions)
      Only the raw per-center source files hold it. The released HECKTOR_2026_*_data.csv files have the
      original T but an already-regenerated N (all of train/val; USZ + CHUN in test), so they are NOT used.
        CHUB, CHUN            data/CHUB_full_data.csv, data/CHUN_full_data.csv
        CHB, USZ, MDA         <TNM_datasets>/CHB_tnm_data.csv, USZ_tnm_data.csv, MDA_tnm_data.csv
        CHUM, CHUS, HGJ, HMR  <TNM_datasets>/<center>_full_data.csv
        CHUP                  <TNM_datasets>/CHUP_full_data.csv  (combined 'TNM' string, e.g. T3N0M0)
        CHUV                  <TNM_datasets>/CHUV_EHR_with_tnm.csv
        MDA-402..447          <TNM_datasets>/MDA_new_data.csv ("Clinical T/N-stage") + MDA_new_case_mapping.xlsx
                              (--mda_new include|exclude; provenance in column ehr_tn_file)

  (b) REGENERATED TNM (AJCC 7th, consistent with the GT masks; = challenge ground truth) -> T_regen, N_regen
        train T  data/tstage_regeneration/HECKTOR_2026_training_data_reg.csv
        train N  data/HECKTOR_2026_training_data.csv (released N is already the regenerated one)
        val/test <GC archive>/{validation_data_GC_archive,testing_data_GC_archive_2026}/ground_truth/ehr_labels.csv
      Rules (data/regeneration_code/): T from GTVp max 3D diameter (T0 empty, <=20 T1, <=40 T2, >40 keeps EHR T3/T4);
      N from GTVn components (none N0; longest node >60 mm N3; single node <=30 mm N1; else N2).

  (c) T_rule, N_rule   rule-based TNM from predicted masks  -> --rule_csv
  (d) T_pred, N_pred   model-predicted TNM                  -> --pred_csv
  (e) no TNM: no column.

--rule_csv / --pred_csv: CSV with PatientID and T/N columns (strings 'T2', 'N1', ... or the 4-class integer
codes written by run_loco.py: T 0=T0/T1,1=T2,2=T3,3=T4 ; N 0..3).
"""
from __future__ import annotations

import argparse
import re
import xml.etree.ElementTree as ET
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
DATA = HERE.parent / "data"
RAW = Path("/home/shahad.hardan/full_pipeline/Unified_MultiTask_HNC/data/TNM_datasets")
ARCHIVE = Path("/nfs-stor/shahad.hardan")

RELEASED = {s: DATA / f"HECKTOR_2026_{n}_data.csv" for s, n in
            [("train", "training"), ("val", "validation"), ("test", "testing")]}
REGEN_T_TRAIN = DATA / "tstage_regeneration" / "HECKTOR_2026_training_data_reg.csv"
GT = {"val": ARCHIVE / "validation_data_GC_archive/ground_truth/ehr_labels.csv",
      "test": ARCHIVE / "testing_data_GC_archive_2026/ground_truth/ehr_labels.csv"}
COMBINED_REGEN = DATA / "ehr_combined_2026_all_regenerated.csv"

CLIN = ["Age", "Gender", "Tobacco Consumption", "Alcohol Consumption", "Performance Status",
        "Treatment", "HPV Status"]
OUTCOME = ["RFS", "Relapse"]
T_INT4 = {0: "T1", 1: "T2", 2: "T3", 3: "T4"}
N_INT4 = {0: "N0", 1: "N1", 2: "N2", 3: "N3"}


# --------------------------------------------------------------------------------------------- helpers
def stage(v, L):
    """'T4a' / '4a' / 'pT2' / 3 -> 'T4' / 'T4' / 'T2' / 'T3'. NX, missing, garbage -> NaN."""
    if pd.isna(v):
        return np.nan
    s = str(v).strip().upper()
    m = re.search(rf"{L}\s*([0-4])", s) or re.match(r"^([0-4])(\.0)?[A-C]?$", s)
    return f"{L}{m.group(1)}" if m else np.nan


def norm(s: pd.Series, L) -> pd.Series:
    return s.map(lambda v: stage(v, L))


def edition(v):
    if pd.isna(v):
        return np.nan
    m = re.search(r"([78])", str(v))
    return int(m.group(1)) if m else np.nan


def rd(p, **kw):
    df = pd.read_csv(p, encoding="utf-8-sig", **kw)
    df["PatientID"] = df["PatientID"].astype(str).str.strip()
    assert not df.PatientID.duplicated().any(), f"duplicate PatientID in {p}"
    return df.set_index("PatientID")


def n_diff(a: pd.Series, b: pd.Series) -> int:
    ids = a.index.intersection(b.index)
    x, y = a.loc[ids], b.loc[ids]
    return int((~((x == y) | (x.isna() & y.isna()))).sum())


def read_xlsx_first_col(path):
    """Minimal xlsx reader (no openpyxl in hecktor1): returns the cell strings of sheet1, row-major."""
    z = zipfile.ZipFile(path)
    ns = {"m": "http://schemas.openxmlformats.org/spreadsheetml/2006/main"}
    ss = [''.join(t.itertext()) for t in ET.fromstring(z.read("xl/sharedStrings.xml")).findall("m:si", ns)]
    out = []
    for c in ET.fromstring(z.read("xl/worksheets/sheet1.xml")).iter(f"{{{ns['m']}}}c"):
        v = c.find("m:v", ns).text
        out.append(ss[int(v)] if c.get("t") == "s" else v)
    return out


def load_original_tn(mda_new: str) -> pd.DataFrame:
    """(a) original TN from the raw per-center files. Columns T_ehr, N_ehr, ehr_edition, ehr_tn_file."""
    parts = []

    def add(df, t, n, fname, ed=None):
        parts.append(pd.DataFrame({"T_ehr": norm(df[t], "T"), "N_ehr": norm(df[n], "N"),
                                   "ehr_edition": df[ed].map(edition) if ed else np.nan,
                                   "ehr_tn_file": fname}, index=df.index))

    add(rd(DATA / "CHUB_full_data.csv", usecols=["PatientID", "T-stage", "N-stage"]), "T-stage", "N-stage",
        "data/CHUB_full_data.csv")
    add(rd(DATA / "CHUN_full_data.csv"), "T-stage", "N-stage", "data/CHUN_full_data.csv")
    for f in ["CHB_tnm_data.csv", "USZ_tnm_data.csv", "MDA_tnm_data.csv"]:
        add(rd(RAW / f), "T-stage", "N-stage", f"TNM_datasets/{f}", ed="TNM edition")
    for c in ["CHUM", "CHUS", "HGJ", "HMR"]:
        add(rd(RAW / f"{c}_full_data.csv"), "T-stage", "N-stage", f"TNM_datasets/{c}_full_data.csv")
    d = rd(RAW / "CHUP_full_data.csv")
    d["_T"], d["_N"] = d.TNM.astype(str).str.extract(r"(T\d)")[0], d.TNM.astype(str).str.extract(r"(N\d)")[0]
    add(d, "_T", "_N", "TNM_datasets/CHUP_full_data.csv", ed="Edition")
    add(rd(RAW / "CHUV_EHR_with_tnm.csv"), "T-stage", "N-stage", "TNM_datasets/CHUV_EHR_with_tnm.csv")
    if mda_new == "include":
        cells = read_xlsx_first_col(RAW / "MDA_new_case_mapping.xlsx")[1:]
        mp = dict(c.split(",") for c in cells)  # AnonymizedID -> MDA-xxx
        d = pd.read_csv(RAW / "MDA_new_data.csv", encoding="utf-8-sig", dtype={"AnonymizedID": str})
        d["PatientID"] = d.AnonymizedID.map(mp)
        assert d.PatientID.notna().all(), "unmapped MDA new case"
        # pathologic stage: these patients were operated; the released original T was taken from the
        # pathologic T for all 46 (clinical T differs for 12 of them)
        add(d.set_index("PatientID"), "Pathologic T-stage", "Pathologic N-stage", "TNM_datasets/MDA_new_data.csv",
            ed="TNM edition")
    out = pd.concat(parts)
    assert not out.index.duplicated().any(), f"patient in two raw files: {out.index[out.index.duplicated()][:5].tolist()}"
    return out


def read_external(path: str, tag: str) -> pd.DataFrame:
    df = pd.read_csv(path)
    for tc, nc in [(f"T_{tag}", f"N_{tag}"), ("T_pred", "N_pred"), ("T-stage", "N-stage"), ("T", "N")]:
        if tc in df.columns and nc in df.columns:
            break
    else:
        raise ValueError(f"{path}: no T/N columns found ({list(df.columns)})")
    t, n = df[tc], df[nc]
    if pd.api.types.is_numeric_dtype(t):
        t = t.map(T_INT4)
    if pd.api.types.is_numeric_dtype(n):
        n = n.map(N_INT4)
    out = pd.DataFrame({f"T_{tag}": norm(t, "T").values, f"N_{tag}": norm(n, "N").values},
                       index=df.PatientID.astype(str))
    assert not out.index.duplicated().any(), f"duplicate PatientID in {path}"
    return out


# --------------------------------------------------------------------------------------------- main
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out_csv", default=str(HERE / "clinical_tnm_sources.csv"))
    ap.add_argument("--versions_dir", default=str(DATA / "tnm_versions"),
                    help="where the original/ and regenerated/ datasets are written")
    ap.add_argument("--mda_new", default="include", choices=["include", "exclude"],
                    help="original TN of MDA-402..447 from MDA_new_data.csv (include) or leave missing (exclude)")
    ap.add_argument("--rule_csv", default=None, help="(c) rule-based TN from predicted masks")
    ap.add_argument("--pred_csv", default=None, help="(d) model-predicted TN")
    args = ap.parse_args()

    log = []
    P = lambda *a: (print(*a), log.append(" ".join(str(x) for x in a)))

    # ---- clinical variables + outcome from the released files (identical everywhere, checked below)
    rows = []
    for split, p in RELEASED.items():
        t = rd(p)[["CenterID"] + CLIN + OUTCOME + ["T-stage", "N-stage"]].copy()
        t["split"] = split
        rows.append(t)
    df = pd.concat(rows)
    df.insert(0, "center", df.index.str.split("-").str[0])
    released_T, released_N = norm(df.pop("T-stage"), "T"), norm(df.pop("N-stage"), "N")

    # ---- (b) regenerated
    regT_train = norm(rd(REGEN_T_TRAIN)["T-stage"], "T")
    gt = pd.concat([rd(GT["val"]), rd(GT["test"])])
    for c in CLIN + OUTCOME:
        assert n_diff(df[c], gt[c]) == 0, f"{c} differs between released files and archive GT"
    df["T_regen"] = pd.concat([regT_train, norm(gt["T-stage"], "T")]).reindex(df.index)
    df["N_regen"] = pd.concat([released_N[df.split == "train"], norm(gt["N-stage"], "N")]).reindex(df.index)

    # ---- (a) original
    orig = load_original_tn(args.mda_new)
    df = df.join(orig, how="left")
    df["ehr_tn_file"] = df.ehr_tn_file.fillna("none")

    # ---- provenance checks (assert = the README statements are true)
    cr = rd(COMBINED_REGEN)
    for c in "TN":
        nd = n_diff(df[f"{c}_regen"], norm(cr[f"{c}-stage"], c))
        P(f"check: {c}_regen == ehr_combined_2026_all_regenerated.csv -> {nd} diffs")
        assert nd == 0
    nd = n_diff(df.T_ehr, released_T)
    P(f"check: original T (raw files) == T in released HECKTOR_2026_*_data.csv -> {nd} diffs")
    assert nd == 0
    for split in ["train", "val", "test"]:
        s = df[df.split == split]
        P(f"\n[{split}] n={len(s)}  original TN available: T {int(s.T_ehr.notna().sum())}, N {int(s.N_ehr.notna().sum())}")
        for cen, g in s.groupby("center"):
            P(f"   {cen:5s} n={len(g):3d} | T orig!=regen {n_diff(g.T_ehr, g.T_regen):3d} | N orig!=regen "
              f"{n_diff(g.N_ehr, g.N_regen):3d} | released N == regen: {n_diff(released_N[g.index], g.N_regen) == 0}"
              f" | edition {g.ehr_edition.value_counts(dropna=False).to_dict()} | file {g.ehr_tn_file.iloc[0]}")

    # ---- (c) / (d)
    for tag, path in [("rule", args.rule_csv), ("pred", args.pred_csv)]:
        if path:
            df = df.join(read_external(path, tag), how="left")
            P(f"[{tag}] merged {path}: coverage per split "
              f"{df.groupby('split')[f'T_{tag}'].apply(lambda s: int(s.notna().sum())).to_dict()}")
        else:
            df[f"T_{tag}"], df[f"N_{tag}"] = np.nan, np.nan

    # ---- outcome
    df["outcome_ok"] = df.RFS.notna() & df.Relapse.notna() & (df.RFS >= 0)
    P(f"\noutcome available: {int(df.outcome_ok.sum())}/{len(df)}; by split "
      f"{df.groupby('split').outcome_ok.sum().astype(int).to_dict()}; events "
      f"{df[df.outcome_ok].groupby('split').Relapse.sum().astype(int).to_dict()}")

    for split in ["train", "val", "test"]:
        s = df[df.split == split]
        for c in "TN":
            P(f"\n[{split}] {c}: rows = original (a), cols = regenerated (b)\n"
              + pd.crosstab(s[f"{c}_ehr"].fillna("NA"), s[f"{c}_regen"].fillna("NA"), margins=True).to_string())

    df.index.name = "PatientID"
    df.reset_index().to_csv(args.out_csv, index=False)

    # ---- two complete datasets, same schema as the released files, only T-stage / N-stage differ
    released_cols = list(rd(RELEASED["train"]).reset_index().columns)
    for version, tag in [("original", "ehr"), ("regenerated", "regen")]:
        vdir = Path(args.versions_dir) / version
        vdir.mkdir(parents=True, exist_ok=True)
        v = df.copy()
        v["T-stage"], v["N-stage"] = v[f"T_{tag}"], v[f"N_{tag}"]
        v = v.reset_index()
        for split, p in RELEASED.items():
            v.loc[v.split == split, released_cols].to_csv(vdir / p.name, index=False)
        v[["PatientID", "split", "center"] + released_cols[1:]].to_csv(
            vdir / f"ehr_combined_2026_{version}.csv", index=False)
        P(f"wrote {vdir}/ (3 split files + ehr_combined_2026_{version}.csv) | missing T "
          f"{int(v['T-stage'].isna().sum())}, missing N {int(v['N-stage'].isna().sum())}")
    rep = HERE / "tables" / "build_report.txt"
    rep.parent.mkdir(exist_ok=True)
    rep.write_text("\n".join(log) + "\n")
    print(f"\nwrote {args.out_csv}\nwrote {rep}")


if __name__ == "__main__":
    main()
