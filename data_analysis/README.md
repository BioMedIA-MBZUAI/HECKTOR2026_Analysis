# data_analysis — clinical-only prognosis with swapped TN sources

Audit date: 2026-11-14 (files in `data/` last changed 2026-11-14 00:11–00:31). `data/README.md` is from
2026-10-24 and predates those changes.

## 1. Where the original and regenerated TN live (verified 2026-11-14)

**(b) Regenerated TNM** = challenge ground truth, AJCC 7th edition, consistent with the GT masks
(rules in `data/regeneration_code/`):
- **T** comes from the GTVp maximum 3D diameter:

  | GTVp | T |
  |---|---|
  | empty | T0 |
  | ≤ 20 mm | T1 |
  | ≤ 40 mm | T2 |
  | > 40 mm | keeps the EHR T3/T4 |

- **N** comes from the GTVn components (`compute_n7_from_ln_features`, which lives in
  `full_pipeline/.../updating_editions.ipynb`; the `regenerate_new_labels.py` it is imported from is not on disk):

  | GTVn | N |
  |---|---|
  | no nodes | N0 |
  | longest node > 60 mm | N3 |
  | single node ≤ 30 mm | N1 |
  | otherwise | N2 |

| split | T_regen | N_regen |
|---|---|---|
| train | `data/tstage_regeneration/HECKTOR_2026_training_data_reg.csv` | `data/HECKTOR_2026_training_data.csv` (released N is already regenerated) |
| val | archive `validation_data_GC_archive/ground_truth/ehr_labels.csv` | same |
| test | archive `testing_data_GC_archive_2026/ground_truth/ehr_labels.csv` | same |

`data/ehr_combined_2026_all_regenerated.csv` = exactly (b) for all splits (asserted).

**(a) Original EHR TNM**, as recorded by each center, with mixed AJCC editions. **Only the raw per-center files
have it.** The released `HECKTOR_2026_{training,validation,testing}_data.csv` carry the original **T** but an
already-regenerated **N**, except CHUB (and the one missing USZ value) in test.

| center (split) | original TN file | edition |
|---|---|---|
| CHUB (test), CHUN (val + test) | `data/CHUB_full_data.csv`, `data/CHUN_full_data.csv` | not recorded |
| CHB (val) | `TNM_datasets/CHB_tnm_data.csv` | 8th |
| USZ (train + test) | `TNM_datasets/USZ_tnm_data.csv` | 7th |
| MDA-001..401 (train) | `TNM_datasets/MDA_tnm_data.csv` | 7th (354) / 8th |
| MDA-402..447 (train) | `TNM_datasets/MDA_new_data.csv` (**Pathologic** T/N; these patients had surgery) via `MDA_new_case_mapping.xlsx` | mostly 8th |
| CHUM, CHUS, HGJ, HMR (train) | `TNM_datasets/<center>_full_data.csv` | not recorded |
| CHUP (train) | `TNM_datasets/CHUP_full_data.csv` (`TNM` string) | 8th |
| CHUV (train) | `TNM_datasets/CHUV_EHR_with_tnm.csv` | not recorded |

(`TNM_datasets` = `/home/shahad.hardan/full_pipeline/Unified_MultiTask_HNC/data/TNM_datasets`.)
The original T from these files equals the T in the released files for **every** patient (asserted). For the 46
MDA-new cases this holds only for the pathologic stage: the clinical T differs in 12/46, which is why the pathologic
stage is used (`--mda_new exclude` leaves them missing instead).

**Two complete datasets** are written by `build_clinical_table.py`. They have the same columns and row order as the
released files, and only `T-stage` / `N-stage` differ:
- `data/tnm_versions/original/`: `HECKTOR_2026_{training,validation,testing}_data.csv` and
  `ehr_combined_2026_original.csv` (with a `split` column). 4 T and 2 N missing, all in train.
- `data/tnm_versions/regenerated/`: the same files plus `ehr_combined_2026_regenerated.csv`, which is identical in
  T/N to `ehr_combined_2026_all_regenerated.csv`. 4 T missing, all in train.

Number of patients whose original label differs from the regenerated one:

| split | T | N |
|---|---|---|
| train | 231 / 778 | 319 / 780 |
| val | 12 / 50 | 24 / 50 |
| test | 52 / 281 | 113 / 281 |

Missing original values: 4 T in train (HMR 1, MDA 3) and 2 N in train (MDA).

Other files:
- `data/full_data_with_tnm_filtered_original.csv`: a 680-patient train subset with original T but **regenerated** N
  (despite the name).
- `data/ehr_combined_2026.csv`: train = original T + regenerated N; val/test = regenerated.
- `data/HECKTOR_2026_testing_data_reg.csv`: stale (CHUB-060).
- `data/Full_DATA(in).csv`: clinical and outcome only, no TN.
- `data/CHUB_full_data.csv` **contains patient names and dates of birth.** Do not share it; only the T/N columns
  are read.

## 2. Clinical variables and preprocessing (`clinical_prep.py`, fitted on train only)

Missingness is set almost entirely **by center**, not by patient:

| center | tobacco | alcohol | PS | HPV | RFS/Relapse |
|---|---|---|---|---|---|
| CHUM, CHUS, HGJ, HMR, USZ | 100 % | 100 % | 100 % | 31–100 % | 0 |
| CHUV | 94 % | 94 % | 100 % | 90 % | 14 % |
| MDA | 0 | 1 % | 11 % | 2 % | 5 % |
| CHUB (test) | 15 % | 39 % | 0 | 55 % | 0 |

Several missingness patterns in test never occur in train (e.g. alcohol missing but tobacco recorded: 5 train
vs 44 test patients; PS recorded with tobacco and alcohol missing: 0 train vs 31 val/test patients).

| Variable | Encoding |
|---|---|
| Age | z-score (train mean/sd) |
| Gender | 0/1 |
| Tobacco, Alcohol | yes dummy (no = reference) + one shared `lifestyle_missing` flag (`grouped`, default) |
| HPV | positive dummy + `hpv_missing` |
| Performance status | 1, ≥2 (3 and 4 together are 17 patients), `ps_missing`; 0 = reference |
| Treatment | 1 vs 0; missing only in patients without an outcome, so it drops out |
| CenterID | not used |
| T | T0 merged into T1 (regenerated T0 is mostly an empty-GTVp artefact; there is no T0 in the val/test EHR); dummies T2/T3/T4 |
| N | dummies N1/N2/N3 (N0 = reference) |

Rare 0/1 columns (< 20 positives in train) and constant columns are dropped automatically.
Missing-data variants (run all three as a sensitivity analysis): `grouped` (default), `indicator`
(one flag per variable; this produced HR 6.4 for `tobacco_missing` against 0.06 for `alcohol_missing`, a
near-collinear center artefact), and `impute` (train mode, no flags).

**Cohort** (identical for every source): outcome present (excludes 56 patients: CHUP 28, MDA 20, CHUV 7, CHUN 1), and T/N present in every compared source (excludes 6 train patients with a missing original T or N). For sources ehr/regen/none: train 721 (147 events), val 49 (7), test 281 (61).
Validation has only 7 events, so its C-index is reported but is not informative.

## 3. Protocol (`clinical_prognosis.py`)
* Official split: fit on train, evaluate on val and test.
* Hyperparameters: 5-fold × 3-repeat stratified CV on train, selected by Harrell's C. The same fold indices
  are used for every source, and preprocessing is refitted inside each fold. Cox: ridge alpha grid (9 values).
  RSF: 500 trees, min_samples_leaf × max_features × max_depth (40 combinations).
* Metrics: Harrell's C with a 1000× bootstrap CI, Uno's C (tau = 5 y), and the paired bootstrap ΔC against
  source (a), using the same resamples for every source. Per-center test C is in `per_center_c_index.csv`.
* `--train_on same` (default): train and test with the same source. `--train_on regen`: train on regenerated
  labels and plug each source in at test time.

## 4. Files
* `build_clinical_table.py` → `clinical_tnm_sources.csv` (one row per patient, every source as columns) and
  `tables/build_report.txt` (assertions, so it fails if any provenance assumption breaks).
* `clinical_prep.py`: preprocessing. `clinical_prognosis.py`: experiments.
  `slurm_clinical_prognosis`: CPU job (runs all three missing-data variants).
* `results/<variant>/`: `summary.csv`, `cv_summary.csv`, `cox_coefficients.csv`, `risk_scores.csv`,
  `per_center_c_index.csv`, `dropped_patients.csv`, `config.json`.

## 5. Sources (c) and (d): not available yet
* (d) model-predicted TN: `run_loco.py` writes `T_pred`/`N_pred` into `test_results/predictions.csv`. The
  challenge run (job 386374) has not written test predictions yet. LOCO predictions exist for 10/11 centers
  (HMR missing).
* (c) rule-based TN from predicted masks: predicted masks are not saved anywhere, and there is no N rule in
  the code.
* When available: `python build_clinical_table.py --pred_csv X --rule_csv Y`, then add `pred`/`rule` to `--sources`.
