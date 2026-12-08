# HECKTOR 2026 — End-to-End Multi-Task Analysis

Code for training and analysing an end-to-end model on HECKTOR 2026 PET/CT that jointly performs:

| Task | Head | Metric |
|---|---|---|
| GTVp / GTVn segmentation | 3D U-Net | Dice |
| T / N staging | deep tabular + image head | balanced accuracy |
| Recurrence-free survival | deep Cox PH | C-index |

Mask properties (tumour size, node count and size) are extracted on the fly from the predicted segmentation and fed to the staging and prognosis heads. The task losses are combined with fixed weights (0.25 / 0.35 / 0.40, the official challenge weighting) or with Kendall uncertainty weighting.

## Repository layout

```
preprocessing_data/      PET/CT → nnU-Net raw format; mask-derived T-stage regeneration
data/regeneration_code/  rules that regenerate T/N from ground-truth masks (AJCC 7th)
model/                   dataset, model, losses, training and evaluation
data_analysis/           clinical baselines, LOCO, subgroups, KM curves, paper figures
  failure_analysis/      comparison with the top modular challenge teams
```

## Training

```bash
python model/prepare_data.py                         # build EHR + image-path tables
python model/run_challenge.py ...                    # official train / val / test split
python model/run_loco.py --heldout_center CHUM ...   # leave-one-center-out
python model/ensemble_challenge.py ...               # checkpoint ensemble on the test set
```

## Analysis (`data_analysis/`)

| Script | Purpose |
|---|---|
| `build_clinical_table.py`, `clinical_prognosis.py` | clinical-only Cox / RSF / ICARE, recorded vs regenerated TN |
| `plot_tn_confusion.py`, `plot_km.py` | recorded vs regenerated TN: confusion matrices and KM curves |
| `annotation_masks.py`, `plot_annotation_diff.py` | inter-annotator variability and its effect on N stage |
| `loco_analysis.py` | per-center generalisation |
| `subgroup_analysis.py`, `subgroup_forest.py` | test-set subgroup analysis |
| `ensemble_metrics.py`, `collect_results.py` | result tables |
| `failure_analysis/` | per-case / per-node failure analysis and qualitative figures |

## Requirements

Python 3.10, PyTorch, MONAI, SimpleITK, scikit-image, scikit-learn, scikit-survival, lifelines, pandas, matplotlib.

## Data

HECKTOR 2026 data are not redistributed here; request access through the challenge. Adapt the data paths in the scripts to your setup.
