# Subject-Wise Evaluation and Multi-Band Riemannian Geometry for Resting-State EEG Schizophrenia Detection

Corrected code and results for:

> Rana MJ, Ria MNT, Mahim SM, Aman N, Ayadi M, Ksibi A. *Subject-Wise Evaluation and Multi-Band Riemannian Geometry for Resting-State EEG Schizophrenia Detection: Leakage Correction, Correlation Structure, and Limits of Cross-Site Transfer.* Under revision, Frontiers in Neuroscience (manuscript 2024366).

## Start here

| What you want to see | Where it is |
|---|---|
| **Corrected results, Dataset-1 (Moscow)** | [`1_dataset_1_moscow_corrected.ipynb`](1_dataset_1_moscow_corrected.ipynb) |
| **Corrected results, Dataset-2 (Poland)** | [`2_dataset_2_poland_corrected.ipynb`](2_dataset_2_poland_corrected.ipynb) |
| **Transfer between the two datasets** | [`3_transfer_between_datasets.ipynb`](3_transfer_between_datasets.ipynb) |
| Subject-wise split, CSP and Riemannian features, all classifiers | [`utils.py`](utils.py), run by [`run_moscow.py`](run_moscow.py) and [`run_poland.py`](run_poland.py) |
| Saved predictions, fold assignments, tables and figures | [`results/`](results/) |
| What was wrong in the first submission | [`AUDIT.md`](AUDIT.md) and [`ERRATUM.md`](ERRATUM.md) |
| **Old notebooks of the first submission (superseded)** | [`old_code/`](old_code/) |

The three notebooks show the corrected code and recompute the reported scores from the saved predictions. They do not train the models again, because the EEG files are not stored here. To train again, see [Reproducing the results](#reproducing-the-results).

## What was corrected

The old notebooks split EEG **epochs** at random, so epochs from the same person were in both the training and the test fold (95.24% of Moscow test epochs and 100% of Poland test epochs). Their accuracies of about 99.6% are not valid and are withdrawn.

The corrected code splits by **person**. CSP filters, Riemannian means, scalers and early stopping use training subjects only. Every person is tested once per repeat, in 10 repeats of 5-fold cross-validation, and also with leave-one-subject-out (LOSO). Dataset-3 (ASZED) is no longer part of the study.

## Main corrected results (subject level)

| Dataset (subjects) | Model | Accuracy, 5-fold (%) [95% CI] | AUC, 5-fold (%) [95% CI] | Accuracy, LOSO (%) |
|---|---|---:|---:|---:|
| Moscow (84) | Original method, corrected (CSP+RG, MLP) | 77.5 [71.3, 83.5] | 84.8 [77.6, 91.3] | 88.1 |
| Moscow (84) | Strongest original baseline (XGBoost) | 83.6 [76.8, 89.9] | 91.1 [85.2, 96.1] | 89.3 |
| Moscow (84) | Multi-band correlation geometry (Corr-RG, CatBoost) | 84.2 [76.7, 91.3] | 90.4 [83.3, 96.0] | 83.3 |
| Poland (28) | Original method, corrected (CSP+RG, MLP) | 77.5 [66.1, 88.2] | 86.7 [74.1, 96.4] | 78.6 |
| Poland (28) | Strongest original baseline (CatBoost) | 82.9 [70.7, 93.2] | 89.0 [75.7, 98.0] | 82.1 |
| Poland (28) | Multi-band correlation geometry (Corr-RG, CatBoost) | 88.9 [79.3, 97.1] | 93.5 [81.6, 99.9] | 85.7 |

- Fusing CSP with Riemannian features did not improve on Riemannian features alone.
- The multi-band analyses are exploratory. They were defined after the first corrected results had been seen.
- No model transferred between the two cohorts: none of 64 configurations was significantly above chance.
- The cohorts are small and single-site. These results do not support clinical use or biomarker claims.

## Datasets (not included here)

Download the two public datasets from their official academic archives into a local folder outside this repo, then set the `DATA_ROOT` environment variable:

| Dataset | Official Source | Subjects (HC / SZ) | Channels | Rate | Epoch | Epochs | Local Folder under `DATA_ROOT` |
|---|---|---|---:|---:|---:|---:|---|
| **Dataset-1: Moscow (MAEDS)** | [Moscow Research Institute of Psychiatry (2003)](http://brain.bio.msu.ru/eeg_schizophrenia.htm) | 39 / 45 (84) | 16 | 128 Hz | 20 s | 252 | `$DATA_ROOT/moscow/{norm,sch}/*.eea` |
| **Dataset-2: Poland (RepOD)** | [Olejarczyk & Jernajczyk (2017), doi:10.18150/repod.0107441](https://doi.org/10.18150/repod.0107441) | 14 / 14 (28) | 19 | 250 Hz | 16 s | 1,790 | `$DATA_ROOT/poland/{h01..h14,s01..s14}.edf` |

Please cite the original dataset publications:
- Moscow Research Institute of Psychiatry (2003). *EEG Dataset for Schizophrenia Research.* http://brain.bio.msu.ru/eeg_schizophrenia.htm
- Olejarczyk E, Jernajczyk W (2017). *EEG in schizophrenia.* RepOD, V1. https://doi.org/10.18150/repod.0107441. Related article: Olejarczyk E, Jernajczyk W (2017). Graph-based analysis of brain connectivity in schizophrenia. *PLoS ONE* 12(11): e0188629.

## Files

| File or folder | Content |
|---|---|
| `1_…`, `2_…`, `3_….ipynb` | Notebooks to read first; saved with their output |
| `utils.py`, `run_moscow.py`, `run_poland.py` | Stage 1: corrected original method, baselines, leakage check, ablations, explainability |
| `utils_improved.py`, `run_improved.py`, `run_improved_m6_epoch.py` | Stage 2: multi-band models M1 to M6 |
| `novelty_extensions.py` | Experiments N1 to N4: correlation geometry, transfer between cohorts, artifact tests, prediction sets |
| `make_summary_and_tables.py`, `make_improved_report.py`, `make_novelty_report.py` | Recompute the metrics from saved predictions and write the tables and figures |
| `results/` | All saved outputs |
| `AUDIT.md`, `ERRATUM.md`, `EVIDENCE.md`, `RESEARCH_LOG.md`, `METHODOLOGY_IMPROVEMENT.md`, `NOVELTY_REPORT.md` | Audit, corrections and working reports |
| `requirements.txt` | Package versions used for the saved results (Python 3.12) |
| `old_code/` | The seven original notebooks, unchanged |

The reports were written while this code was on separate branches. Where they mention `main` or "legacy" notebooks, they mean the old code (commit `3aa3e26`), which is now in `old_code/`. The branch named in the manuscript, `improve/methodology`, holds the same scripts and results; there the old notebooks are in `legacy_leaky_cv/`.

One further notebook, run on a co-author's Kaggle account, was not available for the audit.

## Reproducing the results

Requires Python 3.12 (see `requirements.txt`):

```bash
# 1. Create and activate a Python 3.12 virtual environment
python3.12 -m venv .venv
source .venv/bin/activate          # Windows PowerShell: .venv\Scripts\Activate.ps1
pip install -r requirements.txt

# 2. Point DATA_ROOT to your local folder containing moscow/ and poland/
export DATA_ROOT="/path/to/data_official"   # PowerShell: $env:DATA_ROOT="C:\path\to\data_official"

# 3. Verify built-in assertions
python utils.py

# 4. Run Dataset-1 (Moscow) and Dataset-2 (Poland) full pipelines (Stage 1 and explainability)
python run_moscow.py
python run_poland.py

# 5. Run the multi-band models (M1-M6) and experiments N1-N4
python run_improved.py
python run_improved_m6_epoch.py
python novelty_extensions.py

# 6. Verify numeric provenance and regenerate cross-dataset summary & comparison plot
python make_summary_and_tables.py
```

## Contact

Md. Jewel Rana (`mfz26008@adab.umpsa.edu.my`). Corresponding author of the manuscript: Amel Ksibi (`amelksibi@pnu.edu.sa`).
