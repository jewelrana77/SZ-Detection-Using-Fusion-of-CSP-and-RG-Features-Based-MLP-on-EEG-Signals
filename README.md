# Subject-Wise Evaluation of CSP + Riemannian Geometry EEG Classification in Schizophrenia

Corrected, leak-free codebase and verified results on branch `fix/subject-wise-cv` for:

> Rana MJ, Ria MNT, Mahim SM, Aman N, Ayadi M, Ksibi A. *Schizophrenia detection using fusion of common spatial pattern and Riemannian geometry features based multi layer perceptron on electroencephalography signals.* (Under revision, Frontiers in Neuroscience.)

> **Important Correction Notice (`AUDIT.md` & `ERRATUM.md`):** The earlier submission on `main` split EEG epochs randomly across cross-validation folds (`StratifiedKFold`), leaking 95.24% of Moscow test epochs and 100.00% of Poland test epochs across training and test sets. Those legacy notebooks are preserved untouched in [`legacy_leaky_cv/`](legacy_leaky_cv/) with a superseded note. This branch implements strict subject-wise cross-validation, subject-level evaluation, leakage diagnostics, feature ablations with paired bootstrap CIs, pre-specified sensitivity analyses, and out-of-fold explainability on **Dataset-1 (Moscow)** and **Dataset-2 (Poland/RepOD)**. **Dataset-3 (ASZED)** is completely excluded from this study.

---

## True Method & Evaluation Protocol

1. **Preprocessing (`utils.py`):**
   - Canonical electrode ordering verified per subject (explicitly fixing `h12.edf`'s mismatched channel order in the official RepOD archive).
   - Average reference (`raw.set_eeg_reference('average')`) + `0.5–63.5 Hz` band-pass filter on both datasets (Stage 2 S1 tests `0.5–45 Hz`).
   - Non-overlapping fixed-length epochs: **20 s** on Moscow (3 epochs/subject, 252 epochs) and **16 s** on Poland (46–135 epochs/subject, 1,790 epochs). No subjects or epochs are dropped (all 28 Poland subjects, including `s14.edf`'s 34 single-flat-channel epochs, are retained).
2. **Leak-Free Feature Extraction (fitted strictly on training subjects inside every fold):**
   - **CSP block (6 features):** 6 log-variance features from `mne.decoding.CSP` (`reg=None, log=True, cov_est='epoch'`, verified to `< 1e-11` via precomputed strictly per-epoch covariance matrices).
   - **Riemannian Geometry (RG) block ($C(C+1)/2$ features):** Per-epoch OAS-regularized SPD covariance (`pyriemann.estimation.Covariances(estimator='oas')`), projected into the tangent space at the affine-invariant Riemannian mean fitted on training subjects only (136 features for Moscow 16 ch; 190 features for Poland 19 ch). Pure unregularized sample covariance (`scm`) is rank-deficient on average-referenced EEG (rank $C-1$) and Poland `s14` flat-channel epochs; Stage 2 S2 compares OAS against Ledoit-Wolf (`lwf`) and minimal-ridge sample covariance (`scm_ridge`). No per-subject covariance alignment/re-centering is used.
   - **Fusion & Scaling:** Concatenation of CSP + RG (142 features for Moscow; 196 for Poland), standardized with `StandardScaler` fitted strictly on training subjects. *(Note: No Fisher ratio $J(f)$ feature selection is performed.)*
3. **Classifiers:**
   - **MLP:** Two hidden layers (`128 -> BatchNorm -> Dropout(0.3) -> 64 -> BatchNorm -> Dropout(0.3) -> 2 softmax`), ReLU, L2 regularization (`0.001`), Adam (`lr=0.001`), batch size 32, max 50 epochs, `EarlyStopping(patience=15, restore_best_weights=True)` and `ReduceLROnPlateau(factor=0.5, patience=5)` monitored on a **strictly subject-disjoint inner 80/20 split of training subjects**.
   - **Six Baselines:** `LogisticRegression`, `RandomForest`, `SVM` (with `probability=True`), `KNN`, `XGBoost`, and `CatBoost`, all using untuned library defaults and no class weighting.
4. **Cross-Validation & Disjointness Assertions:**
   - **Repeated Subject-Wise 5-Fold CV:** `StratifiedGroupKFold(n_splits=5, shuffle=True)` grouped by `subject_id` across 10 fixed seeds (`42..51`; 50 folds total per dataset).
   - **Leave-One-Subject-Out (LOSO):** `LeaveOneGroupOut` over all 84 Moscow subjects and all 28 Poland subjects.
   - Inline `assert` checks verify zero train/test and inner-train/inner-val subject overlap in every fold, and that every subject and epoch is tested exactly once per repeat.
5. **Metrics & Statistical Uncertainty:**
   - **Subject-level (primary):** Mean out-of-fold probability across each subject's epochs, threshold 0.5, each subject counted once.
   - **Epoch-level (secondary):** Computed over all out-of-fold epochs with subject-cluster bootstrap CIs.
   - All 8 metrics (Accuracy, Balanced Accuracy, Sensitivity, Specificity, F1, Cohen's Kappa, MCC, AUC) reported as `mean ± SD` plus **95% stratified subject-level bootstrap CI (2,000 resamples)**.

---

## Headline Corrected Results (Subject-Level Primary)

All numbers are computed directly from saved predictions (`results/summary.md`):

| Dataset | Classifier | 10×5-fold Subject BalAcc (%) [95% CI] | 10×5-fold Subject AUC (%) [95% CI] | LOSO Subject BalAcc (%) [95% CI] | LOSO Subject AUC (%) [95% CI] |
|---|---|---:|---:|---:|---:|
| **Dataset-1: Moscow** ($N=84$) | **MLP (fused)** | 77.4 ± 4.1 [71.1, 83.4] | 84.8 ± 3.8 [77.6, 91.3] | 88.2 [80.9, 95.0] | 90.3 [82.7, 96.6] |
| **Dataset-1: Moscow** ($N=84$) | **XGBoost (best baseline)** | 83.3 ± 1.9 [76.4, 89.7] | 91.1 ± 1.1 [85.2, 96.1] | 89.0 [81.5, 95.0] | 94.1 [88.8, 98.2] |
| **Dataset-2: Poland** ($N=28$) | **MLP (fused)** | 77.5 ± 4.8 [66.1, 88.2] | 86.7 ± 2.9 [74.1, 96.4] | 78.6 [64.3, 92.9] | 83.7 [67.3, 96.9] |
| **Dataset-2: Poland** ($N=28$) | **CatBoost (best baseline)** | 82.9 ± 4.1 [70.7, 93.2] | 89.0 ± 2.2 [75.7, 98.0] | 82.1 [67.9, 92.9] | 87.2 [71.4, 98.5] |

Key scientific takeaways (full evidence & paired CIs in [`EVIDENCE.md`](EVIDENCE.md) and [`results/summary.md`](results/summary.md)):
- **Leakage was severe:** With randomly permuted subject labels, the old split scored 84.4% / 97.9% epoch BalAcc (96.5% / 100.0% subject AUC) on Moscow / Poland; the subject-wise split scores 49.8% / 49.7% (chance).
- **Fusion does not beat RG-only:** On both datasets, `MLP (Fused)` vs `MLP (RG-only)` shows no significant gain (Moscow ΔBalAcc −1.3 pp, ΔAUC +0.8 pp; Poland ΔBalAcc −1.4 pp, ΔAUC −1.1 pp; all NS).
- **MLP does not beat classical baselines:** XGBoost significantly beats MLP in AUC on Moscow (−6.3 pp [−11.1, −1.6]), and CatBoost/SVM/RF/XGBoost numerically exceed MLP on Poland (all NS at $N=28$).
- **Robust to 0.5–45 Hz & covariance shrinkage (Stage 2):** Neither 0.5–45 Hz filtering (S1) nor Ledoit-Wolf shrinkage (S2) changes conclusions.
- **Explainability (Stage 3):** The MLP relies overwhelmingly on the Riemannian tangent-space block (ΔAUC +0.298 Moscow / +0.285 Poland) over CSP (+0.010 / +0.013), driven primarily by **temporal electrodes** (`T3/T4/T5/T6`, i.e., `T7/T8/P7/P8`) on both datasets.

---

## Honest Limitations

1. **Small, single-site cohorts & wide CIs:** Moscow has 84 adolescent subjects (3 epochs/subject) and Poland has only 28 adult subjects (95% CIs span ~22 pp). No cross-dataset/external validation was performed.
2. **Not a clinical diagnostic tool or biomarker:** Resting-state EEG differences in small public cohorts cannot be separated from antipsychotic medication, illness state, jaw/temporalis EMG below 45 Hz, or acquisition-site confounds. Tangent-space features $(i, j)$ live in whitened space (not raw pairwise connectivity) and are interpreted at channel/region level only.
3. **Unverifiable private Kaggle notebook:** A notebook run on a co-author's Kaggle account was inaccessible (HTTP 403) during the audit (`AUDIT.md`).

---

## Datasets (Not Committed to Repository)

Download the two public datasets from their official academic archives into a local folder outside this repo, then set the `DATA_ROOT` environment variable:

| Dataset | Official Source | Subjects (HC / SZ) | Channels | Rate | Epoch | Epochs | Local Folder under `DATA_ROOT` |
|---|---|---|---:|---:|---:|---:|---|
| **Dataset-1: Moscow (MAEDS)** | [Moscow Research Institute of Psychiatry (2003)](http://brain.bio.msu.ru/eeg_schizophrenia.htm) | 39 / 45 (84) | 16 | 128 Hz | 20 s | 252 | `$DATA_ROOT/moscow/{norm,sch}/*.eea` |
| **Dataset-2: Poland (RepOD)** | [Olejarczyk & Jernajczyk (2017), doi:10.18150/repod.0107441](https://doi.org/10.18150/repod.0107441) | 14 / 14 (28) | 19 | 250 Hz | 16 s | 1,790 | `$DATA_ROOT/poland/{h01..h14,s01..s14}.edf` |

Please cite the original dataset publications:
- Moscow Research Institute of Psychiatry (2003). *EEG Dataset for Schizophrenia Research.* http://brain.bio.msu.ru/eeg_schizophrenia.htm
- Olejarczyk E, Jernajczyk W (2017). *EEG in schizophrenia.* RepOD, V1. https://doi.org/10.18150/repod.0107441. Related article: Olejarczyk E, Jernajczyk W (2017). Graph-based analysis of brain connectivity in schizophrenia. *PLoS ONE* 12(11): e0188629.

---

## Repository Contents

| File / Folder | Purpose |
|---|---|
| `utils.py` | Shared leak-free loaders, `CSPRGPipeline`, MLP/baselines, subject-wise CV, bootstrap CIs, explainability, 300-dpi plots, and `self_test()` assertions |
| `run_moscow.py` | End-to-end Stages 1b–3 runner for Dataset-1 (Moscow) |
| `run_poland.py` | End-to-end Stages 1b–3 runner for Dataset-2 (Poland/RepOD) |
| `make_summary_and_tables.py` | Verifies every saved CSV/figure, recomputes metrics from raw predictions to `< 1e-9`, and generates `results/summary.md` + `results/fig_old_vs_new_comparison.png` |
| `results/moscow/`, `results/poland/` | Saved fold assignments, epoch & subject predictions, CSV + LaTeX tables, and 300-dpi figures |
| `results/summary.md` | Programmatically generated OLD (leaky) vs NEW (subject-wise) comparison across all tables & figures |
| `AUDIT.md` | Stage 1a forensic audit of legacy notebooks, exact leakage counts, and raw-data discoveries |
| `RESEARCH_LOG.md` | Plain-language record of every decision, numerical fix, and unexpected finding |
| `EVIDENCE.md` | Claim-by-claim evidence matrix (what the numbers + CIs support and do NOT support) |
| `ERRATUM.md` | Item-by-item map of invalidated manuscript tables/figures and their verified replacements |
| `METHODOLOGY_IMPROVEMENT.md` | Leak-free multi-band Riemannian (`1–45 Hz`) & subject-balanced methodology upgrades (`improve/methodology`) |
| `utils_improved.py`, `run_improved.py`, `run_improved_m6_epoch.py`, `make_improved_report.py` | Improved multi-band pipeline (M1–M6), EMG-free `1–30 Hz` check, 5×5 spectral-spatial analysis, and verified `results/improved/` reports |
| `NOVELTY_REPORT.md` | Four leak-free novelty extensions (N1–N4): scale-invariant `Corr-RG` vs power, cross-site transfer paradox (`Moscow ↔ Poland`), `1–20 Hz` & non-temporal EMG stress tests, and conformal/selective abstention |
| `novelty_extensions.py`, `make_novelty_report.py` | Full N1–N4 experiment suite, provenance verifications (`< 1e-9`), LaTeX tables, and 300-dpi figures under `results/novelty/` |
| `requirements.txt` | Pinned Python 3.12 package versions used to produce all saved results |
| `legacy_leaky_cv/` | Original 7 notebooks archived untouched with a superseded notice |

---

## Reproducing All Results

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

# 4. Run Dataset-1 (Moscow) and Dataset-2 (Poland) full pipelines (Stages 1b-3)
python run_moscow.py
python run_poland.py

# 5. Verify numeric provenance and regenerate cross-dataset summary & comparison plot
python make_summary_and_tables.py
```

---

## Contact

Md. Jewel Rana (`mfz26008@adab.umpsa.edu.my`). Corresponding author of the manuscript: Amel Ksibi (`amelksibi@pnu.edu.sa`).
