# Erratum & Correction Map (`ERRATUM.md`)

**Branch:** `fix/subject-wise-cv` (previous `main` commit `3aa3e26` preserved untouched; legacy notebooks moved untouched to `legacy_leaky_cv/`).  
**Scope:** Complete item-by-item inventory of every methodological error, discrepancy, invalidated table, and invalidated figure from the earlier submission of *Schizophrenia Detection Using Fusion of CSP and RG Features Based MLP on EEG Signals* (Frontiers in Neuroscience), paired with the verified replacement artifacts. **Dataset-3 (ASZED)** has been completely excluded from the corrected study.

---

## 1. Root Cause Summary

1. **Subject leakage in cross-validation (Associate Editor finding, confirmed):** Every legacy 5-fold notebook split individual **epochs** randomly via `StratifiedKFold(n_splits=5, shuffle=True, random_state=42)`, ignoring `group_array`. As verified on the official raw files:
   - **Dataset-1 (Moscow, 84 subjects, 252 epochs):** **240 / 252 test epochs (95.24%)** belonged to a subject also present in that fold's training set.
   - **Dataset-2 (Poland/RepOD, 28 subjects, 1,790 epochs):** **1,790 / 1,790 test epochs (100.00%)** belonged to a subject also present in that fold's training set.
   - **Stage 1c proof:** With randomly permuted subject labels (pure noise), the old random-epoch split still achieved **84.4% epoch BalAcc / 96.5% subject AUC (Moscow)** and **97.9% epoch BalAcc / 100.0% subject AUC (Poland)** via subject fingerprinting, whereas the corrected subject-wise split scored **49.8% / 50.7% (Moscow)** and **49.7% / 49.0% (Poland)** (chance).
2. **Additional leakage & bugs in legacy notebooks (`AUDIT.md`):**
   - Pre-split CSP and Tangent Space fitting on the full dataset in the three 80/20 notebooks (`csp_rieman_combination_data2.ipynb` Cell 20, `csp_riemann_combination_data3.ipynb` Cell 22, `CSP_riemann.ipynb` Cell 27) and LDA cell (`dataset_1_poland_csp_rg_combine.ipynb` Cell 17).
   - Keras `validation_split=0.10` class-order bug in `CSP_riemann_dataset_1_final.ipynb` Cell 30 (produced a 100%-SZ validation split with 0 HC epochs).
   - Legacy `h12.edf` channel-order scrambling bug on Dataset-2 (Poland): `h12.edf` has a different EDF channel order than the other 27 subjects and was never reordered before array stacking.
   - Broken ROC code (`ValueError` shape mismatch) in all three `*_final.ipynb` MLP cells.
   - Incorrect CSP pattern indexing (`[:, i]` instead of `[:n_components, :]`) in `dataset_1_poland_csp_rg_combine.ipynb` Cell 17.
   - Hyperparameter ablations (Manuscript Tables 11–13) tuned directly on leaky reporting folds without nested CV.
3. **Code vs. README vs. Manuscript contradictions (`AUDIT.md` Section 6):**
   - **Swapped notebook filenames** in previous `README.md` (`CSP_riemann_dataset_1_final.ipynb` was Poland, not Moscow; `csp_rg_dataset_2_final.ipynb` was Moscow, not Poland).
   - **Missing claimed repository files:** `evaluation/subject_level_evaluation.py`, `results/*.csv`, `requirements.txt`, `CITATION.cff`, and `LICENSE` did not exist on `main`.
   - **Dataset-2 MLP vs. KNN confusion-matrix mismatch:** Manuscript Figure 12(a) ("MLP") and Table 9 ("MLP") reported `[[803, 4], [3, 980]]` (99.61%, Prec 99.60±0.66), which matches Cell 21 (`KNeighborsClassifier`) in `CSP_riemann_dataset_1_final.ipynb` digit-for-digit rather than the MLP cells.
   - **Unimplemented manuscript claims:** Fisher ratio feature selection $J(f)$ (Sections 3.3.1–3.3.2, 3.5) was never implemented; pure sample covariance (`scm`) is non-SPD on average-referenced EEG and Poland `s14.edf` flat-channel epochs (all legacy notebooks used OAS shrinkage); legacy Poland notebook used 0.5–124.5 Hz with no average reference; legacy notebooks had no `StandardScaler`, no BatchNorm/L2/callbacks, and used non-default `class_weight='balanced'` baselines.
   - **Unverifiable external notebook:** The private Kaggle notebook `nusrattasnim09/cse-mlp-sx` could not be inspected (HTTP 403 under local `~/.kaggle/kaggle.json`).

---

## 2. Item-by-Item Erratum Map (Manuscript Tables, Figures & Sections)

| Previous Manuscript Item | Issue Identified | Action Required | Verified Replacement Artifact(s) on `fix/subject-wise-cv` |
|---|---|---|---|
| **Dataset-3 (ASZED)** (throughout text, Tables 1, 3, 5–7, 10, 14–16; Figs. 3, 13–14) | Excluded from corrected study; legacy notebook had file-index `groups_list` (0–1,931 not 0–152), 4–40 Hz filter, incomplete folds, and 5× single-fold CM extrapolation | **Remove entirely** | Excluded per study decision; archived in `legacy_leaky_cv/` + documented in `AUDIT.md` |
| **Table 1, Table 2, Table 5, Table 6, Table 7** (Dataset & Method settings) | Listed Dataset-3; claimed pure sample covariance (`scm`); Table 2 channel list conflicted with Section 3.1.2 prose; Section 3.3 claimed unimplemented Fisher $J(f)$; did not document `h12.edf` channel alignment or `s14.edf` flat channels | **Correct to match verified code** | `README.md`, `AUDIT.md`, `RESEARCH_LOG.md`, `utils.py` |
| **Table 8** (Dataset-1 Moscow: 7 classifiers) | Old leaky epoch-level accuracies (94.05%–99.60%; 95.24% leaked epochs); Section 4.1 prose (`STD=0.00`) contradicted Table 8 (`STD=0.55`) | **Replace completely** with subject-level (primary) + LOSO + epoch-level tables | `results/moscow/metrics_subject_5fold.{csv,tex}`, `metrics_subject_loso.{csv,tex}`, `metrics_epoch_5fold.{csv,tex}`, `results/summary.md` |
| **Table 9** (Dataset-2 Poland: 7 classifiers) | Old leaky epoch-level accuracies (99.10%–99.61%; 100% leaked epochs); MLP row matched legacy KNN Cell 21; CI half-width equaled raw SD | **Replace completely** with subject-level (primary) + LOSO + epoch-level tables | `results/poland/metrics_subject_5fold.{csv,tex}`, `metrics_subject_loso.{csv,tex}`, `metrics_epoch_5fold.{csv,tex}`, `results/summary.md` |
| **Table 10** (Dataset-3 ASZED) | Excluded dataset; prior reporting errors + incomplete legacy notebook | **Remove** | Excluded |
| **Tables 11, 12, 13** (Optimizer, Depth, Dropout ablations) | Tuned on leaky reporting folds (no nested CV); code absent from repository | **Remove / mark invalidated** | Documented in `AUDIT.md` & `RESEARCH_LOG.md` |
| **Table 14** (CSP-only vs RG-only vs Fused ablation) | Old leaky numbers (Moscow 87.70/97.62/99.60%; Poland 81.28/99.50/99.61%); no paired statistical testing | **Replace completely** (note: Fused no longer beats RG-only on either dataset!) | `results/{moscow,poland}/ablation_metrics_subject.{csv,tex}`, `ablation_paired_bootstrap.{csv,tex}` |
| **Tables 15 & 16** (Literature comparison) | Compared leaky 99.6% numbers against subject-wise studies | **Update** with corrected subject-level 10×5-fold & LOSO numbers and remove ASZED | Derived from `results/{moscow,poland}/metrics_subject_{5fold,loso}.csv` |
| **Figure 10** (Dataset-1 Moscow confusion matrices) | Leaky epoch counts (`[[116,1],[0,135]]` did not match any notebook cell) | **Replace** at 300 dpi | `results/moscow/figures/fig_cm_subject_5fold.png`, `fig_cm_subject_loso.png`, `fig_cm_epoch_5fold.png` |
| **Figure 11** (Train/val loss curves) | Derived from leaky epoch-level validation splits | **Remove / replace** with leak-free diagnostic & ROC plots | `results/{moscow,poland}/figures/fig_roc_subject_{5fold,loso}.png`, `fig_leakage_diagnostic.png` |
| **Figure 12** (Dataset-2 Poland confusion matrices) | Leaky epoch counts; panel 12(a) "MLP" was legacy KNN Cell 21 | **Replace** at 300 dpi | `results/poland/figures/fig_cm_subject_5fold.png`, `fig_cm_subject_loso.png`, `fig_cm_epoch_5fold.png` |
| **Figure 13** (Dataset-3 ASZED confusion matrices) | Excluded dataset | **Remove** | Excluded |
| **Figure 14** (Accuracy bar chart across models) | Plotted leaky 99.6% accuracies + ASZED | **Replace** at 300 dpi | `results/fig_old_vs_new_comparison.png` |
| **New Analyses (Stages 1c, 2, 3)** | Absent from previous manuscript | **Add** diagnostic, sensitivity, and explainability tables & 300-dpi figures | `results/{moscow,poland}/leakage_diagnostic*`, `sensitivity_*`, `explainability_*`, `figures/fig_{leakage_diagnostic,csp_topomaps,perm_importance,region_ablation,shap_groups}.png` |

---

## 3. Headline Number Shift (OLD Leaky vs. NEW Subject-Wise Primary)

Every NEW figure below is computed directly from `results/{moscow,poland}/subject_predictions.csv` (see `results/summary.md` for all 8 metrics and all 7 classifiers):

| Dataset | Model | OLD Leaky Epoch Acc (%) | NEW 10×5-fold Subj BalAcc (%) [95% CI] | NEW 10×5-fold Subj AUC (%) [95% CI] | NEW LOSO Subj BalAcc (%) [95% CI] | NEW LOSO Subj AUC (%) [95% CI] |
|---|---|---:|---:|---:|---:|---:|
| **Dataset-1: Moscow** ($N=84$) | **MLP (proposed)** | 99.60 | **77.4 ± 4.1 [71.1, 83.4]** | **84.8 ± 3.8 [77.6, 91.3]** | **88.2 [80.9, 95.0]** | **90.3 [82.7, 96.6]** |
| **Dataset-1: Moscow** ($N=84$) | **XGBoost (best baseline)** | 95.64 | **83.3 ± 1.9 [76.4, 89.7]** | **91.1 ± 1.1 [85.2, 96.1]** | **89.0 [81.5, 95.0]** | **94.1 [88.8, 98.2]** |
| **Dataset-2: Poland** ($N=28$) | **MLP (proposed)** | 99.61 | **77.5 ± 4.8 [66.1, 88.2]** | **86.7 ± 2.9 [74.1, 96.4]** | **78.6 [64.3, 92.9]** | **83.7 [67.3, 96.9]** |
| **Dataset-2: Poland** ($N=28$) | **CatBoost (best baseline)** | 99.33 | **82.9 ± 4.1 [70.7, 93.2]** | **89.0 ± 2.2 [75.7, 98.0]** | **82.1 [67.9, 92.9]** | **87.2 [71.4, 98.5]** |
| **Dataset-2: Poland** ($N=28$) | **KNN (old Fig. 12a match)** | 99.18 / 99.61 | **63.6 ± 4.4 [48.6, 78.6]** | **74.6 ± 4.6 [56.7, 91.2]** | **57.1 [39.3, 75.0]** | **76.5 [56.6, 92.9]** |
