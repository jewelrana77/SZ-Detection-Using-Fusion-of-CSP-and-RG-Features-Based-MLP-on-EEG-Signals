# Legacy Notebooks (Superseded — Subject Leakage)

> **SUPERSEDED — DO NOT USE FOR REPORTING OR DIAGNOSTIC EVALUATION.**

The seven notebooks in this folder are the untouched original notebooks from `main` (commit `3aa3e26`). They are preserved here strictly for transparency and provenance.

## Why these notebooks are superseded

As documented in [`../AUDIT.md`](../AUDIT.md) and [`../ERRATUM.md`](../ERRATUM.md):

1. Every 5-fold cross-validation loop split individual **epochs** randomly across folds via `StratifiedKFold(n_splits=5, shuffle=True, random_state=42)` instead of splitting by **subject** (`group_array` was created and never used).
   - **Dataset-1 (Moscow):** 95.24% (240/252) of test epochs belonged to a subject also present in that fold's training set.
   - **Dataset-2 (Poland/RepOD):** 100.00% (1,790/1,790) of test epochs belonged to a subject also present in that fold's training set.
2. Three 80/20 notebooks (`csp_rieman_combination_data2.ipynb`, `csp_riemann_combination_data3.ipynb`, `CSP_riemann.ipynb`) additionally fitted CSP and Riemannian Tangent Space on the **entire dataset before** splitting into train and test.
3. Multiple code-versus-manuscript discrepancies were found (swapped dataset filenames, Poland 0.5–124.5 Hz filter without average referencing, missing `StandardScaler`, missing callbacks/L2/BatchNorm, OAS covariance vs. reported sample covariance, and Dataset-2 KNN confusion matrix reported as MLP).
4. Dataset-3 (ASZED) is completely excluded from the corrected study.

Use the corrected subject-wise scripts (`utils.py`, `run_moscow.py`, `run_poland.py`) in the repository root instead.
