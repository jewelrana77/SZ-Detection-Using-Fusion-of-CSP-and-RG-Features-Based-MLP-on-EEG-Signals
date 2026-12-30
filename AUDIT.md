# Stage 1a Forensic Audit Report (`AUDIT.md`)

**Repository:** `jewelrana77/SZ-Detection-Using-Fusion-of-CSP-and-RG-Features-Based-MLP-on-EEG-Signals`  
**Audited commit on `main`:** `3aa3e26` (`Add README for schizophrenia detection project`)  
**Working branch:** `fix/subject-wise-cv` (`main` untouched)  
**Scope note:** All seven notebooks currently in the repository were audited against `README.md` and `Manuscript.TEX` (including Figures 9–13 and Tables 1–16). Per your instruction, **Dataset-3 (ASZED)** will be completely excluded from all new analyses in Stages 1b–3, but its existing notebooks are documented below so nothing in the repository audit is swept under the rug.

---

## 1. Executive Summary

1. **Confirmed subject leakage in every notebook:** The Associate Editor's finding is 100% confirmed. Every 5-fold cross-validation loop in the repository splits individual **epochs** randomly with `StratifiedKFold(n_splits=5, shuffle=True, random_state=42)` instead of splitting by **subject**. Every notebook actually creates a `group_array` (or `groups_list`) variable and then **never uses it**.
2. **Quantified old-split subject leakage:**
   - **Dataset-1 (Moscow, 84 subjects, 3 epochs/subject, 252 epochs):** **240 / 252 test epochs (95.24%)** belong to a subject who also appears in that fold's training set (exact, independent of file order within HC/SZ). Under the 80/20 holdout notebooks, **48 / 51 test epochs (94.12%)** leak.
   - **Dataset-2 (Poland/RepOD, 28 subjects, ~58–70 epochs/subject, 1,790 epochs):** **1,790 / 1,790 test epochs (100.00%)** belong to a subject who also appears in that fold's training set (all 28 subjects appear in both train and test in every fold). Under the 80/20 holdout notebooks, **358 / 358 test epochs (100.00%)** leak.
   - **Dataset-3 (ASZED, 153 subjects, 17,795 epochs, excluded from new runs):** Virtually ~100% of test epochs share their subject (and even their exact recording phase file) with training epochs; additionally, its unused `groups_list` used **EDF file index (0–1,931)** rather than `subject_id` (0–152).
3. **Additional leakage bugs found in the repository:**
   - **Pre-split CSP + Tangent Space fitting:** In three 80/20 notebooks (`csp_rieman_combination_data2.ipynb` Cell 20, `csp_riemann_combination_data3.ipynb` Cell 22, `CSP_riemann.ipynb` Cell 27), `CSP.fit_transform(X, y)` (using all labels `y`) and `TangentSpace.fit_transform(...)` are fitted on the **entire dataset before** `train_test_split`. The same happens for LDA in `dataset_1_poland_csp_rg_combine.ipynb` Cell 17.
   - **Inner validation leakage:** In the MLP validation-curve cells (`CSP_riemann_dataset_1_final.ipynb` Cell 28, `csp_rg_dataset_2_final.ipynb` Cell 27, `csp_rg_dataset_3_final.ipynb` Cell 30), CSP and Tangent Space are fitted on all of `X_train` *before* splitting out `X_val`, and `X_val` is split randomly by epoch rather than by subject.
   - **Keras `validation_split=0.10` class-order bug:** In `CSP_riemann_dataset_1_final.ipynb` Cell 30, Keras takes the *last* 10% of `X_train` before shuffling. Because `data_array` stacks all HC epochs first and all SZ epochs second, the validation split in every single fold contains **0 HC epochs and 143 SZ epochs**.
   - **Hyperparameter selection on reporting folds:** Manuscript Tables 11–13 explicitly tune optimizer, block depth, and dropout rate on the same 5-fold CV folds used for reporting (no nested CV or separate holdout set).
4. **Severe code vs. README vs. manuscript contradictions (must be resolved before Stage 1b):**
   - **Swapped notebook filenames** in `README.md` (`dataset_1_final` is actually Poland/Dataset-2; `dataset_2_final` is actually Moscow/Dataset-1).
   - **Missing files** claimed by `README.md`, Manuscript, and Author Response (`evaluation/subject_level_evaluation.py`, `results/*.csv`, `requirements.txt`, `CITATION.cff`, `LICENSE` do not exist in the repo).
   - **Preprocessing mismatch:** Poland notebook filters at **0.5–124.5 Hz with NO average reference** (manuscript claims 0.5–63.5 Hz + average reference + mean normalization); ASZED notebook filters at **4–40 Hz with NO average reference**.
   - **Covariance estimator mismatch:** Every notebook uses **OAS shrinkage** (`Covariances(estimator='oas')`), whereas Manuscript Table 5 and Eq. (1) claim **sample covariance**.
   - **Missing `StandardScaler`:** No notebook applies `StandardScaler` (or any scaling), contradicting Manuscript Table 5, Section 3.5, Reviewer 2 response #4, and `README.md`.
   - **MLP architecture & callbacks mismatch:** Manuscript Figure 9 and Table 5 describe BatchNorm + L2(0.001) + Dropout(0.3) + `EarlyStopping(patience=15)` + `ReduceLROnPlateau(factor=0.5)`. Every notebook in the repo uses a simpler MLP (`Dense(128) -> Dropout(0.2) -> Dense(64) -> Dense(2)`) trained for a fixed 50 epochs with **no** BatchNorm, **no** L2, and **no** callbacks.
   - **Baseline hyperparameters & class weighting mismatch:** Manuscript claims default untuned parameters and no class weighting; notebooks actually pass non-default settings and `class_weight='balanced'` / `auto_class_weights='Balanced'`.
   - **Reported manuscript numbers do not match the uploaded notebooks** in several critical places — most notably on Dataset-2 (Poland), **Manuscript Figure 12(a) ("MLP") and Table 9 ("MLP") contain the exact confusion matrix `[[803, 4], [3, 980]]` (99.61%) produced by Cell 21 (`KNeighborsClassifier`)** in `CSP_riemann_dataset_1_final.ipynb`, not by the MLP cells!
   - **Missing ablation & ROC code:** None of the code for Tables 11–14 exists in the repo, and the ROC calculation in all three `*_final.ipynb` MLP cells crashes with a `ValueError`.
   - **Private notebook run on a co-author's Kaggle account, not yet inspected:** Attempting `kernels_pull` via the local `~/.kaggle/kaggle.json` returned HTTP 403 Forbidden (local `kaggle.json` is authenticated as another account). Because the manuscript's BatchNorm/L2/EarlyStopping MLP and ablation code are missing from GitHub, it is currently **unverifiable** whether that private notebook used the test fold as `validation_data` for `EarlyStopping`/`ReduceLROnPlateau`.

---

## 2. Repository Inventory & Swapped Dataset Mapping

| File in repo | Actual dataset loaded | Actual protocol in code | What `README.md` claims | Contradiction? |
|---|---|---|---|---|
| `CSP_riemann_dataset_1_final.ipynb` | **Poland (RepOD)** — `dataverse_files/*.edf`, 14 HC / 14 SZ, 19 ch, 250 Hz, 16 s, 1,790 epochs (Manuscript **Dataset-2**) | Epoch-level 5-fold `StratifiedKFold` (fused CSP+RG: 6 baselines + 4 MLP cells) | "Dataset-1 (Moscow): CSP and Riemannian features, fusion, MLP and baselines" | **YES — swapped dataset!** |
| `csp_rg_dataset_2_final.ipynb` | **Moscow (MAEDS)** — `data_2/norm/*.eea`, `data_2/sch/*.eea`, 39 HC / 45 SZ, 16 ch, 128 Hz, 20 s, 252 epochs (Manuscript **Dataset-1**) | Epoch-level 5-fold `StratifiedKFold` (fused CSP+RG: 6 baselines + 3 MLP cells) | "Dataset-2 (Poland): same pipeline" | **YES — swapped dataset!** |
| `csp_rg_dataset_3_final.ipynb` | **ASZED** — `data_3/{healthy,patient}/*/*/*.edf`, 1,932 files, 20 ch, 256 Hz, 1 s, 17,795 epochs (Manuscript **Dataset-3**) | Epoch-level 5-fold `StratifiedKFold` (incomplete runs; Cells 15 & 26 multiply 1 fold's CM by 5!) | "Dataset-3 (ASZED): same pipeline" | **YES — incomplete + extrapolated CMs!** |
| `csp_rieman_combination_data2.ipynb` | **Moscow (MAEDS)** — 252 epochs | Single 80/20 epoch-level `train_test_split` (fused CSP+RG only; MLP leaks before split) | "CSP-only, RG-only and fused feature experiments for Datasets 2 and 3" | **YES — Moscow (not Poland), fused only (no CSP/RG ablation)!** |
| `csp_riemann_combination_data3.ipynb` | **ASZED** — 17,795 epochs | Single 80/20 epoch-level `train_test_split` (fused CSP+RG only; MLP leaks before split) | "CSP-only, RG-only and fused feature experiments for Datasets 2 and 3" | **YES — fused only (no CSP/RG ablation)!** |
| `CSP_riemann.ipynb` | **Poland (RepOD)** — 1,790 epochs (stale cells 29–75 show 864 test samples) | Mixed: 5-fold `StratifiedKFold` (Cells 16, 19), 80/20 `train_test_split` (Cells 18, 22–27), CSP-only (`n_components=4`) vs RG-only (Cells 29–75, no MLP) | "Earlier development notebooks" | Partially matches, but stale outputs and no MLP ablation |
| `dataset_1_poland_csp_rg_combine.ipynb` | **Poland (RepOD)** — `/kaggle/input/schizophenia-poland/dataset_poland/*.edf`, 1,790 epochs | Epoch-level 5-fold `StratifiedKFold` MLP with fixed ROC plot (Cell 16) + full-data CSP plot/LDA (Cell 17, crashed) | "Earlier development notebooks" | Runs on Kaggle mirror path |
| `evaluation/subject_level_evaluation.py` | **MISSING** | Does not exist | Listed in README, Manuscript Section 3.6, and Editor reply | **YES — missing file** |
| `results/fold_assignment_*.csv`, `results/epoch_predictions_*.csv` | **MISSING** | Directory does not exist | Listed in README, Manuscript Data Availability, and Editor reply | **YES — missing directory/files** |
| `requirements.txt`, `CITATION.cff`, `LICENSE` | **MISSING** | Do not exist | Referenced in README | **YES — missing files** |

---

## 3. Exact Location of the Data Split & Why Subjects Leak

### 3.1 Exact Files, Cells, and Code

In **every** 5-fold cross-validation notebook, the authors first stack all subjects' epochs into a single 3D array `data_array` (shape `(n_epochs, n_channels, n_samples)`) and a 1D label array `label_array` (shape `(n_epochs,)`). They also construct `group_array` (one integer per file/subject), and then **completely ignore `group_array`** when splitting:

1. **Dataset-1 (Moscow) — `csp_rg_dataset_2_final.ipynb`**
   - **Cell 9–10 (unused group IDs):**
     ```python
     groups_list = [[i]*len(j) for i, j in enumerate(data_list)]
     data_array = np.vstack(data_list)   # (252, 16, 2560)
     label_array = np.hstack(label_list) # (252,)
     group_array = np.hstack(groups_list)# (252,) -- NEVER USED!
     ```
   - **Cell 11 (unused leaky 80/20 split):**
     ```python
     X_train, X_test, y_train, y_test = train_test_split(data_array, label_array, test_size=0.2, random_state=42)
     ```
   - **Cells 14 (LR), 16 (RF), 18 (SVM), 20 (KNN), 22 (XGBoost), 24 (CatBoost), 26 (MLP), 27 (MLP+val), 28 (MLP+curves):**
     ```python
     skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
     for fold_idx, (train_idx, test_idx) in enumerate(skf.split(data_array, label_array)):
     ```
   - *(Note: Cells 26–28 wrap the same call as `skf.split(X, y)` inside `csp_rg_deep_learning_cv(data_array, label_array)`.)*

2. **Dataset-2 (Poland/RepOD) — `CSP_riemann_dataset_1_final.ipynb`**
   - **Cell 10–11 (unused group IDs):** Same pattern (`data_array` shape `(1790, 19, 4000)`, `group_array` never used).
   - **Cell 12 (unused leaky 80/20 split):** `train_test_split(data_array, label_array, test_size=0.2, random_state=42)`.
   - **Cells 15 (LR), 17 (RF), 19 (SVM), 21 (KNN), 23 (XGBoost), 25 (CatBoost), 27–30 (MLP variants):**
     ```python
     skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
     for fold_idx, (train_idx, test_idx) in enumerate(skf.split(data_array, label_array)):
     ```
   - **Same bug in `dataset_1_poland_csp_rg_combine.ipynb` Cell 16** and **`CSP_riemann.ipynb` Cells 12, 16, 19, 27**.

3. **Dataset-3 (ASZED, audited for completeness) — `csp_rg_dataset_3_final.ipynb`**
   - **Cell 9–10:** Creates `groups_list` from file index (wrong; see Section 5.4), does not filter it in Cell 10, never builds `group_array`.
   - **Cells 14, 17, 19, 21, 23, 25, 28, 30:** All use `StratifiedKFold(n_splits=5, shuffle=True, random_state=42)` on `(data_array, label_array)`.

4. **80/20 holdout notebooks (`csp_rieman_combination_data2.ipynb` Cells 11, 20; `csp_riemann_combination_data3.ipynb` Cells 13, 22):**
   - Split epochs randomly with `train_test_split(..., test_size=0.2, random_state=42)`, ignoring `group_array`.

### 3.2 Plain-Language Explanation of Why Subjects Leak

Each person's resting-state EEG has a highly distinctive individual "fingerprint" (electrode-scalp impedances, skull geometry, dominant alpha peak frequency, resting spatial covariance pattern) that remains very stable across consecutive 16 s or 20 s segments recorded in the same session.

`StratifiedKFold` knows only each epoch's diagnosis label (`0 = HC` or `1 = SZ`), not which person it came from. When it shuffles epochs across 5 folds, roughly 80% of a subject's epochs go into the training fold and 20% go into the test fold. Because every epoch from that person has the same diagnosis label, a classifier — especially covariance/tangent-space geometry or KNN/MLP — can score 98–100% simply by recognizing **which known subject** a test epoch belongs to, rather than learning EEG patterns that separate **unseen** SZ patients from **unseen** healthy controls.

---

## 4. Exact Percentage of Leaked Test Epochs in the Old Split

For each fold, a test epoch is counted as **leaked** if its `subject_id` also appears in that fold's training set.

| Dataset | Old split protocol | Total test epochs (pooled 5 folds) | Leaked test epochs | % of test epochs leaked | Per-fold breakdown |
|---|---|---|---|---|---|
| **Dataset-1: Moscow** (84 subjects × 3 epochs = 252) | `StratifiedKFold(5, shuffle=True, random_state=42)` | 252 | **240 / 252** | **95.24%** | Fold 1: 48/51 (94.12%); Fold 2: 48/51 (94.12%); Fold 3: 47/50 (94.00%); Fold 4: 47/50 (94.00%); Fold 5: 50/50 (100.00%). Only 4 of 84 subjects (12 epochs) had all 3 epochs land in a single test fold by chance. |
| **Dataset-1: Moscow** | `train_test_split(test_size=0.2, random_state=42)` | 51 | **48 / 51** | **94.12%** | Single holdout split (`csp_rieman_combination_data2.ipynb`). |
| **Dataset-2: Poland (RepOD)** (28 subjects, 1,790 epochs; ~57.6 HC / ~70.2 SZ epochs per subject) | `StratifiedKFold(5, shuffle=True, random_state=42)` | 1,790 | **1,790 / 1,790** | **100.00%** | Every subject has dozens of 16 s epochs; probability that a subject with $m \ge 30$ epochs has zero epochs in a 4/5 training fold is $0.2^{30} \approx 1.1 \times 10^{-21}$. Every one of the 28 subjects appears in **both** train and test in all 5 folds. *(Exact per-subject epoch counts will be verified from raw EDFs once `DATA_ROOT` is provided.)* |
| **Dataset-2: Poland (RepOD)** | `train_test_split(test_size=0.2, random_state=42)` | 358 | **358 / 358** | **100.00%** | Single holdout split (`CSP_riemann.ipynb`). |
| **Dataset-3: ASZED** *(excluded from new runs)* | `StratifiedKFold(5, shuffle=True, random_state=42)` | 17,795 | ~17,795 | **~100%** | 153 subjects across 1,932 EDF files (~116 epochs/subject on average); exact count requires raw subject mapping. |

*Verification note for Moscow:* Because every Moscow subject contributes **exact** 3 epochs and `data_array` concatenates 39 HC subjects (117 epochs) followed by 45 SZ subjects (135 epochs), `StratifiedKFold(5, shuffle=True, random_state=42)` produces the exact same index assignment regardless of filename order inside `norm/` or `sch/`. Hence **240 / 252 (95.24%)** is exact.

---

## 5. Audit of Other Leakage Sources & Implementation Bugs

### 5.1 CSP, Riemannian Mean, or Scaler Fitted Outside the Training Fold
- **Inside the three `*_final.ipynb` notebooks and `dataset_1_poland_csp_rg_combine.ipynb`:**
  - `CSP.fit_transform(X_train, y_train)`, `Covariances(estimator='oas').fit_transform(X_train)`, and `TangentSpace().fit(cov_train, y_train)` are called *inside* the CV loop on `X_train`. **However**, because `X_train` contains epochs from 95.24%–100% of the test subjects, both the CSP spatial filters and the Riemannian geometric mean $G$ still indirectly learn from the test subjects.
  - **No `StandardScaler` exists anywhere in any of the 7 notebooks** (directly contradicting Manuscript Table 5 and `README.md`).
  - **Inner validation leakage:** In `CSP_riemann_dataset_1_final.ipynb` Cell 28, `csp_rg_dataset_2_final.ipynb` Cell 27, and `csp_rg_dataset_3_final.ipynb` Cell 30, CSP and Tangent Space are fitted on **all** of `X_train` before `StratifiedShuffleSplit` carves out `(X_val, y_val)` from `X_train_combined`, so `X_val` is leaked into both CSP (supervised!) and Tangent Space fitting, and epochs of the same subject appear in both `X_train_new` and `X_val`.
- **SEVERE pre-split leakage in the 80/20 MLP notebooks:**
  - `csp_rieman_combination_data2.ipynb` **Cell 20** (Moscow), `csp_riemann_combination_data3.ipynb` **Cell 22** (ASZED), and `CSP_riemann.ipynb` **Cell 27** (Poland) all execute:
    ```python
    X_csp = csp.fit_transform(X, y)          # FITTED ON FULL DATASET INCLUDING TEST LABELS!
    cov_matrices = cov_estimator.fit_transform(X)
    ts_features = ts_mapper.fit_transform(cov_matrices)  # RIEMANNIAN MEAN ON FULL DATASET!
    combined_features = np.hstack([X_csp, ts_features])
    X_train, X_test, y_train, y_test = train_test_split(combined_features, y, test_size=0.2, random_state=42)
    ```
  - Similarly, `dataset_1_poland_csp_rg_combine.ipynb` **Cell 17** fits `CSP` on the entire dataset `(data_array, label_array)` before splitting `X_csp` into train/test for LDA.

### 5.2 Early Stopping / `ReduceLROnPlateau` / `restore_best_weights` Using Test Fold as Validation Data
- **In all 7 notebooks on GitHub:** None of `EarlyStopping`, `ReduceLROnPlateau`, or `restore_best_weights` appear anywhere in the code! Every MLP trains for a fixed 50 epochs (or 10 epochs in `CSP_riemann.ipynb` Cell 27). None of the GitHub notebooks pass `(X_test, y_test)` into `validation_data`.
- **Severe Keras `validation_split=0.10` bug in `CSP_riemann_dataset_1_final.ipynb` Cell 30:** Passing `validation_split=0.10` to `model.fit(X_train_combined, y_train, ...)` causes Keras to slice the **last 10% of rows** before shuffling. Because `data_array` is sorted with all 807 HC epochs followed by all 983 SZ epochs and `StratifiedKFold` returns sorted indices, the validation set in every fold has **0 HC and 143 SZ epochs** (causing accuracy to drop to 97.26% with 47 SZ false negatives).
- **Unverifiable external code:** Manuscript Table 5, Section 3.5, and Figure 9 explicitly specify `EarlyStopping(patience=15)` and `ReduceLROnPlateau(factor=0.5)`, which are absent from GitHub. Because a private notebook run on a co-author's Kaggle account could not be downloaded (HTTP 403), we **cannot verify** whether the code that generated the manuscript's MLP results used the test fold as `validation_data` for those callbacks.

### 5.3 Hyperparameters Chosen on the Reporting Folds
- **Confirmed by Manuscript Section 4.4 (Tables 11–13) and Section 5.1 (Limitations, point 7):** Eight optimizers, four block depths (2, 4, 6, 8), and four dropout rates (0.1–0.4) were evaluated on the **same 5-fold reporting splits** and the best-performing settings (Adam, 2/4 blocks, dropout 0.3) were chosen directly from those reporting results without nested CV.
- **Baseline hyperparameter tuning:** The `*_final.ipynb` cells explicitly contain comments `# Evaluate ... with optimized parameters` and use non-default hyperparameters (`max_depth=8`, `n_estimators=200`, `class_weight='balanced'`, `weights='distance'`, `subsample=0.8`, `colsample_bytree=0.8`, `learning_rate=0.03`, `auto_class_weights='Balanced'`), contradicting the manuscript's statement that baselines were evaluated with untuned library defaults.

### 5.4 `subject_id` Parsing Audit
- **Dataset-1 (Moscow — `csp_rg_dataset_2_final.ipynb`):** Each `.eea` file holds one subject's 1-minute recording (39 files in `norm/`, 45 in `sch/`). Cell 9 assigns `groups_list = [[i]*len(j) for i, j in enumerate(data_list)]`, which only happens to align 1-to-1 with subjects because there is 1 file per subject, but it relies on OS-dependent `glob.glob` order rather than parsing the true filename-based subject identifier (e.g., `S10W1`, `113W1`) — and `group_array` is never used.
- **Dataset-2 (Poland — `CSP_riemann_dataset_1_final.ipynb`):** Each `.edf` file holds one subject (`h01.edf`–`h14.edf`, `s01.edf`–`s14.edf`). Cell 2 parses class labels via fragile path splitting:
  ```python
  healthy_file_path = [i for i in data_file if 'h' in i.split('\\')[1]]
  patient_file_path = [i for i in data_file if 's' in i.split('\\')[1]]
  ```
  This breaks across OS path separators or nested directories (as seen in `dataset_1_poland_csp_rg_combine.ipynb` Cell 3 needing `i.split('/')[5]`), could double-match if a filename contained both `'h'` and `'s'`, does not record the real subject ID (`h01`..`s14`), and never uses `group_array`.
- **Dataset-3 (ASZED — `csp_rg_dataset_3_final.ipynb`, excluded from new runs):** **Incorrect `subject_id` parsing.** Cell 9 sets `groups_list = [[i]*len(j) for i, j in enumerate(data_list)]` where `i` is the **EDF file index (0–1,931)** across multiple sessions and phases per participant (e.g., `subject_102/2/Phase 1.edf` vs `Phase 2.edf`), NOT the 153 subject IDs (`subject_102`). Furthermore, Cell 10 filters out files with $\ne 20$ channels without filtering `groups_list`.

---

## 6. Complete Table of Contradictions: Code vs. `README.md` vs. Manuscript

| Topic | Manuscript (`Manuscript.TEX`) | `README.md` | Actual Repository Code |
|---|---|---|---|
| **Notebook-to-dataset mapping** | Dataset-1 = Moscow; Dataset-2 = Poland; Dataset-3 = ASZED | Maps `CSP_riemann_dataset_1_final.ipynb` → Moscow, `csp_rg_dataset_2_final.ipynb` → Poland | **Swapped!** `CSP_riemann_dataset_1_final.ipynb` loads Poland; `csp_rg_dataset_2_final.ipynb` loads Moscow |
| **CV protocol** | "Subject-independent 5-fold CV; all epochs of a subject in the same fold" | Same claim ("6, 6, 6, 6, 4 test subjects" for Poland) | Epoch-level `StratifiedKFold(5, shuffle=True, random_state=42)`; 95.24% (Moscow) and 100.00% (Poland) test epochs leak subjects |
| **Saved outputs & scripts** | Data Availability & Editor reply claim fold assignments, epoch predictions, and subject-level script are in repo | Lists `evaluation/subject_level_evaluation.py`, `results/*.csv`, `requirements.txt`, `CITATION.cff`, `LICENSE` | **None of these files or folders exist** in the repo |
| **Band-pass filter** | `0.5–63.5 Hz` on all three datasets (Table 5, Section 3.2) | `0.5–63.5 Hz` on all datasets | Moscow: `0.5–63.5 Hz`; **Poland: `0.5–124.5 Hz`** (`CSP_riemann_dataset_1_final.ipynb` Cell 3); **ASZED: `4–40 Hz`** (`csp_rg_dataset_3_final.ipynb` Cell 2) |
| **Re-referencing & signal normalization** | Average reference on all datasets (Table 5); "mean normalization" on Datasets 2 & 3 (Sections 3.1.2–3.1.3) | Average reference on all datasets | Moscow: `raw.set_eeg_reference()` (average ref); **Poland & ASZED: NO `set_eeg_reference()`, NO mean normalization** |
| **RG covariance estimator** | Sample covariance $\frac{1}{T-1}XX^\top$ (Table 5, Eq. 1) | Implies sample covariance | **OAS shrinkage** (`Covariances(estimator='oas')`) in every single notebook |
| **Feature scaling (`StandardScaler`)** | `StandardScaler` fitted on training folds only (Table 5, Section 3.5, Reviewer 2 #4) | `StandardScaler` fitted on training folds | **No `StandardScaler` anywhere** in any of the 7 notebooks |
| **Fisher feature selection $J(f)$** | Sections 3.3.1, 3.3.2, 3.5 describe selecting features via Fisher ratio $J(f)$ | Not mentioned | **Not implemented** anywhere; all 6 CSP + all $C(C+1)/2$ tangent features are used directly |
| **MLP architecture & callbacks** | `Dense(128, L2=0.001) -> BN -> Dropout(0.3) -> Dense(64, L2=0.001) -> BN -> Dropout(0.3) -> Dense(2, softmax)`; `EarlyStopping(patience=15)`; `ReduceLROnPlateau(factor=0.5)` (Table 5, Fig. 9) | Matches manuscript | `Dense(128) -> Dropout(0.2) -> Dense(64) -> Dense(2, softmax)`; **no BatchNorm, no L2, no second Dropout, no EarlyStopping, no ReduceLROnPlateau**, fixed 50 epochs |
| **Class weighting & baseline hyperparameters** | "Neither resampling nor class weighting was applied"; baselines used "default hyperparameters" (Table 5, Rev 1 #2, Rev 2 #8) | "default hyperparameters" | Baselines use **non-default hyperparameters** and **`class_weight='balanced'`** (LR, RF, SVM) / **`auto_class_weights='Balanced'`** (CatBoost) |
| **ROC / AUC computation** | Tables 11–14 report AUC-ROC (e.g., 99.58%, 99.60%, 95.53%) | Mentions AUC | All 3 `*_final.ipynb` MLP cells **crash with `ValueError`** (`[N, 2N]` shape mismatch) on `roc_curve(y_test_bin.ravel(), np.array(all_y_score).ravel())` |
| **Ablation studies (Tables 11–14)** | Optimizer, block depth, dropout, and CSP vs RG vs CSP+RG MLP ablations | Claims `csp_rieman_combination_data2/3.ipynb` hold CSP/RG/fused ablations | **None of Tables 11–14 code exists in the repo** (`combination_data2/3` only run fused 80/20 splits) |
| **Dataset-2 (Poland) MLP vs. KNN confusion matrix & Table 9** | Fig. 12(a) MLP = `[[803, 4], [3, 980]]` (99.61%, Prec 99.60±0.66); Fig. 12(b) LR = `[[801, 6], [5, 978]]`; Fig. 12(e) KNN = `[[799, 8], [6, 977]]`; Table 9 CI half-width = exact `STD` for every row | — | In `CSP_riemann_dataset_1_final.ipynb`: **Cell 21 (KNN!) = `[[803, 4], [3, 980]]` (99.61%, Prec 99.60±0.66)** — exact match to Manuscript's "MLP"! Cell 15 (LR) = `[[804, 3], [2, 981]]` (99.72%); MLP Cells 27–30 = 99.94%, 99.94%, 99.89%, 97.26%. RF, SVM, XGB, CatBoost match Fig. 12 exactly. |
| **Dataset-1 (Moscow) MLP & prose/table mismatch** | Section 4.1 text says MLP has `99.60%` and `STD=0.00 and zero-width 95% CIs`, while Table 8 says `STD=0.55, CI=99.60±0.48`, and Fig. 10(a) shows `[[116, 1], [0, 135]]` | — | All 6 baselines match `csp_rg_dataset_2_final.ipynb` Cells 14–24 **digit-for-digit**. Notebook MLP Cells 26 & 28 show `[[117, 0], [0, 135]]` (100.00%, `STD=0.00`), and Cell 27 shows `[[113, 4], [3, 132]]` (97.22%). Neither equals `[[116, 1], [0, 135]]`. |
| **Dataset-3 (ASZED) extrapolated confusion matrices** | Table 10 & Fig. 13 report full 5-fold aggregated results for all 7 classifiers | — | In `csp_rg_dataset_3_final.ipynb`, LR (Cell 14) stopped mid-Fold 3 and **Cell 15 multiplied Fold 2's CM by 5**; CatBoost (Cell 25) stopped after Fold 1 and **Cell 26 multiplied Fold 1's CM by 5**; RF/SVM/KNN/XGB cells have no completed outputs. |
| **Dataset-2 (Poland) channel order in Manuscript** | Section 3.1.2 prose lists `...Cz, C4, T4, T5, P3, Pz, P4, T6, O1, O2` whereas Table 2 moves `C4, T4, T5` to positions 17–19 | — | Code reads channels directly from EDF header without reordering (exact EDF order will be verified once `DATA_ROOT` is loaded). |

---

## 7. Data Availability & Kaggle Access Status

- **Local datasets:** Neither Dataset-1 (Moscow) nor Dataset-2 (Poland/RepOD) is present in the workspace or the GitHub repo.
- **Private notebook run on a co-author's Kaggle account:** Attempting to download it with `KaggleApi.kernels_pull` using the existing `~/.kaggle/kaggle.json` returned **HTTP 403 Forbidden** because the local `~/.kaggle/kaggle.json` is authenticated as a different Kaggle user, and the notebook is private to the co-author's account.
- **Credential safety:** Following Integrity Rule 5, the credentials pasted in chat were **not** printed, logged, stored, or committed anywhere. Please rotate that Kaggle API key on Kaggle for security.

---

## 8. Decisions Required Before Proceeding to Stage 1b

Per Integrity Rules 1 and 4, I have **stopped here** without modifying any methods or running experiments. Please review this audit and confirm the following before I start Stage 1b:

1. **Dataset scope:** Confirm that we will run Stages 1b–3 on **Dataset-1 (Moscow)** and **Dataset-2 (Poland/RepOD)** only, completely excluding **Dataset-3 (ASZED)**.
2. **Where to get the data (`DATA_ROOT`):**
   - Provide your local `DATA_ROOT` path if you already have Moscow and Poland EEG files on disk, **OR**
   - Confirm whether I should download them from their **official public sources** (`http://brain.bio.msu.ru/eeg_schizophrenia.htm` and `https://doi.org/10.18150/repod.0107441`), **OR**
   - If you also want me to audit the private notebook run on a co-author's Kaggle account (to see if it contains the manuscript's BatchNorm/L2/EarlyStopping MLP and ablation code) or inspect its attached datasets, please update `~/.kaggle/kaggle.json` locally (or share the `.ipynb` file into the workspace) and let me know.
3. **Which specification defines the "ORIGINAL method" in Stage 1b** (given the code-vs-manuscript contradictions in Section 6):
   - **3a. Preprocessing on Dataset-2 (Poland):**
     - *(Option A — Manuscript/README, recommended for consistency with Stage 2 S1):* `0.5–63.5 Hz` band-pass + average reference (matching Moscow).
     - *(Option B — Repo notebook):* `0.5–124.5 Hz` band-pass, no average reference.
   - **3b. Covariance estimator (Stage 1b vs. Stage 2 S2):**
     - *(Option A — Manuscript Table 5 + Stage 2 S2 as written):* Sample covariance (`'scm'`) in Stage 1b, then OAS and Ledoit-Wolf shrinkage in Stage 2 S2.
     - *(Option B — Repo notebooks):* OAS shrinkage (`'oas'`) in Stage 1b, then compare against `'scm'` (and `'lwf'`) in Stage 2 S2.
   - **3c. MLP architecture, scaling, and callbacks:**
     - *(Option A — Manuscript Figure 9 / Table 5 / README, matches Stage 1b prompt on scaler & early stopping):* `StandardScaler` (fit on train fold only) + `Dense(128, ReLU, L2=0.001) -> BatchNorm -> Dropout(0.3) -> Dense(64, ReLU, L2=0.001) -> BatchNorm -> Dropout(0.3) -> Dense(2, softmax)`, Adam(`lr=0.001`), max 50 epochs, batch size 32, `EarlyStopping(patience=15, restore_best_weights=True)` + `ReduceLROnPlateau(factor=0.5)` monitored on an **inner subject-wise validation split** (~20% of training subjects, stratified by class, disjoint from inner-train and outer-test subjects).
     - *(Option B — Repo notebooks):* No `StandardScaler`, `Dense(128, ReLU) -> Dropout(0.2) -> Dense(64, ReLU) -> Dense(2, softmax)`, Adam(`lr=0.001`), fixed 50 epochs, no BatchNorm/L2/callbacks.
   - **3d. Baseline classifiers:**
     - *(Option A — Manuscript Table 5 / README):* Library default hyperparameters, no class weighting, with train-fold `StandardScaler`.
     - *(Option B — Repo notebooks):* Exact notebook hyperparameters (`class_weight='balanced'`, `max_depth=8`, `n_estimators=200`, etc.) without `StandardScaler`.
4. **Python environment:** Your system Python is 3.14 (which lacks TensorFlow/MNE wheels), and `uv` is installed. Confirm it is okay for me to create a local project virtual environment (`.venv`, git-ignored) with Python 3.12 and pinned packages (`requirements.txt`) for running Stage 1b onward.

---

## 9. Post-Audit Raw-Data Verification Addendum (Verified Upon Loading Official Datasets)

After approval to proceed with official data downloads and the manuscript-aligned protocol (`fix/subject-wise-cv`), loading the official Moscow (`brain.bio.msu.ru`) and Poland/RepOD (`doi:10.18150/repod.0107441`, 100% MD5-verified) files revealed three additional technical findings that are recorded here for complete audit transparency:

1. **Exact Poland old-split leakage confirmed on real per-subject epoch counts:** The 28 official RepOD EDF files yield **1,790 epochs** total (807 HC across `h01`–`h14`, 983 SZ across `s01`–`s14`; per-subject epoch counts range from **46 to 135**, median **57**). Running the legacy `StratifiedKFold(5, shuffle=True, random_state=42)` on the real array confirms **1,790 / 1,790 test epochs (100.00%)** leak their subject into the training fold across all 5 folds.
2. **Legacy Poland channel-order scrambling bug (`h12.edf`):** In the official RepOD archive, 27 of 28 EDF files store channels in the order `Fp2, F8, T4, T6, O2, Fp1, F7, T3, T5, O1, F4, C4, P4, F3, C3, P3, Fz, Cz, Pz`, whereas **`h12.edf` stores the 19 channels in a different order** (`Fp1, Fp2, F3, F4, ...`). None of the legacy notebooks called `raw.pick(canonical_order)` before converting to NumPy arrays, silently scrambling `h12`'s spatial channels relative to the other 27 subjects. Our corrected `utils.load_poland()` explicitly aligns all 28 recordings to the canonical 19-channel list before referencing and filtering.
3. **Rank deficiency & flat-channel epochs make pure unregularized sample covariance (`scm`) mathematically impossible in `TangentSpace`:**
   - Average referencing reduces the rank of every covariance matrix from $C$ to $C-1$ (a structural zero eigenvalue) on **both** Moscow and Poland.
   - In addition, Poland subject `s14.edf` contains **34 out of 135 epochs** where one EEG channel is identically flat/zero (`min_ch_std ~ 1e-25 V`), reducing epoch rank further.
   - Consequently, `Covariances(estimator='scm')` fails inside `pyriemann.tangentspace.TangentSpace` with `ValueError: Matrices must be positive definite` on both datasets. Therefore, **Stage 1b uses `Covariances(estimator='oas')`** (exact match to all 7 legacy notebooks, guaranteed SPD), and **Stage 2 S2** compares OAS against **Ledoit-Wolf (`lwf`)** and **minimal-ridge sample covariance (`scm_ridge`: `scm + 1e-6 * (trace(C)/C) * I`)** on identical folds and seeds.
4. **Resolved Stage 1b protocol summary (documented in full in `RESEARCH_LOG.md`):**
   - **Datasets:** Dataset-1 (Moscow, N=84) and Dataset-2 (Poland/RepOD, N=28) only; Dataset-3 (ASZED) completely excluded.
   - **Preprocessing:** `0.5–63.5 Hz` band-pass + average reference on both datasets (Stage 2 S1 tests `0.5–45 Hz`).
   - **Features:** 6 CSP (`reg=None, log=True, cov_est='epoch'`) + $C(C+1)/2$ Riemannian tangent space (`oas`) + `StandardScaler` — all fitted strictly inside training subjects only.
   - **Models:** Manuscript Fig. 9 / Table 5 MLP (`128 -> BN -> Drop(0.3) -> 64 -> BN -> Drop(0.3) -> 2`, L2 `0.001`, Adam `1e-3`, `EarlyStopping(patience=15, restore_best_weights=True)` + `ReduceLROnPlateau(factor=0.5)` monitored on a strictly subject-disjoint inner 80/20 training-subject split) + 6 untuned library-default baselines (no class weighting).
