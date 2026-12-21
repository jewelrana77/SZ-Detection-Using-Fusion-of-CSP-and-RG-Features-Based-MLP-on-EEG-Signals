# Summary of Corrected Results: OLD (Leaky) vs NEW (Subject-Wise CV)

Every NEW number below is programmatically read from the saved CSV files in `results/moscow/` and `results/poland/` (themselves computed from saved out-of-fold predictions). **Dataset-3 (ASZED)** is completely excluded per study decision.

- **Primary metric unit:** Subject-level (out-of-fold epoch probabilities averaged per subject, threshold 0.5, each subject counts once).
- **CV protocol:** `StratifiedGroupKFold(n_splits=5, shuffle=True)` on `subject_id`, repeated over 10 fixed seeds (`42..51`), plus Leave-One-Subject-Out (LOSO). All transforms (`CSP`, `TangentSpace`, `StandardScaler`) and MLP early stopping (`inner_val` subjects) are fitted strictly inside training subjects.
- **Uncertainty intervals:** `mean ± SD` across repeats (or folds for epoch-level) plus stratified **95% subject-level bootstrap CI (2,000 resamples)**.

## Dataset-1: Moscow Adolescent EEG (MAEDS, 84 subjects: 39 HC / 45 SZ, 252 epochs)

### Replaces Manuscript Table 8 and Figure 10: All 7 Classifiers (Fused CSP+RG)

| Classifier | OLD Leaky Epoch Acc (%) | NEW 10x5-fold Epoch Acc (%) | NEW 10x5-fold Subject Acc (%) | NEW 10x5-fold Subject BalAcc (%) [95% CI] | NEW 10x5-fold Subject AUC (%) [95% CI] | NEW LOSO Subject BalAcc (%) [95% CI] | NEW LOSO Subject AUC (%) [95% CI] |
|---|---|---|---|---|---|---|---|
| MLP | 99.60 | 77.3 ± 9.9 | 77.5 ± 4.1 | 77.4 ± 4.1 [71.1, 83.4] | 84.8 ± 3.8 [77.6, 91.3] | 88.2 [80.9, 95.0] | 90.3 [82.7, 96.6] |
| LogisticRegression | 96.04 | 79.8 ± 8.5 | 80.4 ± 1.9 | 80.1 ± 2.0 [72.8, 86.9] | 87.7 ± 1.9 [80.0, 94.1] | 80.7 [71.9, 88.8] | 89.2 [81.0, 95.9] |
| RandomForest | 96.43 | 80.8 ± 8.7 | 80.4 ± 1.7 | 80.1 ± 1.7 [72.2, 87.5] | 90.0 ± 0.9 [82.9, 95.7] | 77.0 [67.6, 85.6] | 87.6 [79.5, 94.5] |
| SVM | 98.03 | 80.7 ± 8.6 | 80.7 ± 3.2 | 80.5 ± 3.5 [73.6, 86.9] | 90.7 ± 1.5 [84.3, 95.8] | 78.1 [68.9, 86.6] | 91.2 [84.4, 96.2] |
| KNN | 98.42 | 74.1 ± 8.9 | 74.3 ± 2.1 | 73.8 ± 2.1 [64.9, 81.7] | 84.9 ± 1.5 [76.4, 91.8] | 70.9 [60.9, 80.7] | 84.6 [75.3, 91.9] |
| XGBoost | 95.64 | 82.7 ± 8.1 | 83.6 ± 1.8 | 83.3 ± 1.9 [76.4, 89.7] | 91.1 ± 1.1 [85.2, 96.1] | 89.0 [81.5, 95.0] | 94.1 [88.8, 98.2] |
| CatBoost | 94.05 | 81.7 ± 7.8 | 81.7 ± 1.9 | 81.6 ± 2.0 [74.1, 88.4] | 90.2 ± 1.1 [83.6, 95.7] | 82.0 [73.3, 89.7] | 91.3 [84.8, 96.8] |

#### Full Subject-Level Metrics (10x5-fold Subject-Wise CV, Mean ± SD [95% Bootstrap CI])

| Classifier | Acc (%) | BalAcc (%) | Sens (%) | Spec (%) | F1 (%) | Kappa (%) | MCC (%) | AUC (%) |
|---|---|---|---|---|---|---|---|---|
| MLP | 77.5 ± 4.1 [71.3, 83.5] | 77.4 ± 4.1 [71.1, 83.4] | 79.1 ± 5.5 [71.1, 86.4] | 75.6 ± 6.2 [65.9, 84.6] | 79.0 ± 3.9 [73.0, 84.5] | 54.8 ± 8.2 [42.2, 66.7] | 54.9 ± 8.1 [42.6, 67.1] | 84.8 ± 3.8 [77.6, 91.3] |
| LogisticRegression | 80.4 ± 1.9 [73.1, 87.1] | 80.1 ± 2.0 [72.8, 86.9] | 84.0 ± 2.7 [74.0, 92.7] | 76.2 ± 4.8 [64.6, 86.4] | 82.1 ± 1.6 [75.2, 88.4] | 60.4 ± 3.9 [45.7, 74.0] | 60.6 ± 3.9 [46.2, 74.3] | 87.7 ± 1.9 [80.0, 94.1] |
| RandomForest | 80.4 ± 1.7 [72.6, 87.7] | 80.1 ± 1.7 [72.2, 87.5] | 84.2 ± 1.6 [74.2, 92.9] | 75.9 ± 2.2 [63.3, 87.7] | 82.1 ± 1.5 [74.9, 88.8] | 60.4 ± 3.5 [44.8, 75.3] | 60.5 ± 3.5 [45.0, 75.5] | 90.0 ± 0.9 [82.9, 95.7] |
| SVM | 80.7 ± 3.2 [74.0, 87.1] | 80.5 ± 3.5 [73.6, 86.9] | 84.0 ± 3.4 [74.9, 92.0] | 76.9 ± 8.5 [65.9, 86.4] | 82.4 ± 2.3 [76.0, 88.3] | 61.1 ± 6.6 [47.4, 74.1] | 61.4 ± 6.5 [48.2, 74.6] | 90.7 ± 1.5 [84.3, 95.8] |
| KNN | 74.3 ± 2.1 [65.7, 82.3] | 73.8 ± 2.1 [64.9, 81.7] | 80.2 ± 3.2 [69.6, 90.2] | 67.4 ± 2.1 [54.4, 80.5] | 77.0 ± 2.1 [69.0, 84.1] | 48.0 ± 4.2 [30.1, 63.9] | 48.2 ± 4.3 [30.8, 64.7] | 84.9 ± 1.5 [76.4, 91.8] |
| XGBoost | 83.6 ± 1.8 [76.8, 89.9] | 83.3 ± 1.9 [76.4, 89.7] | 87.3 ± 2.6 [78.7, 94.9] | 79.2 ± 3.9 [67.7, 89.2] | 85.1 ± 1.6 [78.8, 90.8] | 66.8 ± 3.7 [52.9, 79.6] | 67.0 ± 3.8 [53.6, 79.9] | 91.1 ± 1.1 [85.2, 96.1] |
| CatBoost | 81.7 ± 1.9 [74.3, 88.6] | 81.6 ± 2.0 [74.1, 88.4] | 83.1 ± 1.9 [72.4, 92.2] | 80.0 ± 4.3 [68.5, 90.3] | 82.9 ± 1.5 [75.4, 89.5] | 63.1 ± 3.9 [48.3, 76.8] | 63.2 ± 3.8 [48.6, 77.4] | 90.2 ± 1.1 [83.6, 95.7] |

### Stage 1c Leakage Diagnostic (Logistic Regression, Fused Features)

| Split Protocol | Labels | Leaked Test Epochs (%) | Epoch BalAcc (%) | Subject BalAcc (%) | Subject AUC (%) |
|---|---|---|---|---|---|
| new_subject_wise | permuted_labels | 0.00% | 49.8 ± 5.6 | 49.8 ± 6.5 | 50.7 ± 8.1 |
| new_subject_wise | real_labels | 0.00% | 79.6 ± 1.5 | 80.1 ± 2.0 | 87.7 ± 1.9 |
| old_random_epoch | permuted_labels | 96.25% | 84.4 ± 3.3 | 92.1 ± 3.6 | 96.5 ± 1.8 |
| old_random_epoch | real_labels | 95.36% | 97.5 ± 1.1 | 99.2 ± 1.6 | 99.8 ± 0.6 |

### Replaces Manuscript Table 14: Feature Ablation on Identical Subject-Wise Folds (MLP)

| Feature Set | OLD Leaky Acc (%) | OLD Leaky AUC (%) | NEW Subject Acc (%) | NEW Subject BalAcc (%) [95% CI] | NEW Subject AUC (%) [95% CI] |
|---|---|---|---|---|---|
| CSP | 87.70 | 87.66 | 76.0 ± 4.6 | 75.5 ± 4.7 [69.0, 81.5] | 80.9 ± 4.1 [72.9, 87.7] |
| RG | 97.62 | 97.61 | 78.8 ± 4.5 | 78.6 ± 4.5 [72.8, 84.4] | 84.0 ± 3.5 [76.5, 90.6] |
| FUSED | 99.60 | 99.58 | 77.5 ± 4.1 | 77.4 ± 4.1 [71.1, 83.4] | 84.8 ± 3.8 [77.6, 91.3] |

#### Paired Subject-Level Bootstrap Comparisons (2,000 Resamples)

| Comparison (A − B) | ΔBalAcc (pp) [95% CI] | Significant (95%) | ΔAUC (pp) [95% CI] | Significant (95%) |
|---|---|---|---|---|
| MLP_Fused_vs_MLP_CSP | +1.9 [-2.3, +6.5] | No | +3.8 [+0.1, +7.7] | Yes |
| MLP_Fused_vs_MLP_RG | -1.3 [-4.1, +1.7] | No | +0.8 [-1.3, +2.7] | No |
| MLP_Fused_vs_BestBaseBalAcc_XGBoost | -5.9 [-11.9, +0.2] | No | -6.3 [-11.1, -1.6] | Yes |

### Stage 2 Pre-Specified Sensitivity Analyses (Same Folds & Seeds, MLP)

| Condition | Subject Acc (%) | Subject BalAcc (%) [95% CI] | Subject AUC (%) [95% CI] |
|---|---|---|---|
| original | 77.5 ± 4.1 | 77.4 ± 4.1 [71.1, 83.4] | 84.8 ± 3.8 [77.6, 91.3] |
| S1_bp_0.5_45Hz | 77.6 ± 4.3 | 77.5 ± 4.2 [71.1, 83.6] | 84.7 ± 3.9 [77.5, 91.3] |
| S2_cov_lwf | 77.5 ± 4.4 | 77.4 ± 4.3 [71.2, 83.6] | 84.9 ± 3.8 [77.6, 91.5] |
| S2_cov_scm_ridge | 77.4 ± 5.0 | 77.2 ± 5.0 [70.9, 83.3] | 84.9 ± 3.8 [77.6, 91.3] |

#### Sensitivity Paired Differences vs Original (MLP, 2,000 Bootstrap Resamples)

| Comparison | ΔBalAcc (pp) [95% CI] | Significant (95%) | ΔAUC (pp) [95% CI] | Significant (95%) |
|---|---|---|---|---|
| S1_bp_0.5_45Hz_minus_original | +0.1 [-0.6, +0.9] | No | -0.0 [-0.3, +0.2] | No |
| S2_cov_lwf_minus_original | +0.0 [-1.1, +1.2] | No | +0.2 [-0.3, +0.7] | No |
| S2_cov_scm_ridge_minus_original | -0.1 [-1.3, +1.0] | No | +0.1 [-0.6, +0.8] | No |

### Stage 3 Out-of-Fold Explainability Summary (Original MLP; Tangent Features Are Whitened-Space Only)

**3a. CSP Spatial Pattern Cross-Fold Consistency (Haufe et al., 2014; 50 Folds):** CSP_1 `|cos|=0.87±0.13`, CSP_2 `|cos|=0.84±0.17`, CSP_3 `|cos|=0.77±0.19`, CSP_4 `|cos|=0.39±0.29`, CSP_5 `|cos|=0.38±0.28`, CSP_6 `|cos|=0.42±0.27`

**3b/3d/3e. Feature-Block & Scalp-Region Permutation Importance (50 perms × 10 repeats) & Held-Out SHAP (Repeat 0):**

| Group | # Feats | Real ΔAUC (mean±SD) | Neg-Ctrl ΔAUC | Real ΔBalAcc (mean±SD) | Neg-Ctrl ΔBalAcc | Subject Sum |SHAP| |
|---|---|---|---|---|---|---|
| `BLOCK_RG` | 136 | +0.2978 ± 0.0398 | -0.0150 | +0.2404 ± 0.0427 | -0.0208 | 0.3658 |
| `BLOCK_CSP` | 6 | +0.0095 ± 0.0060 | -0.0112 | +0.0001 ± 0.0141 | -0.0053 | 0.0253 |
| `REG_Temporal` | 58 | +0.1560 ± 0.0322 | -0.0047 | +0.1341 ± 0.0329 | -0.0128 | 0.1726 |
| `REG_Occipital` | 31 | +0.0800 ± 0.0218 | -0.0173 | +0.0614 ± 0.0335 | -0.0251 | 0.1065 |
| `REG_Parietal` | 45 | +0.0377 ± 0.0179 | +0.0159 | +0.0241 ± 0.0327 | -0.0064 | 0.1040 |
| `REG_Frontal` | 58 | +0.0318 ± 0.0212 | -0.0270 | +0.0292 ± 0.0243 | -0.0335 | 0.1478 |
| `REG_Central` | 45 | +0.0030 ± 0.0181 | -0.0189 | -0.0026 ± 0.0264 | -0.0379 | 0.1092 |

**3e. Importance Rank Stability (Pairwise Spearman ρ):** Channels real (across_10_repeats, drop_auc): `+0.60±0.16`; Channels real (across_50_folds, drop_auc): `+0.21±0.26`; Channels permuted_negctrl (across_5_negctrl_repeats, drop_auc): `-0.09±0.26`; Regions real (across_10_repeats, drop_auc): `+0.85±0.14`; Regions real (across_50_folds, drop_auc): `+0.50±0.38`; Regions permuted_negctrl (across_5_negctrl_repeats, drop_auc): `-0.18±0.72`

**3c. Retrained Region Ablation (MLP, Subject-Level 10×5-fold):**

| Mode | Region | # Ch | Subject BalAcc (%) | Subject AUC (%) | ΔAUC vs Full (pp) | Sig (95%) |
|---|---|---|---|---|---|---|
| `region_only` | Frontal | 4 | 54.5 ± 5.9 | 61.7 ± 4.4 | -23.1 | Yes |
| `region_removed` | Frontal | 12 | 77.2 ± 4.2 | 83.9 ± 3.4 | -0.9 | No |
| `region_only` | Central | 3 | 50.8 ± 6.0 | 50.8 ± 6.2 | -34.0 | Yes |
| `region_removed` | Central | 13 | 81.6 ± 4.3 | 87.4 ± 3.0 | +2.6 | Yes |
| `region_only` | Temporal | 4 | 78.5 ± 4.5 | 83.7 ± 3.7 | -1.1 | No |
| `region_removed` | Temporal | 12 | 68.7 ± 6.9 | 74.5 ± 6.8 | -10.3 | Yes |
| `region_only` | Parietal | 3 | 51.4 ± 4.5 | 52.1 ± 5.7 | -32.7 | Yes |
| `region_removed` | Parietal | 13 | 76.4 ± 4.2 | 82.8 ± 4.1 | -1.9 | No |
| `region_only` | Occipital | 2 | 56.8 ± 4.6 | 58.2 ± 2.9 | -26.5 | Yes |
| `region_removed` | Occipital | 14 | 75.2 ± 5.8 | 82.8 ± 5.0 | -2.0 | No |

## Dataset-2: Poland RepOD EEG (28 subjects: 14 HC / 14 SZ, 1,790 epochs)

### Replaces Manuscript Table 9 and Figure 12: All 7 Classifiers (Fused CSP+RG)

| Classifier | OLD Leaky Epoch Acc (%) | NEW 10x5-fold Epoch Acc (%) | NEW 10x5-fold Subject Acc (%) | NEW 10x5-fold Subject BalAcc (%) [95% CI] | NEW 10x5-fold Subject AUC (%) [95% CI] | NEW LOSO Subject BalAcc (%) [95% CI] | NEW LOSO Subject AUC (%) [95% CI] |
|---|---|---|---|---|---|---|---|
| MLP | 99.61 | 75.2 ± 13.0 | 77.5 ± 4.8 | 77.5 ± 4.8 [66.1, 88.2] | 86.7 ± 2.9 [74.1, 96.4] | 78.6 [64.3, 92.9] | 83.7 [67.3, 96.9] |
| LogisticRegression | 99.39 | 73.8 ± 14.4 | 73.6 ± 5.1 | 73.6 ± 5.1 [58.9, 88.2] | 84.0 ± 2.1 [68.6, 96.4] | 78.6 [64.3, 92.9] | 85.7 [69.9, 98.0] |
| RandomForest | 99.50 | 77.0 ± 9.0 | 82.1 ± 3.4 | 82.1 ± 3.4 [70.0, 93.2] | 86.1 ± 2.6 [71.2, 97.2] | 78.6 [64.3, 92.9] | 85.2 [68.4, 98.0] |
| SVM | 99.10 | 78.0 ± 10.7 | 81.4 ± 3.7 | 81.4 ± 3.7 [67.1, 94.3] | 87.6 ± 1.9 [73.4, 98.2] | 82.1 [67.9, 96.4] | 88.8 [75.0, 99.5] |
| KNN | 99.18 | 61.0 ± 9.3 | 63.6 ± 4.4 | 63.6 ± 4.4 [48.6, 78.6] | 74.6 ± 4.6 [56.7, 91.2] | 57.1 [39.3, 75.0] | 76.5 [56.6, 92.9] |
| XGBoost | 99.55 | 76.6 ± 8.5 | 81.1 ± 7.2 | 81.1 ± 7.2 [68.9, 92.1] | 88.9 ± 1.7 [75.8, 98.1] | 71.4 [57.1, 89.3] | 83.7 [67.9, 95.9] |
| CatBoost | 99.33 | 78.8 ± 8.5 | 82.9 ± 4.1 | 82.9 ± 4.1 [70.7, 93.2] | 89.0 ± 2.2 [75.7, 98.0] | 82.1 [67.9, 92.9] | 87.2 [71.4, 98.5] |

#### Full Subject-Level Metrics (10x5-fold Subject-Wise CV, Mean ± SD [95% Bootstrap CI])

| Classifier | Acc (%) | BalAcc (%) | Sens (%) | Spec (%) | F1 (%) | Kappa (%) | MCC (%) | AUC (%) |
|---|---|---|---|---|---|---|---|---|
| MLP | 77.5 ± 4.8 [66.1, 88.2] | 77.5 ± 4.8 [66.1, 88.2] | 81.4 ± 10.8 [71.4, 90.7] | 73.6 ± 5.9 [53.6, 91.4] | 78.1 ± 5.5 [68.4, 87.9] | 55.0 ± 9.6 [32.1, 76.4] | 55.8 ± 10.3 [34.8, 77.2] | 86.7 ± 2.9 [74.1, 96.4] |
| LogisticRegression | 73.6 ± 5.1 [58.9, 88.2] | 73.6 ± 5.1 [58.9, 88.2] | 71.4 ± 6.7 [51.4, 90.7] | 75.7 ± 5.0 [53.6, 96.4] | 72.9 ± 5.6 [56.8, 87.4] | 47.1 ± 10.2 [17.9, 76.4] | 47.3 ± 10.2 [18.2, 77.1] | 84.0 ± 2.1 [68.6, 96.4] |
| RandomForest | 82.1 ± 3.4 [70.0, 93.2] | 82.1 ± 3.4 [70.0, 93.2] | 100.0 ± 0.0 [100.0, 100.0] | 64.3 ± 6.7 [40.0, 86.4] | 84.9 ± 2.4 [76.9, 93.8] | 64.3 ± 6.7 [40.0, 86.4] | 68.9 ± 5.3 [49.9, 87.4] | 86.1 ± 2.6 [71.2, 97.2] |
| SVM | 81.4 ± 3.7 [67.1, 94.3] | 81.4 ± 3.7 [67.1, 94.3] | 84.3 ± 3.0 [62.9, 100.0] | 78.6 ± 5.8 [57.1, 97.9] | 82.0 ± 3.3 [67.2, 94.4] | 62.9 ± 7.4 [34.3, 88.6] | 63.0 ± 7.3 [34.9, 88.9] | 87.6 ± 1.9 [73.4, 98.2] |
| KNN | 63.6 ± 4.4 [48.6, 78.6] | 63.6 ± 4.4 [48.6, 78.6] | 57.9 ± 4.1 [35.0, 80.0] | 69.3 ± 8.3 [48.6, 89.3] | 61.4 ± 3.7 [41.4, 78.3] | 27.1 ± 8.8 [-2.9, 57.1] | 27.5 ± 8.9 [-2.9, 58.7] | 74.6 ± 4.6 [56.7, 91.2] |
| XGBoost | 81.1 ± 7.2 [68.9, 92.1] | 81.1 ± 7.2 [68.9, 92.1] | 93.6 ± 5.3 [82.9, 100.0] | 68.6 ± 9.6 [47.1, 87.9] | 83.3 ± 6.1 [74.0, 92.4] | 62.1 ± 14.3 [37.9, 84.3] | 64.2 ± 14.0 [42.1, 84.5] | 88.9 ± 1.7 [75.8, 98.1] |
| CatBoost | 82.9 ± 4.1 [70.7, 93.2] | 82.9 ± 4.1 [70.7, 93.2] | 95.0 ± 3.5 [85.0, 100.0] | 70.7 ± 6.3 [49.3, 90.0] | 84.8 ± 3.3 [75.2, 93.7] | 65.7 ± 8.1 [41.4, 86.4] | 67.8 ± 7.9 [45.1, 87.4] | 89.0 ± 2.2 [75.7, 98.0] |

### Stage 1c Leakage Diagnostic (Logistic Regression, Fused Features)

| Split Protocol | Labels | Leaked Test Epochs (%) | Epoch BalAcc (%) | Subject BalAcc (%) | Subject AUC (%) |
|---|---|---|---|---|---|
| new_subject_wise | permuted_labels | 0.00% | 49.7 ± 6.8 | 47.5 ± 9.0 | 49.0 ± 11.9 |
| new_subject_wise | real_labels | 0.00% | 73.8 ± 3.0 | 73.6 ± 5.1 | 84.0 ± 2.1 |
| old_random_epoch | permuted_labels | 100.00% | 97.9 ± 0.7 | 100.0 ± 0.0 | 100.0 ± 0.0 |
| old_random_epoch | real_labels | 100.00% | 99.5 ± 0.1 | 100.0 ± 0.0 | 100.0 ± 0.0 |

### Replaces Manuscript Table 14: Feature Ablation on Identical Subject-Wise Folds (MLP)

| Feature Set | OLD Leaky Acc (%) | OLD Leaky AUC (%) | NEW Subject Acc (%) | NEW Subject BalAcc (%) [95% CI] | NEW Subject AUC (%) [95% CI] |
|---|---|---|---|---|---|
| CSP | 81.28 | 81.36 | 55.7 ± 4.8 | 55.7 ± 4.8 [47.1, 63.9] | 67.5 ± 4.1 [50.5, 83.3] |
| RG | 99.50 | 99.45 | 78.9 ± 5.7 | 78.9 ± 5.7 [68.2, 89.6] | 87.8 ± 2.9 [75.2, 97.2] |
| FUSED | 99.61 | 99.60 | 77.5 ± 4.8 | 77.5 ± 4.8 [66.1, 88.2] | 86.7 ± 2.9 [74.1, 96.4] |

#### Paired Subject-Level Bootstrap Comparisons (2,000 Resamples)

| Comparison (A − B) | ΔBalAcc (pp) [95% CI] | Significant (95%) | ΔAUC (pp) [95% CI] | Significant (95%) |
|---|---|---|---|---|
| MLP_Fused_vs_MLP_CSP | +21.8 [+11.1, +32.9] | Yes | +19.2 [+4.9, +36.2] | Yes |
| MLP_Fused_vs_MLP_RG | -1.4 [-4.3, +1.4] | No | -1.1 [-4.1, +1.8] | No |
| MLP_Fused_vs_BestBaseBalAcc_CatBoost | -5.4 [-13.2, +2.9] | No | -2.3 [-8.4, +3.4] | No |

### Stage 2 Pre-Specified Sensitivity Analyses (Same Folds & Seeds, MLP)

| Condition | Subject Acc (%) | Subject BalAcc (%) [95% CI] | Subject AUC (%) [95% CI] |
|---|---|---|---|
| original | 77.5 ± 4.8 | 77.5 ± 4.8 [66.1, 88.2] | 86.7 ± 2.9 [74.1, 96.4] |
| S1_bp_0.5_45Hz | 78.9 ± 4.9 | 78.9 ± 4.9 [67.9, 89.3] | 87.0 ± 2.9 [74.7, 96.5] |
| S2_cov_lwf | 78.2 ± 5.4 | 78.2 ± 5.4 [66.8, 88.9] | 87.3 ± 3.5 [74.8, 96.4] |
| S2_cov_scm_ridge | 80.0 ± 3.5 | 80.0 ± 3.5 [69.3, 90.0] | 87.0 ± 2.9 [74.3, 96.6] |

#### Sensitivity Paired Differences vs Original (MLP, 2,000 Bootstrap Resamples)

| Comparison | ΔBalAcc (pp) [95% CI] | Significant (95%) | ΔAUC (pp) [95% CI] | Significant (95%) |
|---|---|---|---|---|
| S1_bp_0.5_45Hz_minus_original | +1.4 [-0.7, +3.9] | No | +0.3 [-0.9, +1.6] | No |
| S2_cov_lwf_minus_original | +0.7 [-2.1, +3.2] | No | +0.6 [-1.5, +3.2] | No |
| S2_cov_scm_ridge_minus_original | +2.5 [+0.4, +5.7] | Yes | +0.4 [-1.2, +1.8] | No |

### Stage 3 Out-of-Fold Explainability Summary (Original MLP; Tangent Features Are Whitened-Space Only)

**3a. CSP Spatial Pattern Cross-Fold Consistency (Haufe et al., 2014; 50 Folds):** CSP_1 `|cos|=0.70±0.43`, CSP_2 `|cos|=0.76±0.34`, CSP_3 `|cos|=0.54±0.40`, CSP_4 `|cos|=0.47±0.42`, CSP_5 `|cos|=0.59±0.37`, CSP_6 `|cos|=0.43±0.38`

**3b/3d/3e. Feature-Block & Scalp-Region Permutation Importance (50 perms × 10 repeats) & Held-Out SHAP (Repeat 0):**

| Group | # Feats | Real ΔAUC (mean±SD) | Neg-Ctrl ΔAUC | Real ΔBalAcc (mean±SD) | Neg-Ctrl ΔBalAcc | Subject Sum |SHAP| |
|---|---|---|---|---|---|---|
| `BLOCK_RG` | 190 | +0.2853 ± 0.0465 | +0.0624 | +0.2362 ± 0.0519 | +0.0613 | 0.3454 |
| `BLOCK_CSP` | 6 | +0.0128 ± 0.0085 | +0.0009 | +0.0064 ± 0.0255 | +0.0181 | 0.0132 |
| `REG_Temporal` | 70 | +0.1337 ± 0.0325 | +0.0062 | +0.1174 ± 0.0370 | +0.0173 | 0.1395 |
| `REG_Parietal` | 54 | +0.0587 ± 0.0246 | +0.0411 | +0.0256 ± 0.0506 | +0.0487 | 0.1076 |
| `REG_Occipital` | 37 | +0.0383 ± 0.0192 | -0.0145 | +0.0142 ± 0.0296 | -0.0047 | 0.0720 |
| `REG_Central` | 54 | -0.0058 ± 0.0232 | +0.0101 | -0.0239 ± 0.0359 | +0.0499 | 0.0979 |
| `REG_Frontal` | 112 | -0.0347 ± 0.0211 | -0.0182 | -0.0536 ± 0.0632 | -0.0064 | 0.1778 |

**3e. Importance Rank Stability (Pairwise Spearman ρ):** Channels real (across_10_repeats, drop_auc): `+0.61±0.12`; Channels real (across_50_folds, drop_auc): `+0.10±0.27`; Channels permuted_negctrl (across_5_negctrl_repeats, drop_auc): `-0.02±0.25`; Regions real (across_10_repeats, drop_auc): `+0.92±0.06`; Regions real (across_50_folds, drop_auc): `+0.26±0.49`; Regions permuted_negctrl (across_5_negctrl_repeats, drop_auc): `-0.16±0.46`

**3c. Retrained Region Ablation (MLP, Subject-Level 10×5-fold):**

| Mode | Region | # Ch | Subject BalAcc (%) | Subject AUC (%) | ΔAUC vs Full (pp) | Sig (95%) |
|---|---|---|---|---|---|---|
| `region_only` | Frontal | 7 | 63.2 ± 7.0 | 63.7 ± 3.7 | -23.0 | Yes |
| `region_removed` | Frontal | 12 | 85.4 ± 4.9 | 93.8 ± 3.0 | +7.1 | Yes |
| `region_only` | Central | 3 | 62.1 ± 5.1 | 64.7 ± 5.4 | -22.0 | Yes |
| `region_removed` | Central | 16 | 80.0 ± 5.6 | 88.3 ± 2.8 | +1.6 | No |
| `region_only` | Temporal | 4 | 78.9 ± 7.4 | 81.5 ± 3.3 | -5.2 | No |
| `region_removed` | Temporal | 15 | 69.3 ± 5.1 | 78.2 ± 4.6 | -8.5 | No |
| `region_only` | Parietal | 3 | 61.8 ± 4.5 | 66.9 ± 3.1 | -19.8 | Yes |
| `region_removed` | Parietal | 16 | 78.6 ± 2.9 | 82.9 ± 2.4 | -3.8 | No |
| `region_only` | Occipital | 2 | 55.7 ± 6.6 | 63.2 ± 9.5 | -23.5 | Yes |
| `region_removed` | Occipital | 17 | 77.9 ± 6.5 | 86.5 ± 2.8 | -0.2 | No |

## Manuscript Tables & Figures That Must Be Regenerated or Removed

| Manuscript Item | Status under Corrected Protocol | Replacement Artifact |
|---|---|---|
| Table 1, Table 5, Table 6, Table 7 | Update: remove Dataset-3 (ASZED), correct Poland filter/ref & OAS covariance, remove Fisher $J(f)$ claim | `README.md`, `ERRATUM.md` |
| Table 8 (Dataset-1 Moscow baselines & MLP) | **MUST REGENERATE** (old numbers leaked 95.24% of test epochs) | `results/moscow/metrics_subject_5fold.tex`, `metrics_subject_loso.tex`, `metrics_epoch_5fold.tex` |
| Table 9 (Dataset-2 Poland baselines & MLP) | **MUST REGENERATE** (old numbers leaked 100% of test epochs; old MLP row matched KNN CM) | `results/poland/metrics_subject_5fold.tex`, `metrics_subject_loso.tex`, `metrics_epoch_5fold.tex` |
| Table 10 & Figure 13 (Dataset-3 ASZED) | **REMOVE** (Dataset-3 completely excluded) | Excluded |
| Tables 11–13 (Optimizer, Depth, Dropout ablations) | **REMOVE / INVALIDATED** (tuned on leaky reporting folds; code absent from repo) | Documented in `AUDIT.md` & `ERRATUM.md` |
| Table 14 (CSP vs RG vs CSP+RG ablation) | **MUST REGENERATE** (old numbers leaked; paired bootstrap CIs now included) | `results/{moscow,poland}/ablation_metrics_subject.tex`, `ablation_paired_bootstrap.tex` |
| Table 15 & Table 16 (SOTA comparisons) | **MUST UPDATE** with new subject-level & LOSO metrics (remove Dataset-3) | Computed from `results/{moscow,poland}/metrics_subject_*.csv` |
| Figure 10 (Dataset-1 confusion matrices) | **MUST REGENERATE** at 300 dpi | `results/moscow/figures/fig_cm_subject_5fold.png`, `fig_cm_subject_loso.png` |
| Figure 11 (Train/val loss curves) | **MUST REGENERATE** (old curves came from leaky epoch splits) | Replaced by leak-free ROC & diagnostic figures |
| Figure 12 (Dataset-2 confusion matrices) | **MUST REGENERATE** at 300 dpi | `results/poland/figures/fig_cm_subject_5fold.png`, `fig_cm_subject_loso.png` |
| Figure 14 (Model vs accuracy bar chart) | **MUST REGENERATE** at 300 dpi | `results/fig_old_vs_new_comparison.png` |
| New Figures (Leakage diagnostic, ROC, CSP Haufe topomaps, Permutation importance, Region ablation, SHAP) | **NEW** at 300 dpi | `results/{moscow,poland}/figures/fig_*.png` |
