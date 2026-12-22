# Improved Methodology Summary (MB-RSSF vs Frozen Stage 1b Original)

Every number below is read programmatically from verified saved CSV outputs under `results/improved/{moscow,poland}/` and `results/{moscow,poland}/` (zero hard-coded numbers). **Dataset-3 (ASZED)** is completely excluded. All models share the **exact same 10×5-fold subject-wise splits (seeds `42..51`) and LOSO splits** as Stage 1b.

## Dataset-1: Moscow Adolescent EEG (N = 84, 39 HC / 45 SZ)

### 1. Full Stepwise Progression & Model Suite (10×5-Fold Subject-Level Primary)

| Step | Model | BalAcc (%) [95% CI] | AUC (%) [95% CI] | F1 (%) | MCC (%) | Brier | ECE |
|---|---|---:|---:|---:|---:|---:|---:|
| `M0_FrozenBaseline` | `M0_Original_MLP` | 77.4 ± 4.1 [71.1, 83.4] | 84.8 ± 3.8 [77.6, 91.3] | 79.0 | 54.9 | 0.157 | 0.064 |
| `M0_FrozenBaseline` | `M0_Original_XGBoost` | 83.3 ± 1.9 [76.4, 89.7] | 91.1 ± 1.1 [85.2, 96.1] | 85.1 | 67.0 | 0.122 | 0.051 |
| `M1_Clean1_45Hz_EpochSW` | `M1_Broad145_EpochSW_LR` | 79.8 ± 2.3 [72.7, 86.5] | 87.8 ± 1.9 [80.0, 94.3] | 81.9 | 60.1 | 0.149 | 0.107 |
| `M1_Clean1_45Hz_EpochSW` | `M1_Broad145_EpochSW_XGB` | 85.6 ± 3.3 [79.0, 91.6] | 91.5 ± 1.1 [85.5, 96.5] | 87.1 | 71.6 | 0.116 | 0.058 |
| `M2_Broad_SubjPool` | `M2_Broad145_RiemMed_ShrinkLDA` | 81.6 ± 2.7 [74.5, 88.4] | 88.4 ± 1.7 [80.6, 95.0] | 83.8 | 64.0 | 0.152 | 0.130 |
| `M2_Broad_SubjPool` | `M2_Broad145_RiemMed_NestedLR` | 77.6 ± 2.9 [70.4, 84.3] | 84.3 ± 2.9 [76.4, 91.2] | 80.9 | 56.5 | 0.169 | 0.101 |
| `M2_Broad_SubjPool` | `M2_Broad145_RiemMean_ShrinkLDA` | 82.2 ± 1.9 [75.1, 89.0] | 88.7 ± 1.7 [80.8, 95.1] | 84.4 | 65.2 | 0.152 | 0.132 |
| `M2_Broad_SubjPool` | `M2_Broad145_RiemMean_NestedLR` | 78.1 ± 2.4 [70.8, 84.9] | 84.8 ± 2.4 [77.0, 91.6] | 81.3 | 57.5 | 0.166 | 0.101 |
| `M3_FeatureAblation` | `M3a_MB_PSD_ShrinkLDA` | 73.8 ± 3.0 [66.3, 80.8] | 81.8 ± 2.5 [73.5, 89.2] | 74.8 | 47.5 | 0.210 | 0.175 |
| `M3_FeatureAblation` | `M3a_MB_PSD_NestedLR` | 73.8 ± 3.2 [66.5, 80.8] | 80.3 ± 3.3 [71.9, 87.6] | 75.1 | 47.6 | 0.192 | 0.099 |
| `M3_FeatureAblation` | `M3b_MB_FBCSP_ShrinkLDA` | 83.3 ± 1.7 [76.5, 89.4] | 88.6 ± 1.2 [80.7, 95.2] | 84.6 | 66.8 | 0.133 | 0.092 |
| `M3_FeatureAblation` | `M3b_MB_FBCSP_NestedLR` | 83.7 ± 2.7 [76.6, 89.9] | 88.4 ± 2.2 [80.8, 94.7] | 84.9 | 67.5 | 0.135 | 0.085 |
| `M3_FeatureAblation` | `M3c_MB_RG_ShrinkLDA` | 84.9 ± 3.3 [78.1, 91.5] | 92.5 ± 2.0 [86.3, 97.2] | 86.6 | 70.4 | 0.141 | 0.138 |
| `M3_FeatureAblation` | `M3c_MB_RG_NestedLR` | 84.0 ± 2.4 [77.3, 90.3] | 90.6 ± 1.1 [83.6, 96.2] | 85.7 | 68.4 | 0.125 | 0.079 |
| `M3_FeatureAblation` | `M3d_MB_RG_FBCSP_ShrinkLDA` | 85.7 ± 2.9 [79.0, 92.1] | 93.1 ± 1.9 [87.3, 97.6] | 87.2 | 71.9 | 0.132 | 0.131 |
| `M3_FeatureAblation` | `M3d_MB_RG_FBCSP_NestedLR` | 84.8 ± 2.0 [78.0, 90.9] | 90.9 ± 1.2 [84.2, 96.3] | 86.3 | 69.9 | 0.125 | 0.085 |
| `M3_FeatureAblation` | `M3e_MB_Full_ShrinkLDA` | 87.1 ± 2.3 [80.7, 93.1] | 95.1 ± 1.6 [91.1, 98.2] | 88.5 | 74.7 | 0.120 | 0.120 |
| `M3_FeatureAblation` | `M3e_MB_Full_NestedLR` | 86.7 ± 3.0 [80.2, 92.9] | 93.8 ± 1.7 [88.9, 97.7] | 87.9 | 73.7 | 0.105 | 0.060 |
| `M4_ModelSuite` | `M4_BandExpert_Equal_MB_RG` | 84.9 ± 2.1 [77.9, 91.6] | 91.5 ± 1.3 [84.4, 97.1] | 86.6 | 70.4 | 0.127 | 0.109 |
| `M4_ModelSuite` | `M4_BandExpert_MetaLR_MB_RG` | 85.5 ± 2.1 [78.4, 91.7] | 91.4 ± 1.5 [84.4, 96.8] | 86.6 | 71.1 | 0.113 | 0.046 |
| `M4_ModelSuite` | `M4_BandExpert_Equal_MB_RG_FBCSP` | 85.0 ± 2.5 [78.0, 91.7] | 91.8 ± 1.3 [84.7, 97.2] | 86.8 | 70.7 | 0.125 | 0.104 |
| `M4_ModelSuite` | `M4_BandExpert_MetaLR_MB_RG_FBCSP` | 85.3 ± 2.4 [78.3, 91.6] | 91.5 ± 1.5 [84.6, 96.7] | 86.6 | 70.9 | 0.112 | 0.051 |
| `M4_ModelSuite` | `M4_ShrinkLDA_MB_RG` | 84.9 ± 3.3 [78.1, 91.5] | 92.5 ± 2.0 [86.3, 97.2] | 86.6 | 70.4 | 0.141 | 0.138 |
| `M4_ModelSuite` | `M4_NestedL2LR_MB_RG` | 84.0 ± 2.4 [77.3, 90.3] | 90.6 ± 1.1 [83.6, 96.2] | 85.7 | 68.4 | 0.125 | 0.079 |
| `M4_ModelSuite` | `M4_NestedL2LR_MB_RG_FBCSP` | 84.8 ± 2.0 [78.0, 90.9] | 90.9 ± 1.2 [84.2, 96.3] | 86.3 | 69.9 | 0.125 | 0.085 |
| `M4_ModelSuite` | `M4_NestedSVM_MB_RG` | 83.1 ± 3.1 [76.0, 89.6] | 92.1 ± 0.7 [86.1, 96.9] | 84.7 | 66.5 | 0.113 | 0.033 |
| `M4_ModelSuite` | `M4_XGBoost_MB_RG` | 81.3 ± 2.3 [74.2, 88.3] | 90.8 ± 1.6 [84.6, 96.0] | 83.0 | 62.9 | 0.124 | 0.052 |
| `M4_ModelSuite` | `M4_CatBoost_MB_RG` | 82.6 ± 2.6 [75.7, 89.1] | 91.1 ± 1.1 [85.4, 95.9] | 84.3 | 65.6 | 0.128 | 0.064 |
| `M4_ModelSuite` | `M4_NestedBaggedMLP_MB_RG` | 82.5 ± 3.7 [75.8, 88.5] | 91.3 ± 2.6 [85.2, 96.3] | 84.6 | 65.6 | 0.121 | 0.069 |
| `M4_ModelSuite` | `M4_NestedBaggedMLP_MB_RG_FBCSP` | 84.0 ± 2.6 [77.4, 90.1] | 92.5 ± 2.1 [86.5, 97.1] | 86.3 | 69.2 | 0.111 | 0.053 |
| `M5_Sensitivity_NoGamma` | `S_NoGamma_1_30Hz_ShrinkLDA` | 84.8 ± 2.9 [78.1, 91.1] | 92.9 ± 2.0 [86.9, 97.4] | 86.6 | 70.2 | 0.136 | 0.132 |
| `M5_Sensitivity_NoGamma` | `S_NoGamma_1_30Hz_NestedL2LR` | 84.3 ± 3.6 [77.9, 90.4] | 91.4 ± 1.9 [85.0, 96.6] | 85.9 | 68.9 | 0.117 | 0.061 |
| `M5_Sensitivity_NoGamma` | `S_NoGamma_1_30Hz_BandExpertEqual` | 83.4 ± 2.9 [76.3, 89.9] | 91.0 ± 1.6 [83.9, 96.7] | 84.9 | 67.0 | 0.133 | 0.118 |
| `M5_Sensitivity_NoGamma` | `S_NoGamma_1_30Hz_NestedBaggedMLP` | 82.5 ± 3.0 [75.9, 88.6] | 91.1 ± 2.9 [85.0, 95.9] | 84.8 | 65.9 | 0.124 | 0.057 |
| `M4_ModelSuite` | `M4_ShrinkLDA_MB_RG_FBCSP` | 85.7 ± 2.9 [79.0, 92.1] | 93.1 ± 1.9 [87.3, 97.6] | 87.2 | 71.9 | 0.132 | 0.131 |
| `M4_ModelSuite` | `M4_ShrinkLDA_MB_Full` | 87.1 ± 2.3 [80.7, 93.1] | 95.1 ± 1.6 [91.1, 98.2] | 88.5 | 74.7 | 0.120 | 0.120 |
| `M4_ModelSuite` | `M4_NestedL2LR_MB_Full` | 86.7 ± 3.0 [80.2, 92.9] | 93.8 ± 1.7 [88.9, 97.7] | 87.9 | 73.7 | 0.105 | 0.060 |
| `M6_EpochSW_MultiBand` | `M6_EpochSW_MB_NestedL2LR_RG` | 83.2 ± 2.5 [75.9, 90.0] | 91.5 ± 1.5 [84.9, 96.8] | 84.8 | 66.7 | 0.116 | 0.050 |
| `M6_EpochSW_MultiBand` | `M6_EpochSW_MB_NestedL2LR_RG_FBCSP` | 83.8 ± 2.7 [76.6, 90.3] | 91.9 ± 2.0 [85.7, 96.8] | 85.4 | 68.0 | 0.112 | 0.049 |
| `M6_EpochSW_MultiBand` | `M6_EpochSW_MB_BandExpert_Equal_RG` | 82.6 ± 1.9 [75.0, 89.6] | 90.7 ± 1.2 [83.3, 96.6] | 84.7 | 65.9 | 0.135 | 0.120 |
| `M6_EpochSW_MultiBand` | `M6_EpochSW_MB_BandExpert_Equal_RG_FBCSP` | 83.6 ± 1.8 [76.1, 90.6] | 91.0 ± 1.2 [83.4, 96.8] | 85.4 | 67.8 | 0.132 | 0.122 |
| `M6_EpochSW_MultiBand` | `M6_EpochSW_MB_SVM_RG_FBCSP` | 84.8 ± 2.5 [77.8, 91.0] | 93.3 ± 1.0 [87.7, 97.7] | 85.9 | 69.7 | 0.103 | 0.026 |
| `M6_EpochSW_MultiBand` | `M6_EpochSW_MB_XGBoost_RG_FBCSP` | 85.7 ± 3.4 [79.3, 91.8] | 92.1 ± 1.3 [85.8, 97.1] | 86.8 | 71.5 | 0.107 | 0.033 |
| `M6_EpochSW_MultiBand` | `M6_EpochSW_MB_CatBoost_RG_FBCSP` | 86.4 ± 2.9 [80.3, 92.1] | 93.5 ± 1.3 [87.6, 97.9] | 87.5 | 73.0 | 0.097 | 0.041 |
| `M6_EpochSW_MultiBand` | `M6_EpochSW_MB_BaggedMLP_RG_FBCSP` | 82.2 ± 3.2 [75.7, 88.3] | 92.5 ± 1.8 [86.9, 96.8] | 84.7 | 65.6 | 0.112 | 0.045 |
| `M6_NoGamma_1_30Hz` | `M6_NoGamma_1_30Hz_NestedL2LR_RG` | 85.3 ± 2.6 [78.7, 91.4] | 92.8 ± 1.4 [86.9, 97.4] | 86.9 | 71.1 | 0.106 | 0.056 |
| `M6_NoGamma_1_30Hz` | `M6_NoGamma_1_30Hz_NestedL2LR_RG_FBCSP` | 85.2 ± 2.9 [78.5, 91.4] | 93.0 ± 1.7 [87.2, 97.5] | 86.7 | 70.9 | 0.103 | 0.042 |
| `M6_NoGamma_1_30Hz` | `M6_NoGamma_1_30Hz_BandExpert_Equal_RG` | 82.5 ± 2.1 [75.0, 89.3] | 90.4 ± 1.3 [83.1, 96.3] | 84.3 | 65.3 | 0.136 | 0.111 |
| `M6_NoGamma_1_30Hz` | `M6_NoGamma_1_30Hz_BandExpert_Equal_RG_FBCSP` | 83.6 ± 2.0 [76.1, 90.4] | 90.7 ± 1.1 [83.4, 96.6] | 85.2 | 67.5 | 0.132 | 0.116 |
| `M6_NoGamma_1_30Hz` | `M6_NoGamma_1_30Hz_SVM_RG_FBCSP` | 84.4 ± 2.9 [77.8, 90.7] | 93.0 ± 1.3 [87.4, 97.3] | 85.6 | 69.0 | 0.106 | 0.031 |
| `M6_NoGamma_1_30Hz` | `M6_NoGamma_1_30Hz_XGBoost_RG_FBCSP` | 84.9 ± 2.2 [78.2, 91.3] | 91.4 ± 1.2 [84.8, 96.8] | 86.0 | 69.9 | 0.113 | 0.038 |
| `M6_NoGamma_1_30Hz` | `M6_NoGamma_1_30Hz_CatBoost_RG_FBCSP` | 84.7 ± 2.4 [77.9, 91.0] | 91.9 ± 1.5 [85.7, 96.9] | 85.7 | 69.5 | 0.114 | 0.056 |
| `M6_NoGamma_1_30Hz` | `M6_NoGamma_1_30Hz_BaggedMLP_RG_FBCSP` | 84.2 ± 2.7 [78.4, 90.0] | 92.7 ± 1.1 [87.2, 97.1] | 86.3 | 69.4 | 0.110 | 0.050 |

### 2. Leave-One-Subject-Out (LOSO) Comparison

| Step | Model | LOSO BalAcc (%) [95% CI] | LOSO AUC (%) [95% CI] | Brier |
|---|---|---:|---:|---:|
| `M0_FrozenBaseline` | `M0_Original_MLP` | 88.2 [80.9, 95.0] | 90.3 [82.7, 96.6] | 0.117 |
| `M0_FrozenBaseline` | `M0_Original_XGBoost` | 89.0 [81.5, 95.0] | 94.1 [88.8, 98.2] | 0.094 |
| `M4_ModelSuite` | `M4_BandExpert_Equal_MB_RG` | 85.5 [77.6, 92.6] | 93.0 [86.1, 98.2] | 0.103 |
| `M4_ModelSuite` | `M4_BandExpert_MetaLR_MB_RG` | 87.9 [80.5, 94.1] | 92.3 [84.9, 97.9] | 0.098 |
| `M4_ModelSuite` | `M4_BandExpert_Equal_MB_RG_FBCSP` | 88.8 [81.3, 95.0] | 93.4 [86.4, 98.5] | 0.098 |
| `M4_ModelSuite` | `M4_BandExpert_MetaLR_MB_RG_FBCSP` | 89.1 [82.0, 95.4] | 92.9 [85.8, 98.1] | 0.096 |
| `M4_ModelSuite` | `M4_ShrinkLDA_MB_RG` | 87.7 [80.0, 94.9] | 94.6 [89.0, 98.6] | 0.118 |
| `M4_ModelSuite` | `M4_NestedL2LR_MB_RG` | 87.9 [80.3, 94.9] | 91.7 [84.1, 97.5] | 0.107 |
| `M4_ModelSuite` | `M4_NestedL2LR_MB_RG_FBCSP` | 86.6 [78.9, 93.8] | 92.3 [84.7, 98.1] | 0.099 |
| `M4_ModelSuite` | `M4_NestedSVM_MB_RG` | 85.3 [76.8, 92.5] | 94.1 [88.8, 98.2] | 0.102 |
| `M4_ModelSuite` | `M4_XGBoost_MB_RG` | 81.8 [73.3, 90.4] | 90.9 [83.9, 96.8] | 0.120 |
| `M4_ModelSuite` | `M4_CatBoost_MB_RG` | 79.4 [70.6, 88.0] | 91.5 [85.1, 96.6] | 0.121 |
| `M4_ModelSuite` | `M4_NestedBaggedMLP_MB_RG` | 83.7 [75.0, 91.2] | 93.3 [87.1, 98.1] | 0.115 |
| `M4_ModelSuite` | `M4_NestedBaggedMLP_MB_RG_FBCSP` | 84.8 [76.9, 92.3] | 94.9 [89.0, 99.3] | 0.099 |
| `M5_Sensitivity_NoGamma` | `S_NoGamma_1_30Hz_ShrinkLDA` | 90.3 [83.1, 96.5] | 94.7 [89.2, 98.7] | 0.100 |
| `M5_Sensitivity_NoGamma` | `S_NoGamma_1_30Hz_NestedL2LR` | 87.9 [80.0, 95.0] | 93.3 [86.9, 98.2] | 0.095 |
| `M5_Sensitivity_NoGamma` | `S_NoGamma_1_30Hz_BandExpertEqual` | 85.3 [77.6, 92.6] | 92.6 [85.7, 97.9] | 0.106 |
| `M4_ModelSuite` | `M4_ShrinkLDA_MB_RG_FBCSP` | 87.7 [80.0, 94.9] | 95.6 [90.7, 99.0] | 0.118 |
| `M4_ModelSuite` | `M4_ShrinkLDA_MB_Full` | 89.0 [81.6, 95.4] | 98.0 [95.3, 99.8] | 0.094 |
| `M4_ModelSuite` | `M4_NestedL2LR_MB_Full` | 90.1 [83.1, 96.3] | 95.3 [90.6, 98.8] | 0.080 |
| `M6_EpochSW_MultiBand` | `M6_EpochSW_MB_NestedL2LR_RG` | 84.2 [75.7, 91.9] | 93.8 [87.5, 98.6] | 0.100 |
| `M6_EpochSW_MultiBand` | `M6_EpochSW_MB_NestedL2LR_RG_FBCSP` | 86.6 [78.9, 93.8] | 94.3 [88.4, 98.7] | 0.090 |
| `M6_EpochSW_MultiBand` | `M6_EpochSW_MB_BandExpert_Equal_RG` | 85.1 [77.4, 92.5] | 92.0 [84.4, 97.7] | 0.128 |
| `M6_EpochSW_MultiBand` | `M6_EpochSW_MB_BandExpert_Equal_RG_FBCSP` | 85.1 [76.8, 92.5] | 92.5 [85.1, 97.9] | 0.125 |
| `M6_EpochSW_MultiBand` | `M6_EpochSW_MB_SVM_RG_FBCSP` | 86.8 [78.8, 93.8] | 95.1 [89.9, 99.0] | 0.088 |
| `M6_EpochSW_MultiBand` | `M6_EpochSW_MB_XGBoost_RG_FBCSP` | 86.9 [79.4, 93.9] | 93.9 [87.9, 98.5] | 0.092 |
| `M6_EpochSW_MultiBand` | `M6_EpochSW_MB_CatBoost_RG_FBCSP` | 86.8 [79.1, 93.9] | 94.1 [88.3, 98.5] | 0.088 |
| `M6_EpochSW_MultiBand` | `M6_EpochSW_MB_BaggedMLP_RG_FBCSP` | 83.8 [75.7, 91.4] | 92.5 [85.7, 97.8] | 0.110 |

### 3. Paired Subject-Level Bootstrap Gains vs Frozen Stage 1b Original (10×5-Fold, 2,000 Resamples)

| Model | vs Baseline | ΔBalAcc (pp) [95% CI] | Sig (95%) | ΔAUC (pp) [95% CI] | Sig (95%) |
|---|---|---:|:---:|---:|:---:|
| `M4_BandExpert_Equal_MB_RG` | `M0_Original_MLP` | +7.5 [+3.2, +11.6] | Yes | +6.7 [+3.5, +10.3] | Yes |
| `M4_BandExpert_Equal_MB_RG` | `M0_Original_XGBoost` | +1.6 [-5.6, +9.2] | No | +0.4 [-4.8, +5.4] | No |
| `M4_BandExpert_MetaLR_MB_RG` | `M0_Original_MLP` | +8.1 [+3.8, +12.2] | Yes | +6.6 [+2.8, +10.5] | Yes |
| `M4_BandExpert_MetaLR_MB_RG` | `M0_Original_XGBoost` | +2.2 [-4.9, +9.7] | No | +0.3 [-5.2, +5.6] | No |
| `M4_BandExpert_Equal_MB_RG_FBCSP` | `M0_Original_MLP` | +7.6 [+3.3, +11.7] | Yes | +7.0 [+3.9, +10.4] | Yes |
| `M4_BandExpert_Equal_MB_RG_FBCSP` | `M0_Original_XGBoost` | +1.7 [-5.5, +9.1] | No | +0.7 [-4.4, +5.7] | No |
| `M4_BandExpert_MetaLR_MB_RG_FBCSP` | `M0_Original_MLP` | +7.9 [+3.9, +11.9] | Yes | +6.7 [+3.3, +10.3] | Yes |
| `M4_BandExpert_MetaLR_MB_RG_FBCSP` | `M0_Original_XGBoost` | +2.0 [-4.8, +9.3] | No | +0.4 [-4.7, +5.3] | No |
| `M4_ShrinkLDA_MB_RG` | `M0_Original_MLP` | +7.6 [+2.8, +12.3] | Yes | +7.8 [+4.0, +11.9] | Yes |
| `M4_ShrinkLDA_MB_RG` | `M0_Original_XGBoost` | +1.7 [-4.8, +8.4] | No | +1.4 [-3.5, +6.5] | No |
| `M4_NestedL2LR_MB_RG` | `M0_Original_MLP` | +6.7 [+2.3, +11.0] | Yes | +5.8 [+1.9, +9.8] | Yes |
| `M4_NestedL2LR_MB_RG` | `M0_Original_XGBoost` | +0.8 [-6.1, +7.7] | No | -0.5 [-6.1, +4.9] | No |
| `M4_NestedL2LR_MB_RG_FBCSP` | `M0_Original_MLP` | +7.4 [+3.0, +11.6] | Yes | +6.1 [+2.4, +10.0] | Yes |
| `M4_NestedL2LR_MB_RG_FBCSP` | `M0_Original_XGBoost` | +1.5 [-5.5, +8.4] | No | -0.2 [-5.7, +5.0] | No |
| `M4_NestedSVM_MB_RG` | `M0_Original_MLP` | +5.8 [+1.2, +9.7] | Yes | +7.3 [+4.4, +10.5] | Yes |
| `M4_NestedSVM_MB_RG` | `M0_Original_XGBoost` | -0.2 [-7.5, +6.9] | No | +1.0 [-3.5, +5.3] | No |
| `M4_XGBoost_MB_RG` | `M0_Original_MLP` | +4.0 [-1.5, +9.2] | No | +6.1 [+1.3, +10.5] | Yes |
| `M4_XGBoost_MB_RG` | `M0_Original_XGBoost` | -1.9 [-8.4, +4.3] | No | -0.3 [-4.2, +3.4] | No |
| `M4_CatBoost_MB_RG` | `M0_Original_MLP` | +5.3 [+0.4, +10.0] | Yes | +6.3 [+2.1, +10.7] | Yes |
| `M4_CatBoost_MB_RG` | `M0_Original_XGBoost` | -0.6 [-6.8, +5.8] | No | +0.0 [-4.1, +3.9] | No |
| `M4_NestedBaggedMLP_MB_RG` | `M0_Original_MLP` | +5.1 [+1.0, +9.1] | Yes | +6.6 [+3.2, +10.3] | Yes |
| `M4_NestedBaggedMLP_MB_RG` | `M0_Original_XGBoost` | -0.8 [-7.3, +5.7] | No | +0.2 [-4.5, +5.0] | No |
| `M4_NestedBaggedMLP_MB_RG_FBCSP` | `M0_Original_MLP` | +6.6 [+2.7, +10.7] | Yes | +7.8 [+4.9, +10.8] | Yes |
| `M4_NestedBaggedMLP_MB_RG_FBCSP` | `M0_Original_XGBoost` | +0.7 [-5.1, +6.6] | No | +1.4 [-2.5, +5.6] | No |
| `S_NoGamma_1_30Hz_ShrinkLDA` | `M0_Original_MLP` | +7.4 [+2.8, +11.9] | Yes | +8.1 [+4.5, +12.2] | Yes |
| `S_NoGamma_1_30Hz_ShrinkLDA` | `M0_Original_XGBoost` | +1.5 [-4.3, +7.6] | No | +1.8 [-2.5, +6.5] | No |
| `S_NoGamma_1_30Hz_NestedL2LR` | `M0_Original_MLP` | +6.9 [+2.8, +11.0] | Yes | +6.7 [+3.0, +10.6] | Yes |
| `S_NoGamma_1_30Hz_NestedL2LR` | `M0_Original_XGBoost` | +1.0 [-4.9, +7.2] | No | +0.3 [-4.7, +5.2] | No |
| `S_NoGamma_1_30Hz_BandExpertEqual` | `M0_Original_MLP` | +6.0 [+2.0, +9.7] | Yes | +6.3 [+3.3, +9.5] | Yes |
| `S_NoGamma_1_30Hz_BandExpertEqual` | `M0_Original_XGBoost` | +0.1 [-6.6, +7.1] | No | -0.1 [-5.0, +4.5] | No |
| `S_NoGamma_1_30Hz_NestedBaggedMLP` | `M0_Original_MLP` | +5.1 [+0.7, +9.5] | Yes | +6.3 [+2.7, +10.1] | Yes |
| `S_NoGamma_1_30Hz_NestedBaggedMLP` | `M0_Original_XGBoost` | -0.8 [-7.0, +5.7] | No | -0.0 [-4.3, +4.4] | No |
| `M4_ShrinkLDA_MB_RG_FBCSP` | `M0_Original_MLP` | +8.3 [+3.8, +12.9] | Yes | +8.4 [+4.8, +12.4] | Yes |
| `M4_ShrinkLDA_MB_RG_FBCSP` | `M0_Original_XGBoost` | +2.4 [-4.1, +9.0] | No | +2.0 [-2.5, +6.7] | No |
| `M4_ShrinkLDA_MB_Full` | `M0_Original_MLP` | +9.7 [+5.1, +14.2] | Yes | +10.3 [+5.9, +15.2] | Yes |
| `M4_ShrinkLDA_MB_Full` | `M0_Original_XGBoost` | +3.8 [-2.9, +10.6] | No | +4.0 [-0.3, +9.0] | No |
| `M4_NestedL2LR_MB_Full` | `M0_Original_MLP` | +9.3 [+4.9, +13.9] | Yes | +9.0 [+4.8, +13.6] | Yes |
| `M4_NestedL2LR_MB_Full` | `M0_Original_XGBoost` | +3.4 [-3.5, +10.8] | No | +2.7 [-2.4, +7.9] | No |
| `M6_EpochSW_MB_NestedL2LR_RG` | `M0_Original_MLP` | +5.8 [+1.1, +10.6] | Yes | +6.8 [+3.1, +10.4] | Yes |
| `M6_EpochSW_MB_NestedL2LR_RG` | `M0_Original_XGBoost` | -0.1 [-6.8, +6.8] | No | +0.4 [-4.6, +5.4] | No |
| `M6_EpochSW_MB_NestedL2LR_RG_FBCSP` | `M0_Original_MLP` | +6.4 [+2.1, +10.9] | Yes | +7.1 [+3.4, +10.8] | Yes |
| `M6_EpochSW_MB_NestedL2LR_RG_FBCSP` | `M0_Original_XGBoost` | +0.5 [-6.0, +7.2] | No | +0.8 [-4.1, +5.5] | No |
| `M6_EpochSW_MB_BandExpert_Equal_RG` | `M0_Original_MLP` | +5.2 [+1.0, +9.5] | Yes | +5.9 [+2.7, +9.4] | Yes |
| `M6_EpochSW_MB_BandExpert_Equal_RG` | `M0_Original_XGBoost` | -0.7 [-8.1, +7.1] | No | -0.4 [-6.0, +5.0] | No |
| `M6_EpochSW_MB_BandExpert_Equal_RG_FBCSP` | `M0_Original_MLP` | +6.3 [+2.1, +10.2] | Yes | +6.2 [+3.1, +9.4] | Yes |
| `M6_EpochSW_MB_BandExpert_Equal_RG_FBCSP` | `M0_Original_XGBoost` | +0.4 [-6.9, +8.0] | No | -0.1 [-5.7, +5.1] | No |
| `M6_EpochSW_MB_SVM_RG_FBCSP` | `M0_Original_MLP` | +7.4 [+3.4, +11.3] | Yes | +8.5 [+5.3, +11.7] | Yes |
| `M6_EpochSW_MB_SVM_RG_FBCSP` | `M0_Original_XGBoost` | +1.5 [-5.1, +8.2] | No | +2.2 [-1.9, +6.4] | No |
| `M6_EpochSW_MB_XGBoost_RG_FBCSP` | `M0_Original_MLP` | +8.4 [+3.6, +13.0] | Yes | +7.4 [+3.6, +11.2] | Yes |
| `M6_EpochSW_MB_XGBoost_RG_FBCSP` | `M0_Original_XGBoost` | +2.5 [-3.2, +8.2] | No | +1.0 [-1.9, +4.3] | No |
| `M6_EpochSW_MB_CatBoost_RG_FBCSP` | `M0_Original_MLP` | +9.1 [+4.6, +13.4] | Yes | +8.8 [+4.7, +13.1] | Yes |
| `M6_EpochSW_MB_CatBoost_RG_FBCSP` | `M0_Original_XGBoost` | +3.2 [-2.1, +8.8] | No | +2.4 [-0.5, +5.8] | No |
| `M6_EpochSW_MB_BaggedMLP_RG_FBCSP` | `M0_Original_MLP` | +4.9 [+0.2, +9.6] | Yes | +7.7 [+4.3, +11.3] | Yes |
| `M6_EpochSW_MB_BaggedMLP_RG_FBCSP` | `M0_Original_XGBoost` | -1.0 [-7.0, +4.8] | No | +1.4 [-2.4, +5.6] | No |
| `M6_NoGamma_1_30Hz_NestedL2LR_RG` | `M0_Original_MLP` | +7.9 [+3.7, +12.3] | Yes | +8.0 [+4.2, +12.2] | Yes |
| `M6_NoGamma_1_30Hz_NestedL2LR_RG` | `M0_Original_XGBoost` | +2.0 [-4.0, +8.5] | No | +1.7 [-2.9, +6.3] | No |
| `M6_NoGamma_1_30Hz_NestedL2LR_RG_FBCSP` | `M0_Original_MLP` | +7.9 [+3.7, +12.0] | Yes | +8.2 [+4.6, +12.0] | Yes |
| `M6_NoGamma_1_30Hz_NestedL2LR_RG_FBCSP` | `M0_Original_XGBoost` | +1.9 [-4.1, +8.4] | No | +1.9 [-2.5, +6.3] | No |
| `M6_NoGamma_1_30Hz_BandExpert_Equal_RG` | `M0_Original_MLP` | +5.1 [+1.0, +9.2] | Yes | +5.6 [+2.6, +8.6] | Yes |
| `M6_NoGamma_1_30Hz_BandExpert_Equal_RG` | `M0_Original_XGBoost` | -0.8 [-7.7, +6.3] | No | -0.7 [-6.1, +4.1] | No |
| `M6_NoGamma_1_30Hz_BandExpert_Equal_RG_FBCSP` | `M0_Original_MLP` | +6.2 [+1.9, +10.4] | Yes | +6.0 [+3.2, +8.9] | Yes |
| `M6_NoGamma_1_30Hz_BandExpert_Equal_RG_FBCSP` | `M0_Original_XGBoost` | +0.3 [-6.5, +7.6] | No | -0.4 [-5.6, +4.4] | No |
| `M6_NoGamma_1_30Hz_SVM_RG_FBCSP` | `M0_Original_MLP` | +7.1 [+3.2, +10.7] | Yes | +8.2 [+5.0, +11.5] | Yes |
| `M6_NoGamma_1_30Hz_SVM_RG_FBCSP` | `M0_Original_XGBoost` | +1.1 [-5.0, +7.5] | No | +1.9 [-2.1, +6.0] | No |
| `M6_NoGamma_1_30Hz_XGBoost_RG_FBCSP` | `M0_Original_MLP` | +7.6 [+2.6, +12.2] | Yes | +6.6 [+3.0, +10.4] | Yes |
| `M6_NoGamma_1_30Hz_XGBoost_RG_FBCSP` | `M0_Original_XGBoost` | +1.7 [-3.9, +7.1] | No | +0.3 [-2.7, +3.5] | No |
| `M6_NoGamma_1_30Hz_CatBoost_RG_FBCSP` | `M0_Original_MLP` | +7.4 [+2.2, +12.1] | Yes | +7.2 [+3.4, +10.9] | Yes |
| `M6_NoGamma_1_30Hz_CatBoost_RG_FBCSP` | `M0_Original_XGBoost` | +1.5 [-3.9, +6.8] | No | +0.8 [-1.9, +3.7] | No |
| `M6_NoGamma_1_30Hz_BaggedMLP_RG_FBCSP` | `M0_Original_MLP` | +6.9 [+2.7, +10.9] | Yes | +7.9 [+4.6, +11.5] | Yes |
| `M6_NoGamma_1_30Hz_BaggedMLP_RG_FBCSP` | `M0_Original_XGBoost` | +0.9 [-4.3, +6.5] | No | +1.6 [-2.1, +5.7] | No |

### 4. Permuted-Label Leakage Verification (0.0% Leakage Null Control)

| Model | # Perms | Permuted BalAcc (% ± SD) | Permuted AUC (% ± SD) |
|---|---:|---:|---:|
| `M4_BandExpert_Equal_MB_RG` | 20 | 49.5 ± 7.5 | 48.7 ± 9.4 |
| `M4_BandExpert_MetaLR_MB_RG` | 20 | 50.0 ± 6.9 | 48.9 ± 10.0 |
| `M4_NestedBaggedMLP_MB_RG` | 5 | 45.7 ± 5.5 | 47.4 ± 8.7 |
| `M4_NestedL2LR_MB_RG` | 20 | 49.6 ± 6.3 | 48.6 ± 8.8 |
| `M4_ShrinkLDA_MB_Full` | 20 | 50.7 ± 7.3 | 50.0 ± 10.0 |
| `M4_ShrinkLDA_MB_RG` | 20 | 49.0 ± 7.9 | 49.0 ± 9.6 |
| `M6_EpochSW_MB_BandExpert_Equal_RG_FBCSP` | 20 | 48.7 ± 7.7 | 48.5 ± 9.5 |
| `M6_EpochSW_MB_SVM_RG_FBCSP` | 20 | 49.2 ± 8.9 | 48.4 ± 10.4 |

### 5. Spectral Frequency-Band Ablation & Learned Meta-Fusion Weights

| Band | Band-Only BalAcc (%) | Band-Only AUC (%) | Leave-Band-Out AUC (%) | ΔAUC vs All-5 (pp, Sig) | Meta-LR Weight (± SD) |
|---|---:|---:|---:|---:|---:|
| **Delta** | 80.0 ± 2.5 | 87.3 ± 0.8 | 92.1 ± 2.0 | -0.5 (No) | +0.387 ± 0.186 |
| **Theta** | 74.3 ± 2.1 | 84.2 ± 1.9 | 93.7 ± 1.7 | +1.2 (Yes) | -0.245 ± 0.266 |
| **Alpha** | 81.7 ± 3.4 | 89.9 ± 2.0 | 90.6 ± 1.8 | -1.9 (Yes) | +0.789 ± 0.276 |
| **Beta** | 86.6 ± 1.6 | 93.1 ± 0.9 | 91.4 ± 2.0 | -1.1 (No) | +0.913 ± 0.223 |
| **LowGamma** | 80.6 ± 1.9 | 88.1 ± 1.6 | 92.9 ± 2.0 | +0.4 (No) | +0.407 ± 0.260 |

### 6. 5×5 Band-by-Region Subject AUC (%) Matrix (Single Band + Single Region ShrinkLDA)

| Region | Delta (1–4 Hz) | Theta (4–8 Hz) | Alpha (8–13 Hz) | Beta (13–30 Hz) | LowGamma (30–45 Hz) |
|---|---:|---:|---:|---:|---:|
| **Temporal** | 85.9 | 86.1 | 92.6 | 88.3 | 87.5 |
| **Occipital** | 56.0 | 55.0 | 71.1 | 64.5 | 57.5 |
| **Parietal** | 59.3 | 62.6 | 68.0 | 63.4 | 56.6 |
| **Central** | 58.3 | 60.3 | 65.3 | 74.2 | 68.9 |
| **Frontal** | 57.4 | 51.1 | 66.2 | 61.3 | 59.8 |

## Dataset-2: Poland RepOD EEG (N = 28, 14 HC / 14 SZ)

### 1. Full Stepwise Progression & Model Suite (10×5-Fold Subject-Level Primary)

| Step | Model | BalAcc (%) [95% CI] | AUC (%) [95% CI] | F1 (%) | MCC (%) | Brier | ECE |
|---|---|---:|---:|---:|---:|---:|---:|
| `M0_FrozenBaseline` | `M0_Original_MLP` | 77.5 ± 4.8 [66.1, 88.2] | 86.7 ± 2.9 [74.1, 96.4] | 78.1 | 55.8 | 0.147 | 0.053 |
| `M0_FrozenBaseline` | `M0_Original_CatBoost` | 82.9 ± 4.1 [70.7, 93.2] | 89.0 ± 2.2 [75.7, 98.0] | 84.8 | 67.8 | 0.130 | 0.091 |
| `M1_Clean1_45Hz_EpochSW` | `M1_Broad145_EpochSW_LR` | 71.8 ± 5.9 [57.8, 86.1] | 84.2 ± 2.6 [69.2, 96.3] | 71.7 | 43.7 | 0.182 | 0.154 |
| `M1_Clean1_45Hz_EpochSW` | `M1_Broad145_EpochSW_XGB` | 81.4 ± 5.3 [69.6, 92.1] | 88.8 ± 1.9 [75.7, 97.8] | 83.4 | 64.7 | 0.133 | 0.085 |
| `M2_Broad_SubjPool` | `M2_Broad145_RiemMed_ShrinkLDA` | 68.9 ± 6.5 [53.6, 84.3] | 77.8 ± 6.2 [61.5, 92.5] | 68.6 | 38.0 | 0.296 | 0.300 |
| `M2_Broad_SubjPool` | `M2_Broad145_RiemMed_NestedLR` | 65.0 ± 6.0 [50.7, 80.4] | 73.9 ± 8.2 [57.2, 89.7] | 62.8 | 30.3 | 0.215 | 0.099 |
| `M2_Broad_SubjPool` | `M2_Broad145_RiemMean_ShrinkLDA` | 68.2 ± 5.4 [52.9, 83.6] | 77.8 ± 6.7 [61.4, 92.3] | 68.1 | 36.5 | 0.306 | 0.307 |
| `M2_Broad_SubjPool` | `M2_Broad145_RiemMean_NestedLR` | 62.9 ± 5.4 [47.8, 78.6] | 74.6 ± 6.0 [57.9, 90.5] | 60.0 | 26.1 | 0.212 | 0.107 |
| `M3_FeatureAblation` | `M3a_MB_PSD_ShrinkLDA` | 58.6 ± 6.1 [42.5, 75.4] | 64.7 ± 6.9 [43.7, 83.5] | 56.6 | 17.2 | 0.404 | 0.412 |
| `M3_FeatureAblation` | `M3a_MB_PSD_NestedLR` | 59.3 ± 7.2 [44.6, 73.9] | 66.5 ± 5.5 [47.1, 84.3] | 56.8 | 18.7 | 0.302 | 0.266 |
| `M3_FeatureAblation` | `M3b_MB_FBCSP_ShrinkLDA` | 61.4 ± 4.1 [45.7, 76.4] | 62.8 ± 5.0 [42.3, 81.7] | 55.3 | 23.8 | 0.293 | 0.242 |
| `M3_FeatureAblation` | `M3b_MB_FBCSP_NestedLR` | 61.8 ± 4.8 [46.1, 76.8] | 63.1 ± 3.6 [44.1, 80.8] | 57.7 | 24.3 | 0.262 | 0.152 |
| `M3_FeatureAblation` | `M3c_MB_RG_ShrinkLDA` | 68.2 ± 4.9 [52.5, 83.9] | 79.8 ± 2.8 [63.0, 93.7] | 68.4 | 36.6 | 0.316 | 0.317 |
| `M3_FeatureAblation` | `M3c_MB_RG_NestedLR` | 74.6 ± 5.4 [60.0, 88.6] | 83.2 ± 3.5 [67.1, 95.2] | 74.3 | 49.4 | 0.183 | 0.094 |
| `M3_FeatureAblation` | `M3d_MB_RG_FBCSP_ShrinkLDA` | 67.5 ± 3.9 [51.4, 83.9] | 80.4 ± 3.4 [64.8, 93.8] | 68.9 | 35.3 | 0.323 | 0.324 |
| `M3_FeatureAblation` | `M3d_MB_RG_FBCSP_NestedLR` | 78.6 ± 2.9 [64.3, 91.8] | 85.7 ± 3.6 [71.0, 96.6] | 78.9 | 57.3 | 0.178 | 0.137 |
| `M3_FeatureAblation` | `M3e_MB_Full_ShrinkLDA` | 67.5 ± 6.2 [52.1, 83.2] | 78.1 ± 4.9 [61.5, 92.8] | 68.1 | 35.3 | 0.322 | 0.324 |
| `M3_FeatureAblation` | `M3e_MB_Full_NestedLR` | 75.7 ± 6.3 [61.8, 88.9] | 79.3 ± 6.7 [63.7, 92.8] | 76.1 | 51.5 | 0.191 | 0.118 |
| `M4_ModelSuite` | `M4_BandExpert_Equal_MB_RG` | 72.5 ± 6.3 [58.2, 86.8] | 83.2 ± 3.1 [67.1, 95.8] | 72.1 | 45.3 | 0.246 | 0.245 |
| `M4_ModelSuite` | `M4_BandExpert_MetaLR_MB_RG` | 68.9 ± 6.3 [55.0, 83.2] | 74.7 ± 6.7 [57.4, 90.5] | 69.1 | 38.0 | 0.207 | 0.088 |
| `M4_ModelSuite` | `M4_BandExpert_Equal_MB_RG_FBCSP` | 73.2 ± 5.6 [58.6, 87.2] | 83.4 ± 3.5 [68.0, 95.9] | 73.1 | 46.6 | 0.239 | 0.238 |
| `M4_ModelSuite` | `M4_BandExpert_MetaLR_MB_RG_FBCSP` | 68.2 ± 4.3 [53.6, 83.2] | 75.2 ± 5.5 [58.0, 90.8] | 69.0 | 36.5 | 0.204 | 0.124 |
| `M4_ModelSuite` | `M4_ShrinkLDA_MB_RG` | 68.2 ± 4.9 [52.5, 83.9] | 79.8 ± 2.8 [63.0, 93.7] | 68.4 | 36.6 | 0.316 | 0.317 |
| `M4_ModelSuite` | `M4_ShrinkLDA_MB_RG_FBCSP` | 67.5 ± 3.9 [51.4, 83.9] | 80.4 ± 3.4 [64.8, 93.8] | 68.9 | 35.3 | 0.323 | 0.324 |
| `M4_ModelSuite` | `M4_ShrinkLDA_MB_Full` | 67.5 ± 6.2 [52.1, 83.2] | 78.1 ± 4.9 [61.5, 92.8] | 68.1 | 35.3 | 0.322 | 0.324 |
| `M4_ModelSuite` | `M4_NestedL2LR_MB_RG` | 74.6 ± 5.4 [60.0, 88.6] | 83.2 ± 3.5 [67.1, 95.2] | 74.3 | 49.4 | 0.183 | 0.094 |
| `M4_ModelSuite` | `M4_NestedL2LR_MB_RG_FBCSP` | 78.6 ± 2.9 [64.3, 91.8] | 85.7 ± 3.6 [71.0, 96.6] | 78.9 | 57.3 | 0.178 | 0.137 |
| `M4_ModelSuite` | `M4_NestedL2LR_MB_Full` | 75.7 ± 6.3 [61.8, 88.9] | 79.3 ± 6.7 [63.7, 92.8] | 76.1 | 51.5 | 0.191 | 0.118 |
| `M4_ModelSuite` | `M4_NestedSVM_MB_RG` | 78.6 ± 5.1 [66.1, 90.7] | 87.2 ± 5.4 [71.7, 97.9] | 81.0 | 59.5 | 0.155 | 0.183 |
| `M4_ModelSuite` | `M4_XGBoost_MB_RG` | 74.6 ± 4.3 [60.0, 88.2] | 82.0 ± 5.1 [66.2, 94.2] | 74.8 | 49.4 | 0.172 | 0.040 |
| `M4_ModelSuite` | `M4_CatBoost_MB_RG` | 76.4 ± 5.6 [62.9, 89.3] | 85.3 ± 5.3 [71.3, 95.6] | 77.3 | 53.2 | 0.161 | 0.070 |
| `M4_ModelSuite` | `M4_NestedBaggedMLP_MB_RG` | 73.6 ± 5.4 [60.7, 86.4] | 81.4 ± 4.5 [66.3, 94.2] | 73.3 | 47.4 | 0.178 | 0.075 |
| `M4_ModelSuite` | `M4_NestedBaggedMLP_MB_RG_FBCSP` | 75.0 ± 3.8 [61.8, 87.1] | 82.7 ± 3.7 [66.6, 95.3] | 74.9 | 50.3 | 0.174 | 0.079 |
| `M5_Sensitivity_NoGamma` | `S_NoGamma_1_30Hz_ShrinkLDA` | 68.9 ± 5.1 [54.3, 83.9] | 79.5 ± 4.5 [64.0, 93.8] | 67.7 | 38.2 | 0.308 | 0.310 |
| `M5_Sensitivity_NoGamma` | `S_NoGamma_1_30Hz_NestedL2LR` | 74.6 ± 5.9 [61.1, 88.2] | 83.2 ± 6.0 [68.3, 95.8] | 73.4 | 49.7 | 0.189 | 0.121 |
| `M5_Sensitivity_NoGamma` | `S_NoGamma_1_30Hz_BandExpertEqual` | 71.8 ± 5.4 [56.8, 86.4] | 83.2 ± 3.6 [67.4, 96.0] | 71.1 | 43.7 | 0.253 | 0.271 |
| `M5_Sensitivity_NoGamma` | `S_NoGamma_1_30Hz_NestedBaggedMLP` | 73.6 ± 7.0 [61.1, 85.7] | 80.3 ± 6.0 [64.5, 93.6] | 73.2 | 47.4 | 0.182 | 0.081 |
| `M5_Sensitivity_FlatQC` | `S_FlatQC_RiemMed_BandExpertEqual` | 72.5 ± 6.3 [58.2, 86.8] | 83.2 ± 3.1 [67.1, 95.8] | 72.1 | 45.3 | 0.246 | 0.245 |
| `M5_Sensitivity_FlatQC` | `S_FlatQC_RiemMed_NestedL2LR` | 74.6 ± 5.4 [60.0, 88.6] | 83.2 ± 3.5 [67.1, 95.2] | 74.3 | 49.4 | 0.183 | 0.094 |
| `M5_Sensitivity_FlatQC` | `S_FlatQC_RiemMean_NestedL2LR` | 81.1 ± 4.8 [67.5, 92.9] | 87.3 ± 3.5 [72.9, 98.0] | 81.4 | 62.4 | 0.172 | 0.169 |
| `M6_EpochSW_MultiBand` | `M6_EpochSW_MB_NestedL2LR_RG` | 80.0 ± 4.5 [67.1, 92.1] | 85.9 ± 4.7 [69.5, 97.3] | 79.6 | 60.4 | 0.167 | 0.138 |
| `M6_EpochSW_MultiBand` | `M6_EpochSW_MB_NestedL2LR_RG_FBCSP` | 82.9 ± 2.8 [70.4, 93.9] | 87.8 ± 3.3 [72.9, 98.3] | 82.6 | 66.1 | 0.161 | 0.162 |
| `M6_EpochSW_MultiBand` | `M6_EpochSW_MB_BandExpert_Equal_RG` | 78.9 ± 3.1 [64.3, 91.8] | 88.1 ± 1.6 [73.5, 98.5] | 78.0 | 58.1 | 0.141 | 0.100 |
| `M6_EpochSW_MultiBand` | `M6_EpochSW_MB_BandExpert_Equal_RG_FBCSP` | 77.9 ± 3.7 [63.6, 91.1] | 88.4 ± 1.6 [73.6, 98.6] | 76.8 | 56.0 | 0.141 | 0.103 |
| `M6_EpochSW_MultiBand` | `M6_EpochSW_MB_SVM_RG_FBCSP` | 78.9 ± 4.3 [65.0, 91.1] | 89.1 ± 1.8 [73.4, 99.4] | 77.7 | 58.2 | 0.129 | 0.129 |
| `M6_EpochSW_MultiBand` | `M6_EpochSW_MB_XGBoost_RG_FBCSP` | 83.6 ± 4.5 [72.9, 93.2] | 89.9 ± 4.2 [76.0, 98.8] | 85.2 | 68.8 | 0.124 | 0.085 |
| `M6_EpochSW_MultiBand` | `M6_EpochSW_MB_CatBoost_RG_FBCSP` | 83.6 ± 5.1 [71.4, 94.3] | 90.6 ± 2.8 [76.9, 99.2] | 85.0 | 68.3 | 0.120 | 0.074 |
| `M6_EpochSW_MultiBand` | `M6_EpochSW_MB_BaggedMLP_RG_FBCSP` | 77.1 ± 6.8 [65.3, 89.3] | 86.2 ± 2.7 [71.4, 97.3] | 77.6 | 54.7 | 0.147 | 0.069 |
| `M6_NoGamma_1_30Hz` | `M6_NoGamma_1_30Hz_NestedL2LR_RG` | 79.6 ± 6.3 [66.4, 91.4] | 87.0 ± 4.3 [73.1, 97.2] | 78.9 | 59.6 | 0.165 | 0.132 |
| `M6_NoGamma_1_30Hz` | `M6_NoGamma_1_30Hz_NestedL2LR_RG_FBCSP` | 81.1 ± 5.3 [68.9, 92.1] | 88.0 ± 3.8 [74.5, 97.7] | 80.4 | 62.5 | 0.164 | 0.154 |
| `M6_NoGamma_1_30Hz` | `M6_NoGamma_1_30Hz_BandExpert_Equal_RG` | 76.4 ± 4.8 [61.8, 90.0] | 88.5 ± 1.7 [74.1, 98.7] | 75.1 | 53.2 | 0.144 | 0.129 |
| `M6_NoGamma_1_30Hz` | `M6_NoGamma_1_30Hz_BandExpert_Equal_RG_FBCSP` | 75.4 ± 4.6 [61.1, 88.9] | 88.4 ± 1.9 [74.4, 98.5] | 73.7 | 51.2 | 0.143 | 0.126 |
| `M6_NoGamma_1_30Hz` | `M6_NoGamma_1_30Hz_SVM_RG_FBCSP` | 78.2 ± 5.4 [65.0, 90.4] | 88.6 ± 2.2 [74.2, 98.7] | 77.1 | 56.8 | 0.143 | 0.124 |
| `M6_NoGamma_1_30Hz` | `M6_NoGamma_1_30Hz_XGBoost_RG_FBCSP` | 83.2 ± 2.4 [73.2, 93.2] | 89.6 ± 3.5 [74.9, 98.8] | 85.4 | 69.6 | 0.126 | 0.083 |
| `M6_NoGamma_1_30Hz` | `M6_NoGamma_1_30Hz_CatBoost_RG_FBCSP` | 82.1 ± 3.8 [71.4, 92.5] | 89.7 ± 2.3 [75.3, 98.9] | 83.9 | 66.1 | 0.125 | 0.075 |
| `M6_NoGamma_1_30Hz` | `M6_NoGamma_1_30Hz_BaggedMLP_RG_FBCSP` | 77.5 ± 4.8 [64.6, 90.0] | 86.3 ± 2.6 [72.1, 97.3] | 78.6 | 55.6 | 0.147 | 0.072 |

### 2. Leave-One-Subject-Out (LOSO) Comparison

| Step | Model | LOSO BalAcc (%) [95% CI] | LOSO AUC (%) [95% CI] | Brier |
|---|---|---:|---:|---:|
| `M0_FrozenBaseline` | `M0_Original_MLP` | 78.6 [64.3, 92.9] | 83.7 [67.3, 96.9] | 0.171 |
| `M0_FrozenBaseline` | `M0_Original_CatBoost` | 82.1 [67.9, 92.9] | 87.2 [71.4, 98.5] | 0.141 |
| `M4_ModelSuite` | `M4_BandExpert_Equal_MB_RG` | 75.0 [57.1, 89.3] | 82.4 [64.5, 96.4] | 0.228 |
| `M4_ModelSuite` | `M4_BandExpert_MetaLR_MB_RG` | 71.4 [53.6, 89.3] | 72.4 [51.5, 90.8] | 0.210 |
| `M4_ModelSuite` | `M4_BandExpert_Equal_MB_RG_FBCSP` | 71.4 [53.6, 85.7] | 84.2 [67.3, 96.9] | 0.229 |
| `M4_ModelSuite` | `M4_BandExpert_MetaLR_MB_RG_FBCSP` | 67.9 [50.0, 85.7] | 74.5 [53.6, 92.9] | 0.205 |
| `M4_ModelSuite` | `M4_ShrinkLDA_MB_RG` | 71.4 [53.6, 89.3] | 80.6 [63.0, 95.2] | 0.286 |
| `M4_ModelSuite` | `M4_ShrinkLDA_MB_RG_FBCSP` | 71.4 [53.6, 89.3] | 80.1 [62.0, 94.4] | 0.287 |
| `M4_ModelSuite` | `M4_ShrinkLDA_MB_Full` | 67.9 [50.0, 85.7] | 81.6 [64.5, 95.7] | 0.321 |
| `M4_ModelSuite` | `M4_NestedL2LR_MB_RG` | 75.0 [57.1, 89.3] | 84.2 [66.3, 98.0] | 0.194 |
| `M4_ModelSuite` | `M4_NestedL2LR_MB_RG_FBCSP` | 71.4 [53.6, 85.7] | 84.7 [67.3, 98.0] | 0.188 |
| `M4_ModelSuite` | `M4_NestedL2LR_MB_Full` | 75.0 [57.1, 89.3] | 80.1 [61.2, 95.4] | 0.197 |
| `M4_ModelSuite` | `M4_NestedSVM_MB_RG` | 85.7 [71.4, 96.4] | 89.3 [72.4, 100.0] | 0.140 |
| `M4_ModelSuite` | `M4_XGBoost_MB_RG` | 78.6 [60.7, 92.9] | 83.2 [63.8, 98.0] | 0.150 |
| `M4_ModelSuite` | `M4_CatBoost_MB_RG` | 75.0 [57.1, 89.3] | 89.3 [75.0, 98.5] | 0.150 |
| `M4_ModelSuite` | `M4_NestedBaggedMLP_MB_RG` | 67.9 [50.0, 85.7] | 79.6 [62.2, 93.9] | 0.196 |
| `M4_ModelSuite` | `M4_NestedBaggedMLP_MB_RG_FBCSP` | 75.0 [57.1, 89.3] | 83.2 [65.3, 96.9] | 0.177 |
| `M5_Sensitivity_NoGamma` | `S_NoGamma_1_30Hz_ShrinkLDA` | 67.9 [50.0, 85.7] | 80.1 [62.8, 94.9] | 0.306 |
| `M5_Sensitivity_NoGamma` | `S_NoGamma_1_30Hz_NestedL2LR` | 75.0 [57.1, 89.3] | 78.6 [60.2, 94.4] | 0.200 |
| `M5_Sensitivity_NoGamma` | `S_NoGamma_1_30Hz_BandExpertEqual` | 71.4 [53.6, 89.3] | 83.2 [65.6, 96.9] | 0.260 |
| `M6_EpochSW_MultiBand` | `M6_EpochSW_MB_NestedL2LR_RG` | 75.0 [57.1, 89.3] | 81.1 [62.2, 96.9] | 0.180 |
| `M6_EpochSW_MultiBand` | `M6_EpochSW_MB_NestedL2LR_RG_FBCSP` | 75.0 [57.1, 89.3] | 82.1 [63.3, 98.0] | 0.179 |
| `M6_EpochSW_MultiBand` | `M6_EpochSW_MB_BandExpert_Equal_RG` | 78.6 [64.3, 92.9] | 84.7 [67.9, 97.4] | 0.149 |
| `M6_EpochSW_MultiBand` | `M6_EpochSW_MB_BandExpert_Equal_RG_FBCSP` | 78.6 [64.3, 92.9] | 85.2 [68.4, 97.4] | 0.148 |
| `M6_EpochSW_MultiBand` | `M6_EpochSW_MB_SVM_RG_FBCSP` | 78.6 [64.3, 92.9] | 88.8 [72.4, 99.5] | 0.144 |
| `M6_EpochSW_MultiBand` | `M6_EpochSW_MB_XGBoost_RG_FBCSP` | 71.4 [57.1, 85.7] | 87.2 [70.4, 98.5] | 0.149 |
| `M6_EpochSW_MultiBand` | `M6_EpochSW_MB_CatBoost_RG_FBCSP` | 82.1 [67.9, 92.9] | 89.8 [75.0, 99.5] | 0.123 |
| `M6_EpochSW_MultiBand` | `M6_EpochSW_MB_BaggedMLP_RG_FBCSP` | 67.9 [50.0, 85.7] | 82.1 [64.8, 95.9] | 0.176 |

### 3. Paired Subject-Level Bootstrap Gains vs Frozen Stage 1b Original (10×5-Fold, 2,000 Resamples)

| Model | vs Baseline | ΔBalAcc (pp) [95% CI] | Sig (95%) | ΔAUC (pp) [95% CI] | Sig (95%) |
|---|---|---:|:---:|---:|:---:|
| `M4_BandExpert_Equal_MB_RG` | `M0_Original_MLP` | -5.0 [-13.9, +3.2] | No | -3.5 [-11.4, +3.2] | No |
| `M4_BandExpert_Equal_MB_RG` | `M0_Original_CatBoost` | -10.4 [-21.8, +1.1] | No | -5.8 [-13.4, -0.1] | Yes |
| `M4_BandExpert_MetaLR_MB_RG` | `M0_Original_MLP` | -8.6 [-17.1, -1.1] | Yes | -12.0 [-21.9, -3.1] | Yes |
| `M4_BandExpert_MetaLR_MB_RG` | `M0_Original_CatBoost` | -13.9 [-24.3, -3.6] | Yes | -14.3 [-22.8, -6.2] | Yes |
| `M4_BandExpert_Equal_MB_RG_FBCSP` | `M0_Original_MLP` | -4.3 [-12.9, +3.6] | No | -3.3 [-11.3, +3.3] | No |
| `M4_BandExpert_Equal_MB_RG_FBCSP` | `M0_Original_CatBoost` | -9.6 [-20.7, +0.7] | No | -5.6 [-11.7, -0.9] | Yes |
| `M4_BandExpert_MetaLR_MB_RG_FBCSP` | `M0_Original_MLP` | -9.3 [-18.2, -1.8] | Yes | -11.5 [-21.6, -2.7] | Yes |
| `M4_BandExpert_MetaLR_MB_RG_FBCSP` | `M0_Original_CatBoost` | -14.6 [-24.3, -5.7] | Yes | -13.8 [-22.0, -6.0] | Yes |
| `M4_ShrinkLDA_MB_RG` | `M0_Original_MLP` | -9.3 [-20.4, +0.7] | No | -6.9 [-18.3, +2.5] | No |
| `M4_ShrinkLDA_MB_RG` | `M0_Original_CatBoost` | -14.6 [-27.1, -2.5] | Yes | -9.2 [-19.5, -0.8] | Yes |
| `M4_ShrinkLDA_MB_RG_FBCSP` | `M0_Original_MLP` | -10.0 [-21.1, +0.0] | No | -6.3 [-16.9, +2.5] | No |
| `M4_ShrinkLDA_MB_RG_FBCSP` | `M0_Original_CatBoost` | -15.4 [-25.7, -5.4] | Yes | -8.6 [-17.3, -1.5] | Yes |
| `M4_ShrinkLDA_MB_Full` | `M0_Original_MLP` | -10.0 [-20.4, -0.7] | Yes | -8.6 [-19.9, +0.5] | No |
| `M4_ShrinkLDA_MB_Full` | `M0_Original_CatBoost` | -15.4 [-26.4, -5.0] | Yes | -10.9 [-21.8, -1.9] | Yes |
| `M4_NestedL2LR_MB_RG` | `M0_Original_MLP` | -2.9 [-13.2, +7.5] | No | -3.5 [-12.6, +5.0] | No |
| `M4_NestedL2LR_MB_RG` | `M0_Original_CatBoost` | -8.2 [-20.4, +5.0] | No | -5.8 [-13.9, +0.7] | No |
| `M4_NestedL2LR_MB_RG_FBCSP` | `M0_Original_MLP` | +1.1 [-8.9, +10.7] | No | -1.0 [-9.0, +6.7] | No |
| `M4_NestedL2LR_MB_RG_FBCSP` | `M0_Original_CatBoost` | -4.3 [-15.0, +6.8] | No | -3.3 [-9.8, +1.6] | No |
| `M4_NestedL2LR_MB_Full` | `M0_Original_MLP` | -1.8 [-11.1, +6.8] | No | -7.3 [-17.4, +1.2] | No |
| `M4_NestedL2LR_MB_Full` | `M0_Original_CatBoost` | -7.1 [-17.5, +3.9] | No | -9.6 [-18.4, -2.6] | Yes |
| `M4_NestedSVM_MB_RG` | `M0_Original_MLP` | +1.1 [-7.9, +8.9] | No | +0.6 [-6.9, +8.3] | No |
| `M4_NestedSVM_MB_RG` | `M0_Original_CatBoost` | -4.3 [-14.7, +6.8] | No | -1.7 [-9.5, +6.2] | No |
| `M4_XGBoost_MB_RG` | `M0_Original_MLP` | -2.9 [-16.1, +9.6] | No | -4.6 [-19.4, +8.2] | No |
| `M4_XGBoost_MB_RG` | `M0_Original_CatBoost` | -8.2 [-18.6, +2.1] | No | -6.9 [-18.9, +3.5] | No |
| `M4_CatBoost_MB_RG` | `M0_Original_MLP` | -1.1 [-13.6, +11.1] | No | -1.4 [-14.7, +10.9] | No |
| `M4_CatBoost_MB_RG` | `M0_Original_CatBoost` | -6.4 [-16.4, +2.9] | No | -3.7 [-14.0, +6.2] | No |
| `M4_NestedBaggedMLP_MB_RG` | `M0_Original_MLP` | -3.9 [-10.4, +2.9] | No | -5.3 [-13.6, +2.9] | No |
| `M4_NestedBaggedMLP_MB_RG` | `M0_Original_CatBoost` | -9.3 [-20.7, +2.5] | No | -7.6 [-16.0, -0.7] | Yes |
| `M4_NestedBaggedMLP_MB_RG_FBCSP` | `M0_Original_MLP` | -2.5 [-12.9, +6.4] | No | -4.0 [-17.6, +7.0] | No |
| `M4_NestedBaggedMLP_MB_RG_FBCSP` | `M0_Original_CatBoost` | -7.9 [-16.1, -0.7] | Yes | -6.3 [-18.2, +2.9] | No |
| `S_NoGamma_1_30Hz_ShrinkLDA` | `M0_Original_MLP` | -8.6 [-17.5, -0.7] | Yes | -7.2 [-16.6, +0.4] | No |
| `S_NoGamma_1_30Hz_ShrinkLDA` | `M0_Original_CatBoost` | -13.9 [-26.1, -2.1] | Yes | -9.5 [-18.7, -2.1] | Yes |
| `S_NoGamma_1_30Hz_NestedL2LR` | `M0_Original_MLP` | -2.9 [-12.9, +6.8] | No | -3.5 [-11.4, +3.8] | No |
| `S_NoGamma_1_30Hz_NestedL2LR` | `M0_Original_CatBoost` | -8.2 [-22.9, +6.4] | No | -5.8 [-13.7, +1.8] | No |
| `S_NoGamma_1_30Hz_BandExpertEqual` | `M0_Original_MLP` | -5.7 [-13.6, +1.1] | No | -3.5 [-11.3, +2.8] | No |
| `S_NoGamma_1_30Hz_BandExpertEqual` | `M0_Original_CatBoost` | -11.1 [-23.9, +1.1] | No | -5.8 [-13.5, +0.6] | No |
| `S_NoGamma_1_30Hz_NestedBaggedMLP` | `M0_Original_MLP` | -3.9 [-11.4, +3.6] | No | -6.4 [-15.1, +1.4] | No |
| `S_NoGamma_1_30Hz_NestedBaggedMLP` | `M0_Original_CatBoost` | -9.3 [-21.4, +2.9] | No | -8.7 [-17.0, -1.5] | Yes |
| `M6_EpochSW_MB_NestedL2LR_RG` | `M0_Original_MLP` | +2.5 [-5.7, +11.8] | No | -0.8 [-8.6, +7.4] | No |
| `M6_EpochSW_MB_NestedL2LR_RG` | `M0_Original_CatBoost` | -2.9 [-14.6, +9.3] | No | -3.1 [-9.2, +2.5] | No |
| `M6_EpochSW_MB_NestedL2LR_RG_FBCSP` | `M0_Original_MLP` | +5.4 [-2.5, +14.3] | No | +1.1 [-5.8, +8.7] | No |
| `M6_EpochSW_MB_NestedL2LR_RG_FBCSP` | `M0_Original_CatBoost` | -0.0 [-11.8, +12.2] | No | -1.2 [-6.9, +4.5] | No |
| `M6_EpochSW_MB_BandExpert_Equal_RG` | `M0_Original_MLP` | +1.4 [-7.5, +11.1] | No | +1.4 [-5.4, +8.8] | No |
| `M6_EpochSW_MB_BandExpert_Equal_RG` | `M0_Original_CatBoost` | -3.9 [-17.1, +8.9] | No | -0.9 [-7.2, +5.4] | No |
| `M6_EpochSW_MB_BandExpert_Equal_RG_FBCSP` | `M0_Original_MLP` | +0.4 [-8.2, +9.6] | No | +1.7 [-4.9, +9.1] | No |
| `M6_EpochSW_MB_BandExpert_Equal_RG_FBCSP` | `M0_Original_CatBoost` | -5.0 [-17.9, +7.9] | No | -0.6 [-6.8, +5.5] | No |
| `M6_EpochSW_MB_SVM_RG_FBCSP` | `M0_Original_MLP` | +1.4 [-7.5, +11.1] | No | +2.4 [-5.0, +10.6] | No |
| `M6_EpochSW_MB_SVM_RG_FBCSP` | `M0_Original_CatBoost` | -3.9 [-14.3, +5.7] | No | +0.2 [-5.5, +5.2] | No |
| `M6_EpochSW_MB_XGBoost_RG_FBCSP` | `M0_Original_MLP` | +6.1 [-1.8, +13.6] | No | +3.3 [-3.2, +10.9] | No |
| `M6_EpochSW_MB_XGBoost_RG_FBCSP` | `M0_Original_CatBoost` | +0.7 [-4.6, +5.4] | No | +1.0 [-3.2, +5.4] | No |
| `M6_EpochSW_MB_CatBoost_RG_FBCSP` | `M0_Original_MLP` | +6.1 [-1.4, +13.6] | No | +3.9 [-2.1, +11.3] | No |
| `M6_EpochSW_MB_CatBoost_RG_FBCSP` | `M0_Original_CatBoost` | +0.7 [-5.0, +6.4] | No | +1.6 [-2.6, +6.2] | No |
| `M6_EpochSW_MB_BaggedMLP_RG_FBCSP` | `M0_Original_MLP` | -0.4 [-7.1, +7.9] | No | -0.5 [-7.5, +6.8] | No |
| `M6_EpochSW_MB_BaggedMLP_RG_FBCSP` | `M0_Original_CatBoost` | -5.7 [-16.4, +4.6] | No | -2.8 [-9.3, +2.8] | No |
| `M6_NoGamma_1_30Hz_NestedL2LR_RG` | `M0_Original_MLP` | +2.1 [-5.4, +11.1] | No | +0.3 [-5.9, +6.7] | No |
| `M6_NoGamma_1_30Hz_NestedL2LR_RG` | `M0_Original_CatBoost` | -3.2 [-16.1, +10.0] | No | -2.0 [-7.6, +3.5] | No |
| `M6_NoGamma_1_30Hz_NestedL2LR_RG_FBCSP` | `M0_Original_MLP` | +3.6 [-2.9, +11.1] | No | +1.3 [-4.0, +7.1] | No |
| `M6_NoGamma_1_30Hz_NestedL2LR_RG_FBCSP` | `M0_Original_CatBoost` | -1.8 [-13.6, +10.4] | No | -1.0 [-6.2, +4.5] | No |
| `M6_NoGamma_1_30Hz_BandExpert_Equal_RG` | `M0_Original_MLP` | -1.1 [-10.4, +8.2] | No | +1.8 [-5.0, +8.6] | No |
| `M6_NoGamma_1_30Hz_BandExpert_Equal_RG` | `M0_Original_CatBoost` | -6.4 [-20.4, +7.5] | No | -0.5 [-7.6, +6.4] | No |
| `M6_NoGamma_1_30Hz_BandExpert_Equal_RG_FBCSP` | `M0_Original_MLP` | -2.1 [-11.8, +7.9] | No | +1.7 [-4.9, +8.1] | No |
| `M6_NoGamma_1_30Hz_BandExpert_Equal_RG_FBCSP` | `M0_Original_CatBoost` | -7.5 [-21.8, +6.4] | No | -0.6 [-7.3, +6.0] | No |
| `M6_NoGamma_1_30Hz_SVM_RG_FBCSP` | `M0_Original_MLP` | +0.7 [-6.8, +7.9] | No | +1.9 [-4.7, +8.6] | No |
| `M6_NoGamma_1_30Hz_SVM_RG_FBCSP` | `M0_Original_CatBoost` | -4.6 [-15.7, +5.4] | No | -0.4 [-5.1, +4.4] | No |
| `M6_NoGamma_1_30Hz_XGBoost_RG_FBCSP` | `M0_Original_MLP` | +5.7 [-0.4, +11.8] | No | +3.0 [-3.2, +10.2] | No |
| `M6_NoGamma_1_30Hz_XGBoost_RG_FBCSP` | `M0_Original_CatBoost` | +0.4 [-7.1, +7.9] | No | +0.7 [-4.3, +6.0] | No |
| `M6_NoGamma_1_30Hz_CatBoost_RG_FBCSP` | `M0_Original_MLP` | +4.6 [+0.4, +8.9] | Yes | +3.0 [-3.2, +9.8] | No |
| `M6_NoGamma_1_30Hz_CatBoost_RG_FBCSP` | `M0_Original_CatBoost` | -0.7 [-6.8, +5.7] | No | +0.7 [-3.9, +5.7] | No |
| `M6_NoGamma_1_30Hz_BaggedMLP_RG_FBCSP` | `M0_Original_MLP` | +0.0 [-8.6, +8.6] | No | -0.4 [-7.9, +6.9] | No |
| `M6_NoGamma_1_30Hz_BaggedMLP_RG_FBCSP` | `M0_Original_CatBoost` | -5.4 [-17.9, +6.8] | No | -2.7 [-10.0, +3.9] | No |

### 4. Permuted-Label Leakage Verification (0.0% Leakage Null Control)

| Model | # Perms | Permuted BalAcc (% ± SD) | Permuted AUC (% ± SD) |
|---|---:|---:|---:|
| `M4_BandExpert_Equal_MB_RG` | 20 | 49.6 ± 12.4 | 48.0 ± 13.7 |
| `M4_BandExpert_MetaLR_MB_RG` | 20 | 50.5 ± 11.7 | 49.4 ± 13.5 |
| `M4_NestedBaggedMLP_MB_RG` | 5 | 55.0 ± 10.3 | 54.6 ± 12.9 |
| `M4_NestedL2LR_MB_RG` | 20 | 48.0 ± 12.9 | 45.0 ± 15.5 |
| `M4_ShrinkLDA_MB_Full` | 20 | 50.4 ± 12.4 | 46.8 ± 15.2 |
| `M4_ShrinkLDA_MB_RG` | 20 | 48.8 ± 12.2 | 46.9 ± 14.5 |
| `M6_EpochSW_MB_BandExpert_Equal_RG_FBCSP` | 20 | 48.6 ± 11.9 | 46.7 ± 13.8 |
| `M6_EpochSW_MB_SVM_RG_FBCSP` | 20 | 48.4 ± 12.3 | 45.5 ± 15.3 |

### 5. Spectral Frequency-Band Ablation & Learned Meta-Fusion Weights

| Band | Band-Only BalAcc (%) | Band-Only AUC (%) | Leave-Band-Out AUC (%) | ΔAUC vs All-5 (pp, Sig) | Meta-LR Weight (± SD) |
|---|---:|---:|---:|---:|---:|
| **Delta** | 72.5 ± 4.5 | 76.4 ± 2.9 | 81.5 ± 3.3 | +1.8 (No) | +0.383 ± 0.284 |
| **Theta** | 69.3 ± 4.5 | 80.2 ± 4.0 | 79.7 ± 3.2 | -0.1 (No) | +0.302 ± 0.253 |
| **Alpha** | 66.4 ± 5.9 | 80.0 ± 4.9 | 79.5 ± 3.2 | -0.3 (No) | +0.367 ± 0.290 |
| **Beta** | 76.8 ± 3.5 | 86.0 ± 3.6 | 81.3 ± 3.9 | +1.5 (No) | +0.382 ± 0.398 |
| **LowGamma** | 71.1 ± 4.3 | 75.7 ± 3.3 | 79.5 ± 4.5 | -0.3 (No) | +0.232 ± 0.313 |

### 6. 5×5 Band-by-Region Subject AUC (%) Matrix (Single Band + Single Region ShrinkLDA)

| Region | Delta (1–4 Hz) | Theta (4–8 Hz) | Alpha (8–13 Hz) | Beta (13–30 Hz) | LowGamma (30–45 Hz) |
|---|---:|---:|---:|---:|---:|
| **Temporal** | 76.4 | 81.3 | 85.1 | 94.2 | 80.8 |
| **Occipital** | 55.4 | 54.6 | 55.0 | 68.9 | 48.5 |
| **Parietal** | 70.8 | 61.1 | 45.2 | 39.9 | 51.1 |
| **Central** | 69.9 | 61.6 | 60.6 | 63.3 | 68.9 |
| **Frontal** | 65.9 | 63.1 | 52.7 | 80.5 | 74.7 |
