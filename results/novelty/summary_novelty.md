# Novelty Extensions Master Summary (`results/novelty/summary_novelty.md`)

*Auto-generated directly from saved prediction CSVs by `make_novelty_report.py`. Zero hard-coded values.*

## N1: Disentangled Geometry (Power vs Scale-Invariant Corr-RG vs Cov-RG) & SW-ShrinkLDA

### Dataset-1: Moscow (N=84)

| Model | 10×5-Fold Acc [95% CI] | 10×5-Fold BalAcc [95% CI] | 10×5-Fold AUC [95% CI] | Brier | ECE | LOSO Acc / AUC |
|---|---:|---:|---:|---:|---:|---:|
| `N1_PowerOnly_SW_ShrinkLDA` | 71.7% [63.3, 79.2] | 71.5% [63.0, 79.0] | 76.7% [67.1, 85.0] | 0.197 | 0.092 | 75.0% / 75.1% |
| `N1_PowerOnly_SW_CatBoost` | 80.8% [73.6, 87.3] | 80.7% [73.2, 87.1] | 88.2% [80.9, 94.1] | 0.140 | 0.118 | 83.3% / 90.5% |
| `N1_CorrRG_SW_ShrinkLDA` | 84.8% [78.1, 90.7] | 84.7% [78.0, 90.6] | 92.1% [86.3, 96.6] | 0.110 | 0.092 | 86.9% / 94.3% |
| `N1_CorrRG_SW_SVM` | 81.7% [74.6, 88.1] | 81.2% [74.0, 87.8] | 89.9% [82.7, 95.3] | 0.128 | 0.089 | 84.5% / 91.3% |
| `N1_CorrRG_SW_CatBoost` | 84.2% [76.7, 91.3] | 84.1% [76.4, 91.1] | 90.4% [83.3, 96.0] | 0.127 | 0.115 | 83.3% / 89.9% |
| `N1_CovRG_SW_ShrinkLDA` | 85.0% [78.7, 90.8] | 84.9% [78.4, 90.8] | 93.6% [88.7, 97.2] | 0.102 | 0.087 | 88.1% / 95.4% |
| `N1_CovFull_SW_ShrinkLDA` | 86.3% [80.1, 92.3] | 86.2% [79.9, 92.3] | 94.9% [90.7, 97.9] | 0.091 | 0.084 | 88.1% / 96.9% |
| `N1_Disentangled_SW_ShrinkLDA` | 86.4% [80.5, 91.8] | 86.3% [80.3, 91.7] | 94.3% [89.9, 97.7] | 0.094 | 0.091 | 89.3% / 96.7% |
| `N1_Disentangled_SW_SVM` | 84.3% [78.0, 90.5] | 83.9% [77.3, 90.4] | 93.2% [88.3, 97.2] | 0.105 | 0.084 | 84.5% / 94.0% |
| `N1_Disentangled_SW_CatBoost` | 84.6% [77.5, 91.1] | 84.5% [77.3, 91.0] | 93.2% [87.7, 97.5] | 0.109 | 0.099 | 85.7% / 93.0% |
| `N1_RiemKernel_CovFBCSP` | 86.4% [80.7, 91.7] | 86.3% [80.6, 91.6] | 92.7% [86.8, 97.3] | 0.103 | 0.087 | 86.9% / 92.8% |

**Key Paired Bootstrap Contrasts (2,000 stratified subject resamples):**

| Model A vs Model B | ΔBalAcc (pp) [95% CI] | p | Sig | ΔAUC (pp) [95% CI] | p | Sig |
|---|---:|---:|:---:|---:|---:|:---:|
| `N1_CorrRG_SW_CatBoost` vs `M0_Original_MLP` | +6.7 [+1.6, +11.3] | 0.012 | Yes | +5.6 [+1.9, +9.6] | 0.005 | Yes |
| `N1_CorrRG_SW_CatBoost` vs `M0_Original_XGBoost` | +0.8 [-5.5, +6.9] | 0.814 | No | -0.7 [-5.5, +3.9] | 0.762 | No |
| `N1_CorrRG_SW_CatBoost` vs `N1_PowerOnly_SW_CatBoost` | +3.4 [-7.3, +14.2] | 0.535 | No | +2.2 [-7.3, +12.1] | 0.660 | No |
| `N1_CorrRG_SW_ShrinkLDA` vs `N1_PowerOnly_SW_ShrinkLDA` | +13.2 [+5.0, +21.8] | 0.004 | Yes | +15.3 [+6.6, +24.6] | 0.002 | Yes |
| `N1_Disentangled_SW_CatBoost` vs `M0_Original_MLP` | +7.1 [+2.6, +11.6] | 0.002 | Yes | +8.4 [+5.1, +12.3] | 0.000 | Yes |
| `N1_Disentangled_SW_CatBoost` vs `N1_CorrRG_SW_CatBoost` | +0.4 [-2.0, +2.7] | 0.759 | No | +2.8 [+0.8, +5.2] | 0.001 | Yes |
| `N1_CovFull_SW_ShrinkLDA` vs `M0_Original_MLP` | +8.9 [+3.8, +14.1] | 0.001 | Yes | +10.1 [+5.4, +15.4] | 0.000 | Yes |
| `N1_Disentangled_SW_ShrinkLDA` vs `M0_Original_MLP` | +8.9 [+3.9, +14.4] | 0.002 | Yes | +9.5 [+5.0, +14.7] | 0.000 | Yes |

**20-Permutation Subject-Label Null Control (0.0% Leakage Verification):**

- `N1_CorrRG_SW_ShrinkLDA`: Perm BalAcc = **50.0 ± 6.4%**, Perm AUC = **49.9 ± 7.7%**
- `N1_CovFull_SW_ShrinkLDA`: Perm BalAcc = **49.2 ± 7.5%**, Perm AUC = **51.2 ± 9.2%**
- `N1_Disentangled_SW_ShrinkLDA`: Perm BalAcc = **49.6 ± 6.8%**, Perm AUC = **51.0 ± 7.1%**

### Dataset-2: Poland RepOD (N=28)

| Model | 10×5-Fold Acc [95% CI] | 10×5-Fold BalAcc [95% CI] | 10×5-Fold AUC [95% CI] | Brier | ECE | LOSO Acc / AUC |
|---|---:|---:|---:|---:|---:|---:|
| `N1_PowerOnly_SW_ShrinkLDA` | 68.9% [53.9, 83.2] | 68.9% [53.9, 83.2] | 70.1% [50.4, 87.9] | 0.227 | 0.203 | 67.9% / 61.7% |
| `N1_PowerOnly_SW_CatBoost` | 73.9% [59.6, 86.8] | 73.9% [59.6, 86.8] | 74.9% [54.6, 91.7] | 0.206 | 0.199 | 67.9% / 68.4% |
| `N1_CorrRG_SW_ShrinkLDA` | 80.7% [66.4, 92.9] | 80.7% [66.4, 92.9] | 83.1% [65.0, 97.1] | 0.167 | 0.196 | 82.1% / 81.1% |
| `N1_CorrRG_SW_SVM` | 84.6% [73.6, 94.6] | 84.6% [73.6, 94.6] | 90.2% [75.6, 99.3] | 0.124 | 0.176 | 85.7% / 90.3% |
| `N1_CorrRG_SW_CatBoost` | 88.9% [79.3, 97.1] | 88.9% [79.3, 97.1] | 93.5% [81.6, 99.9] | 0.100 | 0.163 | 85.7% / 94.9% |
| `N1_CovRG_SW_ShrinkLDA` | 77.1% [62.5, 90.4] | 77.1% [62.5, 90.4] | 84.3% [67.9, 96.8] | 0.163 | 0.185 | 75.0% / 81.6% |
| `N1_CovFull_SW_ShrinkLDA` | 73.2% [58.2, 87.2] | 73.2% [58.2, 87.2] | 82.3% [65.3, 95.8] | 0.174 | 0.187 | 71.4% / 78.1% |
| `N1_Disentangled_SW_ShrinkLDA` | 79.6% [65.3, 92.5] | 79.6% [65.3, 92.5] | 81.8% [64.1, 96.4] | 0.178 | 0.213 | 78.6% / 78.6% |
| `N1_Disentangled_SW_SVM` | 85.0% [72.9, 95.4] | 85.0% [72.9, 95.4] | 89.2% [73.8, 99.0] | 0.125 | 0.165 | 85.7% / 90.3% |
| `N1_Disentangled_SW_CatBoost` | 86.8% [76.8, 95.7] | 86.8% [76.8, 95.7] | 91.4% [78.9, 98.9] | 0.109 | 0.159 | 85.7% / 93.9% |
| `N1_RiemKernel_CovFBCSP` | 75.7% [61.4, 87.9] | 75.7% [61.4, 87.9] | 85.3% [68.4, 96.9] | 0.158 | 0.171 | 78.6% / 86.2% |

**Key Paired Bootstrap Contrasts (2,000 stratified subject resamples):**

| Model A vs Model B | ΔBalAcc (pp) [95% CI] | p | Sig | ΔAUC (pp) [95% CI] | p | Sig |
|---|---:|---:|:---:|---:|---:|:---:|
| `N1_CorrRG_SW_CatBoost` vs `M0_Original_MLP` | +11.4 [+3.6, +19.3] | 0.005 | Yes | +6.8 [+1.2, +14.3] | 0.009 | Yes |
| `N1_CorrRG_SW_CatBoost` vs `M0_Original_CatBoost` | +6.1 [+1.4, +12.5] | 0.001 | Yes | +4.5 [+0.1, +11.3] | 0.047 | Yes |
| `N1_CorrRG_SW_CatBoost` vs `N1_PowerOnly_SW_CatBoost` | +15.0 [+5.4, +25.7] | 0.002 | Yes | +18.6 [+4.7, +35.5] | 0.000 | Yes |
| `N1_CorrRG_SW_ShrinkLDA` vs `N1_PowerOnly_SW_ShrinkLDA` | +11.8 [-4.3, +28.6] | 0.173 | No | +13.0 [-2.4, +29.4] | 0.108 | No |
| `N1_Disentangled_SW_CatBoost` vs `M0_Original_MLP` | +9.3 [+2.9, +15.7] | 0.006 | Yes | +4.7 [+0.2, +10.3] | 0.043 | Yes |
| `N1_Disentangled_SW_CatBoost` vs `N1_CorrRG_SW_CatBoost` | -2.1 [-5.4, +0.4] | 0.156 | No | -2.1 [-5.1, -0.1] | 0.039 | Yes |
| `N1_CovFull_SW_ShrinkLDA` vs `M0_Original_MLP` | -4.3 [-14.6, +7.1] | 0.452 | No | -4.3 [-14.9, +5.1] | 0.402 | No |
| `N1_Disentangled_SW_ShrinkLDA` vs `M0_Original_MLP` | +2.1 [-7.1, +11.8] | 0.690 | No | -4.9 [-15.6, +4.4] | 0.323 | No |

**20-Permutation Subject-Label Null Control (0.0% Leakage Verification):**

- `N1_CorrRG_SW_ShrinkLDA`: Perm BalAcc = **43.2 ± 8.8%**, Perm AUC = **41.0 ± 10.5%**
- `N1_CovFull_SW_ShrinkLDA`: Perm BalAcc = **44.1 ± 10.2%**, Perm AUC = **44.9 ± 11.9%**
- `N1_Disentangled_SW_ShrinkLDA`: Perm BalAcc = **44.1 ± 7.8%**, Perm AUC = **42.0 ± 11.2%**

---
## N2: True Zero-Shot Cross-Dataset Transfer (Moscow 16-ch Adolescents ↔ Poland 19-ch Adults)

**Harmonized 16-ch 128 Hz 20 s Within-Site Sanity Check (SW-ShrinkLDA):**

- MOSCOW (`CovRG`): BalAcc = **84.2%**, AUC = **92.1%**
- MOSCOW (`CorrRG`): BalAcc = **79.2%**, AUC = **89.3%**
- POLAND (`CovRG`): BalAcc = **75.0%**, AUC = **80.6%**
- POLAND (`CorrRG`): BalAcc = **71.4%**, AUC = **82.7%**

**Cross-Site Learned Weight Alignment (Moscow vs Poland, 136 tangent coordinates/band):**

| Manifold | Band | Cosine Sim | Spearman r | Spearman p | Perm p (one-sided >=) |
|---|---|---:|---:|---:|---:|
| `CovRG` | Delta | -0.245 | -0.162 | 0.0601 | 0.9995 |
| `CovRG` | Theta | -0.232 | -0.102 | 0.2351 | 0.9940 |
| `CovRG` | Alpha | -0.214 | -0.157 | 0.0678 | 0.9930 |
| `CovRG` | Beta | -0.221 | -0.134 | 0.1206 | 0.9950 |
| `CovRG` | LowGamma | -0.254 | -0.140 | 0.1046 | 0.9975 |
| `CorrRG` | Delta | -0.319 | -0.264 | 0.0019 | 0.9990 |
| `CorrRG` | Theta | -0.147 | -0.131 | 0.1288 | 0.9510 |
| `CorrRG` | Alpha | -0.003 | +0.077 | 0.3712 | 0.5412 |
| `CorrRG` | Beta | +0.050 | +0.110 | 0.2005 | 0.3003 |
| `CorrRG` | LowGamma | -0.226 | -0.118 | 0.1697 | 0.9955 |

**Representative Zero-Shot Cross-Site Transfer Results (Zero Target Labels):**

| Direction | Config | Classifier | Subj BalAcc | Subj AUC [95% CI] | Perm p (AUC >=) |
|---|---|---|---:|---:|---:|
| `moscow_to_poland` | `T0_Naive_CovRG_1_45` | `CatBoost` | 25.0% | 17.9% [4.1, 36.2] | 0.9985 |
| `moscow_to_poland` | `T2a_SiteRPA_CovRG_1_45` | `CatBoost` | 25.0% | 18.9% [4.6, 37.3] | 0.9985 |
| `moscow_to_poland` | `T1_SiteRecenter_CovRG_1_45` | `CatBoost` | 25.0% | 19.9% [5.1, 38.3] | 0.9955 |
| `moscow_to_poland` | `T3c_SiteZScore_CorrRG_1_30_EMGFree` | `NestedSVM` | 53.6% | 44.9% [22.4, 67.9] | 0.6877 |
| `moscow_to_poland` | `T3b_SiteZScore_CorrRG_1_45` | `NestedSVM` | 57.1% | 45.4% [22.4, 68.4] | 0.6692 |
| `moscow_to_poland` | `T0_Naive_CovRG_1_45` | `NestedSVM` | 50.0% | 50.0% [28.6, 72.4] | 0.5262 |
| `poland_to_moscow` | `T3b_SiteZScore_CorrRG_1_45` | `CatBoost` | 31.0% | 21.9% [12.5, 31.7] | 1.0000 |
| `poland_to_moscow` | `T3a_SiteRecenter_CorrRG_1_45` | `CatBoost` | 32.5% | 23.2% [13.8, 33.9] | 1.0000 |
| `poland_to_moscow` | `T2b_SiteZScore_CovRG_1_45` | `CatBoost` | 32.2% | 23.3% [14.0, 33.6] | 1.0000 |
| `poland_to_moscow` | `T3b_SiteZScore_CorrRG_1_45` | `NestedSVM` | 53.4% | 52.4% [40.1, 64.2] | 0.3693 |
| `poland_to_moscow` | `T3c_SiteZScore_CorrRG_1_30_EMGFree` | `NestedSVM` | 53.2% | 52.4% [39.9, 64.5] | 0.3643 |
| `poland_to_moscow` | `T3c_SiteZScore_CorrRG_1_30_EMGFree` | `NestedL2LR` | 56.0% | 53.0% [40.2, 64.8] | 0.3193 |

---
## N3: Strict EMG & Artifact Disentanglement Stress Tests (10×5-Fold)


### Dataset-1: Moscow (N=84)

| Stress Test | Acc [95% CI] | BalAcc [95% CI] | AUC [95% CI] | Brier |
|---|---:|---:|---:|---:|
| `N3a_1_20Hz_FullCap_CovFull_SW_ShrinkLDA` | 89.2% [83.8, 94.2] | 89.0% [83.6, 94.0] | 95.6% [91.9, 98.4] | 0.081 |
| `N3a_1_20Hz_FullCap_CovFull_SW_CatBoost` | 87.9% [81.3, 93.8] | 87.7% [81.1, 93.8] | 93.9% [88.8, 98.0] | 0.097 |
| `N3a_1_20Hz_FullCap_CorrRG_SW_CatBoost` | 83.5% [75.8, 90.5] | 83.3% [75.7, 90.3] | 89.7% [82.4, 95.8] | 0.132 |
| `N3b_NonTemporal_1_45Hz_CovFull_SW_ShrinkLDA` | 80.8% [74.4, 87.0] | 80.7% [73.9, 87.0] | 88.8% [82.4, 94.1] | 0.135 |
| `N3b_NonTemporal_1_45Hz_CovFull_SW_CatBoost` | 88.1% [82.7, 93.0] | 87.7% [82.0, 92.8] | 95.4% [92.1, 98.1] | 0.088 |
| `N3b_NonTemporal_1_30Hz_CovFull_SW_CatBoost` | 81.4% [74.9, 87.7] | 81.0% [74.4, 87.4] | 90.7% [84.8, 95.7] | 0.126 |
| `N3c_TemporalOnly_1_45Hz_PowerOnly_CatBoost` | 74.6% [66.9, 81.8] | 74.3% [66.6, 81.5] | 84.3% [76.4, 91.0] | 0.166 |
| `N3c_TemporalOnly_1_45Hz_CorrRG_CatBoost` | 86.2% [79.0, 92.5] | 86.2% [78.9, 92.6] | 90.9% [83.7, 96.7] | 0.114 |
| `N3c_TemporalOnly_1_45Hz_CovRG_CatBoost` | 88.7% [82.4, 94.2] | 88.6% [82.2, 94.2] | 93.8% [87.8, 98.4] | 0.093 |
| `N3c_TemporalOnly_1_20Hz_PowerOnly_CatBoost` | 65.0% [56.5, 72.7] | 64.8% [56.4, 72.7] | 70.7% [60.0, 80.5] | 0.237 |
| `N3c_TemporalOnly_1_20Hz_CorrRG_CatBoost` | 84.4% [76.7, 91.3] | 84.5% [76.7, 91.3] | 90.6% [83.4, 96.4] | 0.126 |
| `N3c_TemporalOnly_1_20Hz_CovRG_CatBoost` | 86.4% [79.5, 92.6] | 86.4% [79.4, 92.7] | 92.6% [86.2, 97.8] | 0.108 |

### Dataset-2: Poland RepOD (N=28)

| Stress Test | Acc [95% CI] | BalAcc [95% CI] | AUC [95% CI] | Brier |
|---|---:|---:|---:|---:|
| `N3a_1_20Hz_FullCap_CovFull_SW_ShrinkLDA` | 74.6% [60.0, 88.2] | 74.6% [60.0, 88.2] | 79.3% [61.5, 94.5] | 0.190 |
| `N3a_1_20Hz_FullCap_CovFull_SW_CatBoost` | 81.1% [70.3, 91.4] | 81.1% [70.3, 91.4] | 89.6% [75.7, 98.8] | 0.127 |
| `N3a_1_20Hz_FullCap_CorrRG_SW_CatBoost` | 83.9% [71.1, 95.7] | 83.9% [71.1, 95.7] | 90.4% [77.3, 99.1] | 0.120 |
| `N3b_NonTemporal_1_45Hz_CovFull_SW_ShrinkLDA` | 65.7% [48.9, 82.1] | 65.7% [48.9, 82.1] | 68.5% [49.7, 86.4] | 0.229 |
| `N3b_NonTemporal_1_45Hz_CovFull_SW_CatBoost` | 83.6% [71.1, 94.6] | 83.6% [71.1, 94.6] | 93.4% [84.3, 99.3] | 0.105 |
| `N3b_NonTemporal_1_30Hz_CovFull_SW_CatBoost` | 75.7% [62.9, 88.2] | 75.7% [62.9, 88.2] | 90.6% [79.3, 98.3] | 0.124 |
| `N3c_TemporalOnly_1_45Hz_PowerOnly_CatBoost` | 68.2% [52.5, 82.5] | 68.2% [52.5, 82.5] | 72.4% [53.3, 88.9] | 0.208 |
| `N3c_TemporalOnly_1_45Hz_CorrRG_CatBoost` | 85.0% [71.8, 95.7] | 85.0% [71.8, 95.7] | 90.4% [76.4, 99.8] | 0.121 |
| `N3c_TemporalOnly_1_45Hz_CovRG_CatBoost` | 78.6% [64.6, 91.4] | 78.6% [64.6, 91.4] | 83.6% [63.9, 98.5] | 0.156 |
| `N3c_TemporalOnly_1_20Hz_PowerOnly_CatBoost` | 62.5% [45.4, 78.2] | 62.5% [45.4, 78.2] | 74.0% [54.8, 89.5] | 0.209 |
| `N3c_TemporalOnly_1_20Hz_CorrRG_CatBoost` | 73.9% [58.6, 88.2] | 73.9% [58.6, 88.2] | 85.6% [69.3, 98.2] | 0.164 |
| `N3c_TemporalOnly_1_20Hz_CovRG_CatBoost` | 77.9% [62.8, 91.4] | 77.9% [62.8, 91.4] | 81.0% [61.9, 96.6] | 0.179 |

---
## N4: Clinical Reliability — Selective Prediction & Out-of-Fold Conformal Sets


### Dataset-1: Moscow (N=84)

| Model | ECE | Brier | Acc@100% | Acc@80% Cov | Acc@70% Cov | CV+ α=0.10 Coverage / Decisive% / Decisive Acc |
|---|---:|---:|---:|---:|---:|---|
| `M0_Orig_MLP` | 0.115 | 0.157 | 77.5% | 83.3% | 85.9% | 92.4% / 55.1% / 85.6% |
| `M0_Orig_XGBoost` | 0.091 | 0.122 | 83.6% | 89.0% | 91.7% | 92.6% / 74.3% / 90.1% |
| `M4_ShrinkLDA_MB_Full` | 0.123 | 0.120 | 87.4% | 94.6% | 96.3% | 92.3% / 89.0% / 91.3% |
| `M6_EpochSW_CatBoost` | 0.088 | 0.097 | 86.5% | 93.6% | 94.9% | 92.7% / 85.4% / 91.5% |
| `N1_CovFull_SW_ShrinkLDA` | 0.084 | 0.091 | 86.3% | 93.1% | 95.8% | 92.9% / 85.5% / 91.6% |
| `N1_Disentangled_CatBoost` | 0.099 | 0.109 | 84.6% | 92.5% | 95.3% | 92.4% / 83.0% / 90.8% |
| `N1_CorrRG_SW_CatBoost` | 0.115 | 0.127 | 84.2% | 89.1% | 90.8% | 93.0% / 70.7% / 90.0% |

### Dataset-2: Poland RepOD (N=28)

| Model | ECE | Brier | Acc@100% | Acc@80% Cov | Acc@70% Cov | CV+ α=0.10 Coverage / Decisive% / Decisive Acc |
|---|---:|---:|---:|---:|---:|---|
| `M0_Orig_MLP` | 0.144 | 0.147 | 77.5% | 85.0% | 86.0% | 96.1% / 35.7% / 87.9% |
| `M0_Orig_CatBoost` | 0.156 | 0.130 | 82.9% | 86.8% | 88.5% | 95.7% / 40.0% / 88.8% |
| `M4_ShrinkLDA_MB_Full` | 0.324 | 0.322 | 67.5% | 73.6% | 73.0% | 100.0% / 0.0% / nan% |
| `M6_EpochSW_CatBoost` | 0.146 | 0.120 | 83.6% | 90.5% | 91.0% | 95.4% / 40.4% / 86.9% |
| `N1_CovFull_SW_ShrinkLDA` | 0.187 | 0.174 | 73.2% | 81.4% | 84.0% | 95.4% / 21.4% / 76.1% |
| `N1_Disentangled_CatBoost` | 0.159 | 0.109 | 86.8% | 90.9% | 91.0% | 96.1% / 39.6% / 89.5% |
| `N1_CorrRG_SW_CatBoost` | 0.163 | 0.100 | 88.9% | 92.7% | 92.5% | 95.7% / 45.7% / 90.2% |
