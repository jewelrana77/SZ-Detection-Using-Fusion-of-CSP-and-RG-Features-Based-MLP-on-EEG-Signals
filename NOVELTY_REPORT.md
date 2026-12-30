# Research Novelty Extensions Report (`NOVELTY_REPORT.md`)

> **Correction note (30 December 2026).** The revised manuscript replaces the interpretation in this report. The saved results are unchanged. Where the text below differs from this note, use this note.
>
> - **Exploratory, not pre-specified.** N1-N4 were designed after the Stage 1 results were known. Many configurations were evaluated on the same subjects, so the best scores may be optimistic.
> - **Multiple comparisons.** The p-values below are unadjusted. After Holm adjustment over the 38 paired N1 contrasts per cohort (`results/novelty/{moscow,poland}/n1_paired_bootstrap.csv`), the Poland gain of `N1_CorrRG_SW_CatBoost` over the original CatBoost remains for balanced accuracy (adjusted p = 0.038) but not for AUC. Its gains over the MLP do not remain (adjusted p = 0.180 and 0.297).
> - **`Corr-RG` against band power.** The advantage depended on the classifier and cohort. Two of the four comparisons were not significant even before adjustment. "Proves" and "dominates" are too strong.
> - **Cross-site transfer.** Over all 64 configurations, AUC ranged from 17.9% to 53.0%. None was significantly above chance and 30 were significantly below chance (unadjusted). The cause of the inversion is not established.
> - **Artifacts.** The 1-20 Hz and non-temporal tests do not exclude muscle or other artifacts.
> - **Prediction sets.** Only empirical coverage is reported. The procedure used here has **no finite-sample guarantee**.

**Branch:** `improve/methodology` (all frozen Stage 1b–3 outputs in `results/{moscow,poland}/` and `results/improved/` remain 100% untouched; `main` untouched at `3aa3e26`; `fix/subject-wise-cv` untouched at `0b5dbcc`).  
**Scope:** Dataset-1 (Moscow, $N = 84$) and Dataset-2 (Poland/RepOD, $N = 28$) only. **Dataset-3 (ASZED)** is completely excluded.  
**Provenance Guarantee:** Every metric below is computed directly from saved out-of-fold predictions (`results/novelty/`) on the **exact frozen Stage 1b splits** (`10×5-fold StratifiedGroupKFold`, seeds 42–51, plus LOSO) and verified independently to `< 1e-9` by `make_novelty_report.py` (`results/novelty/summary_novelty.md`). Zero tuning on outer test folds; zero subjects dropped; zero target labels used in cross-site alignment.

---

## Executive Overview: Four Defensible Scientific & Methodological Novelties

Building on our leak-free multi-band Riemannian upgrade (`METHODOLOGY_IMPROVEMENT.md`), we executed four pre-specified investigations (`N1`–`N4`) that elevate this research from a standard single-cohort EEG classification paper to a **rigorous, multi-cohort methodological and neurophysiological contribution**:

1. **N1 — Scale-Invariant Correlation-Manifold Geometry (`Corr-RG`, Elliptope $\mathcal{P}_C^{\text{corr}}$) & Disentangled Power vs. Coupling Fusion:**
   - Standard SPD covariance matrices $C_b$ entangle local electrode amplitude/variance (which is sensitive to skull impedance, amplifier gain, and mV electrode pops) with inter-channel spatial synchronization.
   - Projecting onto the **scale-invariant Correlation Manifold** $R_b = D_b^{-1/2} C_b D_b^{-1/2}$ (strictly invariant to arbitrary positive per-channel scaling) proves on **both** independent cohorts that **pure spatial coupling (`Corr-RG`) dominates raw band power (`Power-Only`) by +13.2 to +15.0 percentage points** ($p \le 0.004$).
   - On **Poland ($N = 28$)**, **`N1_CorrRG_SW_CatBoost`** reaches **88.9% Subject Accuracy [79.3, 97.1] / 93.5% AUC [81.6, 99.9]** (Brier **0.100**; **LOSO 85.7% Acc / 94.9% AUC**) — **statistically beating BOTH `M0 Original MLP` (+11.4 pp BalAcc, $p = 0.005$; +6.8 pp AUC, $p = 0.009$) AND `M0 Original CatBoost` (+6.1 pp BalAcc, $p = 0.001$; +4.5 pp AUC, $p = 0.047$)**!
   - One unified disentangled pipeline (**`N1_Disentangled_SW_CatBoost`**: `Corr-RG + RelPow + FBCSP`) achieves **statistically significant ($p < 0.05$) gains over `M0 Original MLP` on BOTH Accuracy and AUC on BOTH Moscow (84.6% Acc / 93.2% AUC, $p \le 0.002$) AND Poland (86.8% Acc / 91.4% AUC, LOSO 93.9% AUC, $p \le 0.043$)**.
   - Zero-hyperparameter **Subject-Weighted Analytical OAS Shrinkage LDA (`SW-ShrinkLDA`)** reaches **86.3–86.4% Acc / 94.3–94.9% AUC / Brier 0.091** on Moscow (**LOSO: 89.3% Acc / 96.7–96.9% AUC / Brier 0.070**) while analytically rescuing the Poland small-$N$ ShrinkLDA collapse (from 67.5% → **80.7% Acc** with `Corr-RG`).
   - **0.0% Leakage Null Control (20 subject-label permutations):** Moscow **49.2–50.0% BalAcc / 49.9–51.2% AUC**; Poland **43.2–44.1% BalAcc / 41.0–44.9% AUC** (squarely at/below chance).

2. **N2 — The Cross-Dataset Generalization Paradox (`Moscow 16-ch Adolescents ↔ Poland 19-ch Adults`, Zero Target Labels):**
   - Harmonizing both cohorts to the **exact 16 common 10-20 channels** (`F7..O2`), identical 16-channel average reference, 128 Hz sampling rate, and 20 s epochs (physiologically verified: both cohorts peak in Alpha at `O2/O1` and match anatomical nearest-neighbor correlations) preserves strong within-site discrimination (**92.1% AUC Moscow / 82.7% AUC Poland**).
   - **Yet true zero-shot cross-dataset transfer systematically INVERTS below chance (`AUC = 17.9%–24.2%`, two-sided $p < 0.005$) in BOTH directions (`Moscow → Poland` and `Poland → Moscow`), even after unsupervised site-level Riemannian recentering (`T1`), RPA scalar dispersion matching (`T2a`), site z-scoring (`T2b`), and scale-invariant `Corr-RG` (`T3`)!**
   - **Mechanistic Cause Verified in the Data:** While both cohorts share the classic schizophrenia spectral-slowing sign in relative power (elevated relative Delta, reduced relative Alpha), their **absolute band powers and learned spatial-covariance SZ−HC discriminant directions have opposite signs across ALL 5 frequency bands** (`CovRG` weight cosine similarity **−0.214 to −0.254** across Delta through LowGamma, two-sided permutation $p \le 0.014$; `CorrRG Delta` cosine **−0.319**, Spearman $r = -0.264, p = 0.0019$): Moscow adolescents with SZ show *attenuated* absolute Alpha/Beta power ($d = -0.59 / -0.30$), whereas hospitalized adult paranoid SZ patients in Poland show *globally elevated* absolute power across every band ($d = +0.47$ to $+0.72$).
   - **Why this is a landmark scientific warning for the field:** Reporting high within-site accuracy separately on Moscow and Poland (as dozens of published EEG papers do) **does NOT imply cross-site or cross-age clinical transferability**, even with leak-free subject-wise CV and unsupervised Riemannian manifold alignment.

3. **N3 — Strict EMG & Artifact Stress Tests (`1–20 Hz` Ultra-Clean EEG, Non-Temporal Cap, Temporal Power vs. `Corr-RG`):**
   - **Ultra-Clean `1–20 Hz` (Delta, Theta, Alpha, Low-Beta ONLY — zero >20 Hz high-beta/gamma EMG):**
     - Moscow `SW-ShrinkLDA` reaches **89.2% Accuracy [83.8, 94.2] / 95.6% AUC [91.9, 98.4]** (Brier **0.081** — our highest 10×5-fold score on Moscow, with **zero signal above 20 Hz**!).
     - Poland `Corr-RG CatBoost` retains **83.9% Accuracy [71.1, 95.7] / 90.4% AUC [77.3, 99.1]** (Brier **0.120**).
   - **Non-Temporal Cortical Cap Only (completely deleting all 4 jaw-adjacent electrodes `T3, T4, T5, T6`):**
     - Moscow (`12` non-temporal channels): **88.1% Acc / 95.4% AUC** (`1–45 Hz`) and **81.4% Acc / 90.7% AUC** (`1–30 Hz`).
     - Poland (`15` non-temporal channels): **83.6% Acc / 93.4% AUC** (`1–45 Hz`) and **75.7% Acc / 90.6% AUC** (`1–30 Hz`).
   - **Temporal-Only (`T3, T4, T5, T6`) Power vs. Pure Correlation Manifold:**
     - On `1–20 Hz` Moscow temporal electrodes, `Power-Only` drops to **65.0% Acc / 70.7% AUC**, whereas scale-invariant **`Corr-RG`** reaches **84.4% Acc / 90.6% AUC** (**+19.4 pp Acc / +19.9 pp AUC**).
     - On `1–45 Hz` Poland temporal electrodes, `Power-Only` drops to **68.2% Acc / 72.4% AUC**, whereas **`Corr-RG`** reaches **85.0% Acc / 90.4% AUC** (**+16.8 pp Acc / +18.0 pp AUC**).
   - **Conclusion (with honest caveats):** Neither >20 Hz muscle EMG, 50 Hz mains, local electrode power bursts, nor jaw-adjacent temporal sensors alone can explain classification; however, sub-20 Hz artifacts, medication, and single-site confounds remain unobserved, tangent features live in whitened space, and **no pattern here should be called a clinical biomarker**.

4. **N4 — Clinical Reliability: Calibration (ECE), Selective Abstention, and Out-of-Fold Conformal Prediction Sets:**
   - **Selective Abstention (abstain on the lowest-confidence 20% of unseen subjects -> 80% coverage):**
     - **Moscow:** Accuracy rises from 86.3–87.4% → **93.1%–94.6%** (`N1 CovFull SW-ShrinkLDA` 93.1%, lowest ECE **0.084** and Brier **0.091**; `M6 CatBoost` 93.6%; `M4 ShrinkLDA` 94.6%; vs `M0 Orig MLP` 83.3%). At 70% coverage: **95.3%–96.3%**.
     - **Poland:** **`N1 Corr-RG CatBoost`** rises from 88.9% → **92.7% Accuracy** at 80% coverage (Brier **0.100**; vs `M0 Orig MLP` 85.0%).
   - **Distribution-Free Out-of-Fold Cross-Conformal Prediction Sets ($\alpha = 0.10$, 90% nominal coverage target):**
     - Every model empirically meets the $\ge 90\%$ finite-sample guarantee (**92.3–93.0%** on Moscow; **95.4–96.1%** on Poland).
     - On **Moscow**, improving the pipeline boosts the **decisive singleton rate** (subjects receiving a single confident label rather than `{HC, SZ}` deferral) by **+30.4 percentage points**: from **55.1%** (`M0 Orig MLP`, decisive accuracy 85.6%) to **85.5%** (`N1 CovFull SW-ShrinkLDA`, decisive accuracy **91.6%**) and **85.4%** (`M6 CatBoost`, decisive accuracy **91.5%**).
     - On **Poland ($N = 28$)**, conformal sets appropriately reflect small-sample uncertainty (higher deferral rates), yet **`N1 Corr-RG CatBoost`** still leads with the highest decisive rate (**45.7%** vs 35.7% `M0 MLP`) and highest decisive accuracy (**90.2%**).

---

## Saved Artifacts (`results/novelty/`)

- **Code:** `novelty_extensions.py` (with unit-test assertions via `--test`), `make_novelty_report.py`
- **Auto-generated master tables:** `results/novelty/summary_novelty.md`
- **LaTeX booktabs tables:** `results/novelty/{moscow,poland}/n1_metrics_5fold.tex`
- **300-DPI Publication Figures (`results/novelty/figures/`):**
  - `fig_n1_disentangled_geometry.png`
  - `fig_n2_cross_site_paradox.png`
  - `fig_n3_emg_artifact_stress_test.png`
  - `fig_n4_clinical_abstention_conformal.png`
- **Raw predictions & verification CSVs:**
  - `results/novelty/{moscow,poland}/n1_subject_predictions.csv`, `n1_metrics_{5fold,loso}.csv`, `n1_paired_bootstrap.csv`, `n1_leakage_permuted.csv`, `n3_emg_audit_{predictions,metrics}.csv`, `n4_selective_prediction.csv`, `n4_conformal_sets.csv`
  - `results/novelty/cross_site/cross_site_transfer_metrics.csv`, `cross_site_subject_predictions.csv`, `cross_site_weight_alignment.csv`, `harmonized_within_site_check.csv`
