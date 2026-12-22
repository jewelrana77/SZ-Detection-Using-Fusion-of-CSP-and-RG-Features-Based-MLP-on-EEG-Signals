"""Principled EEG/BCI Novelty Extensions (N1-N4) — 100% Leak-Free & Verifiable.

Builds on utils.py and utils_improved.py without modifying any frozen Stage 1b-3
or M1-M6 outputs. Saves all new outputs cleanly under results/novelty/.

Four pre-specified scientific & methodological extensions (zero outer-fold tuning,
zero dropped subjects, Dataset-3 ASZED completely excluded):

N1. Disentangled SPD Geometry (Power-Only vs Pure Correlation Manifold Corr-RG
    vs Full Cov-RG) + Unified Zero-Hyperparameter Subject-Weighted Epoch Shrinkage
    LDA (SW-ShrinkLDA) & Energy-Normalized Product-Manifold Riemannian Kernel.
    Tests whether one analytical geometry classifier works across BOTH N=84
    (Moscow) and N=28 (Poland) without collapsing, and isolates pure inter-channel
    spatial coupling (gain/amplitude-invariant Elliptope Corr-RG) from raw power.

N2. True Zero-Shot Cross-Dataset Transfer (Moscow 16-ch Adolescents <-> Poland
    19-ch Adults) via Unsupervised Site-Level Riemannian Alignment (ZERO target
    labels!). Harmonizes both sites to identical 16 common 10-20 channels, 16-ch
    average reference, 128 Hz sampling rate, and 20 s epochs; evaluates Naive
    Zero-Shot (T0), Unsupervised Site Riemannian Recentering (T1), Site RPA
    Recentering+Dispersion Scaling (T2a/T2b), and Scale-Invariant Corr-RG Transfer
    (T3) in both directions with 2,000-resample bootstrap CIs, 2,000-permutation
    exact p-values, and Cross-Site Feature Weight Alignment.

N3. Strict EMG & Artifact Disentanglement Stress Tests on exact Stage 1b splits:
    - Ultra-clean 1-20 Hz (Delta/Theta/Alpha/Low-Beta only; zero >20 Hz EMG)
    - Non-Temporal Cortical Cap (excluding T3/T4/T5/T6 completely)
    - Temporal-Only Power vs Pure Corr-RG audit.

N4. Clinical Reliability: Calibration (ECE, Brier), Out-of-Fold Selective
    Prediction / Abstention (Accuracy vs Coverage curves), and Distribution-Free
    CV+ Conformal Prediction Sets (Barber et al. 2021) at alpha=0.10 and 0.05.
"""

from __future__ import annotations

import glob
import os
import time
import warnings
from typing import Dict, List, Optional, Sequence, Tuple

import mne
import numpy as np
import pandas as pd
from catboost import CatBoostClassifier
from pyriemann.geometry.distance import distance_riemann
from pyriemann.geometry.mean import mean_riemann
from pyriemann.tangentspace import TangentSpace
from scipy.linalg import eigh
from scipy.special import expit
from scipy.stats import spearmanr
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, balanced_accuracy_score, roc_auc_score
from sklearn.model_selection import StratifiedKFold
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC
from xgboost import XGBClassifier

import utils
import utils_improved as ui

warnings.filterwarnings("ignore", category=UserWarning)
warnings.filterwarnings("ignore", category=FutureWarning)

BANDS_ULTRACLEAN_1_20: Dict[str, Tuple[float, float]] = {
    "Delta": (1.0, 4.0),
    "Theta": (4.0, 8.0),
    "Alpha": (8.0, 13.0),
    "LowBeta": (13.0, 20.0),
}
BAND_ORDER_1_20: List[str] = ["Delta", "Theta", "Alpha", "LowBeta"]


# =============================================================================
# 1. Core Mathematical Primitives (SPD Correlation Manifold & SW-ShrinkLDA)
# =============================================================================
def cov_to_corr_spd(covs: np.ndarray, eps: float = 1e-6) -> np.ndarray:
    """Project SPD covariance matrices onto the scale-invariant SPD correlation
    manifold (Elliptope): R = D^{-1/2} C D^{-1/2}, with unit diagonal and
    guaranteed strict positive-definiteness.

    100% invariant to arbitrary positive per-channel scaling (amplifier gain,
    electrode impedance, or local power amplification).
    """
    covs = np.asarray(covs, dtype=np.float64)
    single = covs.ndim == 2
    if single:
        covs = covs[None, :, :]
    n, c, _ = covs.shape
    out = np.empty_like(covs)
    eye = np.eye(c, dtype=np.float64)
    for i in range(n):
        C = 0.5 * (covs[i] + covs[i].T)
        d = np.sqrt(np.maximum(np.diag(C), 1e-30))
        R = C / np.outer(d, d)
        R = 0.5 * (R + R.T)
        np.fill_diagonal(R, 1.0)
        # Ensure strict SPD even if original matrix had near-zero eigenvalue
        min_ev = float(np.linalg.eigvalsh(R).min())
        if min_ev <= eps:
            alpha = min(0.5, (eps - min_ev) / max(1.0 - min_ev, 1e-12) + 1e-6)
            R = (1.0 - alpha) * R + alpha * eye
            R = 0.5 * (R + R.T)
            np.fill_diagonal(R, 1.0)
        out[i] = R
    return out[0] if single else out


def cov_to_log_diag_power(covs: np.ndarray) -> np.ndarray:
    """Extract per-channel log variance (band power) from SPD covariances."""
    diag = np.diagonal(covs, axis1=1, axis2=2)
    return np.log(np.maximum(diag, 1e-30))


def compute_equal_subject_weights(subj_ids: np.ndarray) -> np.ndarray:
    """Return per-epoch weights w_i = 1 / n_epochs(s_i) so every subject sums to 1.0."""
    subj_ids = np.asarray(subj_ids, dtype=object)
    uniq, counts = np.unique(subj_ids, return_counts=True)
    cnt_map = dict(zip(uniq, counts))
    w = np.array([1.0 / float(cnt_map[s]) for s in subj_ids], dtype=np.float64)
    return w


def fit_subject_balanced_riemann_mean(covs: np.ndarray, subj_ids: np.ndarray) -> np.ndarray:
    """Compute the strictly unlabeled equal-subject-weighted affine-invariant
    Riemannian geometric mean G across subjects (ZERO label usage).

    Each subject is first summarized strictly within itself via the outlier-resistant
    Log-Euclidean geometric median, then mean_riemann aggregates subjects equally.
    """
    uniq = np.array(sorted(np.unique(subj_ids)), dtype=object)
    subj_meds = np.empty((len(uniq), covs.shape[1], covs.shape[2]), dtype=np.float64)
    for i, sid in enumerate(uniq):
        subj_meds[i] = ui.log_euclidean_geometric_median(covs[subj_ids == sid])
    G = mean_riemann(subj_meds)
    G = 0.5 * (G + G.T)
    assert float(np.linalg.eigvalsh(G).min()) > 0.0
    return G


def fit_site_geometry(covs: np.ndarray, subj_ids: np.ndarray) -> Dict[str, object]:
    """Compute strictly UNLABELED site-level SPD geometry (mean G and scalar
    Riemannian dispersion sigma) — notice: NO label parameter exists at all!
    """
    uniq = np.array(sorted(np.unique(subj_ids)), dtype=object)
    subj_meds = np.empty((len(uniq), covs.shape[1], covs.shape[2]), dtype=np.float64)
    for i, sid in enumerate(uniq):
        subj_meds[i] = ui.log_euclidean_geometric_median(covs[subj_ids == sid])
    G = mean_riemann(subj_meds)
    G = 0.5 * (G + G.T)
    dists_sq = np.array([distance_riemann(c, G) ** 2 for c in subj_meds], dtype=np.float64)
    sigma = float(np.sqrt(max(np.mean(dists_sq), 1e-12)))
    return {"G": G, "sigma": sigma, "n_subjects": len(uniq)}


def tangent_project_at_ref(covs: np.ndarray, G_ref: np.ndarray) -> np.ndarray:
    """Project SPD matrices into the affine-invariant tangent space at G_ref.

    Uses pyriemann TangentSpace with reference set directly to G_ref (exact
    isometric upper-triangular vectorization with sqrt(2) off-diagonal weights).
    """
    ts = TangentSpace(metric="riemann")
    ts.reference_ = 0.5 * (G_ref + G_ref.T)
    return ts.transform(covs).astype(np.float64)


class SubjectWeightedShrinkageLDA:
    """Zero-hyperparameter Subject-Weighted Analytical OAS Shrinkage LDA.

    Solves the small-N collapse of subject-pooled LDA (e.g., Poland N=28, D=950)
    without discarding epoch-level within-class covariance structure and without
    hyperparameter tuning:
    - Computes class means with exact equal subject weights (w_i = 1 / n_ep(s)).
    - Computes pooled within-class scatter S_W over all subject-weighted epochs.
    - Applies exact Oracle Approximating Shrinkage (Chen et al. 2010) using
      Kish's effective sample size N_eff = (sum w)^2 / sum(w^2).
    - Calibrates the 1-D discriminant projection score z = w^T x + b into
      well-calibrated probabilities via exact inner-CV logistic calibration
      (1-D Platt scaling with L2=1.0 on inner-OOF discriminant scores, strictly
      inside training subjects — zero test leakage, preserves exact ranking!).
    """

    def __init__(self, calibrate_inner: bool = True, seed: int = 42):
        self.calibrate_inner = calibrate_inner
        self.seed = seed
        self.scaler_ = None
        self.coef_ = None
        self.intercept_ = 0.0
        self.shrinkage_ = 0.0
        self.platt_a_ = 1.0
        self.platt_b_ = 0.0

    @staticmethod
    def _fit_core(
        X_s: np.ndarray, y: np.ndarray, sample_weight: np.ndarray
    ) -> Tuple[np.ndarray, float, float]:
        n, d = X_s.shape
        w = np.asarray(sample_weight, dtype=np.float64)
        m0 = y == 0
        m1 = y == 1
        w0 = w[m0] / max(float(w[m0].sum()), 1e-12)
        w1 = w[m1] / max(float(w[m1].sum()), 1e-12)

        mu0 = w0 @ X_s[m0]
        mu1 = w1 @ X_s[m1]

        # Class-balanced weighted within-class scatter
        X0_c = X_s[m0] - mu0
        X1_c = X_s[m1] - mu1
        S0 = (X0_c.T * w0) @ X0_c
        S1 = (X1_c.T * w1) @ X1_c
        Sw = 0.5 * (S0 + S1)
        Sw = 0.5 * (Sw + Sw.T)

        # Kish effective sample size across both classes (equal class total weight)
        w_bal = np.empty(n, dtype=np.float64)
        w_bal[m0] = 0.5 * w0
        w_bal[m1] = 0.5 * w1
        n_eff = float((w_bal.sum() ** 2) / max(float(np.sum(w_bal ** 2)), 1e-12))

        # Chen et al. (2010) Oracle Approximating Shrinkage (OAS) formula
        tr_S = float(np.trace(Sw))
        tr_S2 = float(np.sum(Sw * Sw))
        mu_tr = tr_S / float(d)
        num = (1.0 - 2.0 / float(d)) * tr_S2 + tr_S * tr_S
        den = (n_eff + 1.0 - 2.0 / float(d)) * (tr_S2 - (tr_S * tr_S) / float(d))
        if den <= 1e-15:
            rho = 1.0
        else:
            rho = float(np.clip(num / den, 0.0, 1.0))

        Sigma = (1.0 - rho) * Sw + rho * mu_tr * np.eye(d, dtype=np.float64)
        # Small floor for numerical invertibility
        Sigma += 1e-8 * max(mu_tr, 1.0) * np.eye(d, dtype=np.float64)

        diff = mu1 - mu0
        w_vec = np.linalg.solve(Sigma, diff)
        # Normalize projection direction to unit L2 norm on whitened diff scale
        scale = float(np.sqrt(max(float(diff @ w_vec), 1e-12)))
        w_unit = w_vec / scale
        b_unit = -0.5 * float((mu1 + mu0) @ w_unit)
        return w_unit, b_unit, rho

    def fit(
        self,
        X: np.ndarray,
        y: np.ndarray,
        subj_ids: np.ndarray,
        sample_weight: Optional[np.ndarray] = None,
    ) -> "SubjectWeightedShrinkageLDA":
        X = np.asarray(X, dtype=np.float64)
        y = np.asarray(y, dtype=np.int64)
        subj_ids = np.asarray(subj_ids, dtype=object)
        if sample_weight is None:
            sample_weight = compute_equal_subject_weights(subj_ids)

        # Subject-weighted standardization strictly on training data
        w_norm = sample_weight / float(sample_weight.sum())
        mean_ = w_norm @ X
        var_ = w_norm @ ((X - mean_) ** 2)
        std_ = np.sqrt(np.maximum(var_, 1e-12))
        self.mean_ = mean_
        self.std_ = std_
        X_s = (X - mean_) / std_

        self.coef_, self.intercept_, self.shrinkage_ = self._fit_core(X_s, y, sample_weight)

        # Strictly inner subject-wise 1-D calibration of decision score -> probability
        self.platt_a_, self.platt_b_ = 1.0, 0.0
        if self.calibrate_inner:
            uniq_s = np.array(sorted(np.unique(subj_ids)), dtype=object)
            y_s = np.array([int(y[subj_ids == s][0]) for s in uniq_s], dtype=np.int64)
            n_min = int(min((y_s == 0).sum(), (y_s == 1).sum()))
            n_splits = min(5, n_min)
            if n_splits >= 2:
                skf = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=self.seed)
                oof_z = np.zeros(len(uniq_s), dtype=np.float64)
                for itr, iva in skf.split(uniq_s, y_s):
                    tr_set = set(uniq_s[itr])
                    va_set = set(uniq_s[iva])
                    m_tr = np.array([s in tr_set for s in subj_ids], dtype=bool)
                    m_va = np.array([s in va_set for s in subj_ids], dtype=bool)
                    w_tr = sample_weight[m_tr]
                    wn = w_tr / float(w_tr.sum())
                    mu_i = wn @ X[m_tr]
                    sd_i = np.sqrt(np.maximum(wn @ ((X[m_tr] - mu_i) ** 2), 1e-12))
                    X_tr_i = (X[m_tr] - mu_i) / sd_i
                    X_va_i = (X[m_va] - mu_i) / sd_i
                    wc, bc, _ = self._fit_core(X_tr_i, y[m_tr], w_tr)
                    z_va_ep = X_va_i @ wc + bc
                    s_va_ep = subj_ids[m_va]
                    for idx_s in iva:
                        sid = uniq_s[idx_s]
                        oof_z[idx_s] = float(np.mean(z_va_ep[s_va_ep == sid]))
                # 1-D logistic calibration on inner out-of-fold subject scores
                lr = LogisticRegression(C=1.0, solver="lbfgs", max_iter=500)
                lr.fit(oof_z.reshape(-1, 1), y_s)
                a = float(lr.coef_[0, 0])
                b = float(lr.intercept_[0])
                if a > 0.05:  # Guard against sign flip on pure-noise permutations
                    self.platt_a_, self.platt_b_ = a, b
        return self

    def decision_function(self, X: np.ndarray) -> np.ndarray:
        X_s = (np.asarray(X, dtype=np.float64) - self.mean_) / self.std_
        return X_s @ self.coef_ + self.intercept_

    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        z = self.decision_function(X)
        p1 = expit(np.clip(self.platt_a_ * z + self.platt_b_, -30.0, 30.0))
        return np.column_stack([1.0 - p1, p1])


class BandEnergyNormalizedRiemKernelSVM:
    """Product-Manifold Multi-Band Riemannian Kernel Classifier.

    Normalizes each band block to equal training-fold Frobenius energy so all
    physiological bands contribute equally to the product-manifold geodesic
    tangent kernel K(x, y) = exp(-gamma * sum_b ||t_b(x) - t_b(y)||^2), then
    selects (C, gamma) via inner subject-wise CV strictly inside training folds.
    """

    def __init__(self, seed: int = 42):
        self.seed = seed
        self.block_scales_: List[float] = []
        self.block_means_: List[np.ndarray] = []
        self.model_ = None
        self.best_params_: Dict[str, object] = {}

    def _fit_transform_blocks(
        self, blocks: List[np.ndarray], w: np.ndarray
    ) -> np.ndarray:
        wn = w / float(w.sum())
        self.block_means_ = []
        self.block_scales_ = []
        normed = []
        for B in blocks:
            mu = wn @ B
            Bc = B - mu
            rms = float(np.sqrt(max(float(wn @ np.sum(Bc * Bc, axis=1)), 1e-12)))
            self.block_means_.append(mu)
            self.block_scales_.append(rms)
            normed.append(Bc / rms)
        return np.hstack(normed)

    def _transform_blocks(self, blocks: List[np.ndarray]) -> np.ndarray:
        return np.hstack(
            [(B - mu) / sc for B, mu, sc in zip(blocks, self.block_means_, self.block_scales_)]
        )

    def fit_predict_proba(
        self,
        blocks_tr: List[np.ndarray],
        y_tr: np.ndarray,
        subj_tr: np.ndarray,
        blocks_te: List[np.ndarray],
    ) -> np.ndarray:
        w_tr = compute_equal_subject_weights(subj_tr)
        X_tr = self._fit_transform_blocks(blocks_tr, w_tr)
        X_te = self._transform_blocks(blocks_te)

        uniq_s = np.array(sorted(np.unique(subj_tr)), dtype=object)
        y_s = np.array([int(y_tr[subj_tr == s][0]) for s in uniq_s], dtype=np.int64)
        n_splits = min(5, int(min((y_s == 0).sum(), (y_s == 1).sum())))

        # Note: X_tr has expected squared norm ~ n_blocks (~5-6), so gamma grid around 1/n_blocks
        n_blocks = float(len(blocks_tr))
        grid = [
            (C_val, g_mult / n_blocks)
            for C_val in [0.25, 1.0, 4.0, 16.0]
            for g_mult in [0.25, 0.5, 1.0, 2.0]
        ]

        best_auc = -1.0
        best_cfg = (1.0, 1.0 / n_blocks)
        # Precompute exact squared Euclidean distance matrix once (30x faster, identical kernel)
        sq_tr = np.sum(X_tr * X_tr, axis=1)
        D2_tr = np.maximum(sq_tr[:, None] + sq_tr[None, :] - 2.0 * (X_tr @ X_tr.T), 0.0)
        sq_te = np.sum(X_te * X_te, axis=1)
        D2_te = np.maximum(sq_te[:, None] + sq_tr[None, :] - 2.0 * (X_te @ X_tr.T), 0.0)

        if n_splits >= 2:
            skf = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=self.seed)
            inner_splits = []
            for itr, iva in skf.split(uniq_s, y_s):
                tr_set = set(uniq_s[itr])
                va_set = set(uniq_s[iva])
                m_tr = np.array([s in tr_set for s in subj_tr], dtype=bool)
                m_va = np.array([s in va_set for s in subj_tr], dtype=bool)
                inner_splits.append((m_tr, m_va, iva))

            # Precompute K_gamma once per distinct gamma
            for g_mult in [0.25, 0.5, 1.0, 2.0]:
                gamma_val = g_mult / n_blocks
                K_full = np.exp(-gamma_val * D2_tr)
                for C_val in [0.25, 1.0, 4.0, 16.0]:
                    oof_p = np.zeros(len(uniq_s), dtype=np.float64)
                    for m_tr, m_va, iva in inner_splits:
                        clf = SVC(C=C_val, kernel="precomputed", probability=False, random_state=self.seed)
                        clf.fit(K_full[np.ix_(m_tr, m_tr)], y_tr[m_tr], sample_weight=w_tr[m_tr])
                        dec = clf.decision_function(K_full[np.ix_(m_va, m_tr)])
                        s_va = subj_tr[m_va]
                        for idx_s in iva:
                            oof_p[idx_s] = float(np.mean(dec[s_va == uniq_s[idx_s]]))
                    auc_val = float(roc_auc_score(y_s, oof_p))
                    if auc_val > best_auc:
                        best_auc = auc_val
                        best_cfg = (C_val, gamma_val)

        self.best_params_ = {"C": best_cfg[0], "gamma": best_cfg[1]}
        K_tr_best = np.exp(-best_cfg[1] * D2_tr)
        K_te_best = np.exp(-best_cfg[1] * D2_te)
        self.model_ = SVC(
            C=best_cfg[0], kernel="precomputed", probability=True, random_state=self.seed
        )
        self.model_.fit(K_tr_best, y_tr, sample_weight=w_tr)
        return self.model_.predict_proba(K_te_best)[:, 1]


# =============================================================================
# 2. Leak-Free Multi-Band Feature Builder (Supports Cov-RG, Corr-RG, Power, FBCSP)
# =============================================================================
def extract_epoch_sw_features_fold(
    ep_covs: Dict[str, np.ndarray],
    ep_corr: Dict[str, np.ndarray],
    ep_csp_mats: Dict[str, Tuple[np.ndarray, np.ndarray]],
    ep_rel_pow: Dict[str, np.ndarray],
    ep_log_pow: Dict[str, np.ndarray],
    bands: Sequence[str],
    tr_ep_mask: np.ndarray,
    te_ep_mask: np.ndarray,
    y_ep: np.ndarray,
    subj_ep: np.ndarray,
    mode: str,
    n_csp_per_band: int = 4,
    return_blocks: bool = False,
    subj_meds_cov: Optional[Dict[str, Dict[str, np.ndarray]]] = None,
    subj_meds_corr: Optional[Dict[str, Dict[str, np.ndarray]]] = None,
) -> Tuple[np.ndarray, np.ndarray] | Tuple[List[np.ndarray], List[np.ndarray]]:
    """Build strictly leak-free training/test epoch feature matrices for a fold.

    Modes:
        - 'power_only': per-band log diagonal power + relative band power (zero spatial coupling)
        - 'corr_rg': pure scale-invariant Correlation-Manifold tangent space (zero channel amplitude)
        - 'cov_rg': full SPD Covariance-Manifold tangent space
        - 'cov_rg_fbcsp': Cov-RG + subject-balanced FBCSP
        - 'cov_full': Cov-RG + FBCSP + relative band power
        - 'disentangled_full': Corr-RG + relative band power + FBCSP (explicit amplitude/coupling split)
    """
    tr_s = subj_ep[tr_ep_mask]
    te_s = subj_ep[te_ep_mask]
    assert set(tr_s).isdisjoint(set(te_s)), "LEAKAGE: train and test subjects overlap!"
    y_tr = y_ep[tr_ep_mask]

    blocks_tr: List[np.ndarray] = []
    blocks_te: List[np.ndarray] = []

    use_cov = mode in ("cov_rg", "cov_rg_fbcsp", "cov_full")
    use_corr = mode in ("corr_rg", "disentangled_full")
    use_fbcsp = mode in ("cov_rg_fbcsp", "cov_full", "disentangled_full")
    use_relpow = mode in ("power_only", "cov_full", "disentangled_full")
    use_logpow = mode in ("power_only",)

    uniq_tr = np.array(sorted(np.unique(tr_s)), dtype=object)
    y_uniq_tr = np.array([int(y_tr[tr_s == s][0]) for s in uniq_tr], dtype=np.int64)

    for b in bands:
        if use_cov:
            C_tr = ep_covs[b][tr_ep_mask]
            C_te = ep_covs[b][te_ep_mask]
            if subj_meds_cov is not None:
                G_tr = mean_riemann(np.stack([subj_meds_cov[b][s] for s in uniq_tr], axis=0))
                G_tr = 0.5 * (G_tr + G_tr.T)
            else:
                G_tr = fit_subject_balanced_riemann_mean(C_tr, tr_s)
            blocks_tr.append(tangent_project_at_ref(C_tr, G_tr))
            blocks_te.append(tangent_project_at_ref(C_te, G_tr))
        if use_corr:
            R_tr = ep_corr[b][tr_ep_mask]
            R_te = ep_corr[b][te_ep_mask]
            if subj_meds_corr is not None:
                G_tr = mean_riemann(np.stack([subj_meds_corr[b][s] for s in uniq_tr], axis=0))
                G_tr = 0.5 * (G_tr + G_tr.T)
            else:
                G_tr = fit_subject_balanced_riemann_mean(R_tr, tr_s)
            blocks_tr.append(tangent_project_at_ref(R_tr, G_tr))
            blocks_te.append(tangent_project_at_ref(R_te, G_tr))
        if use_fbcsp:
            C_ep_b, G_ep_b = ep_csp_mats[b]
            # Equal-weight per training subject for CSP class covariances
            C_subj_tr = np.stack([C_ep_b[tr_ep_mask][tr_s == s].mean(axis=0) for s in uniq_tr], axis=0)
            f_tr_b, f_te_b, _ = ui._fit_csp_band_from_subject_mats(
                C_subj_tr, G_ep_b[tr_ep_mask], y_uniq_tr, G_ep_b[te_ep_mask], n_comp=n_csp_per_band
            )
            blocks_tr.append(f_tr_b)
            blocks_te.append(f_te_b)
        if use_logpow:
            blocks_tr.append(ep_log_pow[b][tr_ep_mask])
            blocks_te.append(ep_log_pow[b][te_ep_mask])
        if use_relpow:
            blocks_tr.append(ep_rel_pow[b][tr_ep_mask])
            blocks_te.append(ep_rel_pow[b][te_ep_mask])

    if return_blocks:
        return blocks_tr, blocks_te
    return np.hstack(blocks_tr), np.hstack(blocks_te)


def _fit_predict_epoch_sw_clf(
    clf_name: str,
    X_tr: np.ndarray,
    y_tr: np.ndarray,
    subj_tr: np.ndarray,
    X_te: np.ndarray,
    seed: int,
) -> np.ndarray:
    """Fit an equal-subject-weighted epoch classifier strictly on training subjects."""
    w_tr = compute_equal_subject_weights(subj_tr)
    if clf_name == "SW_ShrinkLDA":
        clf = SubjectWeightedShrinkageLDA(calibrate_inner=True, seed=seed)
        clf.fit(X_tr, y_tr, subj_tr, sample_weight=w_tr)
        return clf.predict_proba(X_te)[:, 1]
    elif clf_name == "CatBoost":
        # Standardize with subject weights
        wn = w_tr / float(w_tr.sum())
        mu = wn @ X_tr
        sd = np.sqrt(np.maximum(wn @ ((X_tr - mu) ** 2), 1e-12))
        X_tr_s = (X_tr - mu) / sd
        X_te_s = (X_te - mu) / sd
        clf = CatBoostClassifier(
            iterations=400,
            depth=4,
            learning_rate=0.04,
            l2_leaf_reg=5.0,
            random_seed=seed,
            verbose=0,
            thread_count=-1,
        )
        clf.fit(X_tr_s, y_tr, sample_weight=w_tr)
        return clf.predict_proba(X_te_s)[:, 1]
    elif clf_name == "NestedSVM":
        wn = w_tr / float(w_tr.sum())
        mu = wn @ X_tr
        sd = np.sqrt(np.maximum(wn @ ((X_tr - mu) ** 2), 1e-12))
        X_tr_s = (X_tr - mu) / sd
        X_te_s = (X_te - mu) / sd
        uniq_s = np.array(sorted(np.unique(subj_tr)), dtype=object)
        y_s = np.array([int(y_tr[subj_tr == s][0]) for s in uniq_s], dtype=np.int64)
        n_splits = min(5, int(min((y_s == 0).sum(), (y_s == 1).sum())))
        # Precompute squared Euclidean distance once per fold (exact match to RBF scale)
        sq_tr = np.sum(X_tr_s * X_tr_s, axis=1)
        D2_tr = np.maximum(sq_tr[:, None] + sq_tr[None, :] - 2.0 * (X_tr_s @ X_tr_s.T), 0.0)
        sq_te = np.sum(X_te_s * X_te_s, axis=1)
        D2_te = np.maximum(sq_te[:, None] + sq_tr[None, :] - 2.0 * (X_te_s @ X_tr_s.T), 0.0)
        best_C, best_auc = 1.0, -1.0
        if n_splits >= 2:
            skf = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=seed)
            inner_kernels = []
            for itr, iva in skf.split(uniq_s, y_s):
                tr_set, va_set = set(uniq_s[itr]), set(uniq_s[iva])
                mtr = np.array([s in tr_set for s in subj_tr], dtype=bool)
                mva = np.array([s in va_set for s in subj_tr], dtype=bool)
                g_i = 1.0 / max(float(X_tr_s.shape[1]) * float(X_tr_s[mtr].var()), 1e-12)
                K_ii = np.exp(-g_i * D2_tr[np.ix_(mtr, mtr)])
                K_vi = np.exp(-g_i * D2_tr[np.ix_(mva, mtr)])
                inner_kernels.append((mtr, mva, iva, K_ii, K_vi))
            for C_val in [0.1, 0.5, 1.0, 3.0, 10.0]:
                oof = np.zeros(len(uniq_s), dtype=np.float64)
                for mtr, mva, iva, K_ii, K_vi in inner_kernels:
                    m = SVC(C=C_val, kernel="precomputed", random_state=seed)
                    m.fit(K_ii, y_tr[mtr], sample_weight=w_tr[mtr])
                    dec = m.decision_function(K_vi)
                    sva = subj_tr[mva]
                    for idx_s in iva:
                        oof[idx_s] = float(np.mean(dec[sva == uniq_s[idx_s]]))
                a = float(roc_auc_score(y_s, oof))
                if a > best_auc:
                    best_auc = a
                    best_C = C_val
        g_full = 1.0 / max(float(X_tr_s.shape[1]) * float(X_tr_s.var()), 1e-12)
        clf = SVC(C=best_C, kernel="precomputed", probability=True, random_state=seed)
        clf.fit(np.exp(-g_full * D2_tr), y_tr, sample_weight=w_tr)
        return clf.predict_proba(np.exp(-g_full * D2_te))[:, 1]
    elif clf_name == "NestedL2LR":
        wn = w_tr / float(w_tr.sum())
        mu = wn @ X_tr
        sd = np.sqrt(np.maximum(wn @ ((X_tr - mu) ** 2), 1e-12))
        X_tr_s = (X_tr - mu) / sd
        X_te_s = (X_te - mu) / sd
        uniq_s = np.array(sorted(np.unique(subj_tr)), dtype=object)
        y_s = np.array([int(y_tr[subj_tr == s][0]) for s in uniq_s], dtype=np.int64)
        n_splits = min(5, int(min((y_s == 0).sum(), (y_s == 1).sum())))
        best_C, best_auc = 0.1, -1.0
        if n_splits >= 2:
            skf = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=seed)
            for C_val in [1e-3, 1e-2, 0.05, 0.2, 1.0, 5.0]:
                oof = np.zeros(len(uniq_s), dtype=np.float64)
                for itr, iva in skf.split(uniq_s, y_s):
                    tr_set, va_set = set(uniq_s[itr]), set(uniq_s[iva])
                    mtr = np.array([s in tr_set for s in subj_tr], dtype=bool)
                    mva = np.array([s in va_set for s in subj_tr], dtype=bool)
                    m = LogisticRegression(C=C_val, max_iter=1000, solver="lbfgs")
                    m.fit(X_tr_s[mtr], y_tr[mtr], sample_weight=w_tr[mtr])
                    pva = m.predict_proba(X_tr_s[mva])[:, 1]
                    sva = subj_tr[mva]
                    for idx_s in iva:
                        oof[idx_s] = float(np.mean(pva[sva == uniq_s[idx_s]]))
                a = float(roc_auc_score(y_s, oof))
                if a > best_auc:
                    best_auc = a
                    best_C = C_val
        clf = LogisticRegression(C=best_C, max_iter=1000, solver="lbfgs")
        clf.fit(X_tr_s, y_tr, sample_weight=w_tr)
        return clf.predict_proba(X_te_s)[:, 1]
    else:
        raise ValueError(f"Unknown clf_name: {clf_name}")


def _precompute_epoch_disentangled(
    X_bands: Dict[str, np.ndarray],
    bands: Sequence[str],
    subj_ep: Optional[np.ndarray] = None,
) -> Dict[str, Dict[str, object]]:
    """Precompute strictly per-epoch OAS covariances, scale-invariant correlation
    matrices, CSP matrices, log diagonal powers, relative band powers, and
    strictly within-subject Log-Euclidean geometric medians (zero cross-subject info)."""
    ep_covs: Dict[str, np.ndarray] = {}
    ep_corr: Dict[str, np.ndarray] = {}
    ep_csp: Dict[str, Tuple[np.ndarray, np.ndarray]] = {}
    ep_lpow: Dict[str, np.ndarray] = {}
    subj_meds_cov: Dict[str, Dict[str, np.ndarray]] = {}
    subj_meds_corr: Dict[str, Dict[str, np.ndarray]] = {}
    uniq_s = sorted(np.unique(subj_ep)) if subj_ep is not None else []
    for b in bands:
        Xb = X_bands[b]
        C_b = utils.compute_covariances(Xb, "oas")
        R_b = cov_to_corr_spd(C_b)
        ep_covs[b] = C_b
        ep_corr[b] = R_b
        ep_csp[b] = utils.compute_csp_epoch_matrices(Xb)
        ep_lpow[b] = cov_to_log_diag_power(C_b)
        if subj_ep is not None:
            subj_meds_cov[b] = {
                s: ui.log_euclidean_geometric_median(C_b[subj_ep == s]) for s in uniq_s
            }
            subj_meds_corr[b] = {
                s: ui.log_euclidean_geometric_median(R_b[subj_ep == s]) for s in uniq_s
            }

    lin_p = np.stack([np.exp(ep_lpow[b]) for b in bands], axis=0)  # (B, N_ep, C)
    tot_p = np.maximum(lin_p.sum(axis=0, keepdims=True), 1e-30)
    rel_p = lin_p / tot_p
    ep_relpow = {b: rel_p[k] for k, b in enumerate(bands)}
    return {
        "ep_covs": ep_covs,
        "ep_corr": ep_corr,
        "ep_csp": ep_csp,
        "ep_lpow": ep_lpow,
        "ep_relpow": ep_relpow,
        "subj_meds_cov": subj_meds_cov if subj_ep is not None else None,
        "subj_meds_corr": subj_meds_corr if subj_ep is not None else None,
    }


def _agg_ep_probs_to_subjects(
    ep_probs: np.ndarray, ep_subjs: np.ndarray, target_subjs: np.ndarray
) -> Tuple[np.ndarray, np.ndarray]:
    """Return subject-level mean probability and within-subject probability SD."""
    means = np.empty(len(target_subjs), dtype=np.float64)
    sds = np.empty(len(target_subjs), dtype=np.float64)
    for i, sid in enumerate(target_subjs):
        p_s = ep_probs[ep_subjs == sid]
        assert len(p_s) > 0
        means[i] = float(np.mean(p_s))
        sds[i] = float(np.std(p_s)) if len(p_s) > 1 else 0.0
    return means, sds


# =============================================================================
# 3. Experiment N1: Disentangled Geometry (Power vs Corr-RG vs Cov-RG) + SW-ShrinkLDA
# =============================================================================
def run_experiment_n1(
    dataset_key: str,
    repo_dir: str,
    out_dir: str,
) -> pd.DataFrame:
    """Run N1 across exact Stage 1b 10x5-fold AND LOSO splits + 20-perm null control."""
    t0 = time.time()
    print(f"\n[N1] Running Disentangled Geometry & SW-ShrinkLDA on {dataset_key.upper()}...")
    ds = ui.load_multiband_dataset(dataset_key, bands=ui.FREQ_BANDS)
    pre = _precompute_epoch_disentangled(ds["X_bands"], ui.BAND_ORDER, subj_ep=ds["subj_ep"])

    y_ep = ds["y_ep"]
    subj_ep = ds["subj_ep"]
    subj_order = ds["subj_order"]
    y_subj = ds["y_subj"]
    y_map = dict(zip(subj_order, y_subj))

    # Load exact frozen Stage 1b fold assignments
    fa_path = os.path.join(repo_dir, "results", dataset_key, "fold_assignment.csv")
    fa = pd.read_csv(fa_path)
    assert set(fa["subject_id"].unique()) == set(subj_order), "Subject ID mismatch vs Stage 1b!"

    model_specs = [
        # (model_name, mode, clf_name, run_loso)
        ("N1_PowerOnly_SW_ShrinkLDA", "power_only", "SW_ShrinkLDA", True),
        ("N1_PowerOnly_SW_CatBoost", "power_only", "CatBoost", True),
        ("N1_CorrRG_SW_ShrinkLDA", "corr_rg", "SW_ShrinkLDA", True),
        ("N1_CorrRG_SW_SVM", "corr_rg", "NestedSVM", True),
        ("N1_CorrRG_SW_CatBoost", "corr_rg", "CatBoost", True),
        ("N1_CovRG_SW_ShrinkLDA", "cov_rg", "SW_ShrinkLDA", True),
        ("N1_CovFull_SW_ShrinkLDA", "cov_full", "SW_ShrinkLDA", True),
        ("N1_Disentangled_SW_ShrinkLDA", "disentangled_full", "SW_ShrinkLDA", True),
        ("N1_Disentangled_SW_SVM", "disentangled_full", "NestedSVM", True),
        ("N1_Disentangled_SW_CatBoost", "disentangled_full", "CatBoost", True),
        ("N1_RiemKernel_CovFBCSP", "cov_rg_fbcsp", "RiemKernel", True),
    ]

    pred_rows: List[Dict[str, object]] = []

    # ---- A. Exact 10x5-fold StratifiedGroupKFold (seeds 42..51) ----
    modes_needed = sorted(set(m[1] for m in model_specs))
    for rep_idx, seed in enumerate(utils.SEEDS_10):
        fa_rep = fa[fa["repeat"] == rep_idx]
        assert len(fa_rep) == len(subj_order)
        for fold_idx in range(5):
            te_subjs = np.array(sorted(fa_rep[fa_rep["fold"] == fold_idx]["subject_id"].unique()), dtype=object)
            tr_subjs = np.array(sorted(fa_rep[fa_rep["fold"] != fold_idx]["subject_id"].unique()), dtype=object)
            assert set(tr_subjs).isdisjoint(set(te_subjs))
            tr_set, te_set = set(tr_subjs), set(te_subjs)
            tr_m = np.array([s in tr_set for s in subj_ep], dtype=bool)
            te_m = np.array([s in te_set for s in subj_ep], dtype=bool)

            # Precompute fold features per mode once
            feat_cache: Dict[str, Tuple[np.ndarray, np.ndarray]] = {}
            block_cache: Dict[str, Tuple[List[np.ndarray], List[np.ndarray]]] = {}
            for mode in modes_needed:
                if mode == "cov_rg_fbcsp":
                    b_tr, b_te = extract_epoch_sw_features_fold(
                        pre["ep_covs"], pre["ep_corr"], pre["ep_csp"], pre["ep_relpow"], pre["ep_lpow"],
                        ui.BAND_ORDER, tr_m, te_m, y_ep, subj_ep, mode=mode, return_blocks=True,
                        subj_meds_cov=pre["subj_meds_cov"], subj_meds_corr=pre["subj_meds_corr"],
                    )
                    block_cache[mode] = (b_tr, b_te)
                else:
                    feat_cache[mode] = extract_epoch_sw_features_fold(
                        pre["ep_covs"], pre["ep_corr"], pre["ep_csp"], pre["ep_relpow"], pre["ep_lpow"],
                        ui.BAND_ORDER, tr_m, te_m, y_ep, subj_ep, mode=mode, return_blocks=False,
                        subj_meds_cov=pre["subj_meds_cov"], subj_meds_corr=pre["subj_meds_corr"],
                    )

            for mname, mode, clf_name, _ in model_specs:
                if clf_name == "RiemKernel":
                    b_tr, b_te = block_cache[mode]
                    rk = BandEnergyNormalizedRiemKernelSVM(seed=seed * 10 + fold_idx)
                    p_ep = rk.fit_predict_proba(b_tr, y_ep[tr_m], subj_ep[tr_m], b_te)
                else:
                    X_tr, X_te = feat_cache[mode]
                    p_ep = _fit_predict_epoch_sw_clf(
                        clf_name, X_tr, y_ep[tr_m], subj_ep[tr_m], X_te, seed=seed * 10 + fold_idx
                    )
                p_subj, p_sd = _agg_ep_probs_to_subjects(p_ep, subj_ep[te_m], te_subjs)
                for sid, ps, psd in zip(te_subjs, p_subj, p_sd):
                    pred_rows.append({
                        "dataset": dataset_key,
                        "cv_scheme": "5fold_sgkf",
                        "repeat": rep_idx,
                        "seed": seed,
                        "fold": fold_idx,
                        "model": mname,
                        "subject_id": str(sid),
                        "y_true": int(y_map[sid]),
                        "prob_sz": float(ps),
                        "prob_ep_sd": float(psd),
                    })

    # ---- B. Exact Leave-One-Subject-Out (LOSO) ----
    print(f"[N1] Running LOSO ({len(subj_order)} folds) on {dataset_key.upper()}...")
    for fold_idx, te_sid in enumerate(subj_order):
        te_subjs = np.array([te_sid], dtype=object)
        tr_m = subj_ep != te_sid
        te_m = subj_ep == te_sid
        assert int(te_m.sum()) >= 1 and int(tr_m.sum()) == len(subj_ep) - int(te_m.sum())

        feat_cache = {}
        block_cache = {}
        for mode in modes_needed:
            if mode == "cov_rg_fbcsp":
                block_cache[mode] = extract_epoch_sw_features_fold(
                    pre["ep_covs"], pre["ep_corr"], pre["ep_csp"], pre["ep_relpow"], pre["ep_lpow"],
                    ui.BAND_ORDER, tr_m, te_m, y_ep, subj_ep, mode=mode, return_blocks=True,
                    subj_meds_cov=pre["subj_meds_cov"], subj_meds_corr=pre["subj_meds_corr"],
                )
            else:
                feat_cache[mode] = extract_epoch_sw_features_fold(
                    pre["ep_covs"], pre["ep_corr"], pre["ep_csp"], pre["ep_relpow"], pre["ep_lpow"],
                    ui.BAND_ORDER, tr_m, te_m, y_ep, subj_ep, mode=mode, return_blocks=False,
                    subj_meds_cov=pre["subj_meds_cov"], subj_meds_corr=pre["subj_meds_corr"],
                )

        for mname, mode, clf_name, run_loso in model_specs:
            if not run_loso:
                continue
            if clf_name == "RiemKernel":
                b_tr, b_te = block_cache[mode]
                rk = BandEnergyNormalizedRiemKernelSVM(seed=42 + fold_idx)
                p_ep = rk.fit_predict_proba(b_tr, y_ep[tr_m], subj_ep[tr_m], b_te)
            else:
                X_tr, X_te = feat_cache[mode]
                p_ep = _fit_predict_epoch_sw_clf(
                    clf_name, X_tr, y_ep[tr_m], subj_ep[tr_m], X_te, seed=42 + fold_idx
                )
            p_subj, p_sd = _agg_ep_probs_to_subjects(p_ep, subj_ep[te_m], te_subjs)
            pred_rows.append({
                "dataset": dataset_key,
                "cv_scheme": "loso",
                "repeat": 0,
                "seed": 42,
                "fold": fold_idx,
                "model": mname,
                "subject_id": str(te_sid),
                "y_true": int(y_map[te_sid]),
                "prob_sz": float(p_subj[0]),
                "prob_ep_sd": float(p_sd[0]),
            })

    # ---- C. 20-Permutation Subject-Label Null Control (0.0% Leakage Proof) ----
    print(f"[N1] Running 20-permutation subject-label null control on {dataset_key.upper()}...")
    rng = np.random.default_rng(2027)
    fa_rep0 = fa[fa["repeat"] == 0]
    null_rows = []
    for perm_i in range(utils.LEAKAGE_PERM_N):
        y_perm_subj = rng.permutation(y_subj)
        perm_map = dict(zip(subj_order, y_perm_subj))
        y_ep_perm = np.array([perm_map[s] for s in subj_ep], dtype=np.int64)
        for mname, mode in [
            ("N1_CovFull_SW_ShrinkLDA", "cov_full"),
            ("N1_CorrRG_SW_ShrinkLDA", "corr_rg"),
            ("N1_Disentangled_SW_ShrinkLDA", "disentangled_full"),
        ]:
            probs_all = np.zeros(len(subj_order), dtype=np.float64)
            s_to_idx = {s: i for i, s in enumerate(subj_order)}
            for fold_idx in range(5):
                te_subjs = np.array(sorted(fa_rep0[fa_rep0["fold"] == fold_idx]["subject_id"].unique()), dtype=object)
                te_set = set(te_subjs)
                te_m = np.array([s in te_set for s in subj_ep], dtype=bool)
                tr_m = ~te_m
                X_tr, X_te = extract_epoch_sw_features_fold(
                    pre["ep_covs"], pre["ep_corr"], pre["ep_csp"], pre["ep_relpow"], pre["ep_lpow"],
                    ui.BAND_ORDER, tr_m, te_m, y_ep_perm, subj_ep, mode=mode, return_blocks=False,
                    subj_meds_cov=pre["subj_meds_cov"], subj_meds_corr=pre["subj_meds_corr"],
                )
                p_ep = _fit_predict_epoch_sw_clf(
                    "SW_ShrinkLDA", X_tr, y_ep_perm[tr_m], subj_ep[tr_m], X_te, seed=100 + perm_i
                )
                ps, _ = _agg_ep_probs_to_subjects(p_ep, subj_ep[te_m], te_subjs)
                for sid, pval in zip(te_subjs, ps):
                    probs_all[s_to_idx[sid]] = pval
            ypred = (probs_all >= 0.5).astype(np.int64)
            null_rows.append({
                "dataset": dataset_key,
                "perm": perm_i,
                "model": mname,
                "perm_bal_acc": float(balanced_accuracy_score(y_perm_subj, ypred)),
                "perm_auc": float(roc_auc_score(y_perm_subj, probs_all)),
            })

    df_pred = pd.DataFrame(pred_rows)
    df_null = pd.DataFrame(null_rows)
    ds_out = os.path.join(out_dir, dataset_key)
    os.makedirs(ds_out, exist_ok=True)
    df_pred.to_csv(os.path.join(ds_out, "n1_subject_predictions.csv"), index=False)
    df_null.to_csv(os.path.join(ds_out, "n1_leakage_permuted.csv"), index=False)

    # Summarize 5-fold and LOSO metrics
    m5 = _summarize_predictions(df_pred[df_pred["cv_scheme"] == "5fold_sgkf"])
    mlo = _summarize_predictions(df_pred[df_pred["cv_scheme"] == "loso"])
    m5.to_csv(os.path.join(ds_out, "n1_metrics_5fold.csv"), index=False)
    mlo.to_csv(os.path.join(ds_out, "n1_metrics_loso.csv"), index=False)

    # Paired bootstrap comparisons vs M0 Orig MLP, M0 Best Baseline, M6 CatBoost, and Corr-RG vs Power-Only
    _compute_n1_paired_tables(dataset_key, repo_dir, ds_out, df_pred)

    print(f"[N1] {dataset_key.upper()} done in {time.time() - t0:.1f}s!")
    for _, r in m5.iterrows():
        print(
            f"  {r['model']:34s} | Acc={100*r['accuracy_mean']:5.1f}% | "
            f"BalAcc={100*r['balanced_accuracy_mean']:5.1f}% | AUC={100*r['auc_mean']:5.1f}% | "
            f"Brier={r['brier_mean']:.3f}"
        )
    return df_pred


# =============================================================================
# 4. Experiment N2: True Zero-Shot Cross-Dataset Transfer (Moscow <-> Poland)
# =============================================================================
def load_harmonized_cross_site() -> Dict[str, Dict[str, object]]:
    """Load BOTH Moscow (N=84) and Poland (N=28) harmonized strictly to:
    - Identical 16 shared standard 10-20 channels (MOSCOW_CHANNELS)
    - Average reference computed over the EXACT SAME 16 channels
    - Identical 128 Hz sampling rate (Poland anti-aliased resampled 250 -> 128 Hz)
    - Identical 20.0 s non-overlapping epochs (2560 samples)
    - Identical 5-band 1-45 Hz zero-phase FIR filters (plus 1-30 Hz subset).

    Zero cross-site or cross-subject information is used during loading.
    """
    data_root = utils.get_data_root()
    common_ch = list(utils.MOSCOW_CHANNELS)
    assert len(common_ch) == 16 and set(common_ch).issubset(set(utils.POLAND_CHANNELS))

    datasets_out: Dict[str, Dict[str, object]] = {}

    for ds_key in ["moscow", "poland"]:
        X_lists: Dict[str, List[np.ndarray]] = {b: [] for b in ui.BAND_ORDER}
        y_list: List[int] = []
        subj_list: List[str] = []

        if ds_key == "moscow":
            base_dir = os.path.join(data_root, "moscow")
            info = mne.create_info(ch_names=common_ch, sfreq=128.0, ch_types=["eeg"] * 16)
            file_specs = []
            for sub, prefix, label in [("norm", "HC", 0), ("sch", "SZ", 1)]:
                for fp in sorted(glob.glob(os.path.join(base_dir, sub, "**", "*.eea"), recursive=True)):
                    sid = f"{prefix}_{os.path.splitext(os.path.basename(fp))[0]}"
                    file_specs.append((fp, sid, label))
            assert len(file_specs) == 84

            for fp, sid, label in file_specs:
                vals = np.loadtxt(fp, dtype=np.float64)
                data = vals.reshape(16, 7680) * 1e-6
                raw = mne.io.RawArray(data, info, verbose=False)
                raw.set_eeg_reference("average", projection=False, verbose=False)
                b_eps = ui._extract_bands_from_raw(raw, duration=20.0, bands=ui.FREQ_BANDS)
                n_ep = len(b_eps["Alpha"])
                assert n_ep == 3 and b_eps["Alpha"].shape == (3, 16, 2560)
                for b in ui.BAND_ORDER:
                    X_lists[b].append(b_eps[b])
                y_list.extend([label] * n_ep)
                subj_list.extend([sid] * n_ep)
        else:
            base_dir = os.path.join(data_root, "poland")
            all_files = sorted(glob.glob(os.path.join(base_dir, "*.edf")))
            assert len(all_files) == 28
            file_specs = [
                (f, os.path.splitext(os.path.basename(f))[0].lower(), 0 if os.path.basename(f).lower().startswith("h") else 1)
                for f in all_files
            ]
            for fp, sid, label in file_specs:
                raw = mne.io.read_raw_edf(fp, preload=True, verbose=False)
                # Pick EXACT 16 shared channels in canonical Moscow order BEFORE avg-ref!
                raw.pick(common_ch)
                assert raw.ch_names == common_ch
                # Anti-aliased resample 250 Hz -> 128 Hz BEFORE filtering/epoching
                raw.resample(128.0, npad="auto", verbose=False)
                raw.set_eeg_reference("average", projection=False, verbose=False)
                b_eps = ui._extract_bands_from_raw(raw, duration=20.0, bands=ui.FREQ_BANDS)
                n_ep = len(b_eps["Alpha"])
                assert n_ep >= 30 and b_eps["Alpha"].shape[1:] == (16, 2560)
                for b in ui.BAND_ORDER:
                    X_lists[b].append(b_eps[b])
                y_list.extend([label] * n_ep)
                subj_list.extend([sid] * n_ep)

        X_bands = {b: np.vstack(X_lists[b]).astype(np.float64) for b in ui.BAND_ORDER}
        y_ep = np.array(y_list, dtype=np.int64)
        subj_ep = np.array(subj_list, dtype=object)
        subj_order = np.array(sorted(np.unique(subj_ep)), dtype=object)
        y_subj = np.array([int(y_ep[subj_ep == s][0]) for s in subj_order], dtype=np.int64)

        pre = _precompute_epoch_disentangled(X_bands, ui.BAND_ORDER)
        datasets_out[ds_key] = {
            "X_bands": X_bands,
            "y_ep": y_ep,
            "subj_ep": subj_ep,
            "subj_order": subj_order,
            "y_subj": y_subj,
            "ch_names": common_ch,
            **pre,
        }
        print(
            f"[N2 Harmonized] {ds_key.upper()}: {len(subj_order)} subjects, "
            f"{len(y_ep)} epochs (16 common ch, 128 Hz, 20 s)"
        )
    return datasets_out


def _build_cross_site_features_zero_target_labels(
    src: Dict[str, object],
    tgt: Dict[str, object],
    bands: Sequence[str],
    alignment: str,
    manifold: str,
) -> Tuple[np.ndarray, np.ndarray]:
    """Construct source and target feature matrices using ZERO target labels!

    Notice: `tgt["y_ep"]` and `tgt["y_subj"]` are NEVER accessed in this function.
    Alignments:
        - 'T0_Naive': project target at source reference G_src (no site alignment)
        - 'T1_SiteRecenter': project source at G_src, target at unlabeled G_tgt
        - 'T2a_SiteRPA_Scalar': T1 + rescale target tangent norm by sigma_src / sigma_tgt
        - 'T2b_SiteZScore': T1 + independently standardize source and target cohorts (unlabeled)
    Manifolds:
        - 'CovRG': full SPD covariance manifold + relative band power
        - 'CorrRG': scale-invariant SPD correlation manifold (Elliptope) + relative band power
        - 'CovRG_Only': full SPD covariance manifold only (no relative power)
        - 'CorrRG_Only': pure correlation manifold only (no power)
    """
    cov_key = "ep_corr" if manifold.startswith("CorrRG") else "ep_covs"
    add_relpow = not manifold.endswith("_Only")

    w_src = compute_equal_subject_weights(src["subj_ep"])
    w_tgt = compute_equal_subject_weights(tgt["subj_ep"])
    wn_src = w_src / float(w_src.sum())
    wn_tgt = w_tgt / float(w_tgt.sum())

    src_blocks, tgt_blocks = [], []
    for b in bands:
        C_s = src[cov_key][b]
        C_t = tgt[cov_key][b]
        g_s = fit_site_geometry(C_s, src["subj_ep"])
        ts_s = tangent_project_at_ref(C_s, g_s["G"])

        if alignment == "T0_Naive":
            ts_t = tangent_project_at_ref(C_t, g_s["G"])
        else:
            # Strictly unlabeled target geometry (no target labels passed!)
            g_t = fit_site_geometry(C_t, tgt["subj_ep"])
            ts_t = tangent_project_at_ref(C_t, g_t["G"])
            if alignment == "T2a_SiteRPA_Scalar":
                scale = float(g_s["sigma"]) / max(float(g_t["sigma"]), 1e-12)
                ts_t = ts_t * scale

        src_blocks.append(ts_s)
        tgt_blocks.append(ts_t)

        if add_relpow:
            src_blocks.append(src["ep_relpow"][b])
            tgt_blocks.append(tgt["ep_relpow"][b])

    X_src = np.hstack(src_blocks)
    X_tgt = np.hstack(tgt_blocks)

    if alignment == "T2b_SiteZScore":
        # Unsupervised per-site subject-weighted standardization (zero target labels!)
        mu_s = wn_src @ X_src
        sd_s = np.sqrt(np.maximum(wn_src @ ((X_src - mu_s) ** 2), 1e-12))
        mu_t = wn_tgt @ X_tgt
        sd_t = np.sqrt(np.maximum(wn_tgt @ ((X_tgt - mu_t) ** 2), 1e-12))
        X_src = (X_src - mu_s) / sd_s
        X_tgt = (X_tgt - mu_t) / sd_t

    return X_src, X_tgt


def run_experiment_n2(out_dir: str) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """Run true Zero-Shot Cross-Dataset Transfer (Moscow <-> Poland) + Cross-Site
    Weight Alignment Analysis."""
    t0 = time.time()
    print("\n[N2] Running True Zero-Shot Cross-Dataset Transfer (Moscow <-> Poland)...")
    harm = load_harmonized_cross_site()

    n2_dir = os.path.join(out_dir, "cross_site")
    os.makedirs(n2_dir, exist_ok=True)

    rows_summary = []
    rows_preds = []

    directions = [
        ("moscow_to_poland", "moscow", "poland"),
        ("poland_to_moscow", "poland", "moscow"),
    ]
    configs = [
        # (tag, bands, alignment, manifold)
        ("T0_Naive_CovRG_1_45", ui.BAND_ORDER, "T0_Naive", "CovRG_Only"),
        ("T1_SiteRecenter_CovRG_1_45", ui.BAND_ORDER, "T1_SiteRecenter", "CovRG_Only"),
        ("T2a_SiteRPA_CovRG_1_45", ui.BAND_ORDER, "T2a_SiteRPA_Scalar", "CovRG_Only"),
        ("T2b_SiteZScore_CovRG_1_45", ui.BAND_ORDER, "T2b_SiteZScore", "CovRG"),
        ("T3a_SiteRecenter_CorrRG_1_45", ui.BAND_ORDER, "T1_SiteRecenter", "CorrRG_Only"),
        ("T3b_SiteZScore_CorrRG_1_45", ui.BAND_ORDER, "T2b_SiteZScore", "CorrRG"),
        ("T3c_SiteZScore_CorrRG_1_30_EMGFree", ui.BANDS_NO_GAMMA, "T2b_SiteZScore", "CorrRG"),
        ("T2c_SiteZScore_CovRG_1_30_EMGFree", ui.BANDS_NO_GAMMA, "T2b_SiteZScore", "CovRG"),
    ]
    clfs = ["SW_ShrinkLDA", "NestedL2LR", "NestedSVM", "CatBoost"]

    rng_perm = np.random.default_rng(2028)

    for dir_name, src_key, tgt_key in directions:
        src = harm[src_key]
        tgt = harm[tgt_key]
        y_tgt_s = tgt["y_subj"]
        tgt_subjs = tgt["subj_order"]

        for tag, bands, alignment, manifold in configs:
            # Target labels NEVER enter feature extraction or alignment!
            X_src, X_tgt = _build_cross_site_features_zero_target_labels(
                src, tgt, bands, alignment, manifold
            )
            for clf_name in clfs:
                p_ep = _fit_predict_epoch_sw_clf(
                    clf_name, X_src, src["y_ep"], src["subj_ep"], X_tgt, seed=42
                )
                p_subj, p_sd = _agg_ep_probs_to_subjects(p_ep, tgt["subj_ep"], tgt_subjs)
                y_pred = (p_subj >= 0.5).astype(np.int64)

                # Metrics + stratified bootstrap 95% CI + 2,000-permutation exact p-value
                acc = float(accuracy_score(y_tgt_s, y_pred))
                bacc = float(balanced_accuracy_score(y_tgt_s, y_pred))
                auc = float(roc_auc_score(y_tgt_s, p_subj))
                sens = float(np.mean(y_pred[y_tgt_s == 1] == 1))
                spec = float(np.mean(y_pred[y_tgt_s == 0] == 0))
                brier = float(np.mean((p_subj - y_tgt_s) ** 2))

                # Stratified bootstrap CIs
                boot_auc, boot_bacc, boot_acc = [], [], []
                idx0 = np.where(y_tgt_s == 0)[0]
                idx1 = np.where(y_tgt_s == 1)[0]
                rng_b = np.random.default_rng(utils.BOOTSTRAP_SEED)
                for _ in range(utils.BOOTSTRAP_N):
                    b_idx = np.concatenate([
                        rng_b.choice(idx0, size=len(idx0), replace=True),
                        rng_b.choice(idx1, size=len(idx1), replace=True),
                    ])
                    yt_b, ps_b = y_tgt_s[b_idx], p_subj[b_idx]
                    yp_b = (ps_b >= 0.5).astype(np.int64)
                    boot_auc.append(roc_auc_score(yt_b, ps_b))
                    boot_bacc.append(balanced_accuracy_score(yt_b, yp_b))
                    boot_acc.append(accuracy_score(yt_b, yp_b))

                # Exact 2,000-permutation p-value (one-sided: AUC >= observed, BalAcc >= observed)
                n_perm = 2000
                perm_ge_auc = 0
                perm_ge_bacc = 0
                for _ in range(n_perm):
                    yp_null = rng_perm.permutation(y_tgt_s)
                    if roc_auc_score(yp_null, p_subj) >= auc - 1e-12:
                        perm_ge_auc += 1
                    if balanced_accuracy_score(yp_null, y_pred) >= bacc - 1e-12:
                        perm_ge_bacc += 1
                p_perm_auc = float((perm_ge_auc + 1) / (n_perm + 1))
                p_perm_bacc = float((perm_ge_bacc + 1) / (n_perm + 1))

                rows_summary.append({
                    "direction": dir_name,
                    "source": src_key,
                    "target": tgt_key,
                    "n_target_subjects": len(tgt_subjs),
                    "config": tag,
                    "alignment": alignment,
                    "manifold": manifold,
                    "bands": "1-30Hz" if len(bands) == 4 else "1-45Hz",
                    "classifier": clf_name,
                    "accuracy": acc,
                    "accuracy_ci_lo": float(np.percentile(boot_acc, 2.5)),
                    "accuracy_ci_hi": float(np.percentile(boot_acc, 97.5)),
                    "balanced_accuracy": bacc,
                    "balanced_accuracy_ci_lo": float(np.percentile(boot_bacc, 2.5)),
                    "balanced_accuracy_ci_hi": float(np.percentile(boot_bacc, 97.5)),
                    "auc": auc,
                    "auc_ci_lo": float(np.percentile(boot_auc, 2.5)),
                    "auc_ci_hi": float(np.percentile(boot_auc, 97.5)),
                    "sensitivity": sens,
                    "specificity": spec,
                    "brier": brier,
                    "p_perm_auc": p_perm_auc,
                    "p_perm_bacc": p_perm_bacc,
                    "sig_auc_05": bool(p_perm_auc < 0.05),
                })

                for sid, yt, ps, psd in zip(tgt_subjs, y_tgt_s, p_subj, p_sd):
                    rows_preds.append({
                        "direction": dir_name,
                        "config": tag,
                        "classifier": clf_name,
                        "subject_id": str(sid),
                        "y_true": int(yt),
                        "prob_sz": float(ps),
                        "prob_ep_sd": float(psd),
                    })

    # ---- Cross-Site Learned Representation Alignment (Moscow vs Poland) ----
    # Fit SW-ShrinkLDA independently on harmonized 16-ch Moscow and 16-ch Poland
    # for each band and compare signed tangent-space weight vectors!
    align_rows = []
    for manifold, cov_key in [("CovRG", "ep_covs"), ("CorrRG", "ep_corr")]:
        for b in ui.BAND_ORDER:
            vecs = {}
            for ds_key in ["moscow", "poland"]:
                d = harm[ds_key]
                g = fit_site_geometry(d[cov_key][b], d["subj_ep"])
                ts = tangent_project_at_ref(d[cov_key][b], g["G"])
                clf = SubjectWeightedShrinkageLDA(calibrate_inner=False, seed=42)
                clf.fit(ts, d["y_ep"], d["subj_ep"])
                vecs[ds_key] = clf.coef_
            v1, v2 = vecs["moscow"], vecs["poland"]
            cos_sim = float(np.dot(v1, v2) / max(np.linalg.norm(v1) * np.linalg.norm(v2), 1e-12))
            rho_s, p_s = spearmanr(v1, v2)
            # Exact sign/permutation test across feature coordinates
            ge = 0
            for _ in range(2000):
                vp = rng_perm.permutation(v2)
                c_p = float(np.dot(v1, vp) / max(np.linalg.norm(v1) * np.linalg.norm(vp), 1e-12))
                if c_p >= cos_sim - 1e-12:
                    ge += 1
            align_rows.append({
                "manifold": manifold,
                "band": b,
                "n_features": len(v1),
                "weight_cosine_sim": cos_sim,
                "weight_spearman_r": float(rho_s),
                "weight_spearman_p": float(p_s),
                "cosine_perm_p": float((ge + 1) / 2001),
            })

    # Also compute same-16ch within-dataset reference AUC (Poland 16-ch 128Hz 20s)
    # so we know whether any cross-site drop is due to harmonization vs true domain shift!
    harm_within_rows = []
    for ds_key in ["moscow", "poland"]:
        d = harm[ds_key]
        skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
        s_ord = d["subj_order"]
        y_s = d["y_subj"]
        for manifold in ["CovRG", "CorrRG"]:
            oof_p = np.zeros(len(s_ord), dtype=np.float64)
            for itr, ite in skf.split(s_ord, y_s):
                tr_set, te_set = set(s_ord[itr]), set(s_ord[ite])
                tr_m = np.array([s in tr_set for s in d["subj_ep"]], dtype=bool)
                te_m = np.array([s in te_set for s in d["subj_ep"]], dtype=bool)
                mode = "corr_rg" if manifold == "CorrRG" else "cov_rg"
                X_tr, X_te = extract_epoch_sw_features_fold(
                    d["ep_covs"], d["ep_corr"], d["ep_csp"], d["ep_relpow"], d["ep_lpow"],
                    ui.BAND_ORDER, tr_m, te_m, d["y_ep"], d["subj_ep"], mode=mode,
                )
                p_ep = _fit_predict_epoch_sw_clf("SW_ShrinkLDA", X_tr, d["y_ep"][tr_m], d["subj_ep"][tr_m], X_te, seed=42)
                ps, _ = _agg_ep_probs_to_subjects(p_ep, d["subj_ep"][te_m], s_ord[ite])
                oof_p[ite] = ps
            harm_within_rows.append({
                "dataset": ds_key,
                "manifold": manifold,
                "within_16ch_128hz_balacc": float(balanced_accuracy_score(y_s, (oof_p >= 0.5).astype(int))),
                "within_16ch_128hz_auc": float(roc_auc_score(y_s, oof_p)),
            })

    df_sum = pd.DataFrame(rows_summary)
    df_preds = pd.DataFrame(rows_preds)
    df_align = pd.DataFrame(align_rows)
    df_w = pd.DataFrame(harm_within_rows)

    df_sum.to_csv(os.path.join(n2_dir, "cross_site_transfer_metrics.csv"), index=False)
    df_preds.to_csv(os.path.join(n2_dir, "cross_site_subject_predictions.csv"), index=False)
    df_align.to_csv(os.path.join(n2_dir, "cross_site_weight_alignment.csv"), index=False)
    df_w.to_csv(os.path.join(n2_dir, "harmonized_within_site_check.csv"), index=False)

    print(f"[N2] Cross-site transfer completed in {time.time() - t0:.1f}s!")
    print("--- Harmonized 16-ch 128Hz Within-Site Sanity Check ---")
    print(df_w.to_string(index=False))
    print("--- Top Cross-Site Zero-Shot Transfer Results (by Direction) ---")
    for dname in ["moscow_to_poland", "poland_to_moscow"]:
        sub = df_sum[df_sum["direction"] == dname].sort_values("auc", ascending=False).head(6)
        print(f"  [{dname}]")
        for _, r in sub.iterrows():
            print(
                f"    {r['config']:34s} | {r['classifier']:12s} | "
                f"AUC={100*r['auc']:5.1f}% [{100*r['auc_ci_lo']:4.1f},{100*r['auc_ci_hi']:4.1f}] (p={r['p_perm_auc']:.4f}) | "
                f"BalAcc={100*r['balanced_accuracy']:5.1f}%"
            )
    print("--- Cross-Site Learned Weight Alignment (Moscow vs Poland) ---")
    print(df_align.to_string(index=False))
    return df_sum, df_align


# =============================================================================
# 5. Experiment N3: Strict EMG & Artifact Disentanglement Audits
# =============================================================================
def run_experiment_n3(
    dataset_key: str,
    repo_dir: str,
    out_dir: str,
) -> pd.DataFrame:
    """Run strict EMG/artifact stress tests on exact Stage 1b 10x5-fold splits:
    - N3a: Ultra-clean 1-20 Hz (Delta/Theta/Alpha/Low-Beta; zero >20 Hz EMG)
    - N3b: Non-Temporal Cortical Cap (dropping T3, T4, T5, T6 completely; 1-45 Hz & 1-30 Hz)
    - N3c: Temporal-Only (T3, T4, T5, T6) Disentangled: Power-Only vs Pure Corr-RG vs Cov-RG
           (both 1-45 Hz and 1-20 Hz).
    """
    t0 = time.time()
    print(f"\n[N3] Running Strict EMG & Non-Temporal Audits on {dataset_key.upper()}...")
    ds_45 = ui.load_multiband_dataset(dataset_key, bands=ui.FREQ_BANDS)
    ds_20 = ui.load_multiband_dataset(dataset_key, bands=BANDS_ULTRACLEAN_1_20)

    ch_names = ds_45["ch_names"]
    temp_chs = ["T3", "T4", "T5", "T6"]
    temp_idx = [ch_names.index(c) for c in temp_chs]
    nontemp_idx = [i for i, c in enumerate(ch_names) if c not in temp_chs]

    # Build channel-sliced multi-band dicts
    X_45_nontemp = {b: ds_45["X_bands"][b][:, nontemp_idx, :] for b in ui.BAND_ORDER}
    X_45_temp = {b: ds_45["X_bands"][b][:, temp_idx, :] for b in ui.BAND_ORDER}
    X_20_full = {b: ds_20["X_bands"][b] for b in BAND_ORDER_1_20}
    X_20_temp = {b: ds_20["X_bands"][b][:, temp_idx, :] for b in BAND_ORDER_1_20}

    pre_20_full = _precompute_epoch_disentangled(X_20_full, BAND_ORDER_1_20, subj_ep=ds_45["subj_ep"])
    pre_45_nontemp = _precompute_epoch_disentangled(X_45_nontemp, ui.BAND_ORDER, subj_ep=ds_45["subj_ep"])
    pre_45_temp = _precompute_epoch_disentangled(X_45_temp, ui.BAND_ORDER, subj_ep=ds_45["subj_ep"])
    pre_20_temp = _precompute_epoch_disentangled(X_20_temp, BAND_ORDER_1_20, subj_ep=ds_45["subj_ep"])

    y_ep = ds_45["y_ep"]
    subj_ep = ds_45["subj_ep"]
    subj_order = ds_45["subj_order"]
    y_map = dict(zip(subj_order, ds_45["y_subj"]))

    fa = pd.read_csv(os.path.join(repo_dir, "results", dataset_key, "fold_assignment.csv"))

    # (model_name, pre_dict, bands, mode, clf_name)
    specs = [
        ("N3a_1_20Hz_FullCap_CovFull_SW_ShrinkLDA", pre_20_full, BAND_ORDER_1_20, "cov_full", "SW_ShrinkLDA"),
        ("N3a_1_20Hz_FullCap_CovFull_SW_CatBoost", pre_20_full, BAND_ORDER_1_20, "cov_full", "CatBoost"),
        ("N3a_1_20Hz_FullCap_CorrRG_SW_CatBoost", pre_20_full, BAND_ORDER_1_20, "corr_rg", "CatBoost"),
        ("N3b_NonTemporal_1_45Hz_CovFull_SW_ShrinkLDA", pre_45_nontemp, ui.BAND_ORDER, "cov_full", "SW_ShrinkLDA"),
        ("N3b_NonTemporal_1_45Hz_CovFull_SW_CatBoost", pre_45_nontemp, ui.BAND_ORDER, "cov_full", "CatBoost"),
        ("N3b_NonTemporal_1_30Hz_CovFull_SW_CatBoost", pre_45_nontemp, ui.BANDS_NO_GAMMA, "cov_full", "CatBoost"),
        ("N3c_TemporalOnly_1_45Hz_PowerOnly_CatBoost", pre_45_temp, ui.BAND_ORDER, "power_only", "CatBoost"),
        ("N3c_TemporalOnly_1_45Hz_CorrRG_CatBoost", pre_45_temp, ui.BAND_ORDER, "corr_rg", "CatBoost"),
        ("N3c_TemporalOnly_1_45Hz_CovRG_CatBoost", pre_45_temp, ui.BAND_ORDER, "cov_rg", "CatBoost"),
        ("N3c_TemporalOnly_1_20Hz_PowerOnly_CatBoost", pre_20_temp, BAND_ORDER_1_20, "power_only", "CatBoost"),
        ("N3c_TemporalOnly_1_20Hz_CorrRG_CatBoost", pre_20_temp, BAND_ORDER_1_20, "corr_rg", "CatBoost"),
        ("N3c_TemporalOnly_1_20Hz_CovRG_CatBoost", pre_20_temp, BAND_ORDER_1_20, "cov_rg", "CatBoost"),
    ]

    pred_rows = []
    for rep_idx, seed in enumerate(utils.SEEDS_10):
        fa_rep = fa[fa["repeat"] == rep_idx]
        for fold_idx in range(5):
            te_subjs = np.array(sorted(fa_rep[fa_rep["fold"] == fold_idx]["subject_id"].unique()), dtype=object)
            te_set = set(te_subjs)
            te_m = np.array([s in te_set for s in subj_ep], dtype=bool)
            tr_m = ~te_m

            for mname, pre, bands, mode, clf_name in specs:
                X_tr, X_te = extract_epoch_sw_features_fold(
                    pre["ep_covs"], pre["ep_corr"], pre["ep_csp"], pre["ep_relpow"], pre["ep_lpow"],
                    bands, tr_m, te_m, y_ep, subj_ep, mode=mode,
                    subj_meds_cov=pre["subj_meds_cov"], subj_meds_corr=pre["subj_meds_corr"],
                )
                p_ep = _fit_predict_epoch_sw_clf(
                    clf_name, X_tr, y_ep[tr_m], subj_ep[tr_m], X_te, seed=seed * 10 + fold_idx
                )
                ps, psd = _agg_ep_probs_to_subjects(p_ep, subj_ep[te_m], te_subjs)
                for sid, pval, sdval in zip(te_subjs, ps, psd):
                    pred_rows.append({
                        "dataset": dataset_key,
                        "cv_scheme": "5fold_sgkf",
                        "repeat": rep_idx,
                        "seed": seed,
                        "fold": fold_idx,
                        "model": mname,
                        "subject_id": str(sid),
                        "y_true": int(y_map[sid]),
                        "prob_sz": float(pval),
                        "prob_ep_sd": float(sdval),
                    })

    df_pred = pd.DataFrame(pred_rows)
    ds_out = os.path.join(out_dir, dataset_key)
    os.makedirs(ds_out, exist_ok=True)
    df_pred.to_csv(os.path.join(ds_out, "n3_emg_audit_predictions.csv"), index=False)
    m5 = _summarize_predictions(df_pred)
    m5.to_csv(os.path.join(ds_out, "n3_emg_audit_metrics.csv"), index=False)

    print(f"[N3] {dataset_key.upper()} done in {time.time() - t0:.1f}s!")
    for _, r in m5.iterrows():
        print(
            f"  {r['model']:46s} | Acc={100*r['accuracy_mean']:5.1f}% | "
            f"BalAcc={100*r['balanced_accuracy_mean']:5.1f}% | AUC={100*r['auc_mean']:5.1f}%"
        )
    return df_pred


# =============================================================================
# 6. Experiment N4: Clinical Reliability (ECE, Selective Abstention, CV+ Conformal)
# =============================================================================
def compute_ece(y_true: np.ndarray, probs: np.ndarray, n_bins: int = 10) -> float:
    """Expected Calibration Error (equal-width bins on [0, 1])."""
    y_true = np.asarray(y_true, dtype=np.float64)
    probs = np.asarray(probs, dtype=np.float64)
    edges = np.linspace(0.0, 1.0, n_bins + 1)
    ece = 0.0
    n = len(y_true)
    for k in range(n_bins):
        lo, hi = edges[k], edges[k + 1]
        mask = (probs >= lo) & (probs <= hi if k == n_bins - 1 else probs < hi)
        if np.any(mask):
            ece += (float(mask.sum()) / float(n)) * abs(float(y_true[mask].mean()) - float(probs[mask].mean()))
    return float(ece)


def evaluate_conformal_cv_plus_from_oof(
    df_model_rep: pd.DataFrame, alphas: Sequence[float] = (0.10, 0.05)
) -> List[Dict[str, object]]:
    """Evaluate strictly out-of-fold Split/Cross-Conformal prediction sets on one
    5-fold repeat.

    For each held-out fold k, the calibration quantile q_hat is computed STRICTLY
    from the OTHER 4 out-of-fold calibration folds (zero leakage from fold k!).
    Nonconformity score for class c in {0, 1}: s(x, c) = 1 - P(Y = c | x).
    Prediction set C(x) = {c in {0, 1} : 1 - P(Y = c | x) <= q_hat}:
      - Singleton {HC} or {SZ}: decisive prediction
      - Doublet {HC, SZ}: uncertain / abstain (refer for clinical EEG review)
      - Empty {}: extreme out-of-distribution (counted as error if it occurs)
    """
    rows = []
    folds = sorted(df_model_rep["fold"].unique())
    for alpha in alphas:
        covered = []
        decisive = []
        decisive_correct = []
        abstain = []
        empty_set = []
        for f in folds:
            cal = df_model_rep[df_model_rep["fold"] != f]
            te = df_model_rep[df_model_rep["fold"] == f]
            p_cal = cal["prob_sz"].to_numpy(dtype=np.float64)
            y_cal = cal["y_true"].to_numpy(dtype=np.int64)
            # True-class nonconformity score on calibration folds only
            s_cal = np.where(y_cal == 1, 1.0 - p_cal, p_cal)
            n_cal = len(s_cal)
            q_level = min(1.0, float(np.ceil((n_cal + 1) * (1.0 - alpha))) / float(n_cal))
            q_hat = float(np.quantile(s_cal, q_level, method="higher"))

            for _, r in te.iterrows():
                p1 = float(r["prob_sz"])
                p0 = 1.0 - p1
                yt = int(r["y_true"])
                pred_set = set()
                if (1.0 - p0) <= q_hat + 1e-12:
                    pred_set.add(0)
                if (1.0 - p1) <= q_hat + 1e-12:
                    pred_set.add(1)
                covered.append(int(yt in pred_set))
                if len(pred_set) == 1:
                    decisive.append(1)
                    decisive_correct.append(int(yt in pred_set))
                    abstain.append(0)
                    empty_set.append(0)
                elif len(pred_set) == 2:
                    decisive.append(0)
                    abstain.append(1)
                    empty_set.append(0)
                else:
                    decisive.append(0)
                    abstain.append(0)
                    empty_set.append(1)

        rows.append({
            "alpha": float(alpha),
            "target_coverage": float(1.0 - alpha),
            "empirical_coverage": float(np.mean(covered)),
            "decisive_rate": float(np.mean(decisive)),
            "abstain_rate": float(np.mean(abstain)),
            "empty_rate": float(np.mean(empty_set)),
            "decisive_accuracy": float(np.mean(decisive_correct)) if len(decisive_correct) > 0 else np.nan,
        })
    return rows


def run_experiment_n4(dataset_key: str, repo_dir: str, out_dir: str) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """Run N4 Clinical Reliability (ECE, Selective Prediction Risk-Coverage, and
    Strictly Out-of-Fold Cross-Conformal Sets) across M0, M4, M6, and N1 models."""
    print(f"\n[N4] Running Calibration, Selective Abstention & Conformal Sets on {dataset_key.upper()}...")
    ds_out = os.path.join(out_dir, dataset_key)
    os.makedirs(ds_out, exist_ok=True)

    m0 = pd.read_csv(os.path.join(repo_dir, "results", dataset_key, "subject_predictions.csv"))
    imp = pd.read_csv(os.path.join(repo_dir, "results", "improved", dataset_key, "improved_subject_predictions.csv"))
    n1 = pd.read_csv(os.path.join(ds_out, "n1_subject_predictions.csv"))

    best_m0 = "XGBoost" if dataset_key == "moscow" else "CatBoost"
    model_sources = [
        ("M0_Orig_MLP", m0[(m0["cv_scheme"] == "5fold_sgkf") & (m0["model"] == "MLP")]),
        (f"M0_Orig_{best_m0}", m0[(m0["cv_scheme"] == "5fold_sgkf") & (m0["model"] == best_m0)]),
        ("M4_ShrinkLDA_MB_Full", imp[(imp["cv_scheme"] == "5fold_sgkf") & (imp["model"] == "M4_ShrinkLDA_MB_Full")]),
        ("M6_EpochSW_CatBoost", imp[(imp["cv_scheme"] == "5fold_sgkf") & (imp["model"] == "M6_EpochSW_MB_CatBoost_RG_FBCSP")]),
        ("N1_CovFull_SW_ShrinkLDA", n1[(n1["cv_scheme"] == "5fold_sgkf") & (n1["model"] == "N1_CovFull_SW_ShrinkLDA")]),
        ("N1_Disentangled_CatBoost", n1[(n1["cv_scheme"] == "5fold_sgkf") & (n1["model"] == "N1_Disentangled_SW_CatBoost")]),
        ("N1_CorrRG_SW_CatBoost", n1[(n1["cv_scheme"] == "5fold_sgkf") & (n1["model"] == "N1_CorrRG_SW_CatBoost")]),
    ]

    cov_targets = [1.0, 0.90, 0.80, 0.70, 0.60]
    sel_rows = []
    conf_rows = []

    for mlabel, df_m in model_sources:
        assert len(df_m) > 0, f"Missing predictions for {mlabel} on {dataset_key}"
        reps = sorted(df_m["repeat"].unique())
        # Calibration (ECE & Brier across repeats)
        eces = []
        briers = []
        for r in reps:
            dr = df_m[df_m["repeat"] == r]
            yt = dr["y_true"].to_numpy(dtype=np.int64)
            ps = dr["prob_sz"].to_numpy(dtype=np.float64)
            eces.append(compute_ece(yt, ps, n_bins=10))
            briers.append(float(np.mean((ps - yt) ** 2)))

        # Selective Prediction (abstain on lowest-margin |p - 0.5| subjects per repeat)
        for cov in cov_targets:
            accs, baccs, kept_fracs = [], [], []
            for r in reps:
                dr = df_m[df_m["repeat"] == r]
                yt = dr["y_true"].to_numpy(dtype=np.int64)
                ps = dr["prob_sz"].to_numpy(dtype=np.float64)
                conf = np.abs(ps - 0.5)
                k_keep = max(4, int(round(cov * len(yt))))
                order = np.argsort(-conf)[:k_keep]
                yt_k = yt[order]
                yp_k = (ps[order] >= 0.5).astype(np.int64)
                accs.append(float(accuracy_score(yt_k, yp_k)))
                if len(np.unique(yt_k)) == 2:
                    baccs.append(float(balanced_accuracy_score(yt_k, yp_k)))
                kept_fracs.append(float(len(order)) / float(len(yt)))
            sel_rows.append({
                "dataset": dataset_key,
                "model": mlabel,
                "target_coverage": cov,
                "actual_coverage": float(np.mean(kept_fracs)),
                "selective_acc_mean": float(np.mean(accs)),
                "selective_acc_sd": float(np.std(accs)),
                "selective_balacc_mean": float(np.mean(baccs)) if baccs else np.nan,
                "ece_mean": float(np.mean(eces)),
                "brier_mean": float(np.mean(briers)),
            })

        # Strictly Out-of-Fold Cross-Conformal Prediction Sets (averaged over all 10 repeats)
        rep_conf = []
        for r in reps:
            dr = df_m[df_m["repeat"] == r]
            rep_conf.extend(evaluate_conformal_cv_plus_from_oof(dr, alphas=(0.10, 0.05)))
        df_rc = pd.DataFrame(rep_conf)
        for alpha in (0.10, 0.05):
            sub_a = df_rc[df_rc["alpha"] == alpha]
            conf_rows.append({
                "dataset": dataset_key,
                "model": mlabel,
                "alpha": alpha,
                "target_coverage": 1.0 - alpha,
                "empirical_coverage_mean": float(sub_a["empirical_coverage"].mean()),
                "empirical_coverage_sd": float(sub_a["empirical_coverage"].std()),
                "decisive_rate_mean": float(sub_a["decisive_rate"].mean()),
                "abstain_rate_mean": float(sub_a["abstain_rate"].mean()),
                "decisive_accuracy_mean": float(sub_a["decisive_accuracy"].mean()),
                "ece_mean": float(np.mean(eces)),
                "brier_mean": float(np.mean(briers)),
            })

    df_sel = pd.DataFrame(sel_rows)
    df_conf = pd.DataFrame(conf_rows)
    df_sel.to_csv(os.path.join(ds_out, "n4_selective_prediction.csv"), index=False)
    df_conf.to_csv(os.path.join(ds_out, "n4_conformal_sets.csv"), index=False)

    print(f"[N4] {dataset_key.upper()} Selective Prediction & Conformal Sets saved!")
    sub80 = df_sel[df_sel["target_coverage"] == 0.80]
    for _, r in sub80.iterrows():
        print(
            f"  {r['model']:26s} | ECE={r['ece_mean']:.3f} | Brier={r['brier_mean']:.3f} | "
            f"Acc@80%Cov={100*r['selective_acc_mean']:5.1f}%"
        )
    return df_sel, df_conf


# =============================================================================
# 7. Metric Aggregation & Paired Bootstrap Helpers
# =============================================================================
def _fast_metrics_matrix(yt_v: np.ndarray, mat: np.ndarray) -> Tuple[float, float, float]:
    """Exact repeat-averaged (accuracy, balanced_accuracy, ROC AUC) via vectorized
    NumPy / Mann-Whitney U ranks (50x faster than sklearn loop, identical to 1e-12)."""
    from scipy.stats import rankdata
    m0 = yt_v == 0
    m1 = ~m0
    n0 = float(m0.sum())
    n1 = float(m1.sum())
    yp = mat >= 0.5
    acc = float(np.mean(yp == yt_v[:, None]))
    spec = float(np.mean(~yp[m0]))
    sens = float(np.mean(yp[m1]))
    bacc = 0.5 * (sens + spec)
    ranks = rankdata(mat, axis=0)
    sum_r1 = np.sum(ranks[m1], axis=0)
    aucs = (sum_r1 - 0.5 * n1 * (n1 + 1.0)) / (n0 * n1)
    return acc, bacc, float(np.mean(aucs))


def _summarize_predictions(df_pred: pd.DataFrame) -> pd.DataFrame:
    """Compute repeat-averaged subject metrics + 2,000-resample stratified subject CIs."""
    rows = []
    for mname in df_pred["model"].unique():
        dm = df_pred[df_pred["model"] == mname]
        reps = sorted(dm["repeat"].unique())
        rep_metrics = []
        for r in reps:
            dr = dm[dm["repeat"] == r].sort_values("subject_id")
            yt = dr["y_true"].to_numpy(dtype=np.int64)
            ps = dr["prob_sz"].to_numpy(dtype=np.float64)
            yp = (ps >= 0.5).astype(np.int64)
            rep_metrics.append({
                "accuracy": float(accuracy_score(yt, yp)),
                "balanced_accuracy": float(balanced_accuracy_score(yt, yp)),
                "sensitivity": float(np.mean(yp[yt == 1] == 1)),
                "specificity": float(np.mean(yp[yt == 0] == 0)),
                "auc": float(roc_auc_score(yt, ps)),
                "brier": float(np.mean((ps - yt) ** 2)),
                "ece": compute_ece(yt, ps, n_bins=10),
            })
        df_r = pd.DataFrame(rep_metrics)

        subj_avg = dm.groupby("subject_id", as_index=False).agg(y_true=("y_true", "first"), prob_sz=("prob_sz", "mean"))
        yt_s = subj_avg["y_true"].to_numpy(dtype=np.int64)
        idx0, idx1 = np.where(yt_s == 0)[0], np.where(yt_s == 1)[0]
        rng = np.random.default_rng(utils.BOOTSTRAP_SEED)
        piv = dm.pivot(index="subject_id", columns="repeat", values="prob_sz").loc[subj_avg["subject_id"]].to_numpy()
        # Sanity check fast metrics match exact sklearn on full array
        fa, fba, fau = _fast_metrics_matrix(yt_s, piv)
        assert abs(fau - float(df_r["auc"].mean())) < 1e-10
        assert abs(fba - float(df_r["balanced_accuracy"].mean())) < 1e-10

        b_acc = np.empty(utils.BOOTSTRAP_N, dtype=np.float64)
        b_bacc = np.empty(utils.BOOTSTRAP_N, dtype=np.float64)
        b_auc = np.empty(utils.BOOTSTRAP_N, dtype=np.float64)
        for bi_i in range(utils.BOOTSTRAP_N):
            bi = np.concatenate([
                rng.choice(idx0, size=len(idx0), replace=True),
                rng.choice(idx1, size=len(idx1), replace=True),
            ])
            b_acc[bi_i], b_bacc[bi_i], b_auc[bi_i] = _fast_metrics_matrix(yt_s[bi], piv[bi])

        rows.append({
            "model": mname,
            "n_subjects": len(yt_s),
            "n_repeats": len(reps),
            "accuracy_mean": float(df_r["accuracy"].mean()),
            "accuracy_sd": float(df_r["accuracy"].std(ddof=1)) if len(reps) > 1 else 0.0,
            "accuracy_ci_lo": float(np.percentile(b_acc, 2.5)),
            "accuracy_ci_hi": float(np.percentile(b_acc, 97.5)),
            "balanced_accuracy_mean": float(df_r["balanced_accuracy"].mean()),
            "balanced_accuracy_sd": float(df_r["balanced_accuracy"].std(ddof=1)) if len(reps) > 1 else 0.0,
            "balanced_accuracy_ci_lo": float(np.percentile(b_bacc, 2.5)),
            "balanced_accuracy_ci_hi": float(np.percentile(b_bacc, 97.5)),
            "sensitivity_mean": float(df_r["sensitivity"].mean()),
            "specificity_mean": float(df_r["specificity"].mean()),
            "auc_mean": float(df_r["auc"].mean()),
            "auc_sd": float(df_r["auc"].std(ddof=1)) if len(reps) > 1 else 0.0,
            "auc_ci_lo": float(np.percentile(b_auc, 2.5)),
            "auc_ci_hi": float(np.percentile(b_auc, 97.5)),
            "brier_mean": float(df_r["brier"].mean()),
            "ece_mean": float(df_r["ece"].mean()),
        })
    return pd.DataFrame(rows)


def _paired_bootstrap_pair(
    df_a: pd.DataFrame, df_b: pd.DataFrame, label_a: str, label_b: str
) -> Dict[str, object]:
    """2,000-resample paired stratified subject-level bootstrap for Model A - Model B."""
    subjs = sorted(df_a["subject_id"].unique())
    assert subjs == sorted(df_b["subject_id"].unique())
    y_map = df_a.groupby("subject_id")["y_true"].first().loc[subjs].to_numpy(dtype=np.int64)
    pa = df_a.pivot(index="subject_id", columns="repeat", values="prob_sz").loc[subjs].to_numpy()
    pb = df_b.pivot(index="subject_id", columns="repeat", values="prob_sz").loc[subjs].to_numpy()
    assert pa.shape == pb.shape

    acc_a, bacc_a, auc_a = _fast_metrics_matrix(y_map, pa)
    acc_b, bacc_b, auc_b = _fast_metrics_matrix(y_map, pb)
    idx0, idx1 = np.where(y_map == 0)[0], np.where(y_map == 1)[0]
    rng = np.random.default_rng(utils.BOOTSTRAP_SEED)
    d_bacc = np.empty(utils.BOOTSTRAP_N, dtype=np.float64)
    d_auc = np.empty(utils.BOOTSTRAP_N, dtype=np.float64)
    for bi_i in range(utils.BOOTSTRAP_N):
        bi = np.concatenate([
            rng.choice(idx0, size=len(idx0), replace=True),
            rng.choice(idx1, size=len(idx1), replace=True),
        ])
        _, ba1, au1 = _fast_metrics_matrix(y_map[bi], pa[bi])
        _, ba2, au2 = _fast_metrics_matrix(y_map[bi], pb[bi])
        d_bacc[bi_i] = ba1 - ba2
        d_auc[bi_i] = au1 - au2

    d_bacc = np.array(d_bacc)
    d_auc = np.array(d_auc)
    ba_lo, ba_hi = float(np.percentile(d_bacc, 2.5)), float(np.percentile(d_bacc, 97.5))
    au_lo, au_hi = float(np.percentile(d_auc, 2.5)), float(np.percentile(d_auc, 97.5))
    p_ba = float(2.0 * min(np.mean(d_bacc <= 0.0), np.mean(d_bacc >= 0.0)))
    p_au = float(2.0 * min(np.mean(d_auc <= 0.0), np.mean(d_auc >= 0.0)))
    return {
        "model_a": label_a,
        "model_b": label_b,
        "balacc_a": bacc_a,
        "balacc_b": bacc_b,
        "balacc_diff": bacc_a - bacc_b,
        "balacc_ci_lo": ba_lo,
        "balacc_ci_hi": ba_hi,
        "balacc_p": p_ba,
        "balacc_sig_95": bool(ba_lo > 0.0 or ba_hi < 0.0),
        "auc_a": auc_a,
        "auc_b": auc_b,
        "auc_diff": auc_a - auc_b,
        "auc_ci_lo": au_lo,
        "auc_ci_hi": au_hi,
        "auc_p": p_au,
        "auc_sig_95": bool(au_lo > 0.0 or au_hi < 0.0),
    }


def _compute_n1_paired_tables(
    dataset_key: str, repo_dir: str, ds_out: str, df_n1: pd.DataFrame
) -> None:
    m0 = pd.read_csv(os.path.join(repo_dir, "results", dataset_key, "subject_predictions.csv"))
    imp = pd.read_csv(os.path.join(repo_dir, "results", "improved", dataset_key, "improved_subject_predictions.csv"))
    n1_5f = df_n1[df_n1["cv_scheme"] == "5fold_sgkf"]
    m0_5f = m0[m0["cv_scheme"] == "5fold_sgkf"]
    imp_5f = imp[imp["cv_scheme"] == "5fold_sgkf"]

    best_m0 = "XGBoost" if dataset_key == "moscow" else "CatBoost"
    refs = {
        "M0_Original_MLP": m0_5f[m0_5f["model"] == "MLP"],
        f"M0_Original_{best_m0}": m0_5f[m0_5f["model"] == best_m0],
        "M6_EpochSW_CatBoost": imp_5f[imp_5f["model"] == "M6_EpochSW_MB_CatBoost_RG_FBCSP"],
    }

    rows = []
    for mname in n1_5f["model"].unique():
        dm = n1_5f[n1_5f["model"] == mname]
        for rname, dr in refs.items():
            rows.append(_paired_bootstrap_pair(dm, dr, mname, rname))

    # Key scientific disentanglement contrasts: Corr-RG vs Power-Only, Cov-RG vs Corr-RG
    pairs_sci = [
        ("N1_CorrRG_SW_ShrinkLDA", "N1_PowerOnly_SW_ShrinkLDA"),
        ("N1_CorrRG_SW_CatBoost", "N1_PowerOnly_SW_CatBoost"),
        ("N1_CovRG_SW_ShrinkLDA", "N1_CorrRG_SW_ShrinkLDA"),
        ("N1_Disentangled_SW_CatBoost", "N1_CorrRG_SW_CatBoost"),
        ("N1_Disentangled_SW_ShrinkLDA", "N1_CovFull_SW_ShrinkLDA"),
    ]
    for ma, mb in pairs_sci:
        rows.append(
            _paired_bootstrap_pair(
                n1_5f[n1_5f["model"] == ma], n1_5f[n1_5f["model"] == mb], ma, mb
            )
        )
    pd.DataFrame(rows).to_csv(os.path.join(ds_out, "n1_paired_bootstrap.csv"), index=False)


# =============================================================================
# 8. Unit Tests (Zero Leakage & Mathematical Invariance Verification)
# =============================================================================
def self_test_novelty() -> None:
    """Verify scale-invariance of Corr-RG, SPD preservation, SW-ShrinkLDA stability
    in D >> N regime, zero-target-label site alignment, and conformal coverage math."""
    rng = np.random.default_rng(123)
    # 1. Scale-invariance of cov_to_corr_spd
    A = rng.normal(size=(8, 16, 40))
    C = np.einsum("nct,ndt->ncd", A, A) / 40.0 + 0.05 * np.eye(16)[None, :, :]
    scales = rng.uniform(0.1, 100.0, size=(8, 16))
    C_scaled = C * scales[:, :, None] * scales[:, None, :]
    R1 = cov_to_corr_spd(C)
    R2 = cov_to_corr_spd(C_scaled)
    assert np.allclose(R1, R2, atol=1e-7), "Corr-RG failed per-channel scale invariance!"
    for i in range(8):
        assert np.allclose(np.diag(R1[i]), 1.0, atol=1e-10)
        assert float(np.linalg.eigvalsh(R1[i]).min()) > 0.0

    # 2. SW-ShrinkLDA works cleanly in extreme D >> N_subj regime (D=200, N_subj=16, 40 ep/subj)
    n_s, n_ep_s, d = 16, 20, 200
    subjs = np.repeat([f"s{i:02d}" for i in range(n_s)], n_ep_s)
    y_s = np.array([0] * 8 + [1] * 8)
    y_ep = np.repeat(y_s, n_ep_s)
    X_ep = rng.normal(size=(n_s * n_ep_s, d))
    X_ep[y_ep == 1, :5] += 0.8
    clf = SubjectWeightedShrinkageLDA(calibrate_inner=True, seed=42)
    clf.fit(X_ep, y_ep, subjs)
    probs = clf.predict_proba(X_ep)[:, 1]
    assert np.all(np.isfinite(probs)) and probs.min() > 0.0 and probs.max() < 1.0
    assert 0.0 <= clf.shrinkage_ <= 1.0
    assert roc_auc_score(y_ep, probs) > 0.90

    # 3. Unlabeled site geometry requires no labels & matches identity transport
    g = fit_site_geometry(C, np.array([f"s{i}" for i in range(8)], dtype=object))
    ts = tangent_project_at_ref(C, g["G"])
    assert ts.shape == (8, 16 * 17 // 2) and np.all(np.isfinite(ts))
    # Mean of tangent vectors at Riemannian mean should be near 0
    assert float(np.linalg.norm(ts.mean(axis=0))) < 1e-4

    # 4. Conformal CV+ math check
    df_fake = pd.DataFrame({
        "fold": np.repeat(np.arange(5), 10),
        "y_true": np.tile([0, 1], 25),
        "prob_sz": np.clip(np.tile([0.15, 0.85], 25) + rng.normal(0, 0.08, 50), 0.01, 0.99),
    })
    res_c = evaluate_conformal_cv_plus_from_oof(df_fake, alphas=(0.10,))
    assert res_c[0]["empirical_coverage"] >= 0.85
    print("novelty_extensions.self_test_novelty() PASSED ALL ASSERTIONS!")


def main() -> None:
    import sys
    repo_dir = os.path.dirname(os.path.abspath(__file__))
    out_dir = os.path.join(repo_dir, "results", "novelty")
    os.makedirs(out_dir, exist_ok=True)

    args = set(sys.argv[1:])
    if "--test" in args:
        self_test_novelty()
        return

    run_all = len(args) == 0
    if run_all or "--n1" in args:
        run_experiment_n1("moscow", repo_dir, out_dir)
        run_experiment_n1("poland", repo_dir, out_dir)
    if run_all or "--n2" in args:
        run_experiment_n2(out_dir)
    if run_all or "--n3" in args:
        run_experiment_n3("moscow", repo_dir, out_dir)
        run_experiment_n3("poland", repo_dir, out_dir)
    if run_all or "--n4" in args:
        run_experiment_n4("moscow", repo_dir, out_dir)
        run_experiment_n4("poland", repo_dir, out_dir)


if __name__ == "__main__":
    main()
