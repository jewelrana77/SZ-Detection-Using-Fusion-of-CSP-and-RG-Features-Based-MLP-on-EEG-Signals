"""Leak-free improved EEG schizophrenia classification methodology (MB-RSSF).

Builds directly on utils.py (identical datasets, identical subject-wise 10x5-fold
and LOSO splits, identical metric and 2,000-resample bootstrap functions) without
touching frozen Stage 1b-3 baseline results.

Principled EEG/BCI methodological upgrades tested here (pre-specified from
neurophysiology and Riemannian BCI theory, never tuned on outer test folds):
1. Spectral Hygiene & 5-Band Filter Bank (1-45 Hz): Delta (1-4), Theta (4-8),
   Alpha (8-13), Beta (13-30), Low-Gamma (30-45 Hz) — removes <1 Hz EOG/drift
   and >45 Hz mains/high-frequency EMG while preserving frequency-specific
   spatial covariances.
2. Strictly Within-Subject Robust Riemannian Aggregation: Log-Euclidean
   geometric median (Weiszfeld) across each subject's own epochs produces one
   unit-invariant, strictly SPD covariance per subject per band, naturally
   resistant to flat-channel segments (e.g., Poland s14) and mV electrode pops,
   while giving every subject exact equal weight + within-subject temporal
   dispersion (non-stationarity) descriptors.
3. Geometry-Aware & Nested-CV Classifiers for High-D / Small-N Tangent Space:
   - Analytic Ledoit-Wolf Shrinkage LDA (zero tuning hyperparameters)
   - Nested-CV L2 Logistic Regression & SVM (C selected strictly inside inner CV)
   - Band-Expert Late Fusion (5 low-dimensional band-wise ShrinkLDA experts
     combined via equal-weight log-odds average or nested L2 meta-learner)
   - Nested-CV Subject-Bagged Bottleneck MLP (per-band unsupervised train-fold
     PCA + compact strongly-regularized MLP bagged over 5 inner subject-wise folds,
     using 100% of training subjects with zero validation data waste or leakage).
4. Built-in Scientific Diagnostics:
   - Exact paired subject-level bootstrap vs frozen Stage 1b Original MLP & Best Baseline
   - 20-permutation subject-level permuted-label leakage verification (~50% chance)
   - EMG-free sensitivity (1-30 Hz only, excluding 30-45 Hz Low-Gamma)
   - Per-band standalone, leave-one-band-out, and 5x5 Band-by-Region explainability
   - Calibration metrics (Brier score, ECE) & per-subject error audit.
"""

from __future__ import annotations

import glob
import os
import warnings
from typing import Dict, List, Optional, Sequence, Tuple

os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")
os.environ.setdefault("TF_ENABLE_ONEDNN_OPTS", "0")

import mne
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from pyriemann.tangentspace import TangentSpace
from pyriemann.geometry.distance import distance_riemann
from pyriemann.geometry.mean import mean_riemann
from scipy.linalg import eigh, expm, logm, pinv
from scipy.special import expit, logit
from sklearn.decomposition import PCA
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC
from xgboost import XGBClassifier
from catboost import CatBoostClassifier

from mne.decoding.base import _handle_restr_mat, _smart_ged
from mne.decoding.csp import _csp_mod

from tensorflow import keras
from tensorflow.keras import layers, regularizers

import utils

# Canonical physiological EEG frequency bands (all strictly <= 45 Hz)
FREQ_BANDS: Dict[str, Tuple[float, float]] = {
    "Delta": (1.0, 4.0),
    "Theta": (4.0, 8.0),
    "Alpha": (8.0, 13.0),
    "Beta": (13.0, 30.0),
    "LowGamma": (30.0, 45.0),
}
BAND_ORDER: List[str] = ["Delta", "Theta", "Alpha", "Beta", "LowGamma"]
BANDS_NO_GAMMA: List[str] = ["Delta", "Theta", "Alpha", "Beta"]


# =============================================================================
# 1. Multi-Band Loaders (Strictly Per-Recording Filtering, Zero Leakage)
# =============================================================================
def _extract_bands_from_raw(
    raw_ref: mne.io.BaseRaw,
    duration: float,
    bands: Dict[str, Tuple[float, float]],
) -> Dict[str, np.ndarray]:
    """Filter a single average-referenced recording into each band and epoch it."""
    out: Dict[str, np.ndarray] = {}
    for bname, (lf, hf) in bands.items():
        r_b = raw_ref.copy().filter(l_freq=lf, h_freq=hf, verbose=False)
        ep = mne.make_fixed_length_epochs(
            r_b, duration=duration, overlap=0.0, preload=True, verbose=False
        ).get_data().astype(np.float64)
        out[bname] = ep
    return out


def load_multiband_dataset(
    dataset_key: str,
    bands: Dict[str, Tuple[float, float]] = FREQ_BANDS,
) -> Dict[str, object]:
    """Load official Moscow or Poland data into 5 physiological bands + broadband 1-45 Hz.

    Returns a dict with:
        - X_bands: Dict[band_name, (N_ep, C, T)]  (includes 'Broad_1_45')
        - y_ep: (N_ep,)
        - subj_ep: (N_ep,)
        - ch_names: List[str]
        - sfreq: float
        - subj_order: sorted unique subject IDs (N_subj,)
        - y_subj: (N_subj,) aligned to subj_order
        - subj_ep_counts: (N_subj,) number of epochs per subject
    """
    data_root = utils.get_data_root()
    all_bands = dict(bands)
    all_bands["Broad_1_45"] = (1.0, 45.0)

    X_lists: Dict[str, List[np.ndarray]] = {b: [] for b in all_bands}
    y_list: List[int] = []
    subj_list: List[str] = []

    if dataset_key == "moscow":
        base_dir = os.path.join(data_root, "moscow")
        ch_names = list(utils.MOSCOW_CHANNELS)
        sfreq = 128.0
        duration = 20.0
        n_samp = 2560
        info = mne.create_info(ch_names=ch_names, sfreq=sfreq, ch_types=["eeg"] * 16)
        file_specs = []
        for sub, prefix, label in [("norm", "HC", 0), ("sch", "SZ", 1)]:
            for fp in sorted(glob.glob(os.path.join(base_dir, sub, "**", "*.eea"), recursive=True)):
                sid = f"{prefix}_{os.path.splitext(os.path.basename(fp))[0]}"
                file_specs.append((fp, sid, label))
        assert len(file_specs) == 84

        for fp, sid, label in file_specs:
            vals = np.loadtxt(fp, dtype=np.float64)
            assert vals.size == 16 * 7680
            data = vals.reshape(16, 7680) * 1e-6
            raw = mne.io.RawArray(data, info, verbose=False)
            raw.set_eeg_reference("average", projection=False, verbose=False)
            b_eps = _extract_bands_from_raw(raw, duration=duration, bands=all_bands)
            n_ep = len(b_eps["Broad_1_45"])
            assert n_ep == 3 and b_eps["Broad_1_45"].shape == (3, 16, n_samp)
            for b in all_bands:
                X_lists[b].append(b_eps[b])
            y_list.extend([label] * n_ep)
            subj_list.extend([sid] * n_ep)

    elif dataset_key == "poland":
        base_dir = os.path.join(data_root, "poland")
        ch_names = list(utils.POLAND_CHANNELS)
        sfreq = 250.0
        duration = 16.0
        n_samp = 4000
        all_files = sorted(glob.glob(os.path.join(base_dir, "*.edf")))
        hc_files = [f for f in all_files if os.path.basename(f).lower().startswith("h")]
        sz_files = [f for f in all_files if os.path.basename(f).lower().startswith("s")]
        assert len(hc_files) == 14 and len(sz_files) == 14
        file_specs = [(f, os.path.splitext(os.path.basename(f))[0].lower(), 0) for f in hc_files] + [
            (f, os.path.splitext(os.path.basename(f))[0].lower(), 1) for f in sz_files
        ]

        for fp, sid, label in file_specs:
            raw = mne.io.read_raw_edf(fp, preload=True, verbose=False)
            assert raw.info["sfreq"] == 250.0
            raw.pick(ch_names)  # Canonical order (fixes h12.edf)
            assert raw.ch_names == ch_names
            raw.set_eeg_reference("average", projection=False, verbose=False)
            b_eps = _extract_bands_from_raw(raw, duration=duration, bands=all_bands)
            n_ep = len(b_eps["Broad_1_45"])
            assert b_eps["Broad_1_45"].shape[1:] == (19, n_samp)
            for b in all_bands:
                X_lists[b].append(b_eps[b])
            y_list.extend([label] * n_ep)
            subj_list.extend([sid] * n_ep)
    else:
        raise ValueError(f"Unsupported dataset: {dataset_key}")

    X_bands = {b: np.vstack(X_lists[b]).astype(np.float64) for b in all_bands}
    y_ep = np.array(y_list, dtype=np.int64)
    subj_ep = np.array(subj_list, dtype=object)

    # Mandatory sanity checks matching Stage 1b
    if dataset_key == "moscow":
        assert X_bands["Broad_1_45"].shape == (252, 16, 2560)
        assert len(np.unique(subj_ep)) == 84
    else:
        assert X_bands["Broad_1_45"].shape == (1790, 19, 4000)
        assert len(np.unique(subj_ep)) == 28

    subj_order = np.array(sorted(np.unique(subj_ep)), dtype=object)
    y_subj = np.array([int(y_ep[subj_ep == s][0]) for s in subj_order], dtype=np.int64)
    subj_ep_counts = np.array([int((subj_ep == s).sum()) for s in subj_order], dtype=np.int64)

    return {
        "X_bands": X_bands,
        "y_ep": y_ep,
        "subj_ep": subj_ep,
        "ch_names": ch_names,
        "sfreq": sfreq,
        "subj_order": subj_order,
        "y_subj": y_subj,
        "subj_ep_counts": subj_ep_counts,
    }


# =============================================================================
# 2. Strictly Within-Subject Robust SPD Aggregation & Spectral/Dispersion Features
# =============================================================================
def spd_logm(C: np.ndarray) -> np.ndarray:
    """Fast exact matrix logarithm of a real symmetric positive definite matrix."""
    w, V = eigh(0.5 * (C + C.T))
    w = np.maximum(w, 1e-18)
    return (V * np.log(w)) @ V.T


def spd_expm(S: np.ndarray) -> np.ndarray:
    """Fast exact matrix exponential of a real symmetric matrix (guaranteed SPD)."""
    w, V = eigh(0.5 * (S + S.T))
    out = (V * np.exp(w)) @ V.T
    return 0.5 * (out + out.T)


def log_euclidean_geometric_median(covs: np.ndarray, max_iter: int = 50, tol: float = 1e-7) -> np.ndarray:
    """Weiszfeld geometric median in the Log-Euclidean SPD manifold.

    100% unit-invariant, strictly SPD, and robust to mV electrode pops or flat-channel
    epochs within a subject's recording without dropping any subject.
    """
    n = len(covs)
    if n == 1:
        return 0.5 * (covs[0] + covs[0].T)
    L = np.stack([spd_logm(c) for c in covs], axis=0)  # (n, C, C)
    if n == 2:
        return spd_expm(L.mean(axis=0))

    # Initialize at coordinate-wise median in log space (symmetric, robust start)
    M = np.median(L, axis=0)
    M = 0.5 * (M + M.T)
    for _ in range(max_iter):
        diff = L - M[None, :, :]
        dists = np.sqrt(np.sum(diff * diff, axis=(1, 2)))
        # Handle exact coincidence with a sample point
        if np.any(dists < 1e-12):
            w = np.where(dists < 1e-12, 1.0, 0.0)
            w /= w.sum()
            M_new = np.tensordot(w, L, axes=(0, 0))
        else:
            inv_d = 1.0 / dists
            M_new = np.tensordot(inv_d, L, axes=(0, 0)) / np.sum(inv_d)
        M_new = 0.5 * (M_new + M_new.T)
        if np.linalg.norm(M_new - M) < tol * max(1.0, np.linalg.norm(M)):
            M = M_new
            break
        M = M_new

    C_med = spd_expm(M)
    assert float(np.linalg.eigvalsh(C_med).min()) > 0.0
    return C_med


def precompute_multiband_subject_representations(
    X_bands: Dict[str, np.ndarray],
    subj_ep: np.ndarray,
    subj_order: np.ndarray,
    cov_estimator: str = "oas",
    exclude_flat_epochs: bool = False,
) -> Dict[str, object]:
    """Compute strictly per-epoch and strictly within-subject multi-band SPD matrices,
    CSP epoch matrices, PSD features, and temporal non-stationarity descriptors.

    Zero cross-subject information and zero label information are used anywhere here.
    """
    n_subj = len(subj_order)
    band_keys = list(X_bands.keys())

    # Optional strictly unsupervised flat-channel mask (std < 1e-10 V) — never drops a subject
    if exclude_flat_epochs:
        X_ref = X_bands["Broad_1_45"]
        min_std = X_ref.std(axis=2).min(axis=1)
        valid_ep = min_std >= 1e-10
    else:
        valid_ep = np.ones(len(subj_ep), dtype=bool)

    ep_covs: Dict[str, np.ndarray] = {}
    ep_csp_mats: Dict[str, Tuple[np.ndarray, np.ndarray]] = {}
    subj_covs_med: Dict[str, np.ndarray] = {}
    subj_covs_mean: Dict[str, np.ndarray] = {}
    subj_csp_C: Dict[str, np.ndarray] = {}
    subj_csp_G: Dict[str, np.ndarray] = {}
    subj_disp_feats: Dict[str, np.ndarray] = {}
    subj_log_pow: Dict[str, np.ndarray] = {}

    for b in band_keys:
        Xb = X_bands[b]
        C_ep_oas = utils.compute_covariances(Xb, cov_estimator)
        C_csp_ep, G_csp_ep = utils.compute_csp_epoch_matrices(Xb)
        ep_covs[b] = C_ep_oas
        ep_csp_mats[b] = (C_csp_ep, G_csp_ep)

        C_dim = Xb.shape[1]
        s_med = np.empty((n_subj, C_dim, C_dim), dtype=np.float64)
        s_mean = np.empty((n_subj, C_dim, C_dim), dtype=np.float64)
        s_csp_c = np.empty((n_subj, C_dim, C_dim), dtype=np.float64)
        s_csp_g = np.empty((n_subj, C_dim, C_dim), dtype=np.float64)
        s_disp = np.empty((n_subj, 2), dtype=np.float64)
        s_lpow = np.empty((n_subj, C_dim), dtype=np.float64)

        for i, sid in enumerate(subj_order):
            mask = subj_ep == sid
            mask_use = mask & valid_ep
            if mask_use.sum() == 0:
                mask_use = mask  # Never drop a subject
            cov_s = C_ep_oas[mask_use]

            c_med = log_euclidean_geometric_median(cov_s)
            c_mean = mean_riemann(cov_s)
            s_med[i] = c_med
            s_mean[i] = c_mean

            # Subject-level CSP average covariance & power (strictly within subject)
            s_csp_c[i] = C_csp_ep[mask_use].mean(axis=0)
            s_csp_g[i] = G_csp_ep[mask_use].mean(axis=0)

            # Within-subject non-stationarity: median & IQR of Riemannian distance from subject median
            dists = np.array([distance_riemann(c, c_med) for c in cov_s], dtype=np.float64)
            s_disp[i, 0] = float(np.median(dists))
            s_disp[i, 1] = float(np.percentile(dists, 75) - np.percentile(dists, 25))

            # Per-channel log band power from subject's robust SPD covariance diagonal
            s_lpow[i] = np.log(np.maximum(np.diag(c_med), 1e-30))

        subj_covs_med[b] = s_med
        subj_covs_mean[b] = s_mean
        subj_csp_C[b] = s_csp_c
        subj_csp_G[b] = s_csp_g
        subj_disp_feats[b] = s_disp
        subj_log_pow[b] = s_lpow

    # Compute relative band power across the 5 canonical bands (sum of linear powers = 1 per channel)
    lin_pows = np.stack([np.exp(subj_log_pow[b]) for b in BAND_ORDER], axis=0)  # (5, N_subj, C)
    tot_pow = np.maximum(lin_pows.sum(axis=0, keepdims=True), 1e-30)
    rel_pows = lin_pows / tot_pow  # (5, N_subj, C)
    subj_rel_pow = {b: rel_pows[k] for k, b in enumerate(BAND_ORDER)}

    return {
        "ep_covs": ep_covs,
        "ep_csp_mats": ep_csp_mats,
        "subj_covs_med": subj_covs_med,
        "subj_covs_mean": subj_covs_mean,
        "subj_csp_C": subj_csp_C,
        "subj_csp_G": subj_csp_G,
        "subj_disp": subj_disp_feats,
        "subj_log_pow": subj_log_pow,
        "subj_rel_pow": subj_rel_pow,
        "n_valid_epochs": int(valid_ep.sum()),
        "n_total_epochs": int(len(valid_ep)),
    }


# =============================================================================
# 3. Leak-Free Multi-Band Feature Extractors (Fitted Strictly on Train Subjects)
# =============================================================================
def _fit_csp_band_from_subject_mats(
    C_tr: np.ndarray,
    G_tr: np.ndarray,
    y_tr: np.ndarray,
    G_te: np.ndarray,
    n_comp: int = 4,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Fit exact MNE GED CSP strictly on training subjects (equal weight per subject)."""
    n_ch = C_tr.shape[1]
    n_comp = min(n_comp, n_ch)
    S = C_tr[y_tr == 0].mean(axis=0)
    R = C_tr[y_tr == 1].mean(axis=0)
    C_ref = 0.5 * (S + R)
    info = mne.create_info(n_ch, 1000.0, "eeg")
    eigs = np.linalg.eigvalsh(C_ref)
    rk = max(1, int(np.sum(eigs > eigs[-1] * 1e-12)))
    sw = np.array([int((y_tr == 0).sum()), int((y_tr == 1).sum())])

    try:
        restr = _handle_restr_mat(C_ref, "restricting", info, {"eeg": rk})
        evals, evecs = _smart_ged(S, R, restr, R_func=sum)
    except np.linalg.LinAlgError:
        eps = 1e-6 * float(np.trace(C_ref)) / float(n_ch)
        eye = np.eye(n_ch, dtype=np.float64)
        S_r, R_r = S + eps * eye, R + eps * eye
        restr = _handle_restr_mat(0.5 * (S_r + R_r), "restricting", info, {"eeg": n_ch})
        evals, evecs = _smart_ged(S_r, R_r, restr, R_func=sum)

    evals, evecs, _ = _csp_mod(
        evals, evecs, np.stack([S, R]), evecs_order="mutual_info", sample_weights=sw
    )
    n_use = min(n_comp, evecs.shape[1])
    W = evecs.T[:n_use]
    pat = pinv(evecs)[:n_use]
    f_tr = np.log(np.maximum(np.einsum("kc,ncd,kd->nk", W, G_tr, W), 1e-300))
    f_te = np.log(np.maximum(np.einsum("kc,ncd,kd->nk", W, G_te, W), 1e-300))
    return f_tr, f_te, pat


class MultiBandFeatureExtractor:
    """Fits per-band Riemannian TangentSpace, FBCSP, and StandardScaler strictly on
    training subjects only."""

    def __init__(
        self,
        bands: Sequence[str] = BAND_ORDER,
        feature_mode: str = "mb_rg",
        agg_mode: str = "med",
        n_csp_per_band: int = 4,
        scale: bool = True,
        ch_idx: Optional[Sequence[int]] = None,
    ):
        assert feature_mode in (
            "mb_rg",
            "mb_fbcsp",
            "mb_psd",
            "mb_rg_fbcsp",
            "mb_full",
        )
        assert agg_mode in ("med", "mean")
        self.bands = list(bands)
        self.feature_mode = feature_mode
        self.agg_mode = agg_mode
        self.n_csp_per_band = n_csp_per_band
        self.scale = scale
        self.ch_idx = list(ch_idx) if ch_idx is not None else None
        self.ts_by_band: Dict[str, TangentSpace] = {}
        self.csp_W_by_band: Dict[str, np.ndarray] = {}
        self.scaler = StandardScaler() if scale else None
        self.block_slices: Dict[str, slice] = {}

    def _slice_cov(self, cov: np.ndarray) -> np.ndarray:
        if self.ch_idx is None:
            return cov
        ix = np.asarray(self.ch_idx, dtype=np.int64)
        return cov[:, ix][:, :, ix]

    def _slice_vec(self, vec: np.ndarray) -> np.ndarray:
        if self.ch_idx is None:
            return vec
        return vec[:, np.asarray(self.ch_idx, dtype=np.int64)]

    def fit_transform(
        self,
        rep: Dict[str, object],
        tr_idx: np.ndarray,
        y_tr: np.ndarray,
    ) -> np.ndarray:
        cov_dict = rep["subj_covs_med"] if self.agg_mode == "med" else rep["subj_covs_mean"]
        parts = []
        self.block_slices = {}
        col = 0

        if self.feature_mode in ("mb_rg", "mb_rg_fbcsp", "mb_full"):
            for b in self.bands:
                C_tr = self._slice_cov(cov_dict[b][tr_idx])
                ts = TangentSpace(metric="riemann")
                F_b = ts.fit_transform(C_tr)
                self.ts_by_band[b] = ts
                parts.append(F_b)
                self.block_slices[f"RG_{b}"] = slice(col, col + F_b.shape[1])
                col += F_b.shape[1]

        if self.feature_mode in ("mb_fbcsp", "mb_rg_fbcsp", "mb_full"):
            for b in self.bands:
                C_c = self._slice_cov(rep["subj_csp_C"][b][tr_idx])
                G_c = self._slice_cov(rep["subj_csp_G"][b][tr_idx])
                # Compute filters via exact MNE GED on training subjects only
                n_ch = C_c.shape[1]
                n_comp = min(self.n_csp_per_band, n_ch)
                S = C_c[y_tr == 0].mean(axis=0)
                R = C_c[y_tr == 1].mean(axis=0)
                C_ref = 0.5 * (S + R)
                info = mne.create_info(n_ch, 1000.0, "eeg")
                eigs = np.linalg.eigvalsh(C_ref)
                rk = max(1, int(np.sum(eigs > eigs[-1] * 1e-12)))
                sw = np.array([int((y_tr == 0).sum()), int((y_tr == 1).sum())])
                try:
                    restr = _handle_restr_mat(C_ref, "restricting", info, {"eeg": rk})
                    evals, evecs = _smart_ged(S, R, restr, R_func=sum)
                except np.linalg.LinAlgError:
                    eps = 1e-6 * float(np.trace(C_ref)) / float(n_ch)
                    eye = np.eye(n_ch, dtype=np.float64)
                    S_r, R_r = S + eps * eye, R + eps * eye
                    restr = _handle_restr_mat(0.5 * (S_r + R_r), "restricting", info, {"eeg": n_ch})
                    evals, evecs = _smart_ged(S_r, R_r, restr, R_func=sum)
                evals, evecs, _ = _csp_mod(
                    evals, evecs, np.stack([S, R]), evecs_order="mutual_info", sample_weights=sw
                )
                W = evecs.T[: min(n_comp, evecs.shape[1])].copy()
                self.csp_W_by_band[b] = W
                F_c = np.log(np.maximum(np.einsum("kc,ncd,kd->nk", W, G_c, W), 1e-300))
                parts.append(F_c)
                self.block_slices[f"FBCSP_{b}"] = slice(col, col + F_c.shape[1])
                col += F_c.shape[1]

        if self.feature_mode in ("mb_psd", "mb_full"):
            for b in self.bands:
                lp = self._slice_vec(rep["subj_log_pow"][b][tr_idx])
                parts.append(lp)
                self.block_slices[f"LPOW_{b}"] = slice(col, col + lp.shape[1])
                col += lp.shape[1]
                if b in rep["subj_rel_pow"]:
                    rp = self._slice_vec(rep["subj_rel_pow"][b][tr_idx])
                    parts.append(rp)
                    self.block_slices[f"RPOW_{b}"] = slice(col, col + rp.shape[1])
                    col += rp.shape[1]

        if self.feature_mode == "mb_full" and self.ch_idx is None:
            for b in self.bands:
                dp = rep["subj_disp"][b][tr_idx]
                parts.append(dp)
                self.block_slices[f"DISP_{b}"] = slice(col, col + dp.shape[1])
                col += dp.shape[1]

        F = np.hstack(parts)
        assert np.all(np.isfinite(F)), "Non-finite multi-band train features"
        if self.scaler is not None:
            F = self.scaler.fit_transform(F)
        return F

    def transform(self, rep: Dict[str, object], te_idx: np.ndarray) -> np.ndarray:
        cov_dict = rep["subj_covs_med"] if self.agg_mode == "med" else rep["subj_covs_mean"]
        parts = []
        if self.feature_mode in ("mb_rg", "mb_rg_fbcsp", "mb_full"):
            for b in self.bands:
                C_te = self._slice_cov(cov_dict[b][te_idx])
                parts.append(self.ts_by_band[b].transform(C_te))
        if self.feature_mode in ("mb_fbcsp", "mb_rg_fbcsp", "mb_full"):
            for b in self.bands:
                G_c = self._slice_cov(rep["subj_csp_G"][b][te_idx])
                W = self.csp_W_by_band[b]
                parts.append(np.log(np.maximum(np.einsum("kc,ncd,kd->nk", W, G_c, W), 1e-300)))
        if self.feature_mode in ("mb_psd", "mb_full"):
            for b in self.bands:
                parts.append(self._slice_vec(rep["subj_log_pow"][b][te_idx]))
                if b in rep["subj_rel_pow"]:
                    parts.append(self._slice_vec(rep["subj_rel_pow"][b][te_idx]))
        if self.feature_mode == "mb_full" and self.ch_idx is None:
            for b in self.bands:
                parts.append(rep["subj_disp"][b][te_idx])

        F = np.hstack(parts)
        assert np.all(np.isfinite(F)), "Non-finite multi-band test features"
        if self.scaler is not None:
            F = self.scaler.transform(F)
        return F


# =============================================================================
# 4. Geometry-Aware & Strictly Nested-CV Subject-Level Classifiers
# =============================================================================
def _make_inner_splits(y_tr: np.ndarray, seed: int, max_splits: int = 5):
    """Stratified inner splits over unique training subjects."""
    min_cls = int(min((y_tr == 0).sum(), (y_tr == 1).sum()))
    n_sp = min(max_splits, min_cls)
    assert n_sp >= 2, f"Too few training subjects per class ({min_cls})"
    skf = StratifiedKFold(n_splits=n_sp, shuffle=True, random_state=seed)
    return list(skf.split(np.zeros((len(y_tr), 1)), y_tr))


def fit_predict_shrink_lda(
    rep: Dict[str, object],
    tr_idx: np.ndarray,
    y_tr: np.ndarray,
    te_idx: np.ndarray,
    bands: Sequence[str] = BAND_ORDER,
    feature_mode: str = "mb_rg",
    agg_mode: str = "med",
    ch_idx: Optional[Sequence[int]] = None,
) -> np.ndarray:
    """Analytic Ledoit-Wolf Shrinkage LDA in tangent space (zero tuning hyperparameters)."""
    fe = MultiBandFeatureExtractor(
        bands=bands, feature_mode=feature_mode, agg_mode=agg_mode, scale=True, ch_idx=ch_idx
    )
    F_tr = fe.fit_transform(rep, tr_idx, y_tr)
    F_te = fe.transform(rep, te_idx)
    clf = LinearDiscriminantAnalysis(solver="lsqr", shrinkage="auto")
    clf.fit(F_tr, y_tr)
    return clf.predict_proba(F_te)[:, 1].astype(np.float64)


def fit_predict_nested_l2_lr(
    rep: Dict[str, object],
    tr_idx: np.ndarray,
    y_tr: np.ndarray,
    te_idx: np.ndarray,
    seed: int,
    bands: Sequence[str] = BAND_ORDER,
    feature_mode: str = "mb_rg",
    agg_mode: str = "med",
    c_grid: Sequence[float] = (1e-4, 1e-3, 1e-2, 1e-1, 1.0, 10.0),
    ch_idx: Optional[Sequence[int]] = None,
) -> Tuple[np.ndarray, float]:
    """L2 Logistic Regression with C chosen strictly inside inner 5-fold subject-wise CV."""
    inner_splits = _make_inner_splits(y_tr, seed=seed)
    # Pre-extract inner-fold features strictly inside each inner training fold
    inner_feats = []
    for in_tr_l, in_va_l in inner_splits:
        in_tr_g = tr_idx[in_tr_l]
        in_va_g = tr_idx[in_va_l]
        assert set(in_tr_g).isdisjoint(set(in_va_g))
        fe_in = MultiBandFeatureExtractor(
            bands=bands, feature_mode=feature_mode, agg_mode=agg_mode, scale=True, ch_idx=ch_idx
        )
        F_in_tr = fe_in.fit_transform(rep, in_tr_g, y_tr[in_tr_l])
        F_in_va = fe_in.transform(rep, in_va_g)
        inner_feats.append((F_in_tr, y_tr[in_tr_l], F_in_va, in_va_l))

    best_c = float(c_grid[0])
    best_auc = -1.0
    for c_val in c_grid:
        oof = np.zeros(len(y_tr), dtype=np.float64)
        for F_in_tr, y_in_tr, F_in_va, in_va_l in inner_feats:
            clf = LogisticRegression(C=float(c_val), max_iter=2000, random_state=seed)
            clf.fit(F_in_tr, y_in_tr)
            oof[in_va_l] = clf.predict_proba(F_in_va)[:, 1]
        auc = utils.compute_binary_metrics(y_tr, oof)["auc"]
        if auc > best_auc:
            best_auc = auc
            best_c = float(c_val)

    fe_out = MultiBandFeatureExtractor(
        bands=bands, feature_mode=feature_mode, agg_mode=agg_mode, scale=True, ch_idx=ch_idx
    )
    F_tr = fe_out.fit_transform(rep, tr_idx, y_tr)
    F_te = fe_out.transform(rep, te_idx)
    clf_out = LogisticRegression(C=best_c, max_iter=2000, random_state=seed)
    clf_out.fit(F_tr, y_tr)
    return clf_out.predict_proba(F_te)[:, 1].astype(np.float64), best_c


def fit_predict_nested_svm(
    rep: Dict[str, object],
    tr_idx: np.ndarray,
    y_tr: np.ndarray,
    te_idx: np.ndarray,
    seed: int,
    bands: Sequence[str] = BAND_ORDER,
    feature_mode: str = "mb_rg",
    agg_mode: str = "med",
    c_grid: Sequence[float] = (0.01, 0.1, 1.0, 10.0),
) -> np.ndarray:
    """RBF SVM with C tuned strictly inside inner subject-wise CV."""
    inner_splits = _make_inner_splits(y_tr, seed=seed)
    inner_feats = []
    for in_tr_l, in_va_l in inner_splits:
        fe_in = MultiBandFeatureExtractor(
            bands=bands, feature_mode=feature_mode, agg_mode=agg_mode, scale=True
        )
        F_in_tr = fe_in.fit_transform(rep, tr_idx[in_tr_l], y_tr[in_tr_l])
        F_in_va = fe_in.transform(rep, tr_idx[in_va_l])
        inner_feats.append((F_in_tr, y_tr[in_tr_l], F_in_va, in_va_l))

    best_c = 1.0
    best_auc = -1.0
    for c_val in c_grid:
        oof = np.zeros(len(y_tr), dtype=np.float64)
        for F_in_tr, y_in_tr, F_in_va, in_va_l in inner_feats:
            clf = SVC(C=float(c_val), kernel="rbf", probability=True, random_state=seed)
            clf.fit(F_in_tr, y_in_tr)
            oof[in_va_l] = clf.predict_proba(F_in_va)[:, 1]
        auc = utils.compute_binary_metrics(y_tr, oof)["auc"]
        if auc > best_auc:
            best_auc = auc
            best_c = float(c_val)

    fe_out = MultiBandFeatureExtractor(
        bands=bands, feature_mode=feature_mode, agg_mode=agg_mode, scale=True
    )
    F_tr = fe_out.fit_transform(rep, tr_idx, y_tr)
    F_te = fe_out.transform(rep, te_idx)
    clf_out = SVC(C=best_c, kernel="rbf", probability=True, random_state=seed)
    clf_out.fit(F_tr, y_tr)
    return clf_out.predict_proba(F_te)[:, 1].astype(np.float64)


def fit_predict_band_experts(
    rep: Dict[str, object],
    tr_idx: np.ndarray,
    y_tr: np.ndarray,
    te_idx: np.ndarray,
    seed: int,
    bands: Sequence[str] = BAND_ORDER,
    agg_mode: str = "med",
    include_fbcsp: bool = False,
) -> Dict[str, object]:
    """Fit one low-dimensional Shrinkage-LDA Riemannian expert per frequency band,
    then combine via:
      - 'BandExpert_Equal': zero-meta-parameter mean of band log-odds (immune to small-N meta-overfitting)
      - 'BandExpert_MetaLR': nested-CV L2 logistic meta-fusion of the 5 band log-odds (returns exact band weights).
    """
    n_bands = len(bands)
    fmode = "mb_rg_fbcsp" if include_fbcsp else "mb_rg"
    eps = 1e-6

    # Step 1: Inner out-of-fold band log-odds for fitting the meta-learner strictly leak-free
    inner_splits = _make_inner_splits(y_tr, seed=seed)
    Z_oof = np.zeros((len(y_tr), n_bands), dtype=np.float64)
    for in_tr_l, in_va_l in inner_splits:
        in_tr_g, in_va_g = tr_idx[in_tr_l], tr_idx[in_va_l]
        assert set(in_tr_g).isdisjoint(set(in_va_g))
        for bi, b in enumerate(bands):
            p_b = fit_predict_shrink_lda(
                rep, in_tr_g, y_tr[in_tr_l], in_va_g, bands=[b], feature_mode=fmode, agg_mode=agg_mode
            )
            Z_oof[in_va_l, bi] = logit(np.clip(p_b, eps, 1.0 - eps))

    # Step 2: Fit each band expert on ALL outer training subjects and predict on outer test
    Z_te = np.zeros((len(te_idx), n_bands), dtype=np.float64)
    for bi, b in enumerate(bands):
        p_te_b = fit_predict_shrink_lda(
            rep, tr_idx, y_tr, te_idx, bands=[b], feature_mode=fmode, agg_mode=agg_mode
        )
        Z_te[:, bi] = logit(np.clip(p_te_b, eps, 1.0 - eps))

    # Equal-weight log-odds average (0 meta-parameters)
    prob_equal = expit(Z_te.mean(axis=1)).astype(np.float64)

    # Regularized meta-LR fitted on standardized out-of-inner-fold band log-odds
    sc_m = StandardScaler()
    Z_oof_s = sc_m.fit_transform(Z_oof)
    Z_te_s = sc_m.transform(Z_te)
    meta = LogisticRegression(C=0.5, max_iter=1000, random_state=seed)
    meta.fit(Z_oof_s, y_tr)
    prob_meta = meta.predict_proba(Z_te_s)[:, 1].astype(np.float64)
    band_weights = meta.coef_.ravel().copy()

    return {
        "prob_equal": prob_equal,
        "prob_meta": prob_meta,
        "band_weights": band_weights,
        "Z_te": Z_te,
    }


def _build_compact_mlp(input_dim: int, seed: int) -> keras.Model:
    """Compact strongly-regularized MLP tailored for small-N PCA-bottleneck tangent inputs."""
    keras.utils.set_random_seed(seed)
    model = keras.Sequential(
        [
            layers.Input(shape=(input_dim,)),
            layers.Dense(64, activation="relu", kernel_regularizer=regularizers.l2(0.01)),
            layers.BatchNormalization(),
            layers.Dropout(0.4),
            layers.Dense(32, activation="relu", kernel_regularizer=regularizers.l2(0.01)),
            layers.BatchNormalization(),
            layers.Dropout(0.3),
            layers.Dense(1, activation="sigmoid"),
        ]
    )
    model.compile(
        optimizer=keras.optimizers.Adam(learning_rate=1e-3),
        loss="binary_crossentropy",
    )
    return model


def fit_predict_nested_bagged_mlp(
    rep: Dict[str, object],
    tr_idx: np.ndarray,
    y_tr: np.ndarray,
    te_idx: np.ndarray,
    seed: int,
    bands: Sequence[str] = BAND_ORDER,
    feature_mode: str = "mb_rg_fbcsp",
    agg_mode: str = "med",
    pca_var: float = 0.95,
) -> np.ndarray:
    """Nested 5-fold subject-bagged bottleneck MLP.

    Fixes all 3 structural flaws of the original single-split MLP:
    1. Uses 100% of outer training subjects across 5 inner folds (no 20% data waste).
    2. Fits per-band unsupervised PCA (95% variance) strictly on inner-train subjects
       to eliminate 120K-weight overfitting on small-N cohorts.
    3. Early stopping & LR scheduling monitor strictly disjoint inner-val subjects,
       and the 5 inner models' probabilities are averaged on outer test subjects.
    """
    inner_splits = _make_inner_splits(y_tr, seed=seed, max_splits=5)
    te_preds = np.zeros((len(inner_splits), len(te_idx)), dtype=np.float64)

    for k, (in_tr_l, in_va_l) in enumerate(inner_splits):
        in_tr_g, in_va_g = tr_idx[in_tr_l], tr_idx[in_va_l]
        assert set(in_tr_g).isdisjoint(set(in_va_g))
        assert set(in_tr_g).isdisjoint(set(te_idx))
        assert set(in_va_g).isdisjoint(set(te_idx))

        fe = MultiBandFeatureExtractor(
            bands=bands, feature_mode=feature_mode, agg_mode=agg_mode, scale=True
        )
        F_tr_raw = fe.fit_transform(rep, in_tr_g, y_tr[in_tr_l])
        F_va_raw = fe.transform(rep, in_va_g)
        F_te_raw = fe.transform(rep, te_idx)

        # Unsupervised per-block PCA bottleneck strictly fitted on inner-train subjects
        tr_parts, va_parts, te_parts = [], [], []
        for bname, sl in fe.block_slices.items():
            sub_tr = F_tr_raw[:, sl]
            sub_va = F_va_raw[:, sl]
            sub_te = F_te_raw[:, sl]
            if sub_tr.shape[1] > 10 and len(sub_tr) > 6:
                n_max = min(sub_tr.shape[0] - 1, sub_tr.shape[1])
                pca = PCA(n_components=min(pca_var, 0.99), svd_solver="full") if n_max >= 4 else None
                if pca is not None:
                    tr_p = pca.fit_transform(sub_tr)
                    va_p = pca.transform(sub_va)
                    te_p = pca.transform(sub_te)
                    tr_parts.append(tr_p)
                    va_parts.append(va_p)
                    te_parts.append(te_p)
                    continue
            tr_parts.append(sub_tr)
            va_parts.append(sub_va)
            te_parts.append(sub_te)

        F_tr = np.hstack(tr_parts).astype(np.float32)
        F_va = np.hstack(va_parts).astype(np.float32)
        F_te = np.hstack(te_parts).astype(np.float32)
        sc2 = StandardScaler()
        F_tr = sc2.fit_transform(F_tr).astype(np.float32)
        F_va = sc2.transform(F_va).astype(np.float32)
        F_te = sc2.transform(F_te).astype(np.float32)

        keras.backend.clear_session()
        model = _build_compact_mlp(F_tr.shape[1], seed=seed * 10 + k)
        cbs = [
            keras.callbacks.EarlyStopping(
                monitor="val_loss", patience=20, restore_best_weights=True
            ),
            keras.callbacks.ReduceLROnPlateau(
                monitor="val_loss", factor=0.5, patience=7, min_lr=1e-5
            ),
        ]
        bs = min(16, max(4, len(F_tr) // 3))
        model.fit(
            F_tr,
            y_tr[in_tr_l],
            validation_data=(F_va, y_tr[in_va_l]),
            epochs=100,
            batch_size=bs,
            verbose=0,
            callbacks=cbs,
        )
        p = model(F_te, training=False).numpy().ravel().astype(np.float64)
        assert np.all(np.isfinite(p))
        te_preds[k] = p
        del model

    return te_preds.mean(axis=0)


def fit_predict_tree_model(
    model_name: str,
    rep: Dict[str, object],
    tr_idx: np.ndarray,
    y_tr: np.ndarray,
    te_idx: np.ndarray,
    seed: int,
    bands: Sequence[str] = BAND_ORDER,
    feature_mode: str = "mb_rg_fbcsp",
    agg_mode: str = "med",
) -> np.ndarray:
    """XGBoost or CatBoost fitted strictly on outer training subjects."""
    fe = MultiBandFeatureExtractor(
        bands=bands, feature_mode=feature_mode, agg_mode=agg_mode, scale=True
    )
    F_tr = fe.fit_transform(rep, tr_idx, y_tr)
    F_te = fe.transform(rep, te_idx)
    if model_name == "XGBoost":
        clf = XGBClassifier(
            n_estimators=100,
            max_depth=3,
            learning_rate=0.05,
            subsample=0.8,
            colsample_bytree=0.5,
            reg_lambda=2.0,
            random_state=seed,
            eval_metric="logloss",
            n_jobs=1,
        )
    elif model_name == "CatBoost":
        clf = CatBoostClassifier(
            iterations=300,
            depth=4,
            l2_leaf_reg=5.0,
            random_seed=seed,
            verbose=False,
            thread_count=-1,
            allow_writing_files=False,
        )
    else:
        raise ValueError(model_name)
    clf.fit(F_tr, y_tr)
    return clf.predict_proba(F_te)[:, 1].astype(np.float64)


# =============================================================================
# 5. Exact Alignment With Frozen Stage 1b Splits + Calibration Metrics
# =============================================================================
def get_subject_level_splits_aligned(
    dataset_key: str,
    subj_order: np.ndarray,
    y_subj: np.ndarray,
    results_root: str,
) -> Tuple[List[Tuple[int, int, int, np.ndarray, np.ndarray]], List[Tuple[int, str, np.ndarray, np.ndarray]]]:
    """Load exact frozen Stage 1b fold_assignment.csv and fold_assignment_loso.csv
    and convert into subject-index splits, asserting 100% alignment with Stage 1b."""
    ds_dir = os.path.join(results_root, dataset_key)
    fa = pd.read_csv(os.path.join(ds_dir, "fold_assignment.csv"))
    fa_lo = pd.read_csv(os.path.join(ds_dir, "fold_assignment_loso.csv"))

    sid_to_idx = {s: i for i, s in enumerate(subj_order)}
    assert set(fa["subject_id"].unique()) == set(subj_order)
    all_idx = np.arange(len(subj_order), dtype=np.int64)

    splits_5f = []
    for rep in sorted(fa["repeat"].unique()):
        sub_r = fa[fa["repeat"] == rep]
        seed = int(sub_r["seed"].iloc[0])
        tested = set()
        for fold in sorted(sub_r["fold"].unique()):
            sub_f = sub_r[sub_r["fold"] == fold]
            te_idx = np.array([sid_to_idx[s] for s in sub_f["subject_id"]], dtype=np.int64)
            tr_idx = np.setdiff1d(all_idx, te_idx)
            assert set(tr_idx).isdisjoint(set(te_idx))
            assert len(tr_idx) + len(te_idx) == len(subj_order)
            tested.update(te_idx.tolist())
            # Verify labels match
            for s, yt in zip(sub_f["subject_id"], sub_f["y_true"]):
                assert y_subj[sid_to_idx[s]] == int(yt)
            splits_5f.append((int(rep), seed, int(fold), tr_idx, te_idx))
        assert len(tested) == len(subj_order)

    splits_lo = []
    for _, row in fa_lo.sort_values("fold").iterrows():
        fold = int(row["fold"])
        sid = row["subject_id"]
        te_idx = np.array([sid_to_idx[sid]], dtype=np.int64)
        tr_idx = np.setdiff1d(all_idx, te_idx)
        assert y_subj[te_idx[0]] == int(row["y_true"])
        splits_lo.append((fold, sid, tr_idx, te_idx))
    assert len(splits_lo) == len(subj_order)

    return splits_5f, splits_lo


def compute_calibration_metrics(y_true: np.ndarray, prob: np.ndarray, n_bins: int = 10) -> Dict[str, float]:
    """Compute Brier score and Expected Calibration Error (ECE)."""
    y_true = np.asarray(y_true, dtype=np.float64)
    prob = np.asarray(prob, dtype=np.float64)
    brier = float(np.mean((prob - y_true) ** 2))
    edges = np.linspace(0.0, 1.0, n_bins + 1)
    ece = 0.0
    n = len(y_true)
    for lo, hi in zip(edges[:-1], edges[1:]):
        if hi == 1.0:
            m = (prob >= lo) & (prob <= hi)
        else:
            m = (prob >= lo) & (prob < hi)
        if np.any(m):
            ece += (m.sum() / n) * abs(float(y_true[m].mean()) - float(prob[m].mean()))
    return {"brier": brier, "ece": float(ece)}


# =============================================================================
# 6. Built-In Self-Test Assertions
# =============================================================================
def self_test_improved() -> None:
    """Fast unit assertions verifying SPD median, within-subject isolation,
    disjointness, and end-to-end nested classifiers."""
    rng = np.random.default_rng(7)
    n_subj, ep_per, C, T = 20, 4, 8, 256
    N_ep = n_subj * ep_per
    subj_order = np.array([f"s{i:02d}" for i in range(n_subj)], dtype=object)
    subj_ep = np.repeat(subj_order, ep_per)
    y_subj = np.array([0] * 10 + [1] * 10, dtype=np.int64)

    # Synthetic 5-band data with mild class signal on bands Alpha & Beta
    X_bands = {}
    for b in BAND_ORDER + ["Broad_1_45"]:
        X = rng.normal(size=(N_ep, C, T))
        if b in ("Alpha", "Beta"):
            X[np.repeat(y_subj, ep_per) == 1, :3, :] *= 1.6
        X -= X.mean(axis=1, keepdims=True)
        X_bands[b] = X

    # Inject a massive 1000x outlier spike in 1 epoch of subject s00 to test robustness
    X_bands["Alpha"][0] *= 1000.0

    rep = precompute_multiband_subject_representations(X_bands, subj_ep, subj_order)
    # 1. Check strict within-subject isolation for s01
    sub_mask = subj_ep == "s01"
    rep_one = precompute_multiband_subject_representations(
        {b: X_bands[b][sub_mask] for b in X_bands},
        subj_ep[sub_mask],
        np.array(["s01"], dtype=object),
    )
    assert np.allclose(rep["subj_covs_med"]["Alpha"][1], rep_one["subj_covs_med"]["Alpha"][0], atol=1e-12)
    assert np.allclose(rep["subj_covs_mean"]["Alpha"][1], rep_one["subj_covs_mean"]["Alpha"][0], atol=1e-12)

    # 2. Check robustness: median matrix trace on s00 stays close to normal (~1), whereas mean jumps
    tr_med = np.trace(rep["subj_covs_med"]["Alpha"][0])
    tr_mean = np.trace(rep["subj_covs_mean"]["Alpha"][0])
    assert tr_med < tr_mean / 5.0, f"Median should resist 1000x spike: med={tr_med}, mean={tr_mean}"

    # 3. Check all nested classifiers run cleanly on a disjoint train/test split
    tr = np.array([0, 1, 2, 3, 4, 5, 6, 7, 10, 11, 12, 13, 14, 15, 16, 17])
    te = np.array([8, 9, 18, 19])
    p_lda = fit_predict_shrink_lda(rep, tr, y_subj[tr], te)
    p_lr, best_c = fit_predict_nested_l2_lr(rep, tr, y_subj[tr], te, seed=42)
    p_svm = fit_predict_nested_svm(rep, tr, y_subj[tr], te, seed=42)
    be = fit_predict_band_experts(rep, tr, y_subj[tr], te, seed=42)
    p_mlp = fit_predict_nested_bagged_mlp(rep, tr, y_subj[tr], te, seed=42)
    p_xgb = fit_predict_tree_model("XGBoost", rep, tr, y_subj[tr], te, seed=42)
    for arr in (p_lda, p_lr, p_svm, be["prob_equal"], be["prob_meta"], p_mlp, p_xgb):
        assert arr.shape == (4,) and np.all(np.isfinite(arr)) and arr.min() >= 0.0 and arr.max() <= 1.0

    # 4. Check calibration helper
    cal = compute_calibration_metrics(np.array([0, 0, 1, 1]), np.array([0.1, 0.2, 0.8, 0.9]))
    assert cal["brier"] < 0.05 and cal["ece"] < 0.2

    print("utils_improved.self_test_improved() PASSED ALL ASSERTIONS!")


if __name__ == "__main__":
    self_test_improved()
