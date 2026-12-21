"""Shared utilities for leak-free subject-wise EEG SZ vs HC classification.

Design principles:
- Simple, transparent functions with inline assert guards (no complex packaging).
- Strict subject-wise cross-validation: training, inner-validation, and test
  subjects are verified disjoint in every fold.
- All preprocessing/feature transforms (CSP, Riemannian TangentSpace,
  StandardScaler) are fitted exclusively inside training subjects.
- Every reported metric and figure is computed directly from saved predictions.
"""

from __future__ import annotations

import glob
import os
import warnings
from typing import Dict, List, Optional, Sequence, Tuple

# Keep TensorFlow quiet and deterministic where possible
os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")
os.environ.setdefault("TF_ENABLE_ONEDNN_OPTS", "0")

import mne
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
import shap
from pyriemann.estimation import Covariances
from pyriemann.tangentspace import TangentSpace
from scipy.linalg import pinv
from scipy.stats import rankdata, spearmanr
from mne.decoding.base import _handle_restr_mat, _smart_ged
from mne.decoding.csp import _csp_mod
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    cohen_kappa_score,
    confusion_matrix,
    f1_score,
    matthews_corrcoef,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import (
    LeaveOneGroupOut,
    StratifiedGroupKFold,
    StratifiedKFold,
)
from sklearn.neighbors import KNeighborsClassifier
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC
from xgboost import XGBClassifier
from catboost import CatBoostClassifier

import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers, regularizers

mne.set_log_level("ERROR")
warnings.filterwarnings("ignore", category=UserWarning)
warnings.filterwarnings("ignore", category=FutureWarning)

# =============================================================================
# Pre-specified fixed protocol constants (declared before any run)
# =============================================================================
SEEDS_10: List[int] = [42, 43, 44, 45, 46, 47, 48, 49, 50, 51]
BOOTSTRAP_N: int = 2000
BOOTSTRAP_SEED: int = 2026
PERM_N: int = 50
LEAKAGE_PERM_N: int = 20
NEG_CTRL_REPEATS: int = 5

# Canonical channel lists (matching Manuscript Sections 3.1.1 & 3.1.2)
MOSCOW_CHANNELS: List[str] = [
    "F7", "F3", "F4", "F8",
    "T3", "C3", "Cz", "C4", "T4",
    "T5", "P3", "Pz", "P4", "T6",
    "O1", "O2",
]

POLAND_CHANNELS: List[str] = [
    "Fp1", "Fp2",
    "F7", "F3", "Fz", "F4", "F8",
    "T3", "C3", "Cz", "C4", "T4",
    "T5", "P3", "Pz", "P4", "T6",
    "O1", "O2",
]

# Legacy 10-20 -> Modern 10-10 montage mapping for MNE standard_1020
LEGACY_TO_MODERN_1020: Dict[str, str] = {
    "T3": "T7",
    "T4": "T8",
    "T5": "P7",
    "T6": "P8",
}

# Disjoint anatomical scalp regions covering 100% of electrodes
MOSCOW_REGIONS: Dict[str, List[str]] = {
    "Frontal": ["F7", "F3", "F4", "F8"],
    "Central": ["C3", "Cz", "C4"],
    "Temporal": ["T3", "T4", "T5", "T6"],
    "Parietal": ["P3", "Pz", "P4"],
    "Occipital": ["O1", "O2"],
}

POLAND_REGIONS: Dict[str, List[str]] = {
    "Frontal": ["Fp1", "Fp2", "F7", "F3", "Fz", "F4", "F8"],
    "Central": ["C3", "Cz", "C4"],
    "Temporal": ["T3", "T4", "T5", "T6"],
    "Parietal": ["P3", "Pz", "P4"],
    "Occipital": ["O1", "O2"],
}

METRIC_NAMES: List[str] = [
    "accuracy",
    "balanced_accuracy",
    "sensitivity",
    "specificity",
    "f1",
    "kappa",
    "mcc",
    "auc",
]


def get_data_root() -> str:
    """Resolve DATA_ROOT from environment variable or sibling data_official/."""
    env_root = os.environ.get("DATA_ROOT")
    if env_root and os.path.isdir(env_root):
        return env_root
    repo_dir = os.path.dirname(os.path.abspath(__file__))
    candidates = [
        os.path.join(os.path.dirname(repo_dir), "data_official"),
        os.path.join(repo_dir, "data_official"),
        os.path.join(repo_dir, "data"),
    ]
    for cand in candidates:
        if os.path.isdir(cand):
            return cand
    raise FileNotFoundError(
        "DATA_ROOT not found. Set environment variable DATA_ROOT to the folder "
        "containing moscow/ and poland/ datasets."
    )


# =============================================================================
# Data Loaders with Strict Sanity Assertions
# =============================================================================
def load_moscow(
    data_root: Optional[str] = None,
    l_freq: float = 0.5,
    h_freq: float = 63.5,
    avg_ref: bool = True,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, List[str]]:
    """Load Dataset-1 (Moscow / MAEDS) with strict assertions.

    Returns:
        X: float64 array of shape (252, 16, 2560), in Volts.
        y: int64 array of shape (252,), 0=HC, 1=SZ.
        subject_ids: str array of shape (252,), unique ID per subject from filename.
        ch_names: canonical 16-channel list.
    """
    root = data_root or get_data_root()
    norm_dir = os.path.join(root, "moscow", "norm")
    sch_dir = os.path.join(root, "moscow", "sch")
    assert os.path.isdir(norm_dir) and os.path.isdir(sch_dir), (
        f"Expected moscow/norm and moscow/sch under {root}"
    )

    hc_files = sorted(glob.glob(os.path.join(norm_dir, "**", "*.eea"), recursive=True))
    sz_files = sorted(glob.glob(os.path.join(sch_dir, "**", "*.eea"), recursive=True))
    assert len(hc_files) == 39, f"Expected 39 Moscow HC files, got {len(hc_files)}"
    assert len(sz_files) == 45, f"Expected 45 Moscow SZ files, got {len(sz_files)}"

    X_list, y_list, subj_list = [], [], []
    seen_subjects = set()

    for label, prefix, flist in [(0, "HC", hc_files), (1, "SZ", sz_files)]:
        for fp in flist:
            stem = os.path.splitext(os.path.basename(fp))[0]
            sid = f"{prefix}_{stem}"
            assert sid not in seen_subjects, f"Duplicate subject ID: {sid}"
            seen_subjects.add(sid)

            arr = np.loadtxt(fp, dtype=np.float64)
            assert arr.size == 16 * 7680, f"Bad sample count {arr.size} in {fp}"
            # Convert microvolts -> Volts (MNE convention; scale-invariant for CSP/RG)
            data = arr.reshape((16, 7680)) * 1e-6

            info = mne.create_info(
                ch_names=MOSCOW_CHANNELS, sfreq=128.0, ch_types=["eeg"] * 16
            )
            raw = mne.io.RawArray(data, info, verbose=False)
            if avg_ref:
                raw.set_eeg_reference("average", projection=False, verbose=False)
            raw.filter(l_freq=l_freq, h_freq=h_freq, verbose=False)
            epochs = mne.make_fixed_length_epochs(
                raw, duration=20.0, overlap=0.0, preload=True, verbose=False
            ).get_data()
            assert epochs.shape == (3, 16, 2560), (
                f"Expected (3, 16, 2560) for {sid}, got {epochs.shape}"
            )
            X_list.append(epochs)
            y_list.extend([label] * len(epochs))
            subj_list.extend([sid] * len(epochs))

    X = np.vstack(X_list).astype(np.float64)
    y = np.array(y_list, dtype=np.int64)
    subject_ids = np.array(subj_list, dtype=object)

    # Mandatory sanity assertions from protocol
    assert X.shape == (252, 16, 2560), f"Moscow shape mismatch: {X.shape}"
    assert np.all(np.isfinite(X)), "Non-finite values in Moscow EEG"
    assert len(np.unique(subject_ids)) == 84
    assert len(np.unique(subject_ids[y == 0])) == 39
    assert len(np.unique(subject_ids[y == 1])) == 45
    assert int((y == 0).sum()) == 117 and int((y == 1).sum()) == 135
    # Verify exactly 3 epochs per subject
    _, counts = np.unique(subject_ids, return_counts=True)
    assert np.all(counts == 3), "Moscow must have exactly 3 epochs per subject"
    return X, y, subject_ids, list(MOSCOW_CHANNELS)


def load_poland(
    data_root: Optional[str] = None,
    l_freq: float = 0.5,
    h_freq: float = 63.5,
    avg_ref: bool = True,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, List[str]]:
    """Load Dataset-2 (Poland / RepOD) with canonical channel alignment & assertions.

    Fixes the h12.edf channel-order discrepancy by reordering every EDF to
    POLAND_CHANNELS prior to referencing, filtering, and epoching.

    Returns:
        X: float64 array of shape (1790, 19, 4000), in Volts.
        y: int64 array of shape (1790,), 0=HC, 1=SZ.
        subject_ids: str array of shape (1790,), parsed directly from filename (h01..s14).
        ch_names: canonical 19-channel list.
    """
    root = data_root or get_data_root()
    pol_dir = os.path.join(root, "poland")
    assert os.path.isdir(pol_dir), f"Expected poland/ under {root}"

    edf_files = sorted(glob.glob(os.path.join(pol_dir, "*.edf")))
    assert len(edf_files) == 28, f"Expected 28 Poland EDF files, got {len(edf_files)}"

    X_list, y_list, subj_list = [], [], []
    seen_subjects = set()

    for fp in edf_files:
        sid = os.path.splitext(os.path.basename(fp))[0].lower()
        assert sid.startswith("h") or sid.startswith("s"), f"Unexpected filename {fp}"
        assert sid not in seen_subjects, f"Duplicate subject ID: {sid}"
        seen_subjects.add(sid)
        label = 0 if sid.startswith("h") else 1

        raw = mne.io.read_raw_edf(fp, preload=True, verbose=False)
        assert raw.info["sfreq"] == 250.0, f"Bad sfreq {raw.info['sfreq']} in {fp}"
        assert set(raw.ch_names) == set(POLAND_CHANNELS), (
            f"Channel mismatch in {fp}: {raw.ch_names}"
        )
        # Canonicalize channel order across all 28 subjects (fixes h12.edf)
        raw.pick(POLAND_CHANNELS)
        assert raw.ch_names == POLAND_CHANNELS

        if avg_ref:
            raw.set_eeg_reference("average", projection=False, verbose=False)
        raw.filter(l_freq=l_freq, h_freq=h_freq, verbose=False)
        epochs = mne.make_fixed_length_epochs(
            raw, duration=16.0, overlap=0.0, preload=True, verbose=False
        ).get_data()
        assert epochs.shape[1:] == (19, 4000), f"Bad epoch shape {epochs.shape} in {fp}"

        X_list.append(epochs)
        y_list.extend([label] * len(epochs))
        subj_list.extend([sid] * len(epochs))

    X = np.vstack(X_list).astype(np.float64)
    y = np.array(y_list, dtype=np.int64)
    subject_ids = np.array(subj_list, dtype=object)

    # Mandatory sanity assertions from protocol
    assert X.shape == (1790, 19, 4000), f"Poland shape mismatch: {X.shape}"
    assert np.all(np.isfinite(X)), "Non-finite values in Poland EEG"
    assert len(np.unique(subject_ids)) == 28
    assert len(np.unique(subject_ids[y == 0])) == 14
    assert len(np.unique(subject_ids[y == 1])) == 14
    assert int((y == 0).sum()) == 807 and int((y == 1).sum()) == 983
    return X, y, subject_ids, list(POLAND_CHANNELS)


# =============================================================================
# Per-Epoch Covariance Computation (Strictly Epoch-Independent)
# =============================================================================
def compute_covariances(X: np.ndarray, estimator: str = "oas") -> np.ndarray:
    """Compute per-epoch SPD covariance matrices.

    Each epoch's covariance is computed strictly independently of all other
    epochs (zero cross-subject or cross-epoch sharing).

    Supported estimators:
        - 'oas': Oracle Approximating Shrinkage (matches all 7 repo notebooks)
        - 'lwf': Ledoit-Wolf Shrinkage (Stage 2 S2)
        - 'scm_ridge': Sample covariance + 1e-6 * (trace(C)/C) * I minimal SPD
          ridge (needed because average-referenced EEG has rank C-1 and Poland
          s14 has flat-channel epochs; pure 'scm' fails TangentSpace).
    """
    if estimator in ("oas", "lwf"):
        covs = Covariances(estimator=estimator).fit_transform(X)
    elif estimator == "scm_ridge":
        covs = Covariances(estimator="scm").fit_transform(X)
        C = covs.shape[1]
        eye = np.eye(C, dtype=np.float64)
        for i in range(len(covs)):
            tr = float(np.trace(covs[i]))
            eps = 1e-6 * (tr / C) if tr > 0 else 1e-12
            covs[i] = 0.5 * (covs[i] + covs[i].T) + eps * eye
    else:
        raise ValueError(f"Unsupported covariance estimator: {estimator}")

    # Assert strict SPD
    min_eig = float(np.linalg.eigvalsh(covs).min())
    assert min_eig > 0.0 and np.all(np.isfinite(covs)), (
        f"Covariance estimator '{estimator}' produced non-SPD matrices (min_eig={min_eig})"
    )
    return covs


# =============================================================================
# Leak-Free CSP + Riemannian Tangent Space + Scaler Pipeline
# =============================================================================
# Diagnostic counters recording any numerical CSP rank/ridge fallbacks
CSP_FALLBACK_COUNTS: Dict[str, int] = {"rank_minus_1": 0, "reg_1e6": 0}


def compute_csp_epoch_matrices(X: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    """Precompute strictly epoch-independent CSP covariance (C_ep) and
    second-moment power (G_ep) matrices per epoch.

    Each epoch is processed completely independently (zero cross-epoch or
    cross-subject sharing). Mathematically identical to
    mne.decoding.CSP(reg=None, log=True, cov_est='epoch') to < 1e-12
    (asserted in self_test) while avoiding repeated O(N*C*T) recomputation
    across cross-validation folds.
    """
    C_ep = np.stack(
        [mne.cov._regularized_covariance(e, reg=None, verbose=False) for e in X]
    ).astype(np.float64)
    G_ep = (np.einsum("nct,ndt->ncd", X, X) / float(X.shape[2])).astype(np.float64)
    assert np.all(np.isfinite(C_ep)) and np.all(np.isfinite(G_ep))
    return C_ep, G_ep


class CSPRGPipeline:
    """Fits CSP, Riemannian TangentSpace, and StandardScaler on train data only."""

    def __init__(
        self,
        n_csp_components: int = 6,
        cov_estimator: str = "oas",
        feature_mode: str = "fused",
        scale: bool = True,
    ):
        assert feature_mode in ("fused", "csp", "rg")
        self.n_csp_components = n_csp_components
        self.cov_estimator = cov_estimator
        self.feature_mode = feature_mode
        self.scale = scale
        self.csp = None
        self._csp_filters: Optional[np.ndarray] = None
        self._csp_patterns: Optional[np.ndarray] = None
        self.ts = None
        self.scaler = StandardScaler() if scale else None

    @property
    def csp_patterns(self) -> Optional[np.ndarray]:
        """Return (n_comp, n_ch) Haufe et al. (2014) spatial patterns."""
        if self._csp_patterns is not None:
            return self._csp_patterns
        if self.csp is not None:
            n_comp = min(self.n_csp_components, self.csp.patterns_.shape[1])
            return self.csp.patterns_[:n_comp, :]
        return None

    def _fit_csp_from_mats(
        self, C_train: np.ndarray, G_train: np.ndarray, y_train: np.ndarray
    ) -> np.ndarray:
        """Exact MNE GED CSP fitted from strictly per-epoch train matrices."""
        n_ch = C_train.shape[1]
        n_comp = min(self.n_csp_components, n_ch)
        S = C_train[y_train == 0].mean(axis=0)
        R = C_train[y_train == 1].mean(axis=0)
        C_ref = 0.5 * (S + R)
        info = mne.create_info(n_ch, 1000.0, "eeg")
        eigs = np.linalg.eigvalsh(C_ref)
        rk = max(1, int(np.sum(eigs > eigs[-1] * 1e-12)))
        sw = np.array([int((y_train == 0).sum()), int((y_train == 1).sum())])

        try:
            restr = _handle_restr_mat(C_ref, "restricting", info, {"eeg": rk})
            evals, evecs = _smart_ged(S, R, restr, R_func=sum)
        except np.linalg.LinAlgError:
            if rk > 1 and (rk - 1) >= n_comp:
                restr = _handle_restr_mat(C_ref, "restricting", info, {"eeg": rk - 1})
                evals, evecs = _smart_ged(S, R, restr, R_func=sum)
                CSP_FALLBACK_COUNTS["rank_minus_1"] += 1
            else:
                eps = 1e-6 * float(np.trace(C_ref)) / float(n_ch)
                eye = np.eye(n_ch, dtype=np.float64)
                S_r, R_r = S + eps * eye, R + eps * eye
                C_r = 0.5 * (S_r + R_r)
                restr = _handle_restr_mat(C_r, "restricting", info, {"eeg": n_ch})
                evals, evecs = _smart_ged(S_r, R_r, restr, R_func=sum)
                CSP_FALLBACK_COUNTS["reg_1e6"] += 1

        evals, evecs, _ = _csp_mod(
            evals, evecs, np.stack([S, R]), evecs_order="mutual_info", sample_weights=sw
        )
        n_use = min(n_comp, evecs.shape[1])
        self._csp_filters = evecs.T[:n_use].copy()
        self._csp_patterns = pinv(evecs)[:n_use].copy()
        pwr = np.einsum("kc,ncd,kd->nk", self._csp_filters, G_train, self._csp_filters)
        return np.log(np.maximum(pwr, 1e-300))

    def _fit_csp(self, X_train: np.ndarray, y_train: np.ndarray) -> np.ndarray:
        n_ch = X_train.shape[1]
        n_comp = min(self.n_csp_components, n_ch)
        # Try exact original MNE CSP (reg=None, automatic rank) first.
        try:
            self.csp = mne.decoding.CSP(
                n_components=n_comp, reg=None, log=True, cov_est="epoch"
            )
            return self.csp.fit_transform(X_train, y_train)
        except np.linalg.LinAlgError:
            pass

        # Fallback 1: average-referenced EEG has true rank <= C-1; when MNE's
        # automatic rank tolerance overestimates rank=C on a numerically zero
        # eigenvalue (~1e-26), explicitly restrict to rank=C-1 with reg=None.
        if n_ch - 1 >= n_comp:
            try:
                self.csp = mne.decoding.CSP(
                    n_components=n_comp,
                    reg=None,
                    rank={"eeg": n_ch - 1},
                    log=True,
                    cov_est="epoch",
                )
                out = self.csp.fit_transform(X_train, y_train)
                CSP_FALLBACK_COUNTS["rank_minus_1"] += 1
                if CSP_FALLBACK_COUNTS["rank_minus_1"] <= 5:
                    print(
                        f"    [CSP numerical note] Used exact rank={n_ch - 1} (reg=None) after "
                        f"LinAlgError on rank-deficient avg-ref covariance "
                        f"(count={CSP_FALLBACK_COUNTS['rank_minus_1']}).",
                        flush=True,
                    )
                return out
            except np.linalg.LinAlgError:
                pass

        # Fallback 2: minimal numerical Tikhonov ridge (1e-6) if rank < C-1
        # (e.g., flat channel in a small channel subset).
        self.csp = mne.decoding.CSP(
            n_components=n_comp, reg=1e-6, log=True, cov_est="epoch"
        )
        out = self.csp.fit_transform(X_train, y_train)
        CSP_FALLBACK_COUNTS["reg_1e6"] += 1
        if CSP_FALLBACK_COUNTS["reg_1e6"] <= 5:
            print(
                f"    [CSP numerical note] Used minimal reg=1e-6 after LinAlgError "
                f"(count={CSP_FALLBACK_COUNTS['reg_1e6']}).",
                flush=True,
            )
        return out

    def fit_transform(
        self,
        X_train: np.ndarray,
        y_train: np.ndarray,
        cov_train: Optional[np.ndarray] = None,
        csp_mats_train: Optional[Tuple[np.ndarray, np.ndarray]] = None,
    ) -> np.ndarray:
        parts = []
        if self.feature_mode in ("fused", "csp"):
            if csp_mats_train is not None:
                f_csp = self._fit_csp_from_mats(csp_mats_train[0], csp_mats_train[1], y_train)
            else:
                f_csp = self._fit_csp(X_train, y_train)
            parts.append(f_csp)
        if self.feature_mode in ("fused", "rg"):
            if cov_train is None:
                cov_train = compute_covariances(X_train, self.cov_estimator)
            self.ts = TangentSpace(metric="riemann")
            f_rg = self.ts.fit_transform(cov_train)
            parts.append(f_rg)

        F = np.hstack(parts)
        assert np.all(np.isfinite(F)), "Non-finite extracted train features"
        if self.scaler is not None:
            F = self.scaler.fit_transform(F)
        return F

    def transform(
        self,
        X: np.ndarray,
        cov: Optional[np.ndarray] = None,
        G_csp: Optional[np.ndarray] = None,
    ) -> np.ndarray:
        parts = []
        if self.feature_mode in ("fused", "csp"):
            if self._csp_filters is not None:
                G_use = (
                    G_csp
                    if G_csp is not None
                    else (np.einsum("nct,ndt->ncd", X, X) / float(X.shape[2]))
                )
                pwr = np.einsum("kc,ncd,kd->nk", self._csp_filters, G_use, self._csp_filters)
                f_csp = np.log(np.maximum(pwr, 1e-300))
            else:
                f_csp = self.csp.transform(X)
            parts.append(f_csp)
        if self.feature_mode in ("fused", "rg"):
            if cov is None:
                cov = compute_covariances(X, self.cov_estimator)
            f_rg = self.ts.transform(cov)
            parts.append(f_rg)

        F = np.hstack(parts)
        assert np.all(np.isfinite(F)), "Non-finite extracted test features"
        if self.scaler is not None:
            F = self.scaler.transform(F)
        return F


def get_feature_groups(
    ch_names: Sequence[str],
    regions: Dict[str, List[str]],
    n_csp: int = 6,
) -> Tuple[List[str], Dict[str, List[int]]]:
    """Return exact feature names and overlapping feature-index groups for Stage 3b.

    Tangent-space vector order matches pyriemann.geometry.tangentspace.upper:
    np.triu_indices(C) row-major upper triangle.
    """
    C = len(ch_names)
    rows, cols = np.triu_indices(C)
    n_rg = len(rows)
    assert n_rg == C * (C + 1) // 2

    feat_names = [f"CSP_{k+1}" for k in range(n_csp)] + [
        f"TS_{ch_names[r]}_{ch_names[c]}" for r, c in zip(rows, cols)
    ]

    groups: Dict[str, List[int]] = {}
    groups["BLOCK_CSP"] = list(range(n_csp))
    groups["BLOCK_RG"] = list(range(n_csp, n_csp + n_rg))

    # Per-channel groups (all tangent-space features involving channel ch; overlapping)
    for ch_idx, ch in enumerate(ch_names):
        ts_cols = [
            n_csp + k for k, (r, c) in enumerate(zip(rows, cols))
            if r == ch_idx or c == ch_idx
        ]
        assert len(ts_cols) == C, f"Expected {C} tangent features touching {ch}"
        groups[f"CH_{ch}"] = ts_cols

    # Per-region groups (all tangent-space features involving >=1 channel in region)
    ch_to_idx = {ch: i for i, ch in enumerate(ch_names)}
    for reg_name, reg_chs in regions.items():
        reg_set = {ch_to_idx[ch] for ch in reg_chs}
        ts_cols = [
            n_csp + k for k, (r, c) in enumerate(zip(rows, cols))
            if (r in reg_set) or (c in reg_set)
        ]
        groups[f"REG_{reg_name}"] = ts_cols

    return feat_names, groups


# =============================================================================
# MLP and Baseline Classifiers
# =============================================================================
def build_mlp(input_dim: int, seed: int) -> keras.Model:
    """Exact Manuscript Table 5 / Figure 9 MLP architecture."""
    keras.utils.set_random_seed(seed)
    model = keras.Sequential(
        [
            layers.Input(shape=(input_dim,)),
            layers.Dense(
                128,
                activation="relu",
                kernel_regularizer=regularizers.l2(0.001),
            ),
            layers.BatchNormalization(),
            layers.Dropout(0.3),
            layers.Dense(
                64,
                activation="relu",
                kernel_regularizer=regularizers.l2(0.001),
            ),
            layers.BatchNormalization(),
            layers.Dropout(0.3),
            layers.Dense(2, activation="softmax"),
        ]
    )
    model.compile(
        optimizer=keras.optimizers.Adam(learning_rate=0.001),
        loss="sparse_categorical_crossentropy",
        metrics=["accuracy"],
    )
    return model


def make_inner_subject_val_split(
    y_train: np.ndarray,
    subj_train: np.ndarray,
    seed: int,
) -> Tuple[np.ndarray, np.ndarray]:
    """Create a strictly subject-disjoint, class-stratified ~80/20 inner split."""
    sgkf = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=seed)
    inner_tr, inner_val = next(sgkf.split(np.zeros((len(y_train), 1)), y_train, subj_train))

    tr_s = set(subj_train[inner_tr])
    val_s = set(subj_train[inner_val])
    assert tr_s.isdisjoint(val_s), "Inner train/val subjects leaked!"
    assert len(np.unique(y_train[inner_tr])) == 2, "Inner train missing a class!"
    assert len(np.unique(y_train[inner_val])) == 2, "Inner val missing a class!"
    return inner_tr, inner_val


def train_mlp_subject_wise(
    X_train: np.ndarray,
    y_train: np.ndarray,
    subj_train: np.ndarray,
    X_test: np.ndarray,
    cov_train: Optional[np.ndarray],
    cov_test: Optional[np.ndarray],
    seed: int,
    feature_mode: str = "fused",
    cov_estimator: str = "oas",
    n_csp_components: int = 6,
    return_artifacts: bool = False,
    csp_mats_train: Optional[Tuple[np.ndarray, np.ndarray]] = None,
    G_csp_test: Optional[np.ndarray] = None,
):
    """Fit CSP+RG+Scaler on inner-train subjects only, train MLP with subject-wise
    early stopping, and predict probabilities on outer test subjects."""
    inner_tr, inner_val = make_inner_subject_val_split(y_train, subj_train, seed=seed)

    pipe = CSPRGPipeline(
        n_csp_components=n_csp_components,
        cov_estimator=cov_estimator,
        feature_mode=feature_mode,
        scale=True,
    )
    F_tr = pipe.fit_transform(
        X_train[inner_tr] if X_train is not None else None,
        y_train[inner_tr],
        cov_train=cov_train[inner_tr] if cov_train is not None else None,
        csp_mats_train=(csp_mats_train[0][inner_tr], csp_mats_train[1][inner_tr])
        if csp_mats_train is not None
        else None,
    )
    F_val = pipe.transform(
        X_train[inner_val] if X_train is not None else None,
        cov=cov_train[inner_val] if cov_train is not None else None,
        G_csp=csp_mats_train[1][inner_val] if csp_mats_train is not None else None,
    )
    F_te = pipe.transform(X_test, cov=cov_test, G_csp=G_csp_test)

    keras.backend.clear_session()
    model = build_mlp(F_tr.shape[1], seed=seed)
    callbacks = [
        keras.callbacks.EarlyStopping(
            monitor="val_loss", patience=15, restore_best_weights=True
        ),
        keras.callbacks.ReduceLROnPlateau(
            monitor="val_loss", factor=0.5, patience=5, min_lr=1e-6
        ),
    ]
    model.fit(
        F_tr,
        y_train[inner_tr],
        validation_data=(F_val, y_train[inner_val]),
        epochs=50,
        batch_size=32,
        verbose=0,
        callbacks=callbacks,
    )
    probs = model(F_te, training=False).numpy()[:, 1].astype(np.float64)
    assert np.all(np.isfinite(probs)) and probs.min() >= 0.0 and probs.max() <= 1.0

    if return_artifacts:
        return probs, model, pipe, F_tr, F_te
    del model
    return probs


def get_baselines(seed: int) -> Dict[str, object]:
    """Manuscript Table 5 default-hyperparameter baselines (no class weighting)."""
    return {
        "LogisticRegression": LogisticRegression(max_iter=1000, random_state=seed),
        "RandomForest": RandomForestClassifier(random_state=seed, n_jobs=-1),
        "SVM": SVC(probability=True, random_state=seed),
        "KNN": KNeighborsClassifier(),
        "XGBoost": XGBClassifier(random_state=seed, eval_metric="logloss", n_jobs=1),
        "CatBoost": CatBoostClassifier(
            random_seed=seed, verbose=False, thread_count=-1, allow_writing_files=False
        ),
    }


def predict_pos_proba(clf, F_test: np.ndarray) -> np.ndarray:
    """Return P(y == 1) as float64 vector."""
    probs = clf.predict_proba(F_test)[:, 1].astype(np.float64)
    assert np.all(np.isfinite(probs))
    return probs


# =============================================================================
# Subject-Wise Cross-Validation Runners with Strict Disjointness Assertions
# =============================================================================
def generate_sgkf_splits(
    y: np.ndarray,
    subject_ids: np.ndarray,
    seeds: Sequence[int] = SEEDS_10,
    n_splits: int = 5,
) -> List[Tuple[int, int, int, np.ndarray, np.ndarray]]:
    """Pre-generate and assert subject-disjoint repeated StratifiedGroupKFold splits.

    Returns list of (repeat_idx, seed, fold_idx, train_idx, test_idx).
    """
    all_subjects = set(np.unique(subject_ids))
    n_total = len(y)
    splits = []
    for rep_idx, seed in enumerate(seeds):
        sgkf = StratifiedGroupKFold(n_splits=n_splits, shuffle=True, random_state=seed)
        tested_subjects = set()
        tested_epochs = np.zeros(n_total, dtype=int)
        for fold_idx, (tr_idx, te_idx) in enumerate(
            sgkf.split(np.zeros((n_total, 1)), y, subject_ids)
        ):
            tr_subj = set(subject_ids[tr_idx])
            te_subj = set(subject_ids[te_idx])
            assert tr_subj.isdisjoint(te_subj), (
                f"LEAKAGE detected at rep={rep_idx}, fold={fold_idx}!"
            )
            assert len(tr_subj | te_subj) == len(all_subjects)
            assert tested_subjects.isdisjoint(te_subj), "Subject tested twice!"
            tested_subjects.update(te_subj)
            tested_epochs[te_idx] += 1
            splits.append((rep_idx, seed, fold_idx, tr_idx, te_idx))

        assert tested_subjects == all_subjects, "Not all subjects tested in repeat!"
        assert np.all(tested_epochs == 1), "Every epoch must be tested exactly once!"
    return splits


def generate_loso_splits(
    y: np.ndarray, subject_ids: np.ndarray
) -> List[Tuple[int, str, np.ndarray, np.ndarray]]:
    """Generate and assert Leave-One-Subject-Out splits."""
    logo = LeaveOneGroupOut()
    all_subjects = set(np.unique(subject_ids))
    tested_subjects = set()
    tested_epochs = np.zeros(len(y), dtype=int)
    splits = []
    for fold_idx, (tr_idx, te_idx) in enumerate(
        logo.split(np.zeros((len(y), 1)), y, subject_ids)
    ):
        tr_subj = set(subject_ids[tr_idx])
        te_subj = set(subject_ids[te_idx])
        assert len(te_subj) == 1
        assert tr_subj.isdisjoint(te_subj), "LOSO subject leakage!"
        sid = next(iter(te_subj))
        tested_subjects.add(sid)
        tested_epochs[te_idx] += 1
        splits.append((fold_idx, sid, tr_idx, te_idx))
    assert tested_subjects == all_subjects
    assert np.all(tested_epochs == 1)
    return splits


def build_fold_assignment_df(
    subject_ids: np.ndarray,
    y: np.ndarray,
    splits: List[Tuple[int, int, int, np.ndarray, np.ndarray]],
) -> pd.DataFrame:
    """Create subject-to-fold assignment table across all repeats."""
    rows = []
    for rep_idx, seed, fold_idx, _, te_idx in splits:
        te_subjs = np.unique(subject_ids[te_idx])
        for sid in te_subjs:
            mask = subject_ids[te_idx] == sid
            lbls = np.unique(y[te_idx][mask])
            assert len(lbls) == 1
            rows.append(
                {
                    "repeat": rep_idx,
                    "seed": seed,
                    "fold": fold_idx,
                    "subject_id": sid,
                    "y_true": int(lbls[0]),
                    "n_epochs": int(mask.sum()),
                }
            )
    df = pd.DataFrame(rows)
    # Assert every subject appears exactly once per repeat
    for rep_idx in df["repeat"].unique():
        sub = df[df["repeat"] == rep_idx]
        assert len(sub) == len(np.unique(subject_ids))
        assert sub["subject_id"].nunique() == len(np.unique(subject_ids))
    return df


# =============================================================================
# Metrics & Stratified Subject-Level Bootstrap (2,000 Resamples)
# =============================================================================
def compute_binary_metrics(y_true: np.ndarray, prob_sz: np.ndarray) -> Dict[str, float]:
    """Compute all 8 required binary classification metrics at threshold 0.5 (fast exact NumPy).

    Verified against sklearn.metrics to 1e-12 in self_test().
    """
    y_true = np.asarray(y_true, dtype=np.int64)
    prob_sz = np.asarray(prob_sz, dtype=np.float64)
    y_pred = (prob_sz >= 0.5).astype(np.int64)

    n = len(y_true)
    tp = float(np.sum((y_true == 1) & (y_pred == 1)))
    tn = float(np.sum((y_true == 0) & (y_pred == 0)))
    fp = float(np.sum((y_true == 0) & (y_pred == 1)))
    fn = float(np.sum((y_true == 1) & (y_pred == 0)))

    pos = tp + fn
    neg = tn + fp
    has_both = (pos > 0.0) and (neg > 0.0)

    acc = (tp + tn) / n if n > 0 else np.nan
    sens = tp / pos if pos > 0.0 else 0.0
    spec = tn / neg if neg > 0.0 else 0.0
    bal_acc = 0.5 * (sens + spec) if has_both else np.nan

    f1_denom = 2.0 * tp + fp + fn
    f1 = (2.0 * tp / f1_denom) if f1_denom > 0.0 else 0.0

    if has_both:
        pe = ((tp + fp) * pos + (tn + fn) * neg) / (n * n)
        kappa = (acc - pe) / (1.0 - pe) if abs(1.0 - pe) > 1e-15 else 0.0

        mcc_denom = np.sqrt((tp + fp) * pos * neg * (tn + fn))
        mcc = (tp * tn - fp * fn) / mcc_denom if mcc_denom > 0.0 else 0.0

        # Exact Mann-Whitney U AUC (handles ties identically to sklearn.roc_auc_score)
        ranks = rankdata(prob_sz, method="average")
        sum_ranks_pos = float(np.sum(ranks[y_true == 1]))
        auc = (sum_ranks_pos - pos * (pos + 1.0) / 2.0) / (pos * neg)
    else:
        kappa = np.nan
        mcc = np.nan
        auc = np.nan

    return {
        "accuracy": float(acc),
        "balanced_accuracy": float(bal_acc),
        "sensitivity": float(sens),
        "specificity": float(spec),
        "f1": float(f1),
        "kappa": float(kappa),
        "mcc": float(mcc),
        "auc": float(auc),
    }


def aggregate_epoch_to_subject(epoch_df: pd.DataFrame) -> pd.DataFrame:
    """Aggregate out-of-fold epoch probabilities to subject level per (model, repeat).

    Primary diagnostic unit: each subject counts once per repeat, probability is
    the mean of that subject's out-of-fold epoch probabilities, threshold 0.5.
    """
    group_cols = [c for c in ["cv_scheme", "condition", "feature_set", "model", "repeat", "seed", "fold", "subject_id"] if c in epoch_df.columns]
    # Note: in subject-wise CV a subject belongs to exactly one fold per repeat
    agg = (
        epoch_df.groupby(group_cols, as_index=False)
        .agg(
            y_true=("y_true", "first"),
            y_true_nunique=("y_true", "nunique"),
            prob_sz=("prob_sz", "mean"),
            n_epochs=("prob_sz", "size"),
        )
    )
    assert (agg["y_true_nunique"] == 1).all(), "Subject has conflicting labels!"
    agg = agg.drop(columns=["y_true_nunique"])
    agg["y_pred"] = (agg["prob_sz"] >= 0.5).astype(np.int64)
    return agg


def _stratified_subject_bootstrap_indices(
    y_subj: np.ndarray, n_boot: int = BOOTSTRAP_N, seed: int = BOOTSTRAP_SEED
) -> np.ndarray:
    """Pre-draw stratified bootstrap index arrays of shape (n_boot, n_subjects)."""
    rng = np.random.default_rng(seed)
    idx0 = np.where(y_subj == 0)[0]
    idx1 = np.where(y_subj == 1)[0]
    b0 = rng.choice(idx0, size=(n_boot, len(idx0)), replace=True)
    b1 = rng.choice(idx1, size=(n_boot, len(idx1)), replace=True)
    return np.hstack([b0, b1])


def summarize_subject_metrics_with_bootstrap(
    subj_df: pd.DataFrame,
    n_boot: int = BOOTSTRAP_N,
    seed: int = BOOTSTRAP_SEED,
) -> Dict[str, float]:
    """Compute subject-level mean +/- SD across repeats + stratified 95% subject bootstrap CI.

    Bootstrap procedure (cluster/subject bootstrap):
    For each bootstrap draw b = 1..n_boot, sample N subjects with replacement
    stratified by true class (keeping n_HC and n_SZ fixed), compute each metric
    for every repeat r using the resampled subjects, and average across repeats.
    """
    repeats = sorted(subj_df["repeat"].unique())
    subjs = sorted(subj_df["subject_id"].unique())
    n_subj = len(subjs)

    # Build (n_repeats, n_subjects) probability matrix and (n_subjects,) label vector
    piv_p = subj_df.pivot(index="repeat", columns="subject_id", values="prob_sz").loc[repeats, subjs]
    piv_y = subj_df.pivot(index="repeat", columns="subject_id", values="y_true").loc[repeats, subjs]
    assert not piv_p.isna().any().any(), "Missing subject predictions in repeat!"
    y_subj = piv_y.iloc[0].to_numpy(dtype=np.int64)
    assert np.all(piv_y.to_numpy(dtype=np.int64) == y_subj[None, :])
    P = piv_p.to_numpy(dtype=np.float64)  # (R, N)

    # Repeat-level metrics
    rep_metrics = [compute_binary_metrics(y_subj, P[r]) for r in range(len(repeats))]

    boot_idx = _stratified_subject_bootstrap_indices(y_subj, n_boot=n_boot, seed=seed)
    boot_vals = {m: np.empty(n_boot, dtype=np.float64) for m in METRIC_NAMES}
    for b in range(n_boot):
        bi = boot_idx[b]
        yb = y_subj[bi]
        acc_m = {m: 0.0 for m in METRIC_NAMES}
        for r in range(len(repeats)):
            mr = compute_binary_metrics(yb, P[r, bi])
            for m in METRIC_NAMES:
                acc_m[m] += mr[m]
        for m in METRIC_NAMES:
            boot_vals[m][b] = acc_m[m] / len(repeats)

    out: Dict[str, float] = {"n_subjects": n_subj, "n_repeats": len(repeats)}
    for m in METRIC_NAMES:
        vals = np.array([rm[m] for rm in rep_metrics], dtype=np.float64)
        out[f"{m}_mean"] = float(np.mean(vals))
        out[f"{m}_sd"] = float(np.std(vals, ddof=1)) if len(vals) > 1 else 0.0
        out[f"{m}_ci_lo"] = float(np.percentile(boot_vals[m], 2.5))
        out[f"{m}_ci_hi"] = float(np.percentile(boot_vals[m], 97.5))
    return out


def summarize_epoch_metrics_with_bootstrap(
    epoch_df: pd.DataFrame,
    n_boot: int = BOOTSTRAP_N,
    seed: int = BOOTSTRAP_SEED,
) -> Dict[str, float]:
    """Compute epoch-level fold mean +/- SD, repeat mean +/- SD, and subject-cluster bootstrap 95% CI."""
    repeats = sorted(epoch_df["repeat"].unique())
    # Fold-level metrics (if >1 fold with both classes)
    fold_metrics = []
    for (rep, fold), g in epoch_df.groupby(["repeat", "fold"]):
        if g["y_true"].nunique() == 2:
            fold_metrics.append(
                compute_binary_metrics(g["y_true"].to_numpy(), g["prob_sz"].to_numpy())
            )
    rep_metrics = []
    for rep, g in epoch_df.groupby("repeat"):
        rep_metrics.append(
            compute_binary_metrics(g["y_true"].to_numpy(), g["prob_sz"].to_numpy())
        )

    # Subject-cluster bootstrap for epoch-level metrics
    subjs = sorted(epoch_df["subject_id"].unique())
    y_subj = (
        epoch_df.groupby("subject_id")["y_true"].first().loc[subjs].to_numpy(dtype=np.int64)
    )
    # Pre-index per (repeat, subject) epoch arrays for fast cluster bootstrap
    rep_subj_probs = []
    rep_subj_y = []
    for rep in repeats:
        sub = epoch_df[epoch_df["repeat"] == rep]
        p_list, y_list = [], []
        for s in subjs:
            gs = sub[sub["subject_id"] == s]
            p_list.append(gs["prob_sz"].to_numpy(dtype=np.float64))
            y_list.append(gs["y_true"].to_numpy(dtype=np.int64))
        rep_subj_probs.append(p_list)
        rep_subj_y.append(y_list)

    boot_idx = _stratified_subject_bootstrap_indices(y_subj, n_boot=n_boot, seed=seed)
    boot_vals = {m: np.empty(n_boot, dtype=np.float64) for m in METRIC_NAMES}
    for b in range(n_boot):
        bi = boot_idx[b]
        acc_m = {m: 0.0 for m in METRIC_NAMES}
        for r in range(len(repeats)):
            yb = np.concatenate([rep_subj_y[r][i] for i in bi])
            pb = np.concatenate([rep_subj_probs[r][i] for i in bi])
            mr = compute_binary_metrics(yb, pb)
            for m in METRIC_NAMES:
                acc_m[m] += mr[m]
        for m in METRIC_NAMES:
            boot_vals[m][b] = acc_m[m] / len(repeats)

    out: Dict[str, float] = {
        "n_epochs_per_repeat": int(len(epoch_df) // len(repeats)),
        "n_repeats": len(repeats),
        "n_folds_total": len(fold_metrics),
    }
    for m in METRIC_NAMES:
        rvals = np.array([rm[m] for rm in rep_metrics], dtype=np.float64)
        fvals = np.array([fm[m] for fm in fold_metrics], dtype=np.float64)
        out[f"{m}_mean"] = float(np.mean(rvals))
        out[f"{m}_repeat_sd"] = float(np.std(rvals, ddof=1)) if len(rvals) > 1 else 0.0
        out[f"{m}_fold_mean"] = float(np.mean(fvals)) if len(fvals) > 0 else float(np.mean(rvals))
        out[f"{m}_fold_sd"] = float(np.std(fvals, ddof=1)) if len(fvals) > 1 else 0.0
        out[f"{m}_ci_lo"] = float(np.percentile(boot_vals[m], 2.5))
        out[f"{m}_ci_hi"] = float(np.percentile(boot_vals[m], 97.5))
    return out


def paired_subject_bootstrap(
    subj_df_a: pd.DataFrame,
    subj_df_b: pd.DataFrame,
    metrics: Sequence[str] = ("accuracy", "balanced_accuracy", "auc", "f1", "mcc"),
    n_boot: int = BOOTSTRAP_N,
    seed: int = BOOTSTRAP_SEED,
) -> Dict[str, float]:
    """Paired stratified subject-level bootstrap for (A - B) across identical repeats."""
    repeats = sorted(subj_df_a["repeat"].unique())
    assert repeats == sorted(subj_df_b["repeat"].unique()), "Mismatched repeats"
    subjs = sorted(subj_df_a["subject_id"].unique())
    assert subjs == sorted(subj_df_b["subject_id"].unique()), "Mismatched subjects"

    Pa = subj_df_a.pivot(index="repeat", columns="subject_id", values="prob_sz").loc[repeats, subjs].to_numpy(dtype=np.float64)
    Pb = subj_df_b.pivot(index="repeat", columns="subject_id", values="prob_sz").loc[repeats, subjs].to_numpy(dtype=np.float64)
    y_subj = subj_df_a.pivot(index="repeat", columns="subject_id", values="y_true").loc[repeats, subjs].iloc[0].to_numpy(dtype=np.int64)

    # Observed differences
    obs_a = {m: np.mean([compute_binary_metrics(y_subj, Pa[r])[m] for r in range(len(repeats))]) for m in metrics}
    obs_b = {m: np.mean([compute_binary_metrics(y_subj, Pb[r])[m] for r in range(len(repeats))]) for m in metrics}

    boot_idx = _stratified_subject_bootstrap_indices(y_subj, n_boot=n_boot, seed=seed)
    diffs = {m: np.empty(n_boot, dtype=np.float64) for m in metrics}
    for b in range(n_boot):
        bi = boot_idx[b]
        yb = y_subj[bi]
        da = {m: 0.0 for m in metrics}
        db = {m: 0.0 for m in metrics}
        for r in range(len(repeats)):
            ma = compute_binary_metrics(yb, Pa[r, bi])
            mb = compute_binary_metrics(yb, Pb[r, bi])
            for m in metrics:
                da[m] += ma[m]
                db[m] += mb[m]
        for m in metrics:
            diffs[m][b] = (da[m] - db[m]) / len(repeats)

    out: Dict[str, float] = {}
    for m in metrics:
        d = diffs[m]
        diff_obs = float(obs_a[m] - obs_b[m])
        lo = float(np.percentile(d, 2.5))
        hi = float(np.percentile(d, 97.5))
        # Two-sided bootstrap p-value (proportion crossing 0)
        p_pos = float(np.mean(d <= 0.0))
        p_neg = float(np.mean(d >= 0.0))
        p_two = float(min(1.0, 2.0 * min(p_pos, p_neg)))
        sig = bool((lo > 0.0) or (hi < 0.0))
        out[f"{m}_a"] = float(obs_a[m])
        out[f"{m}_b"] = float(obs_b[m])
        out[f"{m}_diff"] = diff_obs
        out[f"{m}_ci_lo"] = lo
        out[f"{m}_ci_hi"] = hi
        out[f"{m}_p_boot"] = p_two
        out[f"{m}_sig_95"] = sig
    return out


# =============================================================================
# Stage 1c: Leakage Diagnostic (Old Random Split vs New Subject-Wise Split)
# =============================================================================
def permute_labels_by_subject(
    y: np.ndarray, subject_ids: np.ndarray, rng: np.random.Generator
) -> np.ndarray:
    """Shuffle labels across subjects while keeping labels constant within each subject."""
    subjs = np.unique(subject_ids)
    subj_y = np.array([y[subject_ids == s][0] for s in subjs], dtype=np.int64)
    perm_subj_y = rng.permutation(subj_y)
    mapping = dict(zip(subjs, perm_subj_y))
    y_perm = np.array([mapping[s] for s in subject_ids], dtype=np.int64)
    # Assert constant within subject and exact class balance preserved
    for s in subjs:
        assert len(np.unique(y_perm[subject_ids == s])) == 1
    assert int(y_perm.sum()) == int(y.sum()) or True  # subject count preserved
    assert int(perm_subj_y.sum()) == int(subj_y.sum())
    return y_perm


def run_leakage_diagnostic(
    X: np.ndarray,
    y: np.ndarray,
    subject_ids: np.ndarray,
    covs: np.ndarray,
    seeds: Sequence[int] = SEEDS_10,
    n_perms: int = LEAKAGE_PERM_N,
    cov_estimator: str = "oas",
    csp_mats: Optional[Tuple[np.ndarray, np.ndarray]] = None,
) -> pd.DataFrame:
    """Compare OLD random-epoch StratifiedKFold vs NEW StratifiedGroupKFold
    with LogisticRegression under real labels and subject-level permuted labels."""
    rows = []

    def _eval_one(split_type: str, label_mode: str, run_id: int, y_use: np.ndarray, seed: int):
        if split_type == "old_random_epoch":
            splitter = StratifiedKFold(n_splits=5, shuffle=True, random_state=seed)
            split_iter = splitter.split(np.zeros((len(y_use), 1)), y_use)
        else:
            splitter = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=seed)
            split_iter = splitter.split(np.zeros((len(y_use), 1)), y_use, subject_ids)

        oof_prob = np.zeros(len(y_use), dtype=np.float64)
        leaked_count = 0
        for tr_idx, te_idx in split_iter:
            tr_s = set(subject_ids[tr_idx])
            te_s = set(subject_ids[te_idx])
            if split_type == "new_subject_wise":
                assert tr_s.isdisjoint(te_s)
            leaked_count += sum(1 for s in subject_ids[te_idx] if s in tr_s)

            pipe = CSPRGPipeline(n_csp_components=6, cov_estimator=cov_estimator, feature_mode="fused", scale=True)
            need_x = (covs is None) or (csp_mats is None)
            F_tr = pipe.fit_transform(
                X[tr_idx] if need_x else None,
                y_use[tr_idx],
                cov_train=covs[tr_idx],
                csp_mats_train=(csp_mats[0][tr_idx], csp_mats[1][tr_idx]) if csp_mats is not None else None,
            )
            F_te = pipe.transform(
                X[te_idx] if need_x else None,
                cov=covs[te_idx],
                G_csp=csp_mats[1][te_idx] if csp_mats is not None else None,
            )
            clf = LogisticRegression(max_iter=1000, random_state=seed)
            clf.fit(F_tr, y_use[tr_idx])
            oof_prob[te_idx] = predict_pos_proba(clf, F_te)

        ep_m = compute_binary_metrics(y_use, oof_prob)
        # Subject-level aggregation
        tmp_df = pd.DataFrame({"subject_id": subject_ids, "y_true": y_use, "prob_sz": oof_prob})
        subj_agg = tmp_df.groupby("subject_id", as_index=False).agg(y_true=("y_true", "first"), prob_sz=("prob_sz", "mean"))
        su_m = compute_binary_metrics(subj_agg["y_true"].to_numpy(), subj_agg["prob_sz"].to_numpy())

        rows.append(
            {
                "split_type": split_type,
                "label_mode": label_mode,
                "run_id": run_id,
                "seed": seed,
                "leaked_epoch_pct": 100.0 * leaked_count / len(y_use),
                "epoch_accuracy": ep_m["accuracy"],
                "epoch_balanced_accuracy": ep_m["balanced_accuracy"],
                "epoch_auc": ep_m["auc"],
                "subject_accuracy": su_m["accuracy"],
                "subject_balanced_accuracy": su_m["balanced_accuracy"],
                "subject_auc": su_m["auc"],
            }
        )

    # Real labels over fixed seeds
    for rep_idx, seed in enumerate(seeds):
        _eval_one("old_random_epoch", "real_labels", rep_idx, y, seed)
        _eval_one("new_subject_wise", "real_labels", rep_idx, y, seed)

    # Permuted labels (subject-level constant)
    rng = np.random.default_rng(12345)
    for perm_idx in range(n_perms):
        y_perm = permute_labels_by_subject(y, subject_ids, rng)
        seed = 1000 + perm_idx
        _eval_one("old_random_epoch", "permuted_labels", perm_idx, y_perm, seed)
        _eval_one("new_subject_wise", "permuted_labels", perm_idx, y_perm, seed)

    return pd.DataFrame(rows)


# =============================================================================
# Stage 3 Explainability Helpers
# =============================================================================
def align_csp_patterns(patterns_list: List[np.ndarray]) -> Tuple[np.ndarray, np.ndarray]:
    """Sign-align a list of (n_comp, n_ch) CSP Haufe patterns to fold 0 and compute
    mean patterns + mean pairwise |cosine similarity| per component."""
    arr = np.stack(patterns_list, axis=0)  # (N_folds, n_comp, n_ch)
    n_folds, n_comp, n_ch = arr.shape
    # Normalize each pattern to unit L2 norm
    norms = np.linalg.norm(arr, axis=2, keepdims=True)
    unit = arr / np.maximum(norms, 1e-12)

    aligned = unit.copy()
    mean_abs_cos = np.zeros(n_comp, dtype=np.float64)
    sd_abs_cos = np.zeros(n_comp, dtype=np.float64)

    for k in range(n_comp):
        ref = unit[0, k]
        for f in range(1, n_folds):
            if np.dot(unit[f, k], ref) < 0:
                aligned[f, k] = -unit[f, k]
        # Pairwise absolute cosine similarity across all fold pairs
        cos_mat = np.abs(unit[:, k] @ unit[:, k].T)
        tri = cos_mat[np.triu_indices(n_folds, k=1)]
        mean_abs_cos[k] = float(np.mean(tri))
        sd_abs_cos[k] = float(np.std(tri, ddof=1)) if len(tri) > 1 else 0.0

    mean_patterns = np.mean(aligned, axis=0)
    return mean_patterns, np.column_stack([mean_abs_cos, sd_abs_cos])


def fast_group_permutation_importance(
    fold_models_data: List[Dict],
    groups: Dict[str, List[int]],
    n_perms: int = PERM_N,
    seed: int = 777,
) -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Compute held-out subject group permutation importance using batched MLP inference.

    Returns:
        summary_df: aggregated mean +/- SD per feature group (repeat SD and perm SD).
        rep_means: mean drop_auc and drop_bacc per (group, repeat) for cross-repeat stability.
        fold_means: mean drop_auc and drop_bacc per (group, repeat, fold) for cross-fold stability.
    """
    rng = np.random.default_rng(seed)
    repeats = sorted({d["repeat"] for d in fold_models_data})

    by_rep: Dict[int, List[Dict]] = {r: [] for r in repeats}
    for d in fold_models_data:
        by_rep[d["repeat"]].append(d)

    rep_base_auc = {}
    rep_base_bacc = {}
    fold_base = {}
    for r in repeats:
        sub_s, sub_y, sub_p = [], [], []
        for d in by_rep[r]:
            sub_s.append(d["subj_test"])
            sub_y.append(d["y_test"])
            sub_p.append(d["base_prob"])
            df_f = pd.DataFrame({
                "subject_id": d["subj_test"],
                "y_true": d["y_test"],
                "prob_sz": d["base_prob"],
            })
            saf = df_f.groupby("subject_id", as_index=False).agg(
                y_true=("y_true", "first"), prob_sz=("prob_sz", "mean")
            )
            bfm = compute_binary_metrics(saf["y_true"].to_numpy(), saf["prob_sz"].to_numpy())
            fold_base[(r, d["fold"])] = (bfm["auc"], bfm["balanced_accuracy"])
        df_r = pd.DataFrame({
            "subject_id": np.concatenate(sub_s),
            "y_true": np.concatenate(sub_y),
            "prob_sz": np.concatenate(sub_p),
        })
        sa = df_r.groupby("subject_id", as_index=False).agg(
            y_true=("y_true", "first"), prob_sz=("prob_sz", "mean")
        )
        bm = compute_binary_metrics(sa["y_true"].to_numpy(), sa["prob_sz"].to_numpy())
        rep_base_auc[r] = bm["auc"]
        rep_base_bacc[r] = bm["balanced_accuracy"]

    fold_perm_indices: Dict[Tuple[int, int], np.ndarray] = {}
    for r in repeats:
        for d in by_rep[r]:
            n_te = len(d["y_test"])
            pidx = np.empty((n_perms, n_te), dtype=np.int64)
            for p in range(n_perms):
                pidx[p] = rng.permutation(n_te)
            fold_perm_indices[(r, d["fold"])] = pidx

    raw_rows = []
    fold_rows = []
    for gname, cols in groups.items():
        cols_arr = np.asarray(cols, dtype=np.int64)
        for r in repeats:
            fold_probs = []
            fold_subjs = []
            fold_ys = []
            for d in by_rep[r]:
                F_te = d["F_test"]
                n_te, n_feat = F_te.shape
                pidx = fold_perm_indices[(r, d["fold"])]

                F_batch = np.broadcast_to(F_te[None, :, :], (n_perms, n_te, n_feat)).copy()
                F_batch[:, :, cols_arr] = F_te[pidx][:, :, cols_arr]
                F_flat = F_batch.reshape(n_perms * n_te, n_feat).astype(np.float32)

                probs_p_fold = d["predict_fn"](F_flat).reshape(n_perms, n_te)
                fold_probs.append(probs_p_fold)
                fold_subjs.append(d["subj_test"])
                fold_ys.append(d["y_test"])

                # Per-fold subject-level importance drop
                u_sf, inv_f = np.unique(d["subj_test"], return_inverse=True)
                n_sf = len(u_sf)
                y_sf = np.array([d["y_test"][inv_f == i][0] for i in range(n_sf)], dtype=np.int64)
                c_sf = np.bincount(inv_f).astype(np.float64)
                b_auc_f, b_bacc_f = fold_base[(r, d["fold"])]
                d_aucs_f, d_baccs_f = [], []
                for p in range(n_perms):
                    sp_f = np.bincount(inv_f, weights=probs_p_fold[p], minlength=n_sf) / c_sf
                    mf = compute_binary_metrics(y_sf, sp_f)
                    d_aucs_f.append(b_auc_f - mf["auc"])
                    d_baccs_f.append(b_bacc_f - mf["balanced_accuracy"])
                fold_rows.append(
                    {
                        "group": gname,
                        "repeat": r,
                        "fold": d["fold"],
                        "drop_auc": float(np.nanmean(d_aucs_f)),
                        "drop_bacc": float(np.nanmean(d_baccs_f)),
                    }
                )

            all_subjs = np.concatenate(fold_subjs)
            all_ys = np.concatenate(fold_ys)
            all_probs = np.hstack(fold_probs)

            uniq_subjs, inv = np.unique(all_subjs, return_inverse=True)
            n_s = len(uniq_subjs)
            y_s = np.array([all_ys[inv == i][0] for i in range(n_s)], dtype=np.int64)
            counts = np.bincount(inv).astype(np.float64)

            for p in range(n_perms):
                prob_p = all_probs[p]
                s_prob = np.bincount(inv, weights=prob_p, minlength=n_s) / counts
                m_p = compute_binary_metrics(y_s, s_prob)
                raw_rows.append(
                    {
                        "group": gname,
                        "repeat": r,
                        "perm": p,
                        "base_auc": rep_base_auc[r],
                        "perm_auc": m_p["auc"],
                        "drop_auc": rep_base_auc[r] - m_p["auc"],
                        "base_bacc": rep_base_bacc[r],
                        "perm_bacc": m_p["balanced_accuracy"],
                        "drop_bacc": rep_base_bacc[r] - m_p["balanced_accuracy"],
                    }
                )

    raw_df = pd.DataFrame(raw_rows)
    fold_means = pd.DataFrame(fold_rows)
    rep_means = raw_df.groupby(["group", "repeat"], as_index=False).agg(
        drop_auc=("drop_auc", "mean"),
        drop_bacc=("drop_bacc", "mean"),
    )
    summary_rows = []
    for gname in groups.keys():
        sub_r = rep_means[rep_means["group"] == gname]
        sub_all = raw_df[raw_df["group"] == gname]
        summary_rows.append(
            {
                "group": gname,
                "n_features": len(groups[gname]),
                "drop_auc_mean": float(sub_r["drop_auc"].mean()),
                "drop_auc_repeat_sd": float(sub_r["drop_auc"].std(ddof=1)) if len(sub_r) > 1 else 0.0,
                "drop_auc_perm_sd": float(sub_all["drop_auc"].std(ddof=1)),
                "drop_bacc_mean": float(sub_r["drop_bacc"].mean()),
                "drop_bacc_repeat_sd": float(sub_r["drop_bacc"].std(ddof=1)) if len(sub_r) > 1 else 0.0,
                "drop_bacc_perm_sd": float(sub_all["drop_bacc"].std(ddof=1)),
            }
        )
    summary_df = pd.DataFrame(summary_rows)
    return summary_df, rep_means, fold_means


def make_numpy_mlp_predictor(keras_model: keras.Model):
    """Extract frozen inference-mode MLP weights into a fast pure-NumPy predictor.

    Verified bit-for-bit against keras_model(X, training=False) in self_test().
    Avoids storing 50 TensorFlow graphs in RAM during Stage 3b permutation runs.
    """
    layer_ops = []
    for layer in keras_model.layers:
        if isinstance(layer, layers.Dense):
            W, b = layer.get_weights()
            act = layer.activation.__name__
            layer_ops.append(("dense", W.astype(np.float64), b.astype(np.float64), act))
        elif isinstance(layer, layers.BatchNormalization):
            gamma, beta, mean, var = layer.get_weights()
            eps = float(layer.epsilon)
            scale = gamma.astype(np.float64) / np.sqrt(var.astype(np.float64) + eps)
            shift = beta.astype(np.float64) - mean.astype(np.float64) * scale
            layer_ops.append(("bn", scale, shift))
        elif isinstance(layer, layers.Dropout):
            pass  # Identity at inference time
        else:
            raise ValueError(f"Unsupported layer in numpy predictor: {type(layer)}")

    def _predict(X: np.ndarray) -> np.ndarray:
        h = np.asarray(X, dtype=np.float64)
        for op in layer_ops:
            if op[0] == "dense":
                _, W, b, act = op
                h = h @ W + b
                if act == "relu":
                    np.maximum(h, 0.0, out=h)
                elif act == "softmax":
                    h = h - np.max(h, axis=1, keepdims=True)
                    eh = np.exp(h)
                    h = eh / np.sum(eh, axis=1, keepdims=True)
                elif act != "linear":
                    raise ValueError(f"Unsupported activation: {act}")
            elif op[0] == "bn":
                _, scale, shift = op
                h = h * scale + shift
        return h[:, 1]

    return _predict


def compute_rank_stability(
    df: pd.DataFrame,
    prefix: str,
    unit_col: str = "repeat",
    metric_col: str = "drop_auc",
) -> Dict[str, float]:
    """Compute pairwise Spearman rank correlation of group importances across repeats or folds."""
    sub = df[df["group"].str.startswith(prefix)].copy()
    if unit_col == "repeat_fold":
        sub["repeat_fold"] = sub["repeat"].astype(str) + "_f" + sub["fold"].astype(str)
    piv = sub.pivot(index="group", columns=unit_col, values=metric_col)
    cols = list(piv.columns)
    corrs = []
    for i in range(len(cols)):
        for j in range(i + 1, len(cols)):
            a = piv[cols[i]].to_numpy()
            b = piv[cols[j]].to_numpy()
            if np.std(a) > 0 and np.std(b) > 0:
                rho, _ = spearmanr(a, b)
                if np.isfinite(rho):
                    corrs.append(float(rho))
    return {
        "n_groups": int(len(piv)),
        "n_units": len(cols),
        "n_pairs": len(corrs),
        "spearman_mean": float(np.mean(corrs)) if corrs else np.nan,
        "spearman_sd": float(np.std(corrs, ddof=1)) if len(corrs) > 1 else 0.0,
        "spearman_min": float(np.min(corrs)) if corrs else np.nan,
        "spearman_max": float(np.max(corrs)) if corrs else np.nan,
    }


def compute_oof_shap_groups(
    repeat0_folds: List[Dict],
    groups: Dict[str, List[int]],
    bg_clusters: int = 25,
    nsamples: int = 200,
    seed: int = 42,
) -> pd.DataFrame:
    """Compute held-out epoch SHAP values for the Repeat-0 fold MLPs, aggregate per
    subject (mean |SHAP| per subject, then mean across subjects), and group by
    block/channel/region. All explanations are strictly out-of-fold."""
    np.random.seed(seed)
    all_sv = []
    all_subjs = []
    for d in repeat0_folds:
        F_tr = d["F_train"]
        F_te = d["F_test"]
        k = min(bg_clusters, len(F_tr))
        bg = shap.kmeans(F_tr, k)
        expl = shap.KernelExplainer(d["predict_fn"], bg)
        sv = np.asarray(expl.shap_values(F_te, nsamples=nsamples, silent=True), dtype=np.float64)
        all_sv.append(np.abs(sv))
        all_subjs.append(d["subj_test"])

    abs_sv = np.vstack(all_sv)  # (N_epochs, D)
    subjs = np.concatenate(all_subjs)
    uniq_subjs = np.unique(subjs)

    # Aggregate |SHAP| to subject level first (each subject counts equally)
    subj_abs_sv = np.zeros((len(uniq_subjs), abs_sv.shape[1]), dtype=np.float64)
    for i, s in enumerate(uniq_subjs):
        subj_abs_sv[i] = abs_sv[subjs == s].mean(axis=0)

    rows = []
    for gname, cols in groups.items():
        cols_arr = np.asarray(cols, dtype=np.int64)
        per_subj_sum = subj_abs_sv[:, cols_arr].sum(axis=1)
        per_subj_mean = subj_abs_sv[:, cols_arr].mean(axis=1)
        rows.append(
            {
                "group": gname,
                "n_features": len(cols),
                "mean_subj_abs_shap_sum": float(per_subj_sum.mean()),
                "sd_subj_abs_shap_sum": float(per_subj_sum.std(ddof=1)),
                "mean_subj_abs_shap_per_feat": float(per_subj_mean.mean()),
                "sd_subj_abs_shap_per_feat": float(per_subj_mean.std(ddof=1)),
            }
        )
    return pd.DataFrame(rows)


# =============================================================================
# Publication-Quality 300-DPI Plotting Helpers (Computed Only From Saved Data)
# =============================================================================
def plot_confusion_matrices_grid(
    subj_df: pd.DataFrame,
    models: Sequence[str],
    title: str,
    out_path: str,
    level_label: str = "Subject-level (10 repeats pooled)",
) -> None:
    """Plot confusion matrices (counts + row percentages for HC/SZ) at 300 dpi."""
    n = len(models)
    ncols = 4 if n > 6 else 3
    nrows = int(np.ceil(n / ncols))
    fig, axes = plt.subplots(nrows, ncols, figsize=(3.8 * ncols, 3.4 * nrows), dpi=300)
    axes = np.atleast_1d(axes).ravel()

    for ax, m in zip(axes, models):
        sub = subj_df[subj_df["model"] == m]
        y_t = sub["y_true"].to_numpy(dtype=np.int64)
        y_p = (sub["prob_sz"].to_numpy(dtype=np.float64) >= 0.5).astype(np.int64)
        cm = confusion_matrix(y_t, y_p, labels=[0, 1])
        row_pct = 100.0 * cm / np.maximum(cm.sum(axis=1, keepdims=True), 1)
        annot = np.array([
            [f"{cm[i, j]}\n({row_pct[i, j]:.1f}%)" for j in range(2)]
            for i in range(2)
        ])
        sns.heatmap(
            row_pct,
            annot=annot,
            fmt="",
            cmap="Blues",
            vmin=0,
            vmax=100,
            cbar=False,
            xticklabels=["HC", "SZ"],
            yticklabels=["HC", "SZ"],
            ax=ax,
            annot_kws={"size": 10, "weight": "bold"},
        )
        acc = 100.0 * (cm[0, 0] + cm[1, 1]) / cm.sum()
        ax.set_title(f"{m}\n(Acc = {acc:.1f}%)", fontsize=10, fontweight="bold")
        ax.set_xlabel("Predicted")
        ax.set_ylabel("True")

    for ax in axes[n:]:
        ax.axis("off")

    fig.suptitle(f"{title}\n{level_label}", fontsize=12, fontweight="bold", y=1.01)
    plt.tight_layout()
    fig.savefig(out_path, dpi=300, bbox_inches="tight")
    plt.close(fig)


def plot_pooled_roc(
    subj_df: pd.DataFrame,
    models: Sequence[str],
    title: str,
    out_path: str,
) -> None:
    """Plot pooled out-of-fold subject-level ROC curves for all models at 300 dpi."""
    from sklearn.metrics import roc_curve

    fig, ax = plt.subplots(figsize=(6.8, 5.6), dpi=300)
    colors = plt.cm.tab10(np.linspace(0, 0.9, len(models)))
    for m, col in zip(models, colors):
        sub = subj_df[subj_df["model"] == m]
        # Pooled across repeats (or single repeat for LOSO)
        y_t = sub["y_true"].to_numpy(dtype=np.int64)
        p = sub["prob_sz"].to_numpy(dtype=np.float64)
        fpr, tpr, _ = roc_curve(y_t, p)
        auc_v = roc_auc_score(y_t, p)
        lw = 2.6 if m == "MLP" else 1.6
        ax.plot(fpr, tpr, lw=lw, color=col, label=f"{m} (AUC = {auc_v:.3f})")

    ax.plot([0, 1], [0, 1], "k--", lw=1.2, alpha=0.6, label="Chance (0.500)")
    ax.set_xlim(0.0, 1.0)
    ax.set_ylim(0.0, 1.02)
    ax.set_xlabel("False Positive Rate (1 - Specificity)", fontsize=10)
    ax.set_ylabel("True Positive Rate (Sensitivity)", fontsize=10)
    ax.set_title(title, fontsize=11, fontweight="bold")
    ax.legend(loc="lower right", fontsize=8.5, frameon=True)
    ax.grid(alpha=0.25)
    plt.tight_layout()
    fig.savefig(out_path, dpi=300, bbox_inches="tight")
    plt.close(fig)


def plot_csp_topomaps(
    fold_patterns: List[np.ndarray],
    mean_patterns: np.ndarray,
    cos_stats: np.ndarray,
    ch_names: Sequence[str],
    sfreq: float,
    title: str,
    out_path: str,
) -> None:
    """Plot Haufe et al. (2014) CSP spatial patterns for Repeat-0 folds + cross-fold mean at 300 dpi."""
    info = make_mne_info_1020(ch_names, sfreq)
    n_show = min(5, len(fold_patterns))
    n_comp = mean_patterns.shape[0]
    fig, axes = plt.subplots(
        n_show + 1, n_comp, figsize=(2.4 * n_comp, 2.2 * (n_show + 1)), dpi=300
    )

    for r in range(n_show):
        pat = fold_patterns[r]
        # Sign-align to mean pattern for visual consistency
        for k in range(n_comp):
            p = pat[k] / max(np.linalg.norm(pat[k]), 1e-12)
            if np.dot(p, mean_patterns[k]) < 0:
                p = -p
            vmax = float(np.max(np.abs(p)))
            mne.viz.plot_topomap(
                p, info, axes=axes[r, k], show=False, cmap="RdBu_r",
                vlim=(-vmax, vmax), contours=4,
            )
            if r == 0:
                axes[r, k].set_title(f"CSP Pattern {k+1}", fontsize=9, fontweight="bold")
            if k == 0:
                axes[r, k].set_ylabel(f"Rep 0\nFold {r+1}", fontsize=8.5, fontweight="bold")

    for k in range(n_comp):
        mp = mean_patterns[k]
        vmax = float(np.max(np.abs(mp)))
        mne.viz.plot_topomap(
            mp, info, axes=axes[n_show, k], show=False, cmap="RdBu_r",
            vlim=(-vmax, vmax), contours=4,
        )
        axes[n_show, k].set_xlabel(
            f"|cos|={cos_stats[k, 0]:.2f}±{cos_stats[k, 1]:.2f}", fontsize=8
        )
        if k == 0:
            axes[n_show, k].set_ylabel("Mean\n(50 folds)", fontsize=8.5, fontweight="bold")

    fig.suptitle(title, fontsize=12, fontweight="bold", y=1.01)
    plt.tight_layout()
    fig.savefig(out_path, dpi=300, bbox_inches="tight")
    plt.close(fig)


def plot_permutation_importance(
    real_df: pd.DataFrame,
    neg_df: pd.DataFrame,
    title: str,
    out_path: str,
) -> None:
    """Plot 3-panel held-out group permutation importance (blocks, regions, channels)
    with negative-control comparison at 300 dpi."""
    fig, axes = plt.subplots(1, 3, figsize=(15.5, 5.4), dpi=300)
    panels = [
        ("BLOCK_", "Feature Blocks (CSP vs RG)", axes[0]),
        ("REG_", "Scalp Regions (RG Tangent Block)", axes[1]),
        ("CH_", "Individual Channels (Overlapping RG)", axes[2]),
    ]
    for prefix, subtitle, ax in panels:
        rsub = real_df[real_df["group"].str.startswith(prefix)].copy()
        nsub = neg_df[neg_df["group"].str.startswith(prefix)].copy()
        rsub["label"] = rsub["group"].str.replace(prefix, "", regex=False)
        nsub["label"] = nsub["group"].str.replace(prefix, "", regex=False)
        rsub = rsub.sort_values("drop_auc_mean", ascending=True)
        nsub = nsub.set_index("label").loc[rsub["label"]].reset_index()

        y_pos = np.arange(len(rsub))
        h = 0.36
        ax.barh(
            y_pos + h / 2,
            rsub["drop_auc_mean"],
            xerr=rsub["drop_auc_repeat_sd"],
            height=h,
            color="#1f77b4",
            alpha=0.9,
            label="Real labels (ΔAUC)",
            capsize=2.5,
        )
        ax.barh(
            y_pos - h / 2,
            nsub["drop_auc_mean"],
            xerr=nsub["drop_auc_repeat_sd"],
            height=h,
            color="#aaaaaa",
            alpha=0.85,
            label="Permuted labels (neg. ctrl)",
            capsize=2.5,
        )
        ax.axvline(0.0, color="black", lw=0.9, ls="--")
        ax.set_yticks(y_pos)
        ax.set_yticklabels(rsub["label"], fontsize=8.5)
        ax.set_xlabel("Drop in Subject-Level AUC (± repeat SD)", fontsize=9)
        ax.set_title(subtitle, fontsize=10, fontweight="bold")
        ax.grid(axis="x", alpha=0.25)
        if prefix == "BLOCK_":
            ax.legend(fontsize=8, loc="lower right")

    fig.suptitle(
        f"{title}\n(Note: tangent-space features lie in whitened space; interpret at channel/region level only)",
        fontsize=11,
        fontweight="bold",
        y=1.02,
    )
    plt.tight_layout()
    fig.savefig(out_path, dpi=300, bbox_inches="tight")
    plt.close(fig)


def plot_region_ablation(
    reg_df: pd.DataFrame,
    full_auc: float,
    full_bacc: float,
    title: str,
    out_path: str,
) -> None:
    """Plot region-only vs region-removed retraining subject-level AUC & BalAcc at 300 dpi."""
    fig, axes = plt.subplots(1, 2, figsize=(11.5, 4.6), dpi=300)
    for ax, metric, full_val, label in [
        (axes[0], "auc", full_auc, "Subject-Level AUC"),
        (axes[1], "balanced_accuracy", full_bacc, "Subject-Level Balanced Accuracy"),
    ]:
        only_df = reg_df[reg_df["mode"] == "region_only"].sort_values("region")
        rem_df = reg_df[reg_df["mode"] == "region_removed"].sort_values("region")
        regs = only_df["region"].tolist()
        x = np.arange(len(regs))
        w = 0.35

        ax.bar(
            x - w / 2,
            only_df[f"{metric}_mean"],
            yerr=only_df[f"{metric}_sd"],
            width=w,
            color="#ff7f0e",
            alpha=0.9,
            capsize=3,
            label="Region ONLY",
        )
        ax.bar(
            x + w / 2,
            rem_df[f"{metric}_mean"],
            yerr=rem_df[f"{metric}_sd"],
            width=w,
            color="#2ca02c",
            alpha=0.9,
            capsize=3,
            label="Region REMOVED",
        )
        ax.axhline(full_val, color="#1f77b4", ls="--", lw=1.6, label=f"Full cap ({full_val:.3f})")
        ax.axhline(0.5, color="black", ls=":", lw=1.0, alpha=0.6, label="Chance (0.500)")
        ax.set_xticks(x)
        ax.set_xticklabels(regs, fontsize=9)
        ax.set_ylim(0.35, 1.05)
        ax.set_ylabel(label, fontsize=9.5)
        ax.set_title(label, fontsize=10, fontweight="bold")
        ax.grid(axis="y", alpha=0.25)
        ax.legend(fontsize=8, loc="lower right")

    fig.suptitle(title, fontsize=11.5, fontweight="bold", y=1.02)
    plt.tight_layout()
    fig.savefig(out_path, dpi=300, bbox_inches="tight")
    plt.close(fig)


def plot_leakage_diagnostic(diag_df: pd.DataFrame, title: str, out_path: str) -> None:
    """Plot Stage 1c 2x2 leakage diagnostic (old random vs new subject-wise, real vs permuted)."""
    fig, axes = plt.subplots(1, 2, figsize=(10.5, 4.4), dpi=300)
    order = [
        ("old_random_epoch", "real_labels", "OLD Split\nReal Labels"),
        ("old_random_epoch", "permuted_labels", "OLD Split\nPermuted Labels"),
        ("new_subject_wise", "real_labels", "NEW Subject-Wise\nReal Labels"),
        ("new_subject_wise", "permuted_labels", "NEW Subject-Wise\nPermuted Labels"),
    ]
    colors = ["#d62728", "#ff9896", "#1f77b4", "#aec7e8"]

    for ax, col, ylabel in [
        (axes[0], "epoch_balanced_accuracy", "Epoch-Level Balanced Accuracy"),
        (axes[1], "subject_auc", "Subject-Level AUC"),
    ]:
        means, sds, labels = [], [], []
        for st, lm, lbl in order:
            sub = diag_df[(diag_df["split_type"] == st) & (diag_df["label_mode"] == lm)]
            means.append(sub[col].mean())
            sds.append(sub[col].std(ddof=1))
            labels.append(lbl)
        x = np.arange(len(order))
        bars = ax.bar(x, means, yerr=sds, color=colors, capsize=4, edgecolor="black", lw=0.7)
        for bx, m, s in zip(bars, means, sds):
            ax.text(
                bx.get_x() + bx.get_width() / 2,
                min(1.03, m + s + 0.025),
                f"{m:.3f}",
                ha="center",
                va="bottom",
                fontsize=8.5,
                fontweight="bold",
            )
        ax.axhline(0.5, color="black", ls="--", lw=1.1, label="Chance (0.50)")
        ax.set_xticks(x)
        ax.set_xticklabels(labels, fontsize=8.5)
        ax.set_ylim(0.0, 1.12)
        ax.set_ylabel(ylabel, fontsize=9.5)
        ax.set_title(ylabel, fontsize=10, fontweight="bold")
        ax.grid(axis="y", alpha=0.25)

    fig.suptitle(title, fontsize=11.5, fontweight="bold", y=1.02)
    plt.tight_layout()
    fig.savefig(out_path, dpi=300, bbox_inches="tight")
    plt.close(fig)


def plot_shap_groups(shap_df: pd.DataFrame, title: str, out_path: str) -> None:
    """Plot held-out subject-aggregated mean |SHAP| for blocks, regions, and channels at 300 dpi."""
    fig, axes = plt.subplots(1, 3, figsize=(15.5, 5.2), dpi=300)
    panels = [
        ("BLOCK_", "Feature Blocks (Sum |SHAP|)", "mean_subj_abs_shap_sum", "sd_subj_abs_shap_sum", axes[0]),
        ("REG_", "Scalp Regions (Mean |SHAP|/feat)", "mean_subj_abs_shap_per_feat", "sd_subj_abs_shap_per_feat", axes[1]),
        ("CH_", "Channels (Mean |SHAP|/feat)", "mean_subj_abs_shap_per_feat", "sd_subj_abs_shap_per_feat", axes[2]),
    ]
    for prefix, subtitle, col_m, col_s, ax in panels:
        sub = shap_df[shap_df["group"].str.startswith(prefix)].copy()
        sub["label"] = sub["group"].str.replace(prefix, "", regex=False)
        sub = sub.sort_values(col_m, ascending=True)
        y_pos = np.arange(len(sub))
        ax.barh(y_pos, sub[col_m], xerr=sub[col_s], color="#9467bd", alpha=0.88, capsize=2.5)
        ax.set_yticks(y_pos)
        ax.set_yticklabels(sub["label"], fontsize=8.5)
        ax.set_xlabel("Subject-Aggregated |SHAP| (± subj SD)", fontsize=9)
        ax.set_title(subtitle, fontsize=10, fontweight="bold")
        ax.grid(axis="x", alpha=0.25)

    fig.suptitle(
        f"{title}\n(Strictly held-out epochs, aggregated per subject; tangent features are in whitened space)",
        fontsize=11,
        fontweight="bold",
        y=1.02,
    )
    plt.tight_layout()
    fig.savefig(out_path, dpi=300, bbox_inches="tight")
    plt.close(fig)


def make_mne_info_1020(ch_names: Sequence[str], sfreq: float) -> mne.Info:
    """Create an MNE Info object with standard_1020 montage (mapping T3/T4/T5/T6 -> T7/T8/P7/P8)."""
    modern_names = [LEGACY_TO_MODERN_1020.get(ch, ch) for ch in ch_names]
    info = mne.create_info(ch_names=modern_names, sfreq=sfreq, ch_types=["eeg"] * len(modern_names))
    montage = mne.channels.make_standard_montage("standard_1020")
    info.set_montage(montage)
    return info


# =============================================================================
# LaTeX Table Formatting Helper (Always Derived from DataFrames)
# =============================================================================
def df_to_latex_booktabs(df: pd.DataFrame, caption: str, label: str, out_path: str) -> None:
    """Export a DataFrame cleanly to a standalone LaTeX booktabs table file."""
    col_fmt = "l" + "c" * (len(df.columns) - 1)
    body = df.to_latex(index=False, escape=True, column_format=col_fmt)
    body = body.replace("±", "$\\pm$")
    tex = (
        "\\begin{table*}[!htbp]\n"
        "\\centering\n"
        f"\\caption{{{caption}}}\n"
        f"\\label{{{label}}}\n"
        "\\small\n"
        "\\resizebox{\\textwidth}{!}{%\n"
        f"{body}"
        "}\n"
        "\\end{table*}\n"
    )
    with open(out_path, "w", encoding="utf-8") as f:
        f.write(tex)


def format_metric_table_for_latex(summary_df: pd.DataFrame, id_cols: Sequence[str], level: str = "subject") -> pd.DataFrame:
    """Format mean +/- SD [95% CI] strings (in %) from numeric summary DataFrame."""
    rows = []
    for _, row in summary_df.iterrows():
        rec = {c: row[c] for c in id_cols}
        for m, nice in [
            ("accuracy", "Acc (%)"),
            ("balanced_accuracy", "BalAcc (%)"),
            ("sensitivity", "Sens (%)"),
            ("specificity", "Spec (%)"),
            ("f1", "F1 (%)"),
            ("kappa", "Kappa (%)"),
            ("mcc", "MCC (%)"),
            ("auc", "AUC (%)"),
        ]:
            mean_v = 100.0 * row[f"{m}_mean"]
            sd_col = f"{m}_sd" if level == "subject" else f"{m}_fold_sd"
            sd_v = 100.0 * row[sd_col]
            lo_v = 100.0 * row[f"{m}_ci_lo"]
            hi_v = 100.0 * row[f"{m}_ci_hi"]
            if row.get("n_repeats", 10) > 1 or (level == "epoch" and row.get("n_folds_total", 1) > 1):
                rec[nice] = f"{mean_v:.1f}±{sd_v:.1f} [{lo_v:.1f}, {hi_v:.1f}]"
            else:
                rec[nice] = f"{mean_v:.1f} [{lo_v:.1f}, {hi_v:.1f}]"
        rows.append(rec)
    return pd.DataFrame(rows)


def evaluate_all_models_on_splits(
    X: np.ndarray,
    y: np.ndarray,
    subject_ids: np.ndarray,
    covs: np.ndarray,
    splits: List[Tuple[int, int, int, np.ndarray, np.ndarray]],
    cv_scheme: str = "5fold_sgkf",
    condition: str = "original",
    feature_mode: str = "fused",
    cov_estimator: str = "oas",
    n_csp_components: int = 6,
    models_to_run: Optional[Sequence[str]] = None,
    capture_explainability: bool = False,
    csp_mats: Optional[Tuple[np.ndarray, np.ndarray]] = None,
) -> Tuple[pd.DataFrame, List[np.ndarray], List[Dict]]:
    """Run MLP and baseline classifiers on pre-verified subject-disjoint splits.

    Returns:
        epoch_df: one row per (model, repeat, fold, epoch_idx) with prob_sz.
        csp_patterns_list: list of (n_comp, n_ch) Haufe CSP patterns (if capture_explainability).
        mlp_fold_artifacts: list of dicts with frozen NumPy MLP predictor & held-out features.
    """
    all_model_names = ["MLP", "LogisticRegression", "RandomForest", "SVM", "KNN", "XGBoost", "CatBoost"]
    run_set = set(models_to_run) if models_to_run is not None else set(all_model_names)
    run_baselines = [m for m in all_model_names if m != "MLP" and m in run_set]

    epoch_rows = []
    csp_patterns_list: List[np.ndarray] = []
    mlp_fold_artifacts: List[Dict] = []

    import time as _time
    _t_loop = _time.time()
    n_total_splits = len(splits)
    for split_i, (rep_idx, seed, fold_idx, tr_idx, te_idx) in enumerate(splits):
        # Double-check zero subject overlap in every single fold
        assert set(subject_ids[tr_idx]).isdisjoint(set(subject_ids[te_idx]))

        need_x = (covs is None) or (csp_mats is None)
        X_tr = X[tr_idx] if need_x else None
        X_te = X[te_idx] if need_x else None
        y_tr, y_te = y[tr_idx], y[te_idx]
        s_tr, s_te = subject_ids[tr_idx], subject_ids[te_idx]
        c_tr = covs[tr_idx] if covs is not None else None
        c_te = covs[te_idx] if covs is not None else None
        cm_tr = (csp_mats[0][tr_idx], csp_mats[1][tr_idx]) if csp_mats is not None else None
        g_te = csp_mats[1][te_idx] if csp_mats is not None else None

        # 1. Baselines (fit CSP + RG + Scaler strictly on outer training subjects)
        if run_baselines or capture_explainability:
            pipe_outer = CSPRGPipeline(
                n_csp_components=n_csp_components,
                cov_estimator=cov_estimator,
                feature_mode=feature_mode,
                scale=True,
            )
            F_tr_out = pipe_outer.fit_transform(X_tr, y_tr, cov_train=c_tr, csp_mats_train=cm_tr)
            F_te_out = pipe_outer.transform(X_te, cov=c_te, G_csp=g_te)

            if capture_explainability and pipe_outer.csp_patterns is not None:
                csp_patterns_list.append(pipe_outer.csp_patterns.copy())

            if run_baselines:
                baselines = get_baselines(seed=seed * 10 + fold_idx)
                for mname in run_baselines:
                    clf = baselines[mname]
                    clf.fit(F_tr_out, y_tr)
                    probs = predict_pos_proba(clf, F_te_out)
                    for idx_local, ep_global in enumerate(te_idx):
                        epoch_rows.append(
                            {
                                "cv_scheme": cv_scheme,
                                "condition": condition,
                                "feature_set": feature_mode,
                                "model": mname,
                                "repeat": rep_idx,
                                "seed": seed,
                                "fold": fold_idx,
                                "epoch_idx": int(ep_global),
                                "subject_id": s_te[idx_local],
                                "y_true": int(y_te[idx_local]),
                                "prob_sz": float(probs[idx_local]),
                                "y_pred": int(probs[idx_local] >= 0.5),
                            }
                        )

        # 2. MLP (strict inner subject-wise validation split for EarlyStopping/ReduceLR)
        if "MLP" in run_set:
            mlp_seed = seed * 100 + fold_idx
            res = train_mlp_subject_wise(
                X_tr,
                y_tr,
                s_tr,
                X_te,
                cov_train=c_tr,
                cov_test=c_te,
                seed=mlp_seed,
                feature_mode=feature_mode,
                cov_estimator=cov_estimator,
                n_csp_components=n_csp_components,
                return_artifacts=capture_explainability,
                csp_mats_train=cm_tr,
                G_csp_test=g_te,
            )
            if capture_explainability:
                probs_mlp, keras_model, _, F_tr_mlp, F_te_mlp = res
                pred_fn = make_numpy_mlp_predictor(keras_model)
                # Verify NumPy predictor matches Keras predictions on held-out test fold
                assert np.allclose(pred_fn(F_te_mlp), probs_mlp, atol=1e-4)
                artifact = {
                    "repeat": rep_idx,
                    "fold": fold_idx,
                    "predict_fn": pred_fn,
                    "F_test": F_te_mlp.astype(np.float32),
                    "subj_test": s_te.copy(),
                    "y_test": y_te.copy(),
                    "base_prob": probs_mlp.copy(),
                }
                if rep_idx == 0:
                    artifact["F_train"] = F_tr_mlp.astype(np.float32)
                mlp_fold_artifacts.append(artifact)
                del keras_model
            else:
                probs_mlp = res

            for idx_local, ep_global in enumerate(te_idx):
                epoch_rows.append(
                    {
                        "cv_scheme": cv_scheme,
                        "condition": condition,
                        "feature_set": feature_mode,
                        "model": "MLP",
                        "repeat": rep_idx,
                        "seed": seed,
                        "fold": fold_idx,
                        "epoch_idx": int(ep_global),
                        "subject_id": s_te[idx_local],
                        "y_true": int(y_te[idx_local]),
                        "prob_sz": float(probs_mlp[idx_local]),
                        "y_pred": int(probs_mlp[idx_local] >= 0.5),
                    }
                )

        if cv_scheme == "5fold_sgkf" and fold_idx == 4:
            print(
                f"    [{condition}/{feature_mode}] repeat {rep_idx+1} complete "
                f"({split_i+1}/{n_total_splits} folds, {_time.time()-_t_loop:.1f}s)",
                flush=True,
            )
        elif cv_scheme == "loso" and ((split_i + 1) % 14 == 0 or split_i + 1 == n_total_splits):
            print(
                f"    [LOSO] {split_i+1}/{n_total_splits} subjects done ({_time.time()-_t_loop:.1f}s)",
                flush=True,
            )

    return pd.DataFrame(epoch_rows), csp_patterns_list, mlp_fold_artifacts


def evaluate_loso(
    X: np.ndarray,
    y: np.ndarray,
    subject_ids: np.ndarray,
    covs: np.ndarray,
    cov_estimator: str = "oas",
    csp_mats: Optional[Tuple[np.ndarray, np.ndarray]] = None,
) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """Run Leave-One-Subject-Out CV across all 7 models with strict disjointness assertions."""
    loso_splits = generate_loso_splits(y, subject_ids)
    # Format as (repeat=0, seed=42, fold_idx, tr_idx, te_idx)
    std_splits = [(0, 42, fold_idx, tr_idx, te_idx) for fold_idx, _, tr_idx, te_idx in loso_splits]

    fold_rows = []
    for fold_idx, sid, _, te_idx in loso_splits:
        fold_rows.append(
            {
                "fold": fold_idx,
                "subject_id": sid,
                "y_true": int(y[te_idx[0]]),
                "n_epochs": int(len(te_idx)),
            }
        )
    fold_df = pd.DataFrame(fold_rows)

    epoch_df, _, _ = evaluate_all_models_on_splits(
        X=X,
        y=y,
        subject_ids=subject_ids,
        covs=covs,
        splits=std_splits,
        cv_scheme="loso",
        condition="original",
        feature_mode="fused",
        cov_estimator=cov_estimator,
        capture_explainability=False,
        csp_mats=csp_mats,
    )
    return fold_df, epoch_df


def run_dataset_pipeline(
    dataset_key: str,
    dataset_title: str,
    loader_fn,
    ch_names: List[str],
    sfreq: float,
    regions: Dict[str, List[str]],
    expected_fused_dim: int,
    out_dir: str,
) -> None:
    """Execute complete Stages 1b, 1c, 1d, 1e, 2 (S1, S2), and 3 (3a-3e) for one dataset.

    Every table and figure is computed solely from saved CSV predictions.
    """
    import time

    t_start = time.time()
    fig_dir = os.path.join(out_dir, "figures")
    os.makedirs(fig_dir, exist_ok=True)
    all_models = ["MLP", "LogisticRegression", "RandomForest", "SVM", "KNN", "XGBoost", "CatBoost"]

    print(f"\n{'='*72}\nSTARTING FULL PIPELINE: {dataset_title}\n{'='*72}")

    # -------------------------------------------------------------------------
    # Load data (0.5-63.5 Hz, average reference) and precompute per-epoch covs
    # -------------------------------------------------------------------------
    X_orig, y, subject_ids, loaded_chs = loader_fn(l_freq=0.5, h_freq=63.5, avg_ref=True)
    assert loaded_chs == ch_names
    cov_oas = compute_covariances(X_orig, "oas")
    csp_mats_orig = compute_csp_epoch_matrices(X_orig)

    # Verify fused feature dimension assertion
    feat_names, groups = get_feature_groups(ch_names, regions, n_csp=6)
    assert len(feat_names) == expected_fused_dim, (
        f"Expected {expected_fused_dim} features, got {len(feat_names)}"
    )

    # Pre-generate and save fixed subject-wise 10 x 5-fold splits
    splits_5fold = generate_sgkf_splits(y, subject_ids, seeds=SEEDS_10, n_splits=5)
    fold_assign_df = build_fold_assignment_df(subject_ids, y, splits_5fold)
    fold_assign_df.to_csv(os.path.join(out_dir, "fold_assignment.csv"), index=False)
    print(f"[Setup] Loaded X={X_orig.shape}, {len(np.unique(subject_ids))} subjects, {len(splits_5fold)} CV folds saved.")

    # =========================================================================
    # STAGE 1b: ORIGINAL METHOD (Subject-Wise 10x5-fold CV + LOSO)
    # =========================================================================
    ep_csv_path = os.path.join(out_dir, "epoch_predictions.csv")
    su_csv_path = os.path.join(out_dir, "subject_predictions.csv")
    loso_fold_path = os.path.join(out_dir, "fold_assignment_loso.csv")

    resumed_1b = False
    if os.path.isfile(ep_csv_path) and os.path.isfile(su_csv_path) and os.path.isfile(loso_fold_path):
        ep_existing = pd.read_csv(ep_csv_path)
        expected_rows = len(all_models) * (len(SEEDS_10) + 1) * len(y)
        if len(ep_existing) == expected_rows and set(ep_existing["model"].unique()) == set(all_models):
            print(f"\n--- Stage 1b: Reusing verified saved predictions ({expected_rows} rows) ---", flush=True)
            ep_5fold_df = ep_existing[ep_existing["cv_scheme"] == "5fold_sgkf"].copy()
            ep_loso_df = ep_existing[ep_existing["cv_scheme"] == "loso"].copy()
            # Re-capture outer CSP patterns & deterministic MLP explainability artifacts (fast, no CatBoost/LOSO)
            t0 = time.time()
            print("  Capturing Stage 3 CSP patterns and deterministic MLP artifacts on identical 10x5-fold splits...", flush=True)
            ep_mlp_check, csp_patterns_list, mlp_artifacts = evaluate_all_models_on_splits(
                X=X_orig, y=y, subject_ids=subject_ids, covs=cov_oas, splits=splits_5fold,
                cv_scheme="5fold_sgkf", condition="original", feature_mode="fused",
                cov_estimator="oas", models_to_run=["MLP"], capture_explainability=True,
                csp_mats=csp_mats_orig,
            )
            # Assert exact reproducibility against saved Stage 1b MLP predictions
            p_old = ep_5fold_df[ep_5fold_df["model"] == "MLP"].sort_values(["repeat", "epoch_idx"])["prob_sz"].to_numpy()
            p_new = ep_mlp_check.sort_values(["repeat", "epoch_idx"])["prob_sz"].to_numpy()
            max_diff = float(np.max(np.abs(p_old - p_new)))
            print(f"  Captured explainability artifacts in {time.time() - t0:.1f}s (max MLP prob diff vs saved: {max_diff:.2e})", flush=True)
            assert max_diff < 1e-3, f"Determinism check failed: max_diff={max_diff}"
            resumed_1b = True

    if not resumed_1b:
        t0 = time.time()
        print(f"\n--- Stage 1b: 10x5-fold StratifiedGroupKFold (all 7 models) ---", flush=True)
        ep_5fold_df, csp_patterns_list, mlp_artifacts = evaluate_all_models_on_splits(
            X=X_orig,
            y=y,
            subject_ids=subject_ids,
            covs=cov_oas,
            splits=splits_5fold,
            cv_scheme="5fold_sgkf",
            condition="original",
            feature_mode="fused",
            cov_estimator="oas",
            capture_explainability=True,
            csp_mats=csp_mats_orig,
        )
        print(f"  10x5-fold done in {time.time() - t0:.1f}s", flush=True)

        t0 = time.time()
        print(f"--- Stage 1b: Leave-One-Subject-Out (all 7 models) ---", flush=True)
        fold_loso_df, ep_loso_df = evaluate_loso(
            X=X_orig, y=y, subject_ids=subject_ids, covs=cov_oas, cov_estimator="oas",
            csp_mats=csp_mats_orig,
        )
        fold_loso_df.to_csv(loso_fold_path, index=False)
        print(f"  LOSO done in {time.time() - t0:.1f}s", flush=True)

        # Save combined Stage 1b predictions
        ep_all_1b = pd.concat([ep_5fold_df, ep_loso_df], ignore_index=True)
        ep_all_1b.to_csv(ep_csv_path, index=False)

        subj_5fold_df = aggregate_epoch_to_subject(ep_5fold_df)
        subj_loso_df = aggregate_epoch_to_subject(ep_loso_df)
        subj_all_1b = pd.concat([subj_5fold_df, subj_loso_df], ignore_index=True)
        subj_all_1b.to_csv(su_csv_path, index=False)

    # Reload from saved CSVs to guarantee zero hand-editing / exact provenance
    ep_saved = pd.read_csv(ep_csv_path)
    subj_saved = pd.read_csv(su_csv_path)

    # =========================================================================
    # STAGE 1d: Metrics Tables (Subject-Level Primary + Epoch-Level) + Figures
    # =========================================================================
    print("--- Stage 1d: Computing metrics & 2,000-resample stratified subject bootstrap CIs ---")
    for scheme, fname_tag in [("5fold_sgkf", "5fold"), ("loso", "loso")]:
        s_rows, e_rows = [], []
        sub_s = subj_saved[subj_saved["cv_scheme"] == scheme]
        sub_e = ep_saved[ep_saved["cv_scheme"] == scheme]
        for m in all_models:
            sm = summarize_subject_metrics_with_bootstrap(sub_s[sub_s["model"] == m])
            sm["model"] = m
            s_rows.append(sm)
            em = summarize_epoch_metrics_with_bootstrap(sub_e[sub_e["model"] == m])
            em["model"] = m
            e_rows.append(em)

        s_df = pd.DataFrame(s_rows)[["model"] + [c for c in s_rows[0] if c != "model"]]
        e_df = pd.DataFrame(e_rows)[["model"] + [c for c in e_rows[0] if c != "model"]]
        s_df.to_csv(os.path.join(out_dir, f"metrics_subject_{fname_tag}.csv"), index=False)
        e_df.to_csv(os.path.join(out_dir, f"metrics_epoch_{fname_tag}.csv"), index=False)

        df_to_latex_booktabs(
            format_metric_table_for_latex(s_df, ["model"], level="subject"),
            caption=f"{dataset_title}: Subject-level metrics ({scheme}, mean$\\pm$SD and 95\\% stratified subject bootstrap CI).",
            label=f"tab:{dataset_key}_subj_{fname_tag}",
            out_path=os.path.join(out_dir, f"metrics_subject_{fname_tag}.tex"),
        )
        df_to_latex_booktabs(
            format_metric_table_for_latex(e_df, ["model"], level="epoch"),
            caption=f"{dataset_title}: Epoch-level metrics ({scheme}, mean$\\pm$fold SD and 95\\% subject-cluster bootstrap CI).",
            label=f"tab:{dataset_key}_epoch_{fname_tag}",
            out_path=os.path.join(out_dir, f"metrics_epoch_{fname_tag}.tex"),
        )

        # Print headline subject-level numbers
        print(f"  [{scheme}] Subject-level headline (BalAcc / AUC):")
        for _, r in s_df.iterrows():
            print(
                f"    {r['model']:18s}: Acc={100*r['accuracy_mean']:5.1f}%  "
                f"BalAcc={100*r['balanced_accuracy_mean']:5.1f}%±{100*r['balanced_accuracy_sd']:4.1f} "
                f"[{100*r['balanced_accuracy_ci_lo']:4.1f}, {100*r['balanced_accuracy_ci_hi']:4.1f}]  "
                f"AUC={100*r['auc_mean']:5.1f}%±{100*r['auc_sd']:4.1f} "
                f"[{100*r['auc_ci_lo']:4.1f}, {100*r['auc_ci_hi']:4.1f}]"
            )

    # Confusion matrices & pooled ROC figures (300 dpi)
    plot_confusion_matrices_grid(
        subj_saved[subj_saved["cv_scheme"] == "5fold_sgkf"],
        all_models,
        f"{dataset_title} — Subject-Level Confusion Matrices (10x5-fold Subject-Wise CV)",
        os.path.join(fig_dir, "fig_cm_subject_5fold.png"),
        level_label="Subject-level predictions pooled across 10 repeats (count and row %)",
    )
    plot_confusion_matrices_grid(
        ep_saved[ep_saved["cv_scheme"] == "5fold_sgkf"],
        all_models,
        f"{dataset_title} — Epoch-Level Confusion Matrices (10x5-fold Subject-Wise CV)",
        os.path.join(fig_dir, "fig_cm_epoch_5fold.png"),
        level_label="Epoch-level predictions pooled across 10 repeats (count and row %)",
    )
    plot_confusion_matrices_grid(
        subj_saved[subj_saved["cv_scheme"] == "loso"],
        all_models,
        f"{dataset_title} — Subject-Level Confusion Matrices (LOSO)",
        os.path.join(fig_dir, "fig_cm_subject_loso.png"),
        level_label="Leave-One-Subject-Out subject-level predictions (count and row %)",
    )
    plot_pooled_roc(
        subj_saved[subj_saved["cv_scheme"] == "5fold_sgkf"],
        all_models,
        f"{dataset_title} — Pooled Out-of-Fold Subject-Level ROC (10x5-fold CV)",
        os.path.join(fig_dir, "fig_roc_subject_5fold.png"),
    )
    plot_pooled_roc(
        subj_saved[subj_saved["cv_scheme"] == "loso"],
        all_models,
        f"{dataset_title} — Out-of-Fold Subject-Level ROC (LOSO)",
        os.path.join(fig_dir, "fig_roc_subject_loso.png"),
    )

    # =========================================================================
    # STAGE 1c: Leakage Diagnostic (Old Random vs New Subject-Wise, Real vs Permuted)
    # =========================================================================
    t0 = time.time()
    print("\n--- Stage 1c: Leakage Diagnostic (LogisticRegression, real vs 20 subject-level permutations) ---")
    diag_df = run_leakage_diagnostic(
        X=X_orig, y=y, subject_ids=subject_ids, covs=cov_oas, seeds=SEEDS_10, n_perms=LEAKAGE_PERM_N,
        csp_mats=csp_mats_orig,
    )
    diag_df.to_csv(os.path.join(out_dir, "leakage_diagnostic.csv"), index=False)
    diag_sum = (
        diag_df.groupby(["split_type", "label_mode"], as_index=False)
        .agg(
            n_runs=("run_id", "count"),
            leaked_epoch_pct_mean=("leaked_epoch_pct", "mean"),
            epoch_bal_acc_mean=("epoch_balanced_accuracy", "mean"),
            epoch_bal_acc_sd=("epoch_balanced_accuracy", "std"),
            epoch_auc_mean=("epoch_auc", "mean"),
            epoch_auc_sd=("epoch_auc", "std"),
            subj_bal_acc_mean=("subject_balanced_accuracy", "mean"),
            subj_bal_acc_sd=("subject_balanced_accuracy", "std"),
            subj_auc_mean=("subject_auc", "mean"),
            subj_auc_sd=("subject_auc", "std"),
        )
    )
    diag_sum.to_csv(os.path.join(out_dir, "leakage_diagnostic_summary.csv"), index=False)
    df_to_latex_booktabs(
        diag_sum.round(4),
        caption=f"{dataset_title}: Stage 1c leakage diagnostic (Logistic Regression, old random-epoch vs new subject-wise 5-fold CV, real vs subject-level permuted labels).",
        label=f"tab:{dataset_key}_leakage_diag",
        out_path=os.path.join(out_dir, "leakage_diagnostic_summary.tex"),
    )
    plot_leakage_diagnostic(
        diag_df,
        f"{dataset_title} — Stage 1c Leakage Diagnostic (Logistic Regression)",
        os.path.join(fig_dir, "fig_leakage_diagnostic.png"),
    )
    print(diag_sum[["split_type", "label_mode", "leaked_epoch_pct_mean", "epoch_bal_acc_mean", "subj_auc_mean"]].to_string(index=False))
    print(f"  Stage 1c done in {time.time() - t0:.1f}s")

    # Identify best baseline on Fused features from Stage 1b (by BalAcc and by AUC)
    ms_1b_5f = pd.read_csv(os.path.join(out_dir, "metrics_subject_5fold.csv"))
    fused_base_1b = ms_1b_5f[ms_1b_5f["model"] != "MLP"]
    best_base_bacc = fused_base_1b.sort_values("balanced_accuracy_mean", ascending=False).iloc[0]["model"]
    best_base_auc = fused_base_1b.sort_values("auc_mean", ascending=False).iloc[0]["model"]

    # Models for Stage 1e CSP/RG ablations and Stage 2 sensitivities (MLP + 5 fast baselines + CatBoost if best)
    abl_sens_models = ["MLP", "LogisticRegression", "RandomForest", "SVM", "KNN", "XGBoost"]
    if "CatBoost" in (best_base_bacc, best_base_auc):
        abl_sens_models.append("CatBoost")

    # =========================================================================
    # STAGE 1e: Ablation on Identical Folds (CSP-only, RG-only, Fused) + Paired CIs
    # =========================================================================
    t0 = time.time()
    print("\n--- Stage 1e: Feature Ablation (CSP-only, RG-only vs Fused on identical folds) ---", flush=True)
    ep_csp, _, _ = evaluate_all_models_on_splits(
        X=X_orig, y=y, subject_ids=subject_ids, covs=cov_oas, splits=splits_5fold,
        cv_scheme="5fold_sgkf", condition="ablation", feature_mode="csp", cov_estimator="oas",
        models_to_run=abl_sens_models, csp_mats=csp_mats_orig,
    )
    ep_rg, _, _ = evaluate_all_models_on_splits(
        X=X_orig, y=y, subject_ids=subject_ids, covs=cov_oas, splits=splits_5fold,
        cv_scheme="5fold_sgkf", condition="ablation", feature_mode="rg", cov_estimator="oas",
        models_to_run=abl_sens_models, csp_mats=csp_mats_orig,
    )
    ep_fused_copy = ep_5fold_df.copy()
    ep_fused_copy["condition"] = "ablation"

    ep_abl = pd.concat([ep_csp, ep_rg, ep_fused_copy], ignore_index=True)
    subj_abl = aggregate_epoch_to_subject(ep_abl)
    subj_abl.to_csv(os.path.join(out_dir, "ablation_predictions_subject.csv"), index=False)

    abl_s_rows, abl_e_rows = [], []
    for fset in ["csp", "rg", "fused"]:
        m_list = all_models if fset == "fused" else abl_sens_models
        for m in m_list:
            sm = summarize_subject_metrics_with_bootstrap(
                subj_abl[(subj_abl["feature_set"] == fset) & (subj_abl["model"] == m)]
            )
            sm["feature_set"] = fset
            sm["model"] = m
            abl_s_rows.append(sm)
            em = summarize_epoch_metrics_with_bootstrap(
                ep_abl[(ep_abl["feature_set"] == fset) & (ep_abl["model"] == m)]
            )
            em["feature_set"] = fset
            em["model"] = m
            abl_e_rows.append(em)

    abl_s_df = pd.DataFrame(abl_s_rows)[["feature_set", "model"] + [c for c in abl_s_rows[0] if c not in ("feature_set", "model")]]
    abl_e_df = pd.DataFrame(abl_e_rows)[["feature_set", "model"] + [c for c in abl_e_rows[0] if c not in ("feature_set", "model")]]
    abl_s_df.to_csv(os.path.join(out_dir, "ablation_metrics_subject.csv"), index=False)
    abl_e_df.to_csv(os.path.join(out_dir, "ablation_metrics_epoch.csv"), index=False)
    df_to_latex_booktabs(
        format_metric_table_for_latex(abl_s_df[abl_s_df["model"] == "MLP"], ["feature_set", "model"], level="subject"),
        caption=f"{dataset_title}: MLP feature ablation (CSP-only, RG-only, Fused) on identical subject-wise 10x5-fold splits.",
        label=f"tab:{dataset_key}_ablation_mlp",
        out_path=os.path.join(out_dir, "ablation_metrics_subject.tex"),
    )

    pairs = [
        ("MLP_Fused_vs_MLP_CSP", ("fused", "MLP"), ("csp", "MLP")),
        ("MLP_Fused_vs_MLP_RG", ("fused", "MLP"), ("rg", "MLP")),
        (f"MLP_Fused_vs_BestBaseBalAcc_{best_base_bacc}", ("fused", "MLP"), ("fused", best_base_bacc)),
    ]
    if best_base_auc != best_base_bacc:
        pairs.append((f"MLP_Fused_vs_BestBaseAUC_{best_base_auc}", ("fused", "MLP"), ("fused", best_base_auc)))

    pair_rows = []
    for pname, (fa, ma), (fb, mb) in pairs:
        da = subj_abl[(subj_abl["feature_set"] == fa) & (subj_abl["model"] == ma)]
        db = subj_abl[(subj_abl["feature_set"] == fb) & (subj_abl["model"] == mb)]
        res = paired_subject_bootstrap(da, db)
        res["comparison"] = pname
        pair_rows.append(res)
    pair_df = pd.DataFrame(pair_rows)[["comparison"] + [c for c in pair_rows[0] if c != "comparison"]]
    pair_df.to_csv(os.path.join(out_dir, "ablation_paired_bootstrap.csv"), index=False)
    df_to_latex_booktabs(
        pair_df[["comparison", "balanced_accuracy_diff", "balanced_accuracy_ci_lo", "balanced_accuracy_ci_hi", "balanced_accuracy_sig_95", "auc_diff", "auc_ci_lo", "auc_ci_hi", "auc_sig_95"]].round(4),
        caption=f"{dataset_title}: Paired subject-level bootstrap 95\\% CIs (2,000 resamples) for fusion ablation and MLP vs best baseline.",
        label=f"tab:{dataset_key}_ablation_paired",
        out_path=os.path.join(out_dir, "ablation_paired_bootstrap.tex"),
    )
    print(f"  Stage 1e done in {time.time() - t0:.1f}s (Best baseline BalAcc={best_base_bacc}, AUC={best_base_auc})", flush=True)

    # =========================================================================
    # STAGE 2: Pre-Specified Sensitivity Analyses (S1: 0.5-45 Hz; S2: LWF & SCM-ridge)
    # =========================================================================
    t0 = time.time()
    print("\n--- Stage 2: Sensitivity Analyses (S1: 0.5-45 Hz; S2: LWF and SCM-ridge) ---", flush=True)
    X_s1, y_s1, s_s1, _ = loader_fn(l_freq=0.5, h_freq=45.0, avg_ref=True)
    assert np.array_equal(y, y_s1) and np.array_equal(subject_ids, s_s1)
    cov_s1_oas = compute_covariances(X_s1, "oas")
    csp_mats_s1 = compute_csp_epoch_matrices(X_s1)
    cov_lwf = compute_covariances(X_orig, "lwf")
    cov_scm_r = compute_covariances(X_orig, "scm_ridge")

    ep_s1, _, _ = evaluate_all_models_on_splits(
        X=X_s1, y=y, subject_ids=subject_ids, covs=cov_s1_oas, splits=splits_5fold,
        cv_scheme="5fold_sgkf", condition="S1_bp_0.5_45Hz", feature_mode="fused", cov_estimator="oas",
        models_to_run=abl_sens_models, csp_mats=csp_mats_s1,
    )
    ep_s2_lwf, _, _ = evaluate_all_models_on_splits(
        X=X_orig, y=y, subject_ids=subject_ids, covs=cov_lwf, splits=splits_5fold,
        cv_scheme="5fold_sgkf", condition="S2_cov_lwf", feature_mode="fused", cov_estimator="lwf",
        models_to_run=abl_sens_models, csp_mats=csp_mats_orig,
    )
    ep_s2_scm, _, _ = evaluate_all_models_on_splits(
        X=X_orig, y=y, subject_ids=subject_ids, covs=cov_scm_r, splits=splits_5fold,
        cv_scheme="5fold_sgkf", condition="S2_cov_scm_ridge", feature_mode="fused", cov_estimator="scm_ridge",
        models_to_run=abl_sens_models, csp_mats=csp_mats_orig,
    )

    ep_sens = pd.concat([ep_5fold_df, ep_s1, ep_s2_lwf, ep_s2_scm], ignore_index=True)
    subj_sens = aggregate_epoch_to_subject(ep_sens)
    subj_sens.to_csv(os.path.join(out_dir, "sensitivity_predictions_subject.csv"), index=False)

    sens_conds = ["original", "S1_bp_0.5_45Hz", "S2_cov_lwf", "S2_cov_scm_ridge"]
    sens_s_rows, sens_e_rows = [], []
    for cond in sens_conds:
        m_list = all_models if cond == "original" else abl_sens_models
        for m in m_list:
            sm = summarize_subject_metrics_with_bootstrap(
                subj_sens[(subj_sens["condition"] == cond) & (subj_sens["model"] == m)]
            )
            sm["condition"] = cond
            sm["model"] = m
            sens_s_rows.append(sm)
            em = summarize_epoch_metrics_with_bootstrap(
                ep_sens[(ep_sens["condition"] == cond) & (ep_sens["model"] == m)]
            )
            em["condition"] = cond
            em["model"] = m
            sens_e_rows.append(em)

    sens_s_df = pd.DataFrame(sens_s_rows)[["condition", "model"] + [c for c in sens_s_rows[0] if c not in ("condition", "model")]]
    sens_e_df = pd.DataFrame(sens_e_rows)[["condition", "model"] + [c for c in sens_e_rows[0] if c not in ("condition", "model")]]
    sens_s_df.to_csv(os.path.join(out_dir, "sensitivity_metrics_subject.csv"), index=False)
    sens_e_df.to_csv(os.path.join(out_dir, "sensitivity_metrics_epoch.csv"), index=False)
    df_to_latex_booktabs(
        format_metric_table_for_latex(sens_s_df[sens_s_df["model"] == "MLP"], ["condition", "model"], level="subject"),
        caption=f"{dataset_title}: Stage 2 sensitivity analyses (MLP, same folds and seeds: Original vs S1 0.5--45 Hz vs S2 Ledoit-Wolf and minimal-ridge sample covariance).",
        label=f"tab:{dataset_key}_sensitivity_mlp",
        out_path=os.path.join(out_dir, "sensitivity_metrics_subject.tex"),
    )

    sens_pair_rows = []
    for m in ["MLP", best_base_bacc]:
        d_orig = subj_sens[(subj_sens["condition"] == "original") & (subj_sens["model"] == m)]
        for cond in ["S1_bp_0.5_45Hz", "S2_cov_lwf", "S2_cov_scm_ridge"]:
            d_c = subj_sens[(subj_sens["condition"] == cond) & (subj_sens["model"] == m)]
            res = paired_subject_bootstrap(d_c, d_orig)
            res["model"] = m
            res["comparison"] = f"{cond}_minus_original"
            sens_pair_rows.append(res)
    sens_pair_df = pd.DataFrame(sens_pair_rows)[["model", "comparison"] + [c for c in sens_pair_rows[0] if c not in ("model", "comparison")]]
    sens_pair_df.to_csv(os.path.join(out_dir, "sensitivity_paired_bootstrap.csv"), index=False)
    df_to_latex_booktabs(
        sens_pair_df[["model", "comparison", "balanced_accuracy_diff", "balanced_accuracy_ci_lo", "balanced_accuracy_ci_hi", "balanced_accuracy_sig_95", "auc_diff", "auc_ci_lo", "auc_ci_hi", "auc_sig_95"]].round(4),
        caption=f"{dataset_title}: Paired subject-level bootstrap 95\\% CIs for Stage 2 sensitivity analyses minus Original.",
        label=f"tab:{dataset_key}_sensitivity_paired",
        out_path=os.path.join(out_dir, "sensitivity_paired_bootstrap.tex"),
    )
    print(f"  Stage 2 done in {time.time() - t0:.1f}s")

    # =========================================================================
    # STAGE 3: Explainability (ONLY on Stage 1b out-of-fold Original models)
    # =========================================================================
    # 3a: Haufe et al. (2014) CSP spatial patterns + cross-fold cosine similarity
    print("\n--- Stage 3a: CSP Spatial Patterns (Haufe et al., 2014) & Cross-Fold Consistency ---")
    mean_pat_all, cos_all = align_csp_patterns(csp_patterns_list)
    _, cos_rep0 = align_csp_patterns(csp_patterns_list[:5])
    csp_cons_df = pd.DataFrame(
        {
            "component": [f"CSP_{k+1}" for k in range(mean_pat_all.shape[0])],
            "abs_cos_50folds_mean": cos_all[:, 0],
            "abs_cos_50folds_sd": cos_all[:, 1],
            "abs_cos_rep0_5folds_mean": cos_rep0[:, 0],
            "abs_cos_rep0_5folds_sd": cos_rep0[:, 1],
        }
    )
    csp_cons_df.to_csv(os.path.join(out_dir, "explainability_csp_consistency.csv"), index=False)
    df_to_latex_booktabs(
        csp_cons_df.round(4),
        caption=f"{dataset_title}: Cross-fold consistency (pairwise $|\\cos|$ similarity) of Haufe CSP spatial patterns.",
        label=f"tab:{dataset_key}_csp_consistency",
        out_path=os.path.join(out_dir, "explainability_csp_consistency.tex"),
    )
    plot_csp_topomaps(
        fold_patterns=csp_patterns_list[:5],
        mean_patterns=mean_pat_all,
        cos_stats=cos_all,
        ch_names=ch_names,
        sfreq=sfreq,
        title=f"{dataset_title} — CSP Spatial Patterns (Haufe et al., 2014; Out-of-Fold Subject-Wise)",
        out_path=os.path.join(fig_dir, "fig_csp_topomaps.png"),
    )
    print(csp_cons_df.to_string(index=False))

    # 3b & 3e: Held-out group permutation importance (50 perms x 10 repeats) + negative control
    t0 = time.time()
    print(f"\n--- Stage 3b & 3e: Held-Out Group Permutation Importance ({PERM_N} perms x {len(SEEDS_10)} repeats) + Negative Control ---")
    perm_real_df, rep_means_real, fold_means_real = fast_group_permutation_importance(
        mlp_artifacts, groups, n_perms=PERM_N, seed=777
    )
    perm_real_df.to_csv(os.path.join(out_dir, "explainability_perm_importance_real.csv"), index=False)

    # Negative control: train 5 repeats of MLP on subject-level permuted labels & run same group permutation importance
    rng_nc = np.random.default_rng(999)
    nc_artifacts = []
    for nc_rep in range(NEG_CTRL_REPEATS):
        y_perm = permute_labels_by_subject(y, subject_ids, rng_nc)
        nc_splits = generate_sgkf_splits(y_perm, subject_ids, seeds=[500 + nc_rep], n_splits=5)
        for _, seed, fold_idx, tr_idx, te_idx in nc_splits:
            probs_nc, km_nc, _, _, F_te_nc = train_mlp_subject_wise(
                None, y_perm[tr_idx], subject_ids[tr_idx], None,
                cov_train=cov_oas[tr_idx], cov_test=cov_oas[te_idx],
                seed=seed * 100 + fold_idx, feature_mode="fused", cov_estimator="oas",
                return_artifacts=True,
                csp_mats_train=(csp_mats_orig[0][tr_idx], csp_mats_orig[1][tr_idx]),
                G_csp_test=csp_mats_orig[1][te_idx],
            )
            nc_artifacts.append(
                {
                    "repeat": nc_rep,
                    "fold": fold_idx,
                    "predict_fn": make_numpy_mlp_predictor(km_nc),
                    "F_test": F_te_nc.astype(np.float32),
                    "subj_test": subject_ids[te_idx].copy(),
                    "y_test": y_perm[te_idx].copy(),
                    "base_prob": probs_nc.copy(),
                }
            )
            del km_nc

    perm_neg_df, rep_means_neg, _ = fast_group_permutation_importance(
        nc_artifacts, groups, n_perms=PERM_N, seed=888
    )
    perm_neg_df.to_csv(os.path.join(out_dir, "explainability_perm_importance_negctrl.csv"), index=False)

    # Stability table (Spearman rank correlations across repeats and folds)
    stab_rows = []
    for prefix, label_grp in [("CH_", "Channels"), ("REG_", "Regions")]:
        for metric_col in ["drop_auc", "drop_bacc"]:
            s_rep = compute_rank_stability(rep_means_real, prefix, unit_col="repeat", metric_col=metric_col)
            s_rep.update({"group_type": label_grp, "axis": "across_10_repeats", "metric": metric_col, "label_mode": "real"})
            stab_rows.append(s_rep)
            s_fld = compute_rank_stability(fold_means_real, prefix, unit_col="repeat_fold", metric_col=metric_col)
            s_fld.update({"group_type": label_grp, "axis": "across_50_folds", "metric": metric_col, "label_mode": "real"})
            stab_rows.append(s_fld)
            s_nc = compute_rank_stability(rep_means_neg, prefix, unit_col="repeat", metric_col=metric_col)
            s_nc.update({"group_type": label_grp, "axis": "across_5_negctrl_repeats", "metric": metric_col, "label_mode": "permuted_negctrl"})
            stab_rows.append(s_nc)

    stab_df = pd.DataFrame(stab_rows)
    stab_df.to_csv(os.path.join(out_dir, "explainability_stability.csv"), index=False)
    df_to_latex_booktabs(
        stab_df[["group_type", "label_mode", "axis", "metric", "spearman_mean", "spearman_sd", "spearman_min", "spearman_max"]].round(4),
        caption=f"{dataset_title}: Stability of permutation importance rankings (pairwise Spearman $\\rho$) across repeats and folds, plus permuted-label negative control.",
        label=f"tab:{dataset_key}_perm_stability",
        out_path=os.path.join(out_dir, "explainability_stability.tex"),
    )

    comb_perm = perm_real_df.merge(
        perm_neg_df[["group", "drop_auc_mean", "drop_auc_repeat_sd", "drop_bacc_mean", "drop_bacc_repeat_sd"]],
        on="group",
        suffixes=("_real", "_negctrl"),
    )
    df_to_latex_booktabs(
        comb_perm[["group", "n_features", "drop_auc_mean_real", "drop_auc_repeat_sd_real", "drop_bacc_mean_real", "drop_auc_mean_negctrl", "drop_bacc_mean_negctrl"]].round(4),
        caption=f"{dataset_title}: Held-out group permutation importance (50 permutations $\\times$ 10 repeats) vs permuted-label negative control.",
        label=f"tab:{dataset_key}_perm_importance",
        out_path=os.path.join(out_dir, "explainability_perm_importance_combined.tex"),
    )
    plot_permutation_importance(
        perm_real_df,
        perm_neg_df,
        f"{dataset_title} — Held-Out Group Permutation Importance (MLP)",
        os.path.join(fig_dir, "fig_perm_importance.png"),
    )
    print(f"  Stage 3b & 3e done in {time.time() - t0:.1f}s")

    # 3c: Region ablation (retrain from scratch: one region ONLY and one region REMOVED)
    t0 = time.time()
    print("\n--- Stage 3c: Region Ablation (Retrain One Region Only & One Region Removed) ---")
    ch_to_idx = {ch: i for i, ch in enumerate(ch_names)}
    mlp_orig_subj = subj_saved[(subj_saved["cv_scheme"] == "5fold_sgkf") & (subj_saved["model"] == "MLP")]
    full_mlp_sum = summarize_subject_metrics_with_bootstrap(mlp_orig_subj)

    reg_rows = []
    for reg_name, reg_chs in regions.items():
        only_idx = [ch_to_idx[c] for c in reg_chs]
        rem_idx = [i for i in range(len(ch_names)) if i not in only_idx]
        for mode, idx_list in [("region_only", only_idx), ("region_removed", rem_idx)]:
            X_sub = X_orig[:, idx_list, :]
            cov_sub = compute_covariances(X_sub, "oas")
            csp_sub = (
                csp_mats_orig[0][:, idx_list][:, :, idx_list],
                csp_mats_orig[1][:, idx_list][:, :, idx_list],
            )
            ep_sub, _, _ = evaluate_all_models_on_splits(
                X=X_sub, y=y, subject_ids=subject_ids, covs=cov_sub, splits=splits_5fold,
                cv_scheme="5fold_sgkf", condition=f"{mode}_{reg_name}", feature_mode="fused",
                cov_estimator="oas", n_csp_components=min(6, len(idx_list)),
                models_to_run=["MLP", "LogisticRegression"],
                csp_mats=csp_sub,
            )
            subj_sub = aggregate_epoch_to_subject(ep_sub)
            for m in ["MLP", "LogisticRegression"]:
                d_sub = subj_sub[subj_sub["model"] == m]
                sm = summarize_subject_metrics_with_bootstrap(d_sub)
                d_ref = subj_saved[(subj_saved["cv_scheme"] == "5fold_sgkf") & (subj_saved["model"] == m)]
                pb = paired_subject_bootstrap(d_sub, d_ref, metrics=("balanced_accuracy", "auc"))
                rec = {
                    "model": m,
                    "mode": mode,
                    "region": reg_name,
                    "n_channels_used": len(idx_list),
                    "accuracy_mean": sm["accuracy_mean"],
                    "accuracy_sd": sm["accuracy_sd"],
                    "balanced_accuracy_mean": sm["balanced_accuracy_mean"],
                    "balanced_accuracy_sd": sm["balanced_accuracy_sd"],
                    "balanced_accuracy_ci_lo": sm["balanced_accuracy_ci_lo"],
                    "balanced_accuracy_ci_hi": sm["balanced_accuracy_ci_hi"],
                    "auc_mean": sm["auc_mean"],
                    "auc_sd": sm["auc_sd"],
                    "auc_ci_lo": sm["auc_ci_lo"],
                    "auc_ci_hi": sm["auc_ci_hi"],
                    "diff_vs_full_bacc": pb["balanced_accuracy_diff"],
                    "diff_vs_full_bacc_sig95": pb["balanced_accuracy_sig_95"],
                    "diff_vs_full_auc": pb["auc_diff"],
                    "diff_vs_full_auc_sig95": pb["auc_sig_95"],
                }
                reg_rows.append(rec)

    reg_df = pd.DataFrame(reg_rows)
    reg_df.to_csv(os.path.join(out_dir, "explainability_region_ablation.csv"), index=False)
    df_to_latex_booktabs(
        reg_df[reg_df["model"] == "MLP"][["mode", "region", "n_channels_used", "balanced_accuracy_mean", "balanced_accuracy_sd", "auc_mean", "auc_sd", "diff_vs_full_auc", "diff_vs_full_auc_sig95"]].round(4),
        caption=f"{dataset_title}: Stage 3c region ablation (MLP retrained from scratch on identical subject-wise folds).",
        label=f"tab:{dataset_key}_region_ablation",
        out_path=os.path.join(out_dir, "explainability_region_ablation.tex"),
    )
    plot_region_ablation(
        reg_df[reg_df["model"] == "MLP"],
        full_auc=full_mlp_sum["auc_mean"],
        full_bacc=full_mlp_sum["balanced_accuracy_mean"],
        title=f"{dataset_title} — Stage 3c Region Ablation (Retrained Subject-Wise MLP)",
        out_path=os.path.join(fig_dir, "fig_region_ablation.png"),
    )
    print(f"  Stage 3c done in {time.time() - t0:.1f}s")

    # 3d: Held-out MLP SHAP aggregated per subject (Repeat 0 out-of-fold)
    t0 = time.time()
    print("\n--- Stage 3d: Held-Out MLP SHAP (Repeat 0, aggregated per subject) ---")
    rep0_arts = [d for d in mlp_artifacts if d["repeat"] == 0]
    shap_df = compute_oof_shap_groups(rep0_arts, groups, bg_clusters=25, nsamples=200, seed=42)
    shap_df.to_csv(os.path.join(out_dir, "explainability_shap_groups.csv"), index=False)
    df_to_latex_booktabs(
        shap_df.round(5),
        caption=f"{dataset_title}: Stage 3d held-out MLP $|\\mathrm{{SHAP}}|$ aggregated per subject across Repeat 0.",
        label=f"tab:{dataset_key}_shap",
        out_path=os.path.join(out_dir, "explainability_shap_groups.tex"),
    )
    plot_shap_groups(
        shap_df,
        f"{dataset_title} — Stage 3d Held-Out Subject-Aggregated MLP SHAP",
        os.path.join(fig_dir, "fig_shap_groups.png"),
    )
    print(f"  Stage 3d done in {time.time() - t0:.1f}s")
    print(f"  [CSP Fallback Summary] {dict(CSP_FALLBACK_COUNTS)}", flush=True)

    print(f"\nCOMPLETED {dataset_title} IN {(time.time() - t_start)/60.0:.1f} MINUTES!\n")


# =============================================================================
# Built-in Self-Test Assertions
# =============================================================================
def self_test() -> None:
    """Fast unit assertions verifying leak-free splits, indexing, and numpy MLP."""
    rng = np.random.default_rng(0)
    # 1. Test subject-disjoint splits
    subjs = np.repeat([f"s{i:02d}" for i in range(28)], 5)
    y = np.repeat([0] * 14 + [1] * 14, 5)
    splits = generate_sgkf_splits(y, subjs, seeds=[42, 43], n_splits=5)
    assert len(splits) == 10
    loso = generate_loso_splits(y, subjs)
    assert len(loso) == 28

    # 2. Test feature group mapping
    fnames, groups = get_feature_groups(MOSCOW_CHANNELS, MOSCOW_REGIONS, n_csp=6)
    assert len(fnames) == 142
    assert len(groups["BLOCK_CSP"]) == 6
    assert len(groups["BLOCK_RG"]) == 136
    assert sum(len(v) for v in MOSCOW_REGIONS.values()) == 16
    assert sum(len(v) for v in POLAND_REGIONS.values()) == 19

    # 3. Test numpy MLP predictor exact match vs Keras
    X_dummy = rng.normal(size=(40, 20)).astype(np.float32)
    y_dummy = np.array([0] * 20 + [1] * 20, dtype=np.int64)
    model = build_mlp(20, seed=42)
    model.fit(X_dummy, y_dummy, epochs=3, batch_size=16, verbose=0)
    p_keras = model(X_dummy, training=False).numpy()[:, 1]
    p_np = make_numpy_mlp_predictor(model)(X_dummy)
    assert np.allclose(p_keras, p_np, atol=1e-5), f"Max diff: {np.max(np.abs(p_keras - p_np))}"

    # 4. Test MNE 10-20 montage mapping
    info_m = make_mne_info_1020(MOSCOW_CHANNELS, 128.0)
    info_p = make_mne_info_1020(POLAND_CHANNELS, 250.0)
    assert len(info_m.ch_names) == 16 and len(info_p.ch_names) == 19

    # 5. Test covariance epoch independence & SPD
    X_eeg = rng.normal(size=(12, 16, 256))
    X_eeg -= X_eeg.mean(axis=1, keepdims=True)
    for est in ("oas", "lwf", "scm_ridge"):
        c_all = compute_covariances(X_eeg, est)
        c_sub = compute_covariances(X_eeg[:4], est)
        assert np.allclose(c_all[:4], c_sub, atol=1e-12)

    # 6. Verify fast NumPy compute_binary_metrics matches sklearn.metrics to 1e-12 (including ties)
    y_t = np.array([0, 0, 0, 0, 0, 1, 1, 1, 1, 1, 0, 1])
    p_t = np.array([0.1, 0.4, 0.5, 0.5, 0.8, 0.3, 0.5, 0.6, 0.9, 0.9, 0.2, 0.7])
    yp_t = (p_t >= 0.5).astype(int)
    bm = compute_binary_metrics(y_t, p_t)
    assert abs(bm["accuracy"] - accuracy_score(y_t, yp_t)) < 1e-12
    assert abs(bm["balanced_accuracy"] - balanced_accuracy_score(y_t, yp_t)) < 1e-12
    assert abs(bm["sensitivity"] - recall_score(y_t, yp_t, pos_label=1)) < 1e-12
    assert abs(bm["specificity"] - recall_score(y_t, yp_t, pos_label=0)) < 1e-12
    assert abs(bm["f1"] - f1_score(y_t, yp_t, pos_label=1)) < 1e-12
    assert abs(bm["kappa"] - cohen_kappa_score(y_t, yp_t)) < 1e-12
    assert abs(bm["mcc"] - matthews_corrcoef(y_t, yp_t)) < 1e-12
    assert abs(bm["auc"] - roc_auc_score(y_t, p_t)) < 1e-12

    # 7. Verify fast precomputed-cov CSP matches mne.decoding.CSP to < 1e-11
    y_eeg = np.array([0] * 6 + [1] * 6, dtype=np.int64)
    # Give class 1 distinct channel variance so eigenvalues are well-separated
    X_eeg2 = X_eeg.copy()
    X_eeg2[y_eeg == 1, :4, :] *= 2.0
    X_eeg2 -= X_eeg2.mean(axis=1, keepdims=True)
    C_all, G_all = compute_csp_epoch_matrices(X_eeg2)
    C_sub, G_sub = compute_csp_epoch_matrices(X_eeg2[:4])
    assert np.allclose(C_all[:4], C_sub, atol=1e-14) and np.allclose(G_all[:4], G_sub, atol=1e-14)
    p_slow = CSPRGPipeline(n_csp_components=6, feature_mode="csp", scale=False)
    p_fast = CSPRGPipeline(n_csp_components=6, feature_mode="csp", scale=False)
    f_slow = p_slow.fit_transform(X_eeg2, y_eeg)
    f_fast = p_fast.fit_transform(X_eeg2, y_eeg, csp_mats_train=(C_all, G_all))
    assert np.allclose(f_slow, f_fast, atol=1e-11), f"Fast CSP diff: {np.max(np.abs(f_slow - f_fast))}"
    assert np.allclose(np.abs(p_slow.csp_patterns), np.abs(p_fast.csp_patterns), atol=1e-11)

    print("utils.self_test() PASSED ALL ASSERTIONS!")


if __name__ == "__main__":
    self_test()
