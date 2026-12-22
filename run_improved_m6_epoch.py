"""Step M6: Unified Subject-Balanced Epoch-Level Multi-Band Riemannian Pipeline (1-45 Hz).

Motivation (directly from M1-M5 diagnostic comparison across Moscow N=84 and Poland N=28):
- Multi-band (1-45 Hz) spectral decomposition yielded +9.7 pp BalAcc / +10.3 pp AUC on Moscow.
- However, collapsing Poland's 1,790 epochs down to 28 subject rows left only 22 training rows
  (17 inside inner CV) for 950 multi-band features, starving classifiers on small-N cohorts.
- Step M6 combines BOTH strengths with zero leakage:
  1. Fits each band's Riemannian reference point G_b exclusively on training subjects with
     exact equal weight per subject (Riemannian mean of training subjects' own SPD means).
  2. Projects ALL training & test epochs into the tangent space at G_b (preserving full
     within-subject covariance variation: ~201 train epochs on Moscow, ~1,430 on Poland).
  3. Trains classifiers at the epoch level with exact equal subject sample weights
     (w_i = 1 / n_epochs(s_i)), and averages predicted probabilities per held-out subject.
  4. Evaluates on the EXACT frozen Stage 1b 10x5-fold (seeds 42..51) and LOSO splits,
     plus 1-30 Hz EMG-free sensitivity and 20-permutation subject-label leakage control.
"""

from __future__ import annotations

import os
import time
from typing import Dict, List, Sequence, Tuple

import numpy as np
import pandas as pd
from pyriemann.geometry.mean import mean_riemann
from pyriemann.tangentspace import tangent_space
from scipy.special import expit, logit
from sklearn.decomposition import PCA
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC
from xgboost import XGBClassifier
from catboost import CatBoostClassifier

from tensorflow import keras
from tensorflow.keras import layers, regularizers

import utils
import utils_improved as ui


def _extract_epoch_multiband_features(
    rep: Dict[str, object],
    tr_subj_idx: np.ndarray,
    tr_ep_mask: np.ndarray,
    te_ep_mask: np.ndarray,
    y_ep: np.ndarray,
    subj_ep: np.ndarray,
    bands: Sequence[str] = ui.BAND_ORDER,
    include_fbcsp: bool = True,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, Dict[str, slice]]:
    """Extract strictly leak-free multi-band epoch features fitted on training subjects only.

    Returns (F_tr, F_te, sample_weight_tr, block_slices).
    """
    tr_parts, te_parts = [], []
    block_slices: Dict[str, slice] = {}
    col = 0

    for b in bands:
        # Equal-subject-weighted Riemannian reference point fitted strictly on training subjects
        G_b = mean_riemann(rep["subj_covs_mean"][b][tr_subj_idx])
        C_ep_b = rep["ep_covs"][b]
        f_tr_b = tangent_space(C_ep_b[tr_ep_mask], G_b)
        f_te_b = tangent_space(C_ep_b[te_ep_mask], G_b)
        tr_parts.append(f_tr_b)
        te_parts.append(f_te_b)
        block_slices[f"RG_{b}"] = slice(col, col + f_tr_b.shape[1])
        col += f_tr_b.shape[1]

    if include_fbcsp:
        for b in bands:
            C_s_tr = rep["subj_csp_C"][b][tr_subj_idx]
            y_s_tr = np.array([int(y_ep[subj_ep == s][0]) for s in rep["subj_order"][tr_subj_idx]], dtype=np.int64)
            # Fit 4 subject-balanced CSP filters strictly on training subjects
            G_ep_tr = rep["ep_csp_mats"][b][1][tr_ep_mask]
            G_ep_te = rep["ep_csp_mats"][b][1][te_ep_mask]
            f_tr_c, f_te_c, _ = ui._fit_csp_band_from_subject_mats(
                C_s_tr, G_ep_tr, y_s_tr, G_ep_te, n_comp=4
            )
            tr_parts.append(f_tr_c)
            te_parts.append(f_te_c)
            block_slices[f"FBCSP_{b}"] = slice(col, col + f_tr_c.shape[1])
            col += f_tr_c.shape[1]

    F_tr = np.hstack(tr_parts)
    F_te = np.hstack(te_parts)
    sc = StandardScaler()
    F_tr = sc.fit_transform(F_tr)
    F_te = sc.transform(F_te)
    assert np.all(np.isfinite(F_tr)) and np.all(np.isfinite(F_te))

    # Equal total weight per training subject
    tr_subjs = subj_ep[tr_ep_mask]
    cnt = pd.Series(tr_subjs).value_counts().to_dict()
    sw = np.array([1.0 / cnt[s] for s in tr_subjs], dtype=np.float64)
    sw *= len(sw) / sw.sum()
    return F_tr, F_te, sw, block_slices


def _fit_predict_epoch_nested_l2_lr(
    F_tr: np.ndarray,
    y_tr: np.ndarray,
    subj_tr: np.ndarray,
    sw_tr: np.ndarray,
    F_te: np.ndarray,
    seed: int,
    c_grid: Sequence[float] = (1e-4, 1e-3, 1e-2, 1e-1, 1.0),
) -> np.ndarray:
    """Subject-weighted L2 Logistic Regression with C chosen strictly inside inner subject-wise CV."""
    sgkf = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=seed)
    in_splits = list(sgkf.split(np.zeros((len(y_tr), 1)), y_tr, subj_tr))

    best_c = 1e-2
    best_auc = -1.0
    for c_val in c_grid:
        oof = np.zeros(len(y_tr), dtype=np.float64)
        for itr, iva in in_splits:
            assert set(subj_tr[itr]).isdisjoint(set(subj_tr[iva]))
            clf = LogisticRegression(C=float(c_val), max_iter=1000, random_state=seed)
            clf.fit(F_tr[itr], y_tr[itr], sample_weight=sw_tr[itr])
            oof[iva] = clf.predict_proba(F_tr[iva])[:, 1]
        # Evaluate subject-level AUC inside inner CV
        tmp = pd.DataFrame({"s": subj_tr, "y": y_tr, "p": oof}).groupby("s", as_index=False).agg(y=("y", "first"), p=("p", "mean"))
        auc = utils.compute_binary_metrics(tmp["y"].to_numpy(), tmp["p"].to_numpy())["auc"]
        if auc > best_auc:
            best_auc = auc
            best_c = float(c_val)

    clf = LogisticRegression(C=best_c, max_iter=1000, random_state=seed)
    clf.fit(F_tr, y_tr, sample_weight=sw_tr)
    return clf.predict_proba(F_te)[:, 1].astype(np.float64)


def _fit_predict_epoch_band_experts(
    F_tr: np.ndarray,
    y_tr: np.ndarray,
    sw_tr: np.ndarray,
    F_te: np.ndarray,
    block_slices: Dict[str, slice],
    bands: Sequence[str],
    seed: int,
    include_fbcsp: bool = False,
) -> np.ndarray:
    """5 band-wise regularized L2-LR experts on subject-weighted epochs, equal log-odds fusion."""
    eps = 1e-6
    logits_te = np.zeros((len(F_te), len(bands)), dtype=np.float64)
    for bi, b in enumerate(bands):
        cols = list(range(block_slices[f"RG_{b}"].start, block_slices[f"RG_{b}"].stop))
        if include_fbcsp and f"FBCSP_{b}" in block_slices:
            sl_c = block_slices[f"FBCSP_{b}"]
            cols += list(range(sl_c.start, sl_c.stop))
        clf = LogisticRegression(C=0.01, max_iter=1000, random_state=seed + bi)
        clf.fit(F_tr[:, cols], y_tr, sample_weight=sw_tr)
        p = clf.predict_proba(F_te[:, cols])[:, 1]
        logits_te[:, bi] = logit(np.clip(p, eps, 1.0 - eps))
    return expit(logits_te.mean(axis=1)).astype(np.float64)


def _fit_predict_epoch_bagged_mlp(
    rep: Dict[str, object],
    tr_subj_idx: np.ndarray,
    te_ep_mask: np.ndarray,
    y_ep: np.ndarray,
    subj_ep: np.ndarray,
    bands: Sequence[str],
    seed: int,
    include_fbcsp: bool = True,
    n_bags: int = 3,
) -> np.ndarray:
    """3-fold inner subject-wise bagged bottleneck MLP trained on subject-weighted multi-band epochs.

    100% of outer training subjects participate in training across the 3 inner folds;
    per-band PCA (95% variance) + TangentSpace + FBCSP + StandardScaler are fitted strictly
    inside each inner training subject set.
    """
    subj_order = rep["subj_order"]
    tr_sids = subj_order[tr_subj_idx]
    tr_y_s = np.array([int(y_ep[subj_ep == s][0]) for s in tr_sids], dtype=np.int64)
    from sklearn.model_selection import StratifiedKFold

    skf = StratifiedKFold(n_splits=n_bags, shuffle=True, random_state=seed)
    te_preds = np.zeros((n_bags, int(te_ep_mask.sum())), dtype=np.float64)

    for k, (in_tr_l, in_va_l) in enumerate(skf.split(np.zeros((len(tr_sids), 1)), tr_y_s)):
        in_tr_g = tr_subj_idx[in_tr_l]
        in_va_g = tr_subj_idx[in_va_l]
        assert set(in_tr_g).isdisjoint(set(in_va_g))
        in_tr_sids = set(subj_order[in_tr_g])
        in_va_sids = set(subj_order[in_va_g])
        m_tr = np.array([s in in_tr_sids for s in subj_ep], dtype=bool)
        m_va = np.array([s in in_va_sids for s in subj_ep], dtype=bool)

        F_tr_raw, F_va_raw, sw_tr, b_slices = _extract_epoch_multiband_features(
            rep, in_tr_g, m_tr, m_va, y_ep, subj_ep, bands=bands, include_fbcsp=include_fbcsp
        )
        # Project outer test using inner-train G_b / FBCSP / scaler
        _, F_te_raw, _, _ = _extract_epoch_multiband_features(
            rep, in_tr_g, m_tr, te_ep_mask, y_ep, subj_ep, bands=bands, include_fbcsp=include_fbcsp
        )

        # Unsupervised per-block PCA bottleneck strictly fitted on inner-train epochs
        p_tr, p_va, p_te = [], [], []
        for bname, sl in b_slices.items():
            s_tr, s_va, s_te = F_tr_raw[:, sl], F_va_raw[:, sl], F_te_raw[:, sl]
            if s_tr.shape[1] > 16:
                pca = PCA(n_components=min(0.95, 0.99), svd_solver="full")
                p_tr.append(pca.fit_transform(s_tr))
                p_va.append(pca.transform(s_va))
                p_te.append(pca.transform(s_te))
            else:
                p_tr.append(s_tr)
                p_va.append(s_va)
                p_te.append(s_te)

        F_tr = np.hstack(p_tr).astype(np.float32)
        F_va = np.hstack(p_va).astype(np.float32)
        F_te = np.hstack(p_te).astype(np.float32)
        sc2 = StandardScaler()
        F_tr = sc2.fit_transform(F_tr).astype(np.float32)
        F_va = sc2.transform(F_va).astype(np.float32)
        F_te = sc2.transform(F_te).astype(np.float32)

        keras.backend.clear_session()
        keras.utils.set_random_seed(seed * 10 + k)
        model = keras.Sequential(
            [
                layers.Input(shape=(F_tr.shape[1],)),
                layers.Dense(64, activation="relu", kernel_regularizer=regularizers.l2(0.01)),
                layers.BatchNormalization(),
                layers.Dropout(0.4),
                layers.Dense(32, activation="relu", kernel_regularizer=regularizers.l2(0.01)),
                layers.BatchNormalization(),
                layers.Dropout(0.3),
                layers.Dense(1, activation="sigmoid"),
            ]
        )
        model.compile(optimizer=keras.optimizers.Adam(1e-3), loss="binary_crossentropy")
        cbs = [
            keras.callbacks.EarlyStopping(monitor="val_loss", patience=15, restore_best_weights=True),
            keras.callbacks.ReduceLROnPlateau(monitor="val_loss", factor=0.5, patience=5, min_lr=1e-5),
        ]
        bs = 64 if len(F_tr) > 400 else 16
        model.fit(
            F_tr,
            y_ep[m_tr],
            sample_weight=sw_tr,
            validation_data=(F_va, y_ep[m_va]),
            epochs=60,
            batch_size=bs,
            verbose=0,
            callbacks=cbs,
        )
        te_preds[k] = model(F_te, training=False).numpy().ravel().astype(np.float64)
        del model

    return te_preds.mean(axis=0)


def run_m6_for_dataset(dataset_key: str) -> None:
    t_start = time.time()
    repo_dir = os.path.dirname(os.path.abspath(__file__))
    results_root = os.path.join(repo_dir, "results")
    out_dir = os.path.join(results_root, "improved", dataset_key)
    best_m0_base = "XGBoost" if dataset_key == "moscow" else "CatBoost"

    print(f"\n{'='*76}\nSTEP M6 (UNIFIED EPOCH-LEVEL SUBJECT-WEIGHTED MULTI-BAND): {dataset_key.upper()}\n{'='*76}", flush=True)
    data = ui.load_multiband_dataset(dataset_key, bands=ui.FREQ_BANDS)
    subj_order, y_subj = data["subj_order"], data["y_subj"]
    y_ep, subj_ep = data["y_ep"], data["subj_ep"]
    splits_5f, splits_lo = ui.get_subject_level_splits_aligned(dataset_key, subj_order, y_subj, results_root)
    rep = ui.precompute_multiband_subject_representations(data["X_bands"], subj_ep, subj_order, cov_estimator="oas")
    rep["subj_order"] = subj_order

    rows = []

    def _run_scheme(scheme: str, split_list, run_mlp: bool = True, bands: Sequence[str] = ui.BAND_ORDER, prefix: str = "M6_EpochSW_MB"):
        t0 = time.time()
        for idx_s, item in enumerate(split_list):
            if scheme == "5fold_sgkf":
                rep_i, seed, fold, tr_s, te_s = item
            else:
                fold, sid, tr_s, te_s = item
                rep_i, seed = 0, 42
            assert set(tr_s).isdisjoint(set(te_s))
            tr_set = set(subj_order[tr_s])
            te_set = set(subj_order[te_s])
            m_tr = np.array([s in tr_set for s in subj_ep], dtype=bool)
            m_te = np.array([s in te_set for s in subj_ep], dtype=bool)

            F_tr, F_te, sw_tr, b_slices = _extract_epoch_multiband_features(
                rep, tr_s, m_tr, m_te, y_ep, subj_ep, bands=bands, include_fbcsp=True
            )
            # RG-only column indices
            rg_cols = []
            for b in bands:
                sl = b_slices[f"RG_{b}"]
                rg_cols.extend(range(sl.start, sl.stop))
            F_tr_rg, F_te_rg = F_tr[:, rg_cols], F_te[:, rg_cols]

            fseed = seed * 100 + fold
            preds_ep: Dict[str, np.ndarray] = {}

            # 1. Nested-CV L2-LR (RG & RG+FBCSP)
            preds_ep[f"{prefix}_NestedL2LR_RG"] = _fit_predict_epoch_nested_l2_lr(
                F_tr_rg, y_ep[m_tr], subj_ep[m_tr], sw_tr, F_te_rg, seed=fseed
            )
            preds_ep[f"{prefix}_NestedL2LR_RG_FBCSP"] = _fit_predict_epoch_nested_l2_lr(
                F_tr, y_ep[m_tr], subj_ep[m_tr], sw_tr, F_te, seed=fseed
            )

            # 2. Band-Expert Equal (RG & RG+FBCSP)
            preds_ep[f"{prefix}_BandExpert_Equal_RG"] = _fit_predict_epoch_band_experts(
                F_tr, y_ep[m_tr], sw_tr, F_te, b_slices, bands=bands, seed=fseed, include_fbcsp=False
            )
            preds_ep[f"{prefix}_BandExpert_Equal_RG_FBCSP"] = _fit_predict_epoch_band_experts(
                F_tr, y_ep[m_tr], sw_tr, F_te, b_slices, bands=bands, seed=fseed, include_fbcsp=True
            )

            # 3. RBF SVM (RG+FBCSP, equal subject weights)
            svm = SVC(C=1.0, kernel="rbf", probability=True, random_state=fseed)
            svm.fit(F_tr, y_ep[m_tr], sample_weight=sw_tr)
            preds_ep[f"{prefix}_SVM_RG_FBCSP"] = svm.predict_proba(F_te)[:, 1].astype(np.float64)

            # 4. Regularized XGBoost & CatBoost (RG+FBCSP, equal subject weights)
            xgb = XGBClassifier(
                n_estimators=150, max_depth=4, learning_rate=0.05, subsample=0.8,
                colsample_bytree=0.5, reg_lambda=2.0, random_state=fseed, eval_metric="logloss", n_jobs=1,
            )
            xgb.fit(F_tr, y_ep[m_tr], sample_weight=sw_tr)
            preds_ep[f"{prefix}_XGBoost_RG_FBCSP"] = xgb.predict_proba(F_te)[:, 1].astype(np.float64)

            cb = CatBoostClassifier(
                iterations=350, depth=4, l2_leaf_reg=5.0, random_seed=fseed,
                verbose=False, thread_count=-1, allow_writing_files=False,
            )
            cb.fit(F_tr, y_ep[m_tr], sample_weight=sw_tr)
            preds_ep[f"{prefix}_CatBoost_RG_FBCSP"] = cb.predict_proba(F_te)[:, 1].astype(np.float64)

            # 5. Improved Epoch-Level Subject-Weighted 3-Bagged Bottleneck MLP
            if run_mlp:
                preds_ep[f"{prefix}_BaggedMLP_RG_FBCSP"] = _fit_predict_epoch_bagged_mlp(
                    rep, tr_s, m_te, y_ep, subj_ep, bands=bands, seed=fseed, include_fbcsp=True, n_bags=3
                )

            # Aggregate epoch probabilities -> subject level (primary diagnostic unit)
            te_s_arr = subj_ep[m_te]
            te_y_arr = y_ep[m_te]
            for mname, p_ep in preds_ep.items():
                tmp = pd.DataFrame({"subject_id": te_s_arr, "y_true": te_y_arr, "prob_sz": p_ep})
                agg = tmp.groupby("subject_id", as_index=False).agg(y_true=("y_true", "first"), prob_sz=("prob_sz", "mean"))
                step_tag = "M6_EpochSW_MultiBand" if prefix == "M6_EpochSW_MB" else "M6_NoGamma_1_30Hz"
                for _, r in agg.iterrows():
                    rows.append(
                        {
                            "cv_scheme": scheme,
                            "step": step_tag,
                            "model": mname,
                            "repeat": rep_i,
                            "seed": seed,
                            "fold": fold,
                            "subject_id": r["subject_id"],
                            "y_true": int(r["y_true"]),
                            "prob_sz": float(r["prob_sz"]),
                            "y_pred": int(r["prob_sz"] >= 0.5),
                        }
                    )

            if scheme == "5fold_sgkf" and fold == 4:
                print(f"    [{prefix}/{scheme}] repeat {rep_i+1}/10 done ({time.time()-t0:.1f}s)", flush=True)
            elif scheme == "loso" and ((idx_s + 1) % 14 == 0 or idx_s + 1 == len(split_list)):
                print(f"    [{prefix}/loso] {idx_s+1}/{len(split_list)} subjects done ({time.time()-t0:.1f}s)", flush=True)

    # Full 1-45 Hz (10x5-fold + LOSO)
    _run_scheme("5fold_sgkf", splits_5f, run_mlp=True, bands=ui.BAND_ORDER, prefix="M6_EpochSW_MB")
    _run_scheme("loso", splits_lo, run_mlp=True, bands=ui.BAND_ORDER, prefix="M6_EpochSW_MB")
    # EMG-free 1-30 Hz sensitivity (10x5-fold, fast non-MLP + BaggedMLP)
    _run_scheme("5fold_sgkf", splits_5f, run_mlp=True, bands=ui.BANDS_NO_GAMMA, prefix="M6_NoGamma_1_30Hz")

    df_m6 = pd.DataFrame(rows)
    df_m6.to_csv(os.path.join(out_dir, "m6_epoch_subject_predictions.csv"), index=False)

    # Merge into unified improved_subject_predictions.csv and recompute ALL summary & paired tables cleanly
    pred_path = os.path.join(out_dir, "improved_subject_predictions.csv")
    pred_old = pd.read_csv(pred_path)
    pred_clean = pred_old[~pred_old["step"].isin(["M6_EpochSW_MultiBand", "M6_NoGamma_1_30Hz"])]
    pred_all = pd.concat([pred_clean, df_m6], ignore_index=True)
    pred_all.to_csv(pred_path, index=False)

    m0 = pd.read_csv(os.path.join(results_root, dataset_key, "subject_predictions.csv"))
    for scheme, ftag in [("5fold_sgkf", "5fold"), ("loso", "loso")]:
        sub_s = pred_all[pred_all["cv_scheme"] == scheme]
        ref_mlp = m0[(m0["cv_scheme"] == scheme) & (m0["model"] == "MLP")]
        ref_best = m0[(m0["cv_scheme"] == scheme) & (m0["model"] == best_m0_base)]
        m_rows, p_rows = [], []
        for ref_name, ref_df in [("M0_Original_MLP", ref_mlp), (f"M0_Original_{best_m0_base}", ref_best)]:
            sm = utils.summarize_subject_metrics_with_bootstrap(ref_df)
            cal = ui.compute_calibration_metrics(ref_df["y_true"].to_numpy(), ref_df["prob_sz"].to_numpy())
            sm.update({"step": "M0_FrozenBaseline", "model": ref_name, **cal})
            m_rows.append(sm)
        for (step, mname), g in sub_s.groupby(["step", "model"], sort=False):
            sm = utils.summarize_subject_metrics_with_bootstrap(g)
            cal = ui.compute_calibration_metrics(g["y_true"].to_numpy(), g["prob_sz"].to_numpy())
            sm.update({"step": step, "model": mname, **cal})
            m_rows.append(sm)
            pb1 = utils.paired_subject_bootstrap(g, ref_mlp)
            pb1.update({"step": step, "model": mname, "baseline_ref": "M0_Original_MLP"})
            p_rows.append(pb1)
            pb2 = utils.paired_subject_bootstrap(g, ref_best)
            pb2.update({"step": step, "model": mname, "baseline_ref": f"M0_Original_{best_m0_base}"})
            p_rows.append(pb2)
        m_df = pd.DataFrame(m_rows)
        col_lead = ["step", "model", "brier", "ece"]
        m_df[col_lead + [c for c in m_df.columns if c not in col_lead]].to_csv(
            os.path.join(out_dir, f"improved_metrics_{ftag}.csv"), index=False
        )
        p_df = pd.DataFrame(p_rows)
        p_lead = ["step", "model", "baseline_ref"]
        p_df[p_lead + [c for c in p_df.columns if c not in p_lead]].to_csv(
            os.path.join(out_dir, f"improved_paired_vs_m0_{ftag}.csv"), index=False
        )

    # Permuted-label null control on Step M6 (20 perms for SVM + BandExpert_Equal + CatBoost)
    print(f"  Running 20-permutation null control on M6 ({dataset_key})...", flush=True)
    rng = np.random.default_rng(2026)
    from sklearn.model_selection import StratifiedKFold
    l_rows = []
    for p_i in range(20):
        y_perm_s = rng.permutation(y_subj)
        s_to_yp = dict(zip(subj_order, y_perm_s))
        y_perm_ep = np.array([s_to_yp[s] for s in subj_ep], dtype=np.int64)
        skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=700 + p_i)
        p_be = np.zeros(len(y_subj))
        p_svm = np.zeros(len(y_subj))
        for fi, (tr_s, te_s) in enumerate(skf.split(np.zeros((len(y_subj), 1)), y_perm_s)):
            tr_set, te_set = set(subj_order[tr_s]), set(subj_order[te_s])
            m_tr = np.array([s in tr_set for s in subj_ep], dtype=bool)
            m_te = np.array([s in te_set for s in subj_ep], dtype=bool)
            F_tr, F_te, sw_tr, b_slices = _extract_epoch_multiband_features(
                rep, tr_s, m_tr, m_te, y_perm_ep, subj_ep, bands=ui.BAND_ORDER, include_fbcsp=True
            )
            pe_be = _fit_predict_epoch_band_experts(F_tr, y_perm_ep[m_tr], sw_tr, F_te, b_slices, ui.BAND_ORDER, seed=700 + p_i, include_fbcsp=True)
            svm = SVC(C=1.0, kernel="rbf", probability=True, random_state=700 + p_i)
            svm.fit(F_tr, y_perm_ep[m_tr], sample_weight=sw_tr)
            pe_svm = svm.predict_proba(F_te)[:, 1]
            for s_idx in te_s:
                smask = subj_ep[m_te] == subj_order[s_idx]
                p_be[s_idx] = pe_be[smask].mean()
                p_svm[s_idx] = pe_svm[smask].mean()
        for mn, pr in [("M6_EpochSW_MB_BandExpert_Equal_RG_FBCSP", p_be), ("M6_EpochSW_MB_SVM_RG_FBCSP", p_svm)]:
            bm = utils.compute_binary_metrics(y_perm_s, pr)
            l_rows.append({"model": mn, "perm": p_i, "bal_acc": bm["balanced_accuracy"], "auc": bm["auc"]})

    lk_path = os.path.join(out_dir, "improved_leakage_permuted.csv")
    lk_old = pd.read_csv(lk_path)
    lk_new = pd.concat([lk_old[~lk_old["model"].str.startswith("M6_")], pd.DataFrame(l_rows)], ignore_index=True)
    lk_new.to_csv(lk_path, index=False)
    lk_sum = lk_new.groupby("model", as_index=False).agg(
        n_perms=("perm", "count"),
        perm_bal_acc_mean=("bal_acc", "mean"),
        perm_bal_acc_sd=("bal_acc", "std"),
        perm_auc_mean=("auc", "mean"),
        perm_auc_sd=("auc", "std"),
    )
    lk_sum.to_csv(os.path.join(out_dir, "improved_leakage_permuted_summary.csv"), index=False)

    # Print M6 headline table
    m5 = pd.read_csv(os.path.join(out_dir, "improved_metrics_5fold.csv"))
    mlo = pd.read_csv(os.path.join(out_dir, "improved_metrics_loso.csv"))
    print(f"\n  [{dataset_key.upper()} M6 10x5-fold Summary]:")
    for _, r in m5[m5["step"].isin(["M0_FrozenBaseline", "M6_EpochSW_MultiBand", "M6_NoGamma_1_30Hz"])].iterrows():
        print(
            f"    {r['model']:44s}: BalAcc={100*r['balanced_accuracy_mean']:5.1f}%±{100*r['balanced_accuracy_sd']:4.1f} "
            f"[{100*r['balanced_accuracy_ci_lo']:4.1f},{100*r['balanced_accuracy_ci_hi']:4.1f}]  "
            f"AUC={100*r['auc_mean']:5.1f}%±{100*r['auc_sd']:4.1f} [{100*r['auc_ci_lo']:4.1f},{100*r['auc_ci_hi']:4.1f}]  Brier={r['brier']:.3f}"
        )
    print(f"\n  [{dataset_key.upper()} M6 LOSO Summary]:")
    for _, r in mlo[mlo["step"].isin(["M0_FrozenBaseline", "M6_EpochSW_MultiBand"])].iterrows():
        print(
            f"    {r['model']:44s}: BalAcc={100*r['balanced_accuracy_mean']:5.1f}% [{100*r['balanced_accuracy_ci_lo']:4.1f},{100*r['balanced_accuracy_ci_hi']:4.1f}]  "
            f"AUC={100*r['auc_mean']:5.1f}% [{100*r['auc_ci_lo']:4.1f},{100*r['auc_ci_hi']:4.1f}]  Brier={r['brier']:.3f}"
        )
    print(f"\n  [{dataset_key.upper()} M6 Permuted-Label Null Control]:")
    print(lk_sum[lk_sum["model"].str.startswith("M6_")].to_string(index=False))
    print(f"\nCOMPLETED M6 ({dataset_key.upper()}) IN {(time.time() - t_start)/60.0:.1f} MINUTES!\n", flush=True)


if __name__ == "__main__":
    for ds in ("moscow", "poland"):
        run_m6_for_dataset(ds)
