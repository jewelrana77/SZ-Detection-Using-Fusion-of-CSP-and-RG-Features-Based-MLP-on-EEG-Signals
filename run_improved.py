"""Run the complete leak-free improved methodology evaluation (MB-RSSF) on
Dataset-1 (Moscow) and Dataset-2 (Poland/RepOD) using the EXACT frozen subject-wise
10x5-fold (seeds 42..51) and LOSO splits from Stage 1b.

Dataset-3 (ASZED) is completely excluded. All Stage 1b-3 baseline files under
results/{moscow,poland}/ remain untouched; all new predictions, tables, and
300-dpi figures are written to results/improved/{moscow,poland}/.
"""

from __future__ import annotations

import argparse
import os
import time
from typing import Dict, List, Sequence, Tuple

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns

import utils
import utils_improved as ui


def _eval_subject_model_on_splits(
    model_name: str,
    step_tag: str,
    predict_fold_fn,
    subj_order: np.ndarray,
    y_subj: np.ndarray,
    splits_5f: List[Tuple[int, int, int, np.ndarray, np.ndarray]],
    splits_lo: Optional[List[Tuple[int, str, np.ndarray, np.ndarray]]] = None,
) -> Tuple[pd.DataFrame, List[dict]]:
    """Evaluate a strictly subject-level leak-free model across 10x5-fold (and optional LOSO)."""
    rows = []
    extras = []
    for rep, seed, fold, tr_idx, te_idx in splits_5f:
        assert set(tr_idx).isdisjoint(set(te_idx))
        out = predict_fold_fn(tr_idx, y_subj[tr_idx], te_idx, seed * 100 + fold)
        if isinstance(out, dict):
            probs = out["probs"]
            extras.append({"cv_scheme": "5fold_sgkf", "repeat": rep, "fold": fold, **out})
        else:
            probs = out
        assert len(probs) == len(te_idx) and np.all(np.isfinite(probs))
        for local_i, g_idx in enumerate(te_idx):
            rows.append(
                {
                    "cv_scheme": "5fold_sgkf",
                    "step": step_tag,
                    "model": model_name,
                    "repeat": rep,
                    "seed": seed,
                    "fold": fold,
                    "subject_id": subj_order[g_idx],
                    "y_true": int(y_subj[g_idx]),
                    "prob_sz": float(probs[local_i]),
                    "y_pred": int(probs[local_i] >= 0.5),
                }
            )

    if splits_lo is not None:
        for fold, sid, tr_idx, te_idx in splits_lo:
            assert set(tr_idx).isdisjoint(set(te_idx))
            out = predict_fold_fn(tr_idx, y_subj[tr_idx], te_idx, 4200 + fold)
            probs = out["probs"] if isinstance(out, dict) else out
            assert len(probs) == 1 and np.all(np.isfinite(probs))
            rows.append(
                {
                    "cv_scheme": "loso",
                    "step": step_tag,
                    "model": model_name,
                    "repeat": 0,
                    "seed": 42,
                    "fold": fold,
                    "subject_id": sid,
                    "y_true": int(y_subj[te_idx[0]]),
                    "prob_sz": float(probs[0]),
                    "y_pred": int(probs[0] >= 0.5),
                }
            )

    return pd.DataFrame(rows), extras


def _eval_epoch_weighted_baseline(
    X_broad: np.ndarray,
    cov_broad: np.ndarray,
    csp_mats_broad: Tuple[np.ndarray, np.ndarray],
    y_ep: np.ndarray,
    subj_ep: np.ndarray,
    subj_order: np.ndarray,
    splits_5f: List[Tuple[int, int, int, np.ndarray, np.ndarray]],
) -> pd.DataFrame:
    """Step M1: 1-45 Hz broadband epoch-level with equal subject sample weights (LR + XGBoost)."""
    from sklearn.linear_model import LogisticRegression
    from xgboost import XGBClassifier

    rows = []
    for rep, seed, fold, tr_s, te_s in splits_5f:
        tr_subjs = set(subj_order[tr_s])
        te_subjs = set(subj_order[te_s])
        assert tr_subjs.isdisjoint(te_subjs)
        tr_ep = np.array([s in tr_subjs for s in subj_ep], dtype=bool)
        te_ep = np.array([s in te_subjs for s in subj_ep], dtype=bool)

        # Equal weight per training subject (1 / n_epochs_of_subject)
        tr_subj_arr = subj_ep[tr_ep]
        counts = pd.Series(tr_subj_arr).value_counts().to_dict()
        sw = np.array([1.0 / counts[s] for s in tr_subj_arr], dtype=np.float64)
        sw *= len(sw) / sw.sum()

        pipe = utils.CSPRGPipeline(n_csp_components=6, cov_estimator="oas", feature_mode="fused", scale=True)
        F_tr = pipe.fit_transform(
            None,
            y_ep[tr_ep],
            cov_train=cov_broad[tr_ep],
            csp_mats_train=(csp_mats_broad[0][tr_ep], csp_mats_broad[1][tr_ep]),
        )
        F_te = pipe.transform(None, cov=cov_broad[te_ep], G_csp=csp_mats_broad[1][te_ep])

        models = {
            "M1_Broad145_EpochSW_LR": LogisticRegression(max_iter=1000, random_state=seed * 10 + fold),
            "M1_Broad145_EpochSW_XGB": XGBClassifier(
                random_state=seed * 10 + fold, eval_metric="logloss", n_jobs=1
            ),
        }
        te_subj_arr = subj_ep[te_ep]
        y_te_arr = y_ep[te_ep]
        for mname, clf in models.items():
            clf.fit(F_tr, y_ep[tr_ep], sample_weight=sw)
            p_ep = clf.predict_proba(F_te)[:, 1].astype(np.float64)
            # Aggregate to subject level
            tmp = pd.DataFrame({"subject_id": te_subj_arr, "y_true": y_te_arr, "prob_sz": p_ep})
            agg = tmp.groupby("subject_id", as_index=False).agg(y_true=("y_true", "first"), prob_sz=("prob_sz", "mean"))
            for _, r in agg.iterrows():
                rows.append(
                    {
                        "cv_scheme": "5fold_sgkf",
                        "step": "M1_Clean1_45Hz_EpochSW",
                        "model": mname,
                        "repeat": rep,
                        "seed": seed,
                        "fold": fold,
                        "subject_id": r["subject_id"],
                        "y_true": int(r["y_true"]),
                        "prob_sz": float(r["prob_sz"]),
                        "y_pred": int(r["prob_sz"] >= 0.5),
                    }
                )
    return pd.DataFrame(rows)


def run_dataset_improved(dataset_key: str) -> None:
    t_all = time.time()
    repo_dir = os.path.dirname(os.path.abspath(__file__))
    results_root = os.path.join(repo_dir, "results")
    out_dir = os.path.join(results_root, "improved", dataset_key)
    fig_dir = os.path.join(out_dir, "figures")
    os.makedirs(fig_dir, exist_ok=True)

    ds_title = (
        "Dataset-1: Moscow Adolescent EEG (N=84)"
        if dataset_key == "moscow"
        else "Dataset-2: Poland RepOD EEG (N=28)"
    )
    regions = utils.MOSCOW_REGIONS if dataset_key == "moscow" else utils.POLAND_REGIONS
    best_m0_base = "XGBoost" if dataset_key == "moscow" else "CatBoost"

    print(f"\n{'='*76}\nIMPROVED METHODOLOGY SUITE (MB-RSSF): {ds_title}\n{'='*76}", flush=True)

    # 1. Load frozen Stage 1b baseline predictions & exact aligned splits
    m0_subj_all = pd.read_csv(os.path.join(results_root, dataset_key, "subject_predictions.csv"))
    data = ui.load_multiband_dataset(dataset_key, bands=ui.FREQ_BANDS)
    subj_order = data["subj_order"]
    y_subj = data["y_subj"]
    ch_names = data["ch_names"]
    splits_5f, splits_lo = ui.get_subject_level_splits_aligned(
        dataset_key, subj_order, y_subj, results_root
    )
    print(f"[Setup] Loaded 5 bands + Broad_1_45 for {len(subj_order)} subjects; exact Stage 1b splits verified.", flush=True)

    t0 = time.time()
    rep = ui.precompute_multiband_subject_representations(
        data["X_bands"], data["subj_ep"], subj_order, cov_estimator="oas", exclude_flat_epochs=False
    )
    print(f"[Setup] Precomputed per-epoch & within-subject SPD representations in {time.time() - t0:.1f}s.", flush=True)

    all_pred_dfs: List[pd.DataFrame] = []

    # =========================================================================
    # STEP M1: Clean 1-45 Hz Broadband + Equal Subject Weighting (Epoch-Level)
    # =========================================================================
    t0 = time.time()
    print("\n--- Step M1: Broadband 1-45 Hz Epoch-Level (Equal Subject Weights) ---", flush=True)
    df_m1 = _eval_epoch_weighted_baseline(
        data["X_bands"]["Broad_1_45"],
        rep["ep_covs"]["Broad_1_45"],
        rep["ep_csp_mats"]["Broad_1_45"],
        data["y_ep"],
        data["subj_ep"],
        subj_order,
        splits_5f,
    )
    all_pred_dfs.append(df_m1)
    print(f"  M1 done in {time.time() - t0:.1f}s", flush=True)

    # =========================================================================
    # STEP M2: Broadband 1-45 Hz Subject-Level SPD Pooling (RiemMed vs RiemMean)
    # =========================================================================
    t0 = time.time()
    print("\n--- Step M2: Broadband 1-45 Hz Subject-Level SPD Pooling (RiemMed vs RiemMean) ---", flush=True)
    for agg_tag, agg_mode in [("RiemMed", "med"), ("RiemMean", "mean")]:
        df_lda, _ = _eval_subject_model_on_splits(
            f"M2_Broad145_{agg_tag}_ShrinkLDA",
            "M2_Broad_SubjPool",
            lambda tr, yt, te, sd, am=agg_mode: ui.fit_predict_shrink_lda(
                rep, tr, yt, te, bands=["Broad_1_45"], feature_mode="mb_rg", agg_mode=am
            ),
            subj_order, y_subj, splits_5f,
        )
        df_lr, _ = _eval_subject_model_on_splits(
            f"M2_Broad145_{agg_tag}_NestedLR",
            "M2_Broad_SubjPool",
            lambda tr, yt, te, sd, am=agg_mode: ui.fit_predict_nested_l2_lr(
                rep, tr, yt, te, seed=sd, bands=["Broad_1_45"], feature_mode="mb_rg", agg_mode=am
            )[0],
            subj_order, y_subj, splits_5f,
        )
        all_pred_dfs.extend([df_lda, df_lr])
    print(f"  M2 done in {time.time() - t0:.1f}s", flush=True)

    # =========================================================================
    # STEP M3: Multi-Band 1-45 Hz Feature Representation Ablation (Same Classifier)
    # =========================================================================
    t0 = time.time()
    print("\n--- Step M3: Multi-Band (1-45 Hz) Feature Representation Ablation ---", flush=True)
    for ftag, fmode in [
        ("M3a_MB_PSD", "mb_psd"),
        ("M3b_MB_FBCSP", "mb_fbcsp"),
        ("M3c_MB_RG", "mb_rg"),
        ("M3d_MB_RG_FBCSP", "mb_rg_fbcsp"),
        ("M3e_MB_Full", "mb_full"),
    ]:
        df_lda, _ = _eval_subject_model_on_splits(
            f"{ftag}_ShrinkLDA",
            "M3_FeatureAblation",
            lambda tr, yt, te, sd, fm=fmode: ui.fit_predict_shrink_lda(
                rep, tr, yt, te, bands=ui.BAND_ORDER, feature_mode=fm, agg_mode="med"
            ),
            subj_order, y_subj, splits_5f,
        )
        df_lr, _ = _eval_subject_model_on_splits(
            f"{ftag}_NestedLR",
            "M3_FeatureAblation",
            lambda tr, yt, te, sd, fm=fmode: ui.fit_predict_nested_l2_lr(
                rep, tr, yt, te, seed=sd, bands=ui.BAND_ORDER, feature_mode=fm, agg_mode="med"
            )[0],
            subj_order, y_subj, splits_5f,
        )
        all_pred_dfs.extend([df_lda, df_lr])
    print(f"  M3 done in {time.time() - t0:.1f}s", flush=True)

    # =========================================================================
    # STEP M4: Full Improved Classifier Suite (10x5-fold AND LOSO!)
    # =========================================================================
    t0 = time.time()
    print("\n--- Step M4: Full Improved Classifier Suite (10x5-fold + LOSO) ---", flush=True)

    # 4a. Band-Expert Late Fusion (RG only & RG+FBCSP) — capture learned band weights too!
    band_weight_rows = []
    for inc_csp, tag in [(False, "MB_RG"), (True, "MB_RG_FBCSP")]:
        rows_eq, rows_meta = [], []
        # 10x5-fold
        for rep_i, seed, fold, tr_idx, te_idx in splits_5f:
            out = ui.fit_predict_band_experts(
                rep, tr_idx, y_subj[tr_idx], te_idx, seed=seed * 100 + fold,
                bands=ui.BAND_ORDER, agg_mode="med", include_fbcsp=inc_csp,
            )
            for bi, b in enumerate(ui.BAND_ORDER):
                band_weight_rows.append(
                    {"variant": tag, "repeat": rep_i, "fold": fold, "band": b, "meta_weight": float(out["band_weights"][bi])}
                )
            for li, g_idx in enumerate(te_idx):
                base_rec = {
                    "cv_scheme": "5fold_sgkf", "step": "M4_ModelSuite", "repeat": rep_i, "seed": seed,
                    "fold": fold, "subject_id": subj_order[g_idx], "y_true": int(y_subj[g_idx]),
                }
                rows_eq.append({**base_rec, "model": f"M4_BandExpert_Equal_{tag}", "prob_sz": float(out["prob_equal"][li]), "y_pred": int(out["prob_equal"][li] >= 0.5)})
                rows_meta.append({**base_rec, "model": f"M4_BandExpert_MetaLR_{tag}", "prob_sz": float(out["prob_meta"][li]), "y_pred": int(out["prob_meta"][li] >= 0.5)})
        # LOSO
        for fold, sid, tr_idx, te_idx in splits_lo:
            out = ui.fit_predict_band_experts(
                rep, tr_idx, y_subj[tr_idx], te_idx, seed=4200 + fold,
                bands=ui.BAND_ORDER, agg_mode="med", include_fbcsp=inc_csp,
            )
            base_rec = {
                "cv_scheme": "loso", "step": "M4_ModelSuite", "repeat": 0, "seed": 42,
                "fold": fold, "subject_id": sid, "y_true": int(y_subj[te_idx[0]]),
            }
            rows_eq.append({**base_rec, "model": f"M4_BandExpert_Equal_{tag}", "prob_sz": float(out["prob_equal"][0]), "y_pred": int(out["prob_equal"][0] >= 0.5)})
            rows_meta.append({**base_rec, "model": f"M4_BandExpert_MetaLR_{tag}", "prob_sz": float(out["prob_meta"][0]), "y_pred": int(out["prob_meta"][0] >= 0.5)})
        all_pred_dfs.extend([pd.DataFrame(rows_eq), pd.DataFrame(rows_meta)])

    bw_df = pd.DataFrame(band_weight_rows)
    bw_df.to_csv(os.path.join(out_dir, "band_expert_weights_raw.csv"), index=False)
    bw_sum = bw_df.groupby(["variant", "band"], as_index=False).agg(
        weight_mean=("meta_weight", "mean"),
        weight_sd=("meta_weight", "std"),
    )
    bw_sum.to_csv(os.path.join(out_dir, "band_expert_weights_summary.csv"), index=False)
    print(f"  Band-Experts done ({time.time() - t0:.1f}s)", flush=True)

    # 4b. ShrinkLDA, Nested-L2-LR, Nested-SVM, XGBoost, CatBoost (10x5-fold + LOSO)
    m4_specs = [
        ("M4_ShrinkLDA_MB_RG", lambda tr, yt, te, sd: ui.fit_predict_shrink_lda(rep, tr, yt, te, bands=ui.BAND_ORDER, feature_mode="mb_rg")),
        ("M4_ShrinkLDA_MB_RG_FBCSP", lambda tr, yt, te, sd: ui.fit_predict_shrink_lda(rep, tr, yt, te, bands=ui.BAND_ORDER, feature_mode="mb_rg_fbcsp")),
        ("M4_ShrinkLDA_MB_Full", lambda tr, yt, te, sd: ui.fit_predict_shrink_lda(rep, tr, yt, te, bands=ui.BAND_ORDER, feature_mode="mb_full")),
        ("M4_NestedL2LR_MB_RG", lambda tr, yt, te, sd: ui.fit_predict_nested_l2_lr(rep, tr, yt, te, seed=sd, bands=ui.BAND_ORDER, feature_mode="mb_rg")[0]),
        ("M4_NestedL2LR_MB_RG_FBCSP", lambda tr, yt, te, sd: ui.fit_predict_nested_l2_lr(rep, tr, yt, te, seed=sd, bands=ui.BAND_ORDER, feature_mode="mb_rg_fbcsp")[0]),
        ("M4_NestedL2LR_MB_Full", lambda tr, yt, te, sd: ui.fit_predict_nested_l2_lr(rep, tr, yt, te, seed=sd, bands=ui.BAND_ORDER, feature_mode="mb_full")[0]),
        ("M4_NestedSVM_MB_RG", lambda tr, yt, te, sd: ui.fit_predict_nested_svm(rep, tr, yt, te, seed=sd, bands=ui.BAND_ORDER, feature_mode="mb_rg")),
        ("M4_XGBoost_MB_RG", lambda tr, yt, te, sd: ui.fit_predict_tree_model("XGBoost", rep, tr, yt, te, seed=sd, bands=ui.BAND_ORDER, feature_mode="mb_rg")),
        ("M4_CatBoost_MB_RG", lambda tr, yt, te, sd: ui.fit_predict_tree_model("CatBoost", rep, tr, yt, te, seed=sd, bands=ui.BAND_ORDER, feature_mode="mb_rg")),
    ]
    for mname, fn in m4_specs:
        t1 = time.time()
        df_m, _ = _eval_subject_model_on_splits(mname, "M4_ModelSuite", fn, subj_order, y_subj, splits_5f, splits_lo)
        all_pred_dfs.append(df_m)
        print(f"  {mname} done in {time.time() - t1:.1f}s", flush=True)

    # 4c. Improved Neural Network: Nested-CV Subject-Bagged Bottleneck MLP (10x5-fold + LOSO)
    for tag, fmode in [("MB_RG", "mb_rg"), ("MB_RG_FBCSP", "mb_rg_fbcsp")]:
        t1 = time.time()
        mname = f"M4_NestedBaggedMLP_{tag}"
        df_mlp, _ = _eval_subject_model_on_splits(
            mname,
            "M4_ModelSuite",
            lambda tr, yt, te, sd, fm=fmode: ui.fit_predict_nested_bagged_mlp(
                rep, tr, yt, te, seed=sd, bands=ui.BAND_ORDER, feature_mode=fm, agg_mode="med"
            ),
            subj_order, y_subj, splits_5f, splits_lo,
        )
        all_pred_dfs.append(df_mlp)
        print(f"  {mname} done in {time.time() - t1:.1f}s", flush=True)

    # =========================================================================
    # STEP M5: EMG-Free Cortical Sensitivity (1-30 Hz Only: Drop 30-45 Hz LowGamma)
    #          + Unsupervised Flat-Epoch QC Sensitivity (Poland s14 check)
    # =========================================================================
    t0 = time.time()
    print("\n--- Step M5: EMG-Free (1-30 Hz Only) & Unsupervised Flat-Epoch QC Sensitivities ---", flush=True)
    # 1-30 Hz (Delta, Theta, Alpha, Beta only — ZERO >30 Hz Gamma/EMG)
    df_ng_lda, _ = _eval_subject_model_on_splits(
        "S_NoGamma_1_30Hz_ShrinkLDA",
        "M5_Sensitivity_NoGamma",
        lambda tr, yt, te, sd: ui.fit_predict_shrink_lda(rep, tr, yt, te, bands=ui.BANDS_NO_GAMMA, feature_mode="mb_rg"),
        subj_order, y_subj, splits_5f, splits_lo,
    )
    df_ng_lr, _ = _eval_subject_model_on_splits(
        "S_NoGamma_1_30Hz_NestedL2LR",
        "M5_Sensitivity_NoGamma",
        lambda tr, yt, te, sd: ui.fit_predict_nested_l2_lr(rep, tr, yt, te, seed=sd, bands=ui.BANDS_NO_GAMMA, feature_mode="mb_rg")[0],
        subj_order, y_subj, splits_5f, splits_lo,
    )
    df_ng_be_eq, _ = _eval_subject_model_on_splits(
        "S_NoGamma_1_30Hz_BandExpertEqual",
        "M5_Sensitivity_NoGamma",
        lambda tr, yt, te, sd: ui.fit_predict_band_experts(rep, tr, yt, te, seed=sd, bands=ui.BANDS_NO_GAMMA, include_fbcsp=False)["prob_equal"],
        subj_order, y_subj, splits_5f, splits_lo,
    )
    df_ng_mlp, _ = _eval_subject_model_on_splits(
        "S_NoGamma_1_30Hz_NestedBaggedMLP",
        "M5_Sensitivity_NoGamma",
        lambda tr, yt, te, sd: ui.fit_predict_nested_bagged_mlp(rep, tr, yt, te, seed=sd, bands=ui.BANDS_NO_GAMMA, feature_mode="mb_rg"),
        subj_order, y_subj, splits_5f,
    )
    all_pred_dfs.extend([df_ng_lda, df_ng_lr, df_ng_be_eq, df_ng_mlp])

    # Unsupervised flat-channel epoch QC check (only differs on Poland where s14 has 35 flat epochs)
    if dataset_key == "poland":
        rep_qc = ui.precompute_multiband_subject_representations(
            data["X_bands"], data["subj_ep"], subj_order, cov_estimator="oas", exclude_flat_epochs=True
        )
        print(f"  [Poland Flat-Epoch QC] Kept {rep_qc['n_valid_epochs']}/{rep_qc['n_total_epochs']} epochs across all 28 subjects.", flush=True)
        for mtag, fn in [
            ("S_FlatQC_RiemMed_BandExpertEqual", lambda tr, yt, te, sd: ui.fit_predict_band_experts(rep_qc, tr, yt, te, seed=sd, bands=ui.BAND_ORDER)["prob_equal"]),
            ("S_FlatQC_RiemMed_NestedL2LR", lambda tr, yt, te, sd: ui.fit_predict_nested_l2_lr(rep_qc, tr, yt, te, seed=sd, bands=ui.BAND_ORDER, feature_mode="mb_rg")[0]),
            ("S_FlatQC_RiemMean_NestedL2LR", lambda tr, yt, te, sd: ui.fit_predict_nested_l2_lr(rep_qc, tr, yt, te, seed=sd, bands=ui.BAND_ORDER, feature_mode="mb_rg", agg_mode="mean")[0]),
        ]:
            df_q, _ = _eval_subject_model_on_splits(mtag, "M5_Sensitivity_FlatQC", fn, subj_order, y_subj, splits_5f)
            all_pred_dfs.append(df_q)
    print(f"  M5 done in {time.time() - t0:.1f}s", flush=True)

    # Save ALL subject-level predictions first (zero hand-editing guarantee!)
    pred_all = pd.concat(all_pred_dfs, ignore_index=True)
    pred_csv = os.path.join(out_dir, "improved_subject_predictions.csv")
    pred_all.to_csv(pred_csv, index=False)
    pred_saved = pd.read_csv(pred_csv)

    # =========================================================================
    # METRICS, CALIBRATION & PAIRED BOOTSTRAP VS FROZEN STAGE 1b ORIGINAL (M0)
    # =========================================================================
    print("\n--- Computing Metrics, Calibration & Paired Bootstrap vs Stage 1b Original (M0) ---", flush=True)
    m0_5f_mlp = m0_subj_all[(m0_subj_all["cv_scheme"] == "5fold_sgkf") & (m0_subj_all["model"] == "MLP")]
    m0_5f_best = m0_subj_all[(m0_subj_all["cv_scheme"] == "5fold_sgkf") & (m0_subj_all["model"] == best_m0_base)]
    m0_lo_mlp = m0_subj_all[(m0_subj_all["cv_scheme"] == "loso") & (m0_subj_all["model"] == "MLP")]
    m0_lo_best = m0_subj_all[(m0_subj_all["cv_scheme"] == "loso") & (m0_subj_all["model"] == best_m0_base)]

    for scheme, ftag in [("5fold_sgkf", "5fold"), ("loso", "loso")]:
        sub_s = pred_saved[pred_saved["cv_scheme"] == scheme]
        if sub_s.empty:
            continue
        m_rows = []
        p_rows = []
        ref_mlp = m0_5f_mlp if scheme == "5fold_sgkf" else m0_lo_mlp
        ref_best = m0_5f_best if scheme == "5fold_sgkf" else m0_lo_best

        # Prepend frozen M0 Original MLP and Best Baseline for one unified table
        for ref_name, ref_df in [(f"M0_Original_MLP", ref_mlp), (f"M0_Original_{best_m0_base}", ref_best)]:
            sm = utils.summarize_subject_metrics_with_bootstrap(ref_df)
            cal = ui.compute_calibration_metrics(ref_df["y_true"].to_numpy(), ref_df["prob_sz"].to_numpy())
            sm.update({"step": "M0_FrozenBaseline", "model": ref_name, **cal})
            m_rows.append(sm)

        for (step, mname), g in sub_s.groupby(["step", "model"], sort=False):
            sm = utils.summarize_subject_metrics_with_bootstrap(g)
            cal = ui.compute_calibration_metrics(g["y_true"].to_numpy(), g["prob_sz"].to_numpy())
            sm.update({"step": step, "model": mname, **cal})
            m_rows.append(sm)

            # Paired bootstrap vs M0 Original MLP & M0 Best Baseline
            pb_mlp = utils.paired_subject_bootstrap(g, ref_mlp)
            pb_mlp.update({"step": step, "model": mname, "baseline_ref": "M0_Original_MLP"})
            p_rows.append(pb_mlp)
            pb_best = utils.paired_subject_bootstrap(g, ref_best)
            pb_best.update({"step": step, "model": mname, "baseline_ref": f"M0_Original_{best_m0_base}"})
            p_rows.append(pb_best)

        m_df = pd.DataFrame(m_rows)
        col_lead = ["step", "model", "brier", "ece"]
        m_df = m_df[col_lead + [c for c in m_df.columns if c not in col_lead]]
        m_df.to_csv(os.path.join(out_dir, f"improved_metrics_{ftag}.csv"), index=False)

        p_df = pd.DataFrame(p_rows)
        p_lead = ["step", "model", "baseline_ref"]
        p_df = p_df[p_lead + [c for c in p_df.columns if c not in p_lead]]
        p_df.to_csv(os.path.join(out_dir, f"improved_paired_vs_m0_{ftag}.csv"), index=False)

        # Print clean summary table to stdout
        print(f"\n  [{scheme}] Subject-Level Summary (BalAcc / AUC / Brier):")
        for _, r in m_df.iterrows():
            print(
                f"    {r['model']:36s}: BalAcc={100*r['balanced_accuracy_mean']:5.1f}%±{100*r['balanced_accuracy_sd']:4.1f} "
                f"[{100*r['balanced_accuracy_ci_lo']:4.1f}, {100*r['balanced_accuracy_ci_hi']:4.1f}]  "
                f"AUC={100*r['auc_mean']:5.1f}%±{100*r['auc_sd']:4.1f} "
                f"[{100*r['auc_ci_lo']:4.1f}, {100*r['auc_ci_hi']:4.1f}]  Brier={r['brier']:.3f}"
            )

    # =========================================================================
    # CHECK 1: Permuted-Label Leakage Diagnostic on Improved Pipeline
    # =========================================================================
    t0 = time.time()
    print("\n--- Check 1: Permuted-Label Leakage Diagnostic on Improved Pipeline (20 subject perms) ---", flush=True)
    rng = np.random.default_rng(2026)
    leak_rows = []
    # Use Repeat-0 splits with real labels + 20 subject-level permutations
    splits_r0 = [s for s in splits_5f if s[0] == 0]
    for p_i in range(20):
        y_perm = rng.permutation(y_subj)
        # Re-stratify 5-fold on permuted subject labels
        from sklearn.model_selection import StratifiedKFold
        skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=700 + p_i)
        p_lda = np.zeros(len(y_subj))
        p_lda_full = np.zeros(len(y_subj))
        p_lr = np.zeros(len(y_subj))
        p_be = np.zeros(len(y_subj))
        p_bm = np.zeros(len(y_subj))
        for fi, (tr_i, te_i) in enumerate(skf.split(np.zeros((len(y_subj), 1)), y_perm)):
            assert set(tr_i).isdisjoint(set(te_i))
            p_lda[te_i] = ui.fit_predict_shrink_lda(rep, tr_i, y_perm[tr_i], te_i)
            p_lda_full[te_i] = ui.fit_predict_shrink_lda(rep, tr_i, y_perm[tr_i], te_i, feature_mode="mb_full")
            p_lr[te_i], _ = ui.fit_predict_nested_l2_lr(rep, tr_i, y_perm[tr_i], te_i, seed=700 + p_i * 10 + fi)
            bo = ui.fit_predict_band_experts(rep, tr_i, y_perm[tr_i], te_i, seed=700 + p_i * 10 + fi)
            p_be[te_i] = bo["prob_equal"]
            p_bm[te_i] = bo["prob_meta"]
        for mname, probs in [
            ("M4_ShrinkLDA_MB_RG", p_lda),
            ("M4_ShrinkLDA_MB_Full", p_lda_full),
            ("M4_NestedL2LR_MB_RG", p_lr),
            ("M4_BandExpert_Equal_MB_RG", p_be),
            ("M4_BandExpert_MetaLR_MB_RG", p_bm),
        ]:
            bm = utils.compute_binary_metrics(y_perm, probs)
            leak_rows.append({"model": mname, "perm": p_i, "bal_acc": bm["balanced_accuracy"], "auc": bm["auc"]})

    # Also verify NestedBaggedMLP on 5 permuted-label runs
    for p_i in range(5):
        y_perm = rng.permutation(y_subj)
        skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=900 + p_i)
        p_mlp = np.zeros(len(y_subj))
        for fi, (tr_i, te_i) in enumerate(skf.split(np.zeros((len(y_subj), 1)), y_perm)):
            assert set(tr_i).isdisjoint(set(te_i))
            p_mlp[te_i] = ui.fit_predict_nested_bagged_mlp(rep, tr_i, y_perm[tr_i], te_i, seed=900 + p_i * 10 + fi, feature_mode="mb_rg")
        bm = utils.compute_binary_metrics(y_perm, p_mlp)
        leak_rows.append({"model": "M4_NestedBaggedMLP_MB_RG", "perm": p_i, "bal_acc": bm["balanced_accuracy"], "auc": bm["auc"]})

    leak_df = pd.DataFrame(leak_rows)
    leak_df.to_csv(os.path.join(out_dir, "improved_leakage_permuted.csv"), index=False)
    leak_sum = leak_df.groupby("model", as_index=False).agg(
        n_perms=("perm", "count"),
        perm_bal_acc_mean=("bal_acc", "mean"),
        perm_bal_acc_sd=("bal_acc", "std"),
        perm_auc_mean=("auc", "mean"),
        perm_auc_sd=("auc", "std"),
    )
    leak_sum.to_csv(os.path.join(out_dir, "improved_leakage_permuted_summary.csv"), index=False)
    print(leak_sum.to_string(index=False), flush=True)
    print(f"  Leakage check done in {time.time() - t0:.1f}s", flush=True)

    # =========================================================================
    # CHECK 2: Spectral (Per-Band & Leave-One-Band-Out) + 5x5 Band x Region Matrix
    # =========================================================================
    t0 = time.time()
    print("\n--- Check 2: Spectral Band Ablation & 5x5 Band-by-Region Explainability ---", flush=True)
    band_rows = []
    # Full 5-band ShrinkLDA reference (already computed)
    ref_full_lda = pred_saved[(pred_saved["cv_scheme"] == "5fold_sgkf") & (pred_saved["model"] == "M4_ShrinkLDA_MB_RG")]
    for b in ui.BAND_ORDER:
        # Band ONLY
        df_bo, _ = _eval_subject_model_on_splits(
            f"BandOnly_{b}", "BandAblation",
            lambda tr, yt, te, sd, bn=b: ui.fit_predict_shrink_lda(rep, tr, yt, te, bands=[bn], feature_mode="mb_rg"),
            subj_order, y_subj, splits_5f,
        )
        sm_o = utils.summarize_subject_metrics_with_bootstrap(df_bo)
        pb_o = utils.paired_subject_bootstrap(df_bo, ref_full_lda, metrics=("balanced_accuracy", "auc"))
        band_rows.append({
            "mode": "band_only", "band": b,
            "bal_acc_mean": sm_o["balanced_accuracy_mean"], "bal_acc_sd": sm_o["balanced_accuracy_sd"],
            "bal_acc_ci_lo": sm_o["balanced_accuracy_ci_lo"], "bal_acc_ci_hi": sm_o["balanced_accuracy_ci_hi"],
            "auc_mean": sm_o["auc_mean"], "auc_sd": sm_o["auc_sd"],
            "auc_ci_lo": sm_o["auc_ci_lo"], "auc_ci_hi": sm_o["auc_ci_hi"],
            "diff_vs_all5_auc": pb_o["auc_diff"], "diff_vs_all5_auc_sig95": pb_o["auc_sig_95"],
        })
        # Band REMOVED (leave-one-band-out)
        rem_bands = [x for x in ui.BAND_ORDER if x != b]
        df_br, _ = _eval_subject_model_on_splits(
            f"BandRemoved_{b}", "BandAblation",
            lambda tr, yt, te, sd, rbs=rem_bands: ui.fit_predict_shrink_lda(rep, tr, yt, te, bands=rbs, feature_mode="mb_rg"),
            subj_order, y_subj, splits_5f,
        )
        sm_r = utils.summarize_subject_metrics_with_bootstrap(df_br)
        pb_r = utils.paired_subject_bootstrap(df_br, ref_full_lda, metrics=("balanced_accuracy", "auc"))
        band_rows.append({
            "mode": "band_removed", "band": b,
            "bal_acc_mean": sm_r["balanced_accuracy_mean"], "bal_acc_sd": sm_r["balanced_accuracy_sd"],
            "bal_acc_ci_lo": sm_r["balanced_accuracy_ci_lo"], "bal_acc_ci_hi": sm_r["balanced_accuracy_ci_hi"],
            "auc_mean": sm_r["auc_mean"], "auc_sd": sm_r["auc_sd"],
            "auc_ci_lo": sm_r["auc_ci_lo"], "auc_ci_hi": sm_r["auc_ci_hi"],
            "diff_vs_all5_auc": pb_r["auc_diff"], "diff_vs_all5_auc_sig95": pb_r["auc_sig_95"],
        })

    band_abl_df = pd.DataFrame(band_rows)
    band_abl_df.to_csv(os.path.join(out_dir, "band_ablation_shrinklda.csv"), index=False)

    # 5 x 5 Band x Scalp-Region Matrix (ShrinkLDA on single band + single region)
    ch_to_idx = {c: i for i, c in enumerate(ch_names)}
    br_rows = []
    for b in ui.BAND_ORDER:
        for rname, rchs in regions.items():
            rix = [ch_to_idx[c] for c in rchs]
            df_br, _ = _eval_subject_model_on_splits(
                f"{b}_{rname}", "BandRegion",
                lambda tr, yt, te, sd, bn=b, ix=rix: ui.fit_predict_shrink_lda(
                    rep, tr, yt, te, bands=[bn], feature_mode="mb_rg", ch_idx=ix
                ),
                subj_order, y_subj, splits_5f,
            )
            sm = utils.summarize_subject_metrics_with_bootstrap(df_br)
            br_rows.append({
                "band": b, "region": rname, "n_channels": len(rix),
                "bal_acc_mean": sm["balanced_accuracy_mean"], "bal_acc_sd": sm["balanced_accuracy_sd"],
                "auc_mean": sm["auc_mean"], "auc_sd": sm["auc_sd"],
            })
    br_df = pd.DataFrame(br_rows)
    br_df.to_csv(os.path.join(out_dir, "band_by_region_matrix.csv"), index=False)
    print(f"  Spectral & 5x5 BandxRegion analysis done in {time.time() - t0:.1f}s", flush=True)

    # =========================================================================
    # CHECK 3: Per-Subject Out-of-Fold Error Audit (Across 10 Repeats)
    # =========================================================================
    m4_5f = pred_saved[(pred_saved["cv_scheme"] == "5fold_sgkf") & (pred_saved["step"] == "M4_ModelSuite")]
    # Pick top M4 model by subject AUC for detailed per-subject audit alongside M0 MLP
    m_tab = pd.read_csv(os.path.join(out_dir, "improved_metrics_5fold.csv"))
    m4_tab = m_tab[m_tab["step"] == "M4_ModelSuite"].sort_values("auc_mean", ascending=False)
    top_m4_name = str(m4_tab.iloc[0]["model"])

    audit_rows = []
    for s_idx, sid in enumerate(subj_order):
        rec = {"subject_id": sid, "y_true": int(y_subj[s_idx]), "n_epochs": int(data["subj_ep_counts"][s_idx])}
        for tag, sub_df in [
            ("M0_MLP", m0_5f_mlp),
            (f"M0_{best_m0_base}", m0_5f_best),
            ("TopM4", m4_5f[m4_5f["model"] == top_m4_name]),
            ("M4_BaggedMLP", m4_5f[m4_5f["model"] == "M4_NestedBaggedMLP_MB_RG"]),
        ]:
            g = sub_df[sub_df["subject_id"] == sid]
            rec[f"{tag}_mean_prob"] = float(g["prob_sz"].mean())
            rec[f"{tag}_acc_10rep"] = float((g["y_pred"] == g["y_true"]).mean())
        audit_rows.append(rec)
    audit_df = pd.DataFrame(audit_rows).sort_values("TopM4_acc_10rep")
    audit_df.to_csv(os.path.join(out_dir, "per_subject_error_audit.csv"), index=False)

    print(f"\nCOMPLETED IMPROVED SUITE FOR {ds_title} IN {(time.time() - t_all)/60.0:.1f} MINUTES! (Top M4 AUC model: {top_m4_name})\n", flush=True)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset", choices=["moscow", "poland", "all"], default="all")
    args = parser.parse_args()
    ui.self_test_improved()
    if args.dataset in ("moscow", "all"):
        run_dataset_improved("moscow")
    if args.dataset in ("poland", "all"):
        run_dataset_improved("poland")


if __name__ == "__main__":
    main()
