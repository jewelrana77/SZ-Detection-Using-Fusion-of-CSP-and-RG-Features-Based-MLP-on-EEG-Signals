"""Generate results/summary.md, combined figures, and run end-to-end numeric provenance
assertions solely from saved CSV predictions in results/moscow/ and results/poland/.

Dataset-3 (ASZED) is completely excluded per study protocol.
"""

from __future__ import annotations

import os
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

import utils

# Exact published values from Manuscript.TEX Tables 8, 9, and 14 (OLD leaky protocol)
OLD_MANUSCRIPT_MODELS = {
    "moscow": {
        "MLP":                {"acc": 99.60, "spec": 99.15, "sens": 100.00, "f1": 99.63, "kappa": 99.21},
        "LogisticRegression": {"acc": 96.04, "spec": 97.46, "sens": 94.82,  "f1": 96.22, "kappa": 92.22},
        "RandomForest":       {"acc": 96.43, "spec": 96.59, "sens": 96.30,  "f1": 96.66, "kappa": 93.09},
        "SVM":                {"acc": 98.03, "spec": 99.17, "sens": 97.04,  "f1": 98.11, "kappa": 96.29},
        "KNN":                {"acc": 98.42, "spec": 100.00,"sens": 97.04,  "f1": 98.46, "kappa": 96.83},
        "XGBoost":            {"acc": 95.64, "spec": 93.99, "sens": 97.04,  "f1": 95.97, "kappa": 91.25},
        "CatBoost":           {"acc": 94.05, "spec": 93.12, "sens": 94.82,  "f1": 94.49, "kappa": 88.01},
    },
    "poland": {
        "MLP":                {"acc": 99.61, "spec": 99.26, "sens": 99.69,  "f1": 99.65, "kappa": 99.21},
        "LogisticRegression": {"acc": 99.39, "spec": 99.12, "sens": 99.58,  "f1": 99.51, "kappa": 98.76},
        "RandomForest":       {"acc": 99.50, "spec": 99.01, "sens": 99.69,  "f1": 99.53, "kappa": 98.79},
        "SVM":                {"acc": 99.10, "spec": 98.50, "sens": 99.38,  "f1": 99.26, "kappa": 97.85},
        "KNN":                {"acc": 99.18, "spec": 98.85, "sens": 99.25,  "f1": 99.22, "kappa": 98.15},
        "XGBoost":            {"acc": 99.55, "spec": 99.15, "sens": 99.65,  "f1": 99.56, "kappa": 98.92},
        "CatBoost":           {"acc": 99.33, "spec": 99.05, "sens": 99.48,  "f1": 99.41, "kappa": 98.55},
    },
}

OLD_MANUSCRIPT_ABLATION = {
    "moscow": {
        "csp":   {"acc": 87.70, "auc": 87.66},
        "rg":    {"acc": 97.62, "auc": 97.61},
        "fused": {"acc": 99.60, "auc": 99.58},
    },
    "poland": {
        "csp":   {"acc": 81.28, "auc": 81.36},
        "rg":    {"acc": 99.50, "auc": 99.45},
        "fused": {"acc": 99.61, "auc": 99.60},
    },
}


def verify_dataset_outputs(ds_dir: str, expected_n_subj: int, expected_n_ep: int) -> None:
    """Assert that every required file exists and saved metrics match raw prediction CSVs."""
    required_files = [
        "fold_assignment.csv",
        "fold_assignment_loso.csv",
        "epoch_predictions.csv",
        "subject_predictions.csv",
        "metrics_subject_5fold.csv",
        "metrics_subject_5fold.tex",
        "metrics_epoch_5fold.csv",
        "metrics_epoch_5fold.tex",
        "metrics_subject_loso.csv",
        "metrics_subject_loso.tex",
        "metrics_epoch_loso.csv",
        "metrics_epoch_loso.tex",
        "leakage_diagnostic.csv",
        "leakage_diagnostic_summary.csv",
        "leakage_diagnostic_summary.tex",
        "ablation_predictions_subject.csv",
        "ablation_metrics_subject.csv",
        "ablation_metrics_subject.tex",
        "ablation_paired_bootstrap.csv",
        "ablation_paired_bootstrap.tex",
        "sensitivity_predictions_subject.csv",
        "sensitivity_metrics_subject.csv",
        "sensitivity_metrics_subject.tex",
        "sensitivity_paired_bootstrap.csv",
        "sensitivity_paired_bootstrap.tex",
        "explainability_csp_consistency.csv",
        "explainability_csp_consistency.tex",
        "explainability_perm_importance_real.csv",
        "explainability_perm_importance_negctrl.csv",
        "explainability_perm_importance_combined.tex",
        "explainability_stability.csv",
        "explainability_stability.tex",
        "explainability_region_ablation.csv",
        "explainability_region_ablation.tex",
        "explainability_shap_groups.csv",
        "explainability_shap_groups.tex",
    ]
    for fn in required_files:
        p = os.path.join(ds_dir, fn)
        assert os.path.isfile(p) and os.path.getsize(p) > 0, f"Missing/empty output: {p}"

    required_figs = [
        "fig_cm_subject_5fold.png",
        "fig_cm_epoch_5fold.png",
        "fig_cm_subject_loso.png",
        "fig_roc_subject_5fold.png",
        "fig_roc_subject_loso.png",
        "fig_leakage_diagnostic.png",
        "fig_csp_topomaps.png",
        "fig_perm_importance.png",
        "fig_region_ablation.png",
        "fig_shap_groups.png",
    ]
    for fn in required_figs:
        p = os.path.join(ds_dir, "figures", fn)
        assert os.path.isfile(p) and os.path.getsize(p) > 10000, f"Missing/small figure: {p}"

    # Verify raw predictions independently recompute the exact table means
    ep_df = pd.read_csv(os.path.join(ds_dir, "epoch_predictions.csv"))
    su_df = pd.read_csv(os.path.join(ds_dir, "subject_predictions.csv"))
    ms_5f = pd.read_csv(os.path.join(ds_dir, "metrics_subject_5fold.csv"))
    ms_lo = pd.read_csv(os.path.join(ds_dir, "metrics_subject_loso.csv"))

    for m in ms_5f["model"]:
        sub = su_df[(su_df["cv_scheme"] == "5fold_sgkf") & (su_df["model"] == m)]
        assert len(sub) == expected_n_subj * 10
        rep_baccs = [
            utils.compute_binary_metrics(g["y_true"].to_numpy(), g["prob_sz"].to_numpy())["balanced_accuracy"]
            for _, g in sub.groupby("repeat")
        ]
        tab_val = float(ms_5f.loc[ms_5f["model"] == m, "balanced_accuracy_mean"].iloc[0])
        assert abs(np.mean(rep_baccs) - tab_val) < 1e-9, f"Mismatch for {m}: {np.mean(rep_baccs)} vs {tab_val}"
        rep_aucs = [
            utils.compute_binary_metrics(g["y_true"].to_numpy(), g["prob_sz"].to_numpy())["auc"]
            for _, g in sub.groupby("repeat")
        ]
        tab_auc = float(ms_5f.loc[ms_5f["model"] == m, "auc_mean"].iloc[0])
        assert abs(np.mean(rep_aucs) - tab_auc) < 1e-9, f"AUC mismatch for {m}"

        sub_l = su_df[(su_df["cv_scheme"] == "loso") & (su_df["model"] == m)]
        assert len(sub_l) == expected_n_subj
        lo_m = utils.compute_binary_metrics(sub_l["y_true"].to_numpy(), sub_l["prob_sz"].to_numpy())
        tab_lo = float(ms_lo.loc[ms_lo["model"] == m, "balanced_accuracy_mean"].iloc[0])
        assert abs(lo_m["balanced_accuracy"] - tab_lo) < 1e-9
        tab_lo_auc = float(ms_lo.loc[ms_lo["model"] == m, "auc_mean"].iloc[0])
        assert abs(lo_m["auc"] - tab_lo_auc) < 1e-9

    ep_5f_mlp = ep_df[(ep_df["cv_scheme"] == "5fold_sgkf") & (ep_df["model"] == "MLP")]
    assert len(ep_5f_mlp) == expected_n_ep * 10


def _fmt_pct(mean_v: float, sd_v: float, lo_v: float, hi_v: float, show_sd: bool = True) -> str:
    if show_sd:
        return f"{100*mean_v:.1f} ± {100*sd_v:.1f} [{100*lo_v:.1f}, {100*hi_v:.1f}]"
    return f"{100*mean_v:.1f} [{100*lo_v:.1f}, {100*hi_v:.1f}]"


def plot_old_vs_new(results_dir: str) -> None:
    """Create a 300-dpi cross-dataset OLD (leaky) vs NEW (subject-wise) comparison figure."""
    fig, axes = plt.subplots(1, 2, figsize=(13.5, 5.2), dpi=300)
    models = ["MLP", "LogisticRegression", "RandomForest", "SVM", "KNN", "XGBoost", "CatBoost"]
    short = ["MLP", "LR", "RF", "SVM", "KNN", "XGB", "CatB"]

    for ax, (ds_key, ds_label) in zip(
        axes,
        [("moscow", "Dataset-1: Moscow (N=84)"), ("poland", "Dataset-2: Poland RepOD (N=28)")],
    ):
        ms_5f = pd.read_csv(os.path.join(results_dir, ds_key, "metrics_subject_5fold.csv")).set_index("model")
        ms_lo = pd.read_csv(os.path.join(results_dir, ds_key, "metrics_subject_loso.csv")).set_index("model")

        old_acc = [OLD_MANUSCRIPT_MODELS[ds_key][m]["acc"] for m in models]
        new_5f = [100.0 * ms_5f.loc[m, "balanced_accuracy_mean"] for m in models]
        new_5f_err_lo = [100.0 * (ms_5f.loc[m, "balanced_accuracy_mean"] - ms_5f.loc[m, "balanced_accuracy_ci_lo"]) for m in models]
        new_5f_err_hi = [100.0 * (ms_5f.loc[m, "balanced_accuracy_ci_hi"] - ms_5f.loc[m, "balanced_accuracy_mean"]) for m in models]
        new_lo = [100.0 * ms_lo.loc[m, "balanced_accuracy_mean"] for m in models]

        x = np.arange(len(models))
        w = 0.27
        ax.bar(x - w, old_acc, width=w, color="#d62728", alpha=0.82, label="OLD Manuscript (Leaky Epoch Acc)")
        ax.bar(
            x, new_5f, width=w, color="#1f77b4", alpha=0.92,
            yerr=[new_5f_err_lo, new_5f_err_hi], capsize=3,
            label="NEW Subject-Wise 10x5-fold (Subj BalAcc, 95% CI)",
        )
        ax.bar(x + w, new_lo, width=w, color="#2ca02c", alpha=0.85, label="NEW LOSO (Subj BalAcc)")
        ax.axhline(50.0, color="black", ls="--", lw=1.0, alpha=0.6, label="Chance (50%)")

        ax.set_xticks(x)
        ax.set_xticklabels(short, fontsize=9.5, fontweight="bold")
        ax.set_ylim(30, 108)
        ax.set_ylabel("Performance (%)", fontsize=10)
        ax.set_title(ds_label, fontsize=11, fontweight="bold")
        ax.grid(axis="y", alpha=0.25)

    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(
        handles,
        labels,
        loc="upper center",
        bbox_to_anchor=(0.5, 0.96),
        ncol=2,
        fontsize=8.5,
        frameon=True,
    )
    fig.suptitle(
        "Impact of Removing Subject Leakage: OLD Manuscript vs NEW Subject-Wise Evaluation",
        fontsize=12,
        fontweight="bold",
        y=1.03,
    )
    plt.tight_layout(rect=[0, 0, 1, 0.87])
    fig.savefig(os.path.join(results_dir, "fig_old_vs_new_comparison.png"), dpi=300, bbox_inches="tight")
    plt.close(fig)


def generate_summary_md(results_dir: str) -> None:
    """Write results/summary.md purely from saved CSV tables (zero hard-coded new numbers)."""
    lines = [
        "# Summary of Corrected Results: OLD (Leaky) vs NEW (Subject-Wise CV)",
        "",
        "Every NEW number below is programmatically read from the saved CSV files in `results/moscow/` and `results/poland/` (themselves computed from saved out-of-fold predictions). **Dataset-3 (ASZED)** is completely excluded per study decision.",
        "",
        "- **Primary metric unit:** Subject-level (out-of-fold epoch probabilities averaged per subject, threshold 0.5, each subject counts once).",
        "- **CV protocol:** `StratifiedGroupKFold(n_splits=5, shuffle=True)` on `subject_id`, repeated over 10 fixed seeds (`42..51`), plus Leave-One-Subject-Out (LOSO). All transforms (`CSP`, `TangentSpace`, `StandardScaler`) and MLP early stopping (`inner_val` subjects) are fitted strictly inside training subjects.",
        "- **Uncertainty intervals:** `mean ± SD` across repeats (or folds for epoch-level) plus stratified **95% subject-level bootstrap CI (2,000 resamples)**.",
        "",
    ]

    for ds_key, ds_name, old_tab_ref, old_fig_ref in [
        ("moscow", "Dataset-1: Moscow Adolescent EEG (MAEDS, 84 subjects: 39 HC / 45 SZ, 252 epochs)", "Table 8", "Figure 10"),
        ("poland", "Dataset-2: Poland RepOD EEG (28 subjects: 14 HC / 14 SZ, 1,790 epochs)", "Table 9", "Figure 12"),
    ]:
        ds_dir = os.path.join(results_dir, ds_key)
        ms_5f = pd.read_csv(os.path.join(ds_dir, "metrics_subject_5fold.csv")).set_index("model")
        me_5f = pd.read_csv(os.path.join(ds_dir, "metrics_epoch_5fold.csv")).set_index("model")
        ms_lo = pd.read_csv(os.path.join(ds_dir, "metrics_subject_loso.csv")).set_index("model")
        diag = pd.read_csv(os.path.join(ds_dir, "leakage_diagnostic_summary.csv"))
        abl = pd.read_csv(os.path.join(ds_dir, "ablation_metrics_subject.csv"))
        abl_p = pd.read_csv(os.path.join(ds_dir, "ablation_paired_bootstrap.csv"))
        sens = pd.read_csv(os.path.join(ds_dir, "sensitivity_metrics_subject.csv"))
        sens_p = pd.read_csv(os.path.join(ds_dir, "sensitivity_paired_bootstrap.csv"))

        lines += [
            f"## {ds_name}",
            "",
            f"### Replaces Manuscript {old_tab_ref} and {old_fig_ref}: All 7 Classifiers (Fused CSP+RG)",
            "",
            "| Classifier | OLD Leaky Epoch Acc (%) | NEW 10x5-fold Epoch Acc (%) | NEW 10x5-fold Subject Acc (%) | NEW 10x5-fold Subject BalAcc (%) [95% CI] | NEW 10x5-fold Subject AUC (%) [95% CI] | NEW LOSO Subject BalAcc (%) [95% CI] | NEW LOSO Subject AUC (%) [95% CI] |",
            "|---|---|---|---|---|---|---|---|",
        ]
        for m in ["MLP", "LogisticRegression", "RandomForest", "SVM", "KNN", "XGBoost", "CatBoost"]:
            old_a = OLD_MANUSCRIPT_MODELS[ds_key][m]["acc"]
            r_ep = me_5f.loc[m]
            r_su = ms_5f.loc[m]
            r_lo = ms_lo.loc[m]
            lines.append(
                f"| {m} | {old_a:.2f} | "
                f"{100*r_ep['accuracy_mean']:.1f} ± {100*r_ep['accuracy_fold_sd']:.1f} | "
                f"{100*r_su['accuracy_mean']:.1f} ± {100*r_su['accuracy_sd']:.1f} | "
                f"{_fmt_pct(r_su['balanced_accuracy_mean'], r_su['balanced_accuracy_sd'], r_su['balanced_accuracy_ci_lo'], r_su['balanced_accuracy_ci_hi'])} | "
                f"{_fmt_pct(r_su['auc_mean'], r_su['auc_sd'], r_su['auc_ci_lo'], r_su['auc_ci_hi'])} | "
                f"{_fmt_pct(r_lo['balanced_accuracy_mean'], 0.0, r_lo['balanced_accuracy_ci_lo'], r_lo['balanced_accuracy_ci_hi'], show_sd=False)} | "
                f"{_fmt_pct(r_lo['auc_mean'], 0.0, r_lo['auc_ci_lo'], r_lo['auc_ci_hi'], show_sd=False)} |"
            )

        # Full 8-metric subject-level table for MLP & best baseline
        lines += [
            "",
            "#### Full Subject-Level Metrics (10x5-fold Subject-Wise CV, Mean ± SD [95% Bootstrap CI])",
            "",
            "| Classifier | Acc (%) | BalAcc (%) | Sens (%) | Spec (%) | F1 (%) | Kappa (%) | MCC (%) | AUC (%) |",
            "|---|---|---|---|---|---|---|---|---|",
        ]
        for m in ["MLP", "LogisticRegression", "RandomForest", "SVM", "KNN", "XGBoost", "CatBoost"]:
            r = ms_5f.loc[m]
            cols = [
                _fmt_pct(r[f"{k}_mean"], r[f"{k}_sd"], r[f"{k}_ci_lo"], r[f"{k}_ci_hi"])
                for k in utils.METRIC_NAMES
            ]
            lines.append(f"| {m} | " + " | ".join(cols) + " |")

        # Stage 1c Leakage Diagnostic
        lines += [
            "",
            "### Stage 1c Leakage Diagnostic (Logistic Regression, Fused Features)",
            "",
            "| Split Protocol | Labels | Leaked Test Epochs (%) | Epoch BalAcc (%) | Subject BalAcc (%) | Subject AUC (%) |",
            "|---|---|---|---|---|---|",
        ]
        for _, r in diag.iterrows():
            lines.append(
                f"| {r['split_type']} | {r['label_mode']} | {r['leaked_epoch_pct_mean']:.2f}% | "
                f"{100*r['epoch_bal_acc_mean']:.1f} ± {100*r['epoch_bal_acc_sd']:.1f} | "
                f"{100*r['subj_bal_acc_mean']:.1f} ± {100*r['subj_bal_acc_sd']:.1f} | "
                f"{100*r['subj_auc_mean']:.1f} ± {100*r['subj_auc_sd']:.1f} |"
            )

        # Stage 1e Feature Ablation (replaces Manuscript Table 14)
        lines += [
            "",
            "### Replaces Manuscript Table 14: Feature Ablation on Identical Subject-Wise Folds (MLP)",
            "",
            "| Feature Set | OLD Leaky Acc (%) | OLD Leaky AUC (%) | NEW Subject Acc (%) | NEW Subject BalAcc (%) [95% CI] | NEW Subject AUC (%) [95% CI] |",
            "|---|---|---|---|---|---|",
        ]
        abl_mlp = abl[abl["model"] == "MLP"].set_index("feature_set")
        for fset in ["csp", "rg", "fused"]:
            r = abl_mlp.loc[fset]
            old_ab = OLD_MANUSCRIPT_ABLATION[ds_key][fset]
            lines.append(
                f"| {fset.upper()} | {old_ab['acc']:.2f} | {old_ab['auc']:.2f} | "
                f"{100*r['accuracy_mean']:.1f} ± {100*r['accuracy_sd']:.1f} | "
                f"{_fmt_pct(r['balanced_accuracy_mean'], r['balanced_accuracy_sd'], r['balanced_accuracy_ci_lo'], r['balanced_accuracy_ci_hi'])} | "
                f"{_fmt_pct(r['auc_mean'], r['auc_sd'], r['auc_ci_lo'], r['auc_ci_hi'])} |"
            )

        lines += [
            "",
            "#### Paired Subject-Level Bootstrap Comparisons (2,000 Resamples)",
            "",
            "| Comparison (A − B) | ΔBalAcc (pp) [95% CI] | Significant (95%) | ΔAUC (pp) [95% CI] | Significant (95%) |",
            "|---|---|---|---|---|",
        ]
        for _, r in abl_p.iterrows():
            lines.append(
                f"| {r['comparison']} | "
                f"{100*r['balanced_accuracy_diff']:+.1f} [{100*r['balanced_accuracy_ci_lo']:+.1f}, {100*r['balanced_accuracy_ci_hi']:+.1f}] | "
                f"{'Yes' if r['balanced_accuracy_sig_95'] else 'No'} | "
                f"{100*r['auc_diff']:+.1f} [{100*r['auc_ci_lo']:+.1f}, {100*r['auc_ci_hi']:+.1f}] | "
                f"{'Yes' if r['auc_sig_95'] else 'No'} |"
            )

        # Stage 2 Sensitivity Analyses
        lines += [
            "",
            "### Stage 2 Pre-Specified Sensitivity Analyses (Same Folds & Seeds, MLP)",
            "",
            "| Condition | Subject Acc (%) | Subject BalAcc (%) [95% CI] | Subject AUC (%) [95% CI] |",
            "|---|---|---|---|",
        ]
        sens_mlp = sens[sens["model"] == "MLP"].set_index("condition")
        for cond in ["original", "S1_bp_0.5_45Hz", "S2_cov_lwf", "S2_cov_scm_ridge"]:
            r = sens_mlp.loc[cond]
            lines.append(
                f"| {cond} | {100*r['accuracy_mean']:.1f} ± {100*r['accuracy_sd']:.1f} | "
                f"{_fmt_pct(r['balanced_accuracy_mean'], r['balanced_accuracy_sd'], r['balanced_accuracy_ci_lo'], r['balanced_accuracy_ci_hi'])} | "
                f"{_fmt_pct(r['auc_mean'], r['auc_sd'], r['auc_ci_lo'], r['auc_ci_hi'])} |"
            )

        lines += [
            "",
            "#### Sensitivity Paired Differences vs Original (MLP, 2,000 Bootstrap Resamples)",
            "",
            "| Comparison | ΔBalAcc (pp) [95% CI] | Significant (95%) | ΔAUC (pp) [95% CI] | Significant (95%) |",
            "|---|---|---|---|---|",
        ]
        for _, r in sens_p[sens_p["model"] == "MLP"].iterrows():
            lines.append(
                f"| {r['comparison']} | "
                f"{100*r['balanced_accuracy_diff']:+.1f} [{100*r['balanced_accuracy_ci_lo']:+.1f}, {100*r['balanced_accuracy_ci_hi']:+.1f}] | "
                f"{'Yes' if r['balanced_accuracy_sig_95'] else 'No'} | "
                f"{100*r['auc_diff']:+.1f} [{100*r['auc_ci_lo']:+.1f}, {100*r['auc_ci_hi']:+.1f}] | "
                f"{'Yes' if r['auc_sig_95'] else 'No'} |"
            )

        # Stage 3 Explainability Summary (programmatically read from CSVs)
        csp_c = pd.read_csv(os.path.join(ds_dir, "explainability_csp_consistency.csv"))
        perm_r = pd.read_csv(os.path.join(ds_dir, "explainability_perm_importance_real.csv"))
        perm_n = pd.read_csv(os.path.join(ds_dir, "explainability_perm_importance_negctrl.csv")).set_index("group")
        stab = pd.read_csv(os.path.join(ds_dir, "explainability_stability.csv"))
        reg_ab = pd.read_csv(os.path.join(ds_dir, "explainability_region_ablation.csv"))
        shap_g = pd.read_csv(os.path.join(ds_dir, "explainability_shap_groups.csv")).set_index("group")

        lines += [
            "",
            "### Stage 3 Out-of-Fold Explainability Summary (Original MLP; Tangent Features Are Whitened-Space Only)",
            "",
            "**3a. CSP Spatial Pattern Cross-Fold Consistency (Haufe et al., 2014; 50 Folds):** "
            + ", ".join(
                f"{r['component']} `|cos|={r['abs_cos_50folds_mean']:.2f}±{r['abs_cos_50folds_sd']:.2f}`"
                for _, r in csp_c.iterrows()
            ),
            "",
            "**3b/3d/3e. Feature-Block & Scalp-Region Permutation Importance (50 perms × 10 repeats) & Held-Out SHAP (Repeat 0):**",
            "",
            "| Group | # Feats | Real ΔAUC (mean±SD) | Neg-Ctrl ΔAUC | Real ΔBalAcc (mean±SD) | Neg-Ctrl ΔBalAcc | Subject Sum |SHAP| |",
            "|---|---|---|---|---|---|---|",
        ]
        blk_reg = perm_r[perm_r["group"].str.startswith(("BLOCK_", "REG_"))].copy()
        blk_reg["is_reg"] = blk_reg["group"].str.startswith("REG_").astype(int)
        blk_reg = blk_reg.sort_values(["is_reg", "drop_auc_mean"], ascending=[True, False])
        for _, r in blk_reg.iterrows():
            g = r["group"]
            rn = perm_n.loc[g]
            sh = shap_g.loc[g]
            lines.append(
                f"| `{g}` | {int(r['n_features'])} | "
                f"{r['drop_auc_mean']:+.4f} ± {r['drop_auc_repeat_sd']:.4f} | "
                f"{rn['drop_auc_mean']:+.4f} | "
                f"{r['drop_bacc_mean']:+.4f} ± {r['drop_bacc_repeat_sd']:.4f} | "
                f"{rn['drop_bacc_mean']:+.4f} | "
                f"{sh['mean_subj_abs_shap_sum']:.4f} |"
            )

        lines += [
            "",
            "**3e. Importance Rank Stability (Pairwise Spearman ρ):** "
            + "; ".join(
                f"{r['group_type']} {r['label_mode']} ({r['axis']}, {r['metric']}): `{r['spearman_mean']:+.2f}±{r['spearman_sd']:.2f}`"
                for _, r in stab[stab["metric"] == "drop_auc"].iterrows()
            ),
            "",
            "**3c. Retrained Region Ablation (MLP, Subject-Level 10×5-fold):**",
            "",
            "| Mode | Region | # Ch | Subject BalAcc (%) | Subject AUC (%) | ΔAUC vs Full (pp) | Sig (95%) |",
            "|---|---|---|---|---|---|---|",
        ]
        for _, r in reg_ab[reg_ab["model"] == "MLP"].iterrows():
            lines.append(
                f"| `{r['mode']}` | {r['region']} | {int(r['n_channels_used'])} | "
                f"{100*r['balanced_accuracy_mean']:.1f} ± {100*r['balanced_accuracy_sd']:.1f} | "
                f"{100*r['auc_mean']:.1f} ± {100*r['auc_sd']:.1f} | "
                f"{100*r['diff_vs_full_auc']:+.1f} | "
                f"{'Yes' if r['diff_vs_full_auc_sig95'] else 'No'} |"
            )

        lines.append("")

    # Manuscript Figures & Tables Regeneration Checklist
    lines += [
        "## Manuscript Tables & Figures That Must Be Regenerated or Removed",
        "",
        "| Manuscript Item | Status under Corrected Protocol | Replacement Artifact |",
        "|---|---|---|",
        "| Table 1, Table 5, Table 6, Table 7 | Update: remove Dataset-3 (ASZED), correct Poland filter/ref & OAS covariance, remove Fisher $J(f)$ claim | `README.md`, `ERRATUM.md` |",
        "| Table 8 (Dataset-1 Moscow baselines & MLP) | **MUST REGENERATE** (old numbers leaked 95.24% of test epochs) | `results/moscow/metrics_subject_5fold.tex`, `metrics_subject_loso.tex`, `metrics_epoch_5fold.tex` |",
        "| Table 9 (Dataset-2 Poland baselines & MLP) | **MUST REGENERATE** (old numbers leaked 100% of test epochs; old MLP row matched KNN CM) | `results/poland/metrics_subject_5fold.tex`, `metrics_subject_loso.tex`, `metrics_epoch_5fold.tex` |",
        "| Table 10 & Figure 13 (Dataset-3 ASZED) | **REMOVE** (Dataset-3 completely excluded) | Excluded |",
        "| Tables 11–13 (Optimizer, Depth, Dropout ablations) | **REMOVE / INVALIDATED** (tuned on leaky reporting folds; code absent from repo) | Documented in `AUDIT.md` & `ERRATUM.md` |",
        "| Table 14 (CSP vs RG vs CSP+RG ablation) | **MUST REGENERATE** (old numbers leaked; paired bootstrap CIs now included) | `results/{moscow,poland}/ablation_metrics_subject.tex`, `ablation_paired_bootstrap.tex` |",
        "| Table 15 & Table 16 (SOTA comparisons) | **MUST UPDATE** with new subject-level & LOSO metrics (remove Dataset-3) | Computed from `results/{moscow,poland}/metrics_subject_*.csv` |",
        "| Figure 10 (Dataset-1 confusion matrices) | **MUST REGENERATE** at 300 dpi | `results/moscow/figures/fig_cm_subject_5fold.png`, `fig_cm_subject_loso.png` |",
        "| Figure 11 (Train/val loss curves) | **MUST REGENERATE** (old curves came from leaky epoch splits) | Replaced by leak-free ROC & diagnostic figures |",
        "| Figure 12 (Dataset-2 confusion matrices) | **MUST REGENERATE** at 300 dpi | `results/poland/figures/fig_cm_subject_5fold.png`, `fig_cm_subject_loso.png` |",
        "| Figure 14 (Model vs accuracy bar chart) | **MUST REGENERATE** at 300 dpi | `results/fig_old_vs_new_comparison.png` |",
        "| New Figures (Leakage diagnostic, ROC, CSP Haufe topomaps, Permutation importance, Region ablation, SHAP) | **NEW** at 300 dpi | `results/{moscow,poland}/figures/fig_*.png` |",
        "",
    ]

    with open(os.path.join(results_dir, "summary.md"), "w", encoding="utf-8") as f:
        f.write("\n".join(lines))
    print("Wrote results/summary.md cleanly!")


def main() -> None:
    repo_dir = os.path.dirname(os.path.abspath(__file__))
    results_dir = os.path.join(repo_dir, "results")
    verify_dataset_outputs(os.path.join(results_dir, "moscow"), expected_n_subj=84, expected_n_ep=252)
    verify_dataset_outputs(os.path.join(results_dir, "poland"), expected_n_subj=28, expected_n_ep=1790)
    plot_old_vs_new(results_dir)
    generate_summary_md(results_dir)
    print("ALL VERIFICATION ASSERTIONS & SUMMARY GENERATION PASSED!")


if __name__ == "__main__":
    main()
