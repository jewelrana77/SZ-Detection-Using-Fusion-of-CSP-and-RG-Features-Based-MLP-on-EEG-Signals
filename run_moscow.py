"""Dataset-1 (Moscow / MAEDS) complete leak-free evaluation & explainability script.

Dataset sanity contract (asserted inside utils.load_moscow):
- 84 subjects (39 HC / 45 SZ), 16 EEG channels, 128 Hz, 20 s epochs,
  252 epochs (3 per subject), 6 CSP + 136 RG = 142 fused features.

Runs:
- Stage 1b: Subject-wise 10x5-fold StratifiedGroupKFold (seeds 42..51) + LOSO
- Stage 1c: Leakage diagnostic (old random vs new subject-wise, real vs permuted)
- Stage 1d: Subject-level (primary) and epoch-level metrics + 95% subject bootstrap CIs
- Stage 1e: CSP-only, RG-only, Fused ablation + paired subject bootstrap CIs
- Stage 2:  Pre-specified sensitivities (S1: 0.5-45 Hz; S2: LWF and minimal-ridge SCM)
- Stage 3:  Haufe CSP topographies, group permutation importance + stability +
            permuted-label negative control, region ablation, and held-out MLP SHAP
"""

import os
import utils


def main() -> None:
    repo_dir = os.path.dirname(os.path.abspath(__file__))
    out_dir = os.path.join(repo_dir, "results", "moscow")

    utils.run_dataset_pipeline(
        dataset_key="moscow",
        dataset_title="Dataset-1: Moscow Adolescent EEG (MAEDS, N=84)",
        loader_fn=utils.load_moscow,
        ch_names=utils.MOSCOW_CHANNELS,
        sfreq=128.0,
        regions=utils.MOSCOW_REGIONS,
        expected_fused_dim=142,
        out_dir=out_dir,
    )


if __name__ == "__main__":
    main()
