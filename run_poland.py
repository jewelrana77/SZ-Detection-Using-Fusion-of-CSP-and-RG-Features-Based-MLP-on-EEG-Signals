"""Dataset-2 (Poland / RepOD) complete leak-free evaluation & explainability script.

Dataset sanity contract (asserted inside utils.load_poland):
- 28 subjects (14 HC / 14 SZ), 19 EEG channels (canonical 10-20 order fixing h12.edf),
  250 Hz, 16 s epochs, 1,790 epochs (807 HC / 983 SZ), 6 CSP + 190 RG = 196 fused features.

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
    out_dir = os.path.join(repo_dir, "results", "poland")

    utils.run_dataset_pipeline(
        dataset_key="poland",
        dataset_title="Dataset-2: Poland RepOD EEG (N=28)",
        loader_fn=utils.load_poland,
        ch_names=utils.POLAND_CHANNELS,
        sfreq=250.0,
        regions=utils.POLAND_REGIONS,
        expected_fused_dim=196,
        out_dir=out_dir,
    )


if __name__ == "__main__":
    main()
