"""CLI entrypoint to run one regime (or shared prep) of `01-het-r2-loss-ablation-k1234` on a cluster GPU.

Matches `code/papers/jmr/train/het-r2-ablation/01-het-r2-loss-ablation-k1234.ipynb` 1-to-1 so outputs
pulled back via `cluster/pull-narval.sh` reload directly inside the local notebook without retraining.

Usage:
    python cluster/run_ablation_regime.py --list
    python cluster/run_ablation_regime.py --prep-only
    python cluster/run_ablation_regime.py --regime legacy_unscaled_r2
    python cluster/run_ablation_regime.py --regime rms_scaled_r2_w3
"""

from __future__ import annotations

import argparse
import dataclasses
from pathlib import Path
import sys

PAPER_DIR = Path(__file__).resolve().parents[1]
if str(PAPER_DIR) not in sys.path:
    sys.path.insert(0, str(PAPER_DIR))

from src.losses.het_r2 import HetR2LossConfig
from src.pipelines.hints_diag import (
    DiagExperiment,
    RegimeSpec,
    evaluate_diag_results,
    init_models_and_tune,
    prepare_hints_diag_data,
    resolve_paper_dir,
    run_diag_regime,
    verify_diag_checkpoints,
)


def build_het_r2_ablation_v1(*, from_scratch: bool = False) -> DiagExperiment:
    """Return the exact `DiagExperiment` defined in `01-het-r2-loss-ablation-k1234.ipynb`."""
    return DiagExperiment(
        notebook_name="01-het-r2-loss-ablation-k1234",
        run_group="het-r2-ablation",
        regime_group_tag="het_r2_ablation_v1",
        k_schedule=(1, 2, 3, 4),
        epochs=1,
        sample_size=128,
        lr=1e-5,
        grad_clip=2.0,
        best_metric="hints7_val20/R2_het_avg",
        best_mode="max",
        eval_every_steps=200,
        het_r2_min_level_n=20,
        # ASSUMPTION: pin micro_chunk=16, gradient_checkpointing=False to match local RTX 5090 run_identity cleanly
        auto_tune_memory=False,
        micro_chunk=16,
        gradient_checkpointing=False,
        from_scratch=from_scratch,
        regimes=(
            RegimeSpec(
                name="rms_scaled_r2_w1_floored",
                label="P1: RMS-scaled R2 (w_ce=1, w_r2=1, floored)",
                short="P1: RMS w=1 floor",
                color="#257de0",
                loss_config=HetR2LossConfig(
                    w_ce=1.0,
                    w_r2=1.0,
                    w_marginal_ce=0.0,
                    den_mode="floored",
                    min_attr_den_ratio=1.0,
                    attrs_per_step=4,
                    normalize_r2_by_rms_shift=True,
                ),
            ),
            RegimeSpec(
                name="rms_scaled_r2_w3_floored",
                label="P2: RMS-scaled R2 (w_ce=1, w_r2=3, floored)",
                short="P2: RMS w=3 floor",
                color="#f47230",
                loss_config=HetR2LossConfig(
                    w_ce=1.0,
                    w_r2=3.0,
                    w_marginal_ce=0.0,
                    den_mode="floored",
                    min_attr_den_ratio=1.0,
                    attrs_per_step=4,
                    normalize_r2_by_rms_shift=True,
                ),
            ),
            RegimeSpec(
                name="r2_w3_marginal_ce_only",
                label="P3: Stream-B only R2 + 1-trait CE (w_r2=3, w_mce=1, floored)",
                short="P3: Stream-B R2+1TCE",
                color="#00b894",
                loss_config=HetR2LossConfig(
                    w_ce=0.0,
                    w_r2=3.0,
                    w_marginal_ce=1.0,
                    den_mode="floored",
                    min_attr_den_ratio=1.0,
                    attrs_per_step=4,
                    normalize_r2_by_rms_shift=True,
                ),
            ),
            RegimeSpec(
                name="rms_scaled_r2_w1",
                label="P4: RMS-scaled R2 (w_ce=1, w_r2=1, exact)",
                short="P4: RMS w=1 exact",
                color="#f2a600",
                loss_config=HetR2LossConfig(
                    w_ce=1.0,
                    w_r2=1.0,
                    w_marginal_ce=0.0,
                    den_mode="exact",
                    attrs_per_step=4,
                    normalize_r2_by_rms_shift=True,
                ),
            ),
            RegimeSpec(
                name="legacy_unscaled_r2",
                label="P5: Legacy unscaled R2 (w_ce=1, w_r2=1, exact)",
                short="P5: Legacy unscaled",
                color="#ee7fac",
                loss_config=HetR2LossConfig(
                    w_ce=1.0,
                    w_r2=1.0,
                    w_marginal_ce=0.0,
                    den_mode="exact",
                    attrs_per_step=4,
                    normalize_r2_by_rms_shift=False,
                ),
            ),
            RegimeSpec(
                name="rms_scaled_r2_w3",
                label="P6: RMS-scaled R2 (w_ce=1, w_r2=3, exact)",
                short="P6: RMS w=3 exact",
                color="#008a17",
                loss_config=HetR2LossConfig(
                    w_ce=1.0,
                    w_r2=3.0,
                    w_marginal_ce=0.0,
                    den_mode="exact",
                    attrs_per_step=4,
                    normalize_r2_by_rms_shift=True,
                ),
            ),
        ),
    )


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    """Parse CLI arguments for single-regime execution or shared pre-population."""
    parser = argparse.ArgumentParser(description="Run one het_r2 ablation regime on GPU.")
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--list", action="store_true", help="List available regime names and exit (CPU only).")
    mode.add_argument(
        "--prep-only",
        action="store_true",
        help="Populate split manifest, split-half cache, shipped/step0 evals, and memory tune once before array jobs.",
    )
    mode.add_argument("--regime", type=str, help="Single regime name to train, evaluate, and verify.")
    parser.add_argument("--skip-eval", action="store_true", help="Skip post-training 3-benchmark het_eval caching.")
    parser.add_argument("--skip-verify", action="store_true", help="Skip best.pt reload parity verification.")
    parser.add_argument("--from-scratch", action="store_true", help="Ignore existing checkpoints/caches and retrain.")
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> None:
    args = parse_args(argv)
    paper_dir = resolve_paper_dir(PAPER_DIR)
    exp = build_het_r2_ablation_v1(from_scratch=args.from_scratch)
    regimes_by_name = {r.name: r for r in exp.regimes}

    if args.list:
        print(f"Run root: {exp.paths(paper_dir)['run_root']}")
        for idx, regime in enumerate(exp.regimes, start=1):
            print(f"  P{idx}: {regime.name:28s} | {regime.label}")
        return

    if args.regime is not None and args.regime not in regimes_by_name:
        raise KeyError(f"Unknown --regime {args.regime!r}; expected one of {list(regimes_by_name)}")

    data = prepare_hints_diag_data(exp, paper_dir=paper_dir)
    ctx = init_models_and_tune(exp, data)

    if args.prep_only:
        print("[prep-only] Shared split, baselines, and memory tune cached. Ready for parallel --regime jobs.")
        return

    regime_name = str(args.regime)
    target_regime = regimes_by_name[regime_name]
    result = run_diag_regime(exp, data, ctx, regime_name)

    active_exp = dataclasses.replace(exp, regimes=(target_regime,))
    results = {regime_name: result}
    if not args.skip_eval:
        evaluate_diag_results(active_exp, data, ctx, results)
    if not args.skip_verify:
        verify_diag_checkpoints(active_exp, data, ctx, results)


if __name__ == "__main__":
    main()
