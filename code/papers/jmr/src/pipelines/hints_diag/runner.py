"""GPU model initialization, memory auto-tuning, and regime training orchestration for HINTS 7 diagnostics."""

from __future__ import annotations

import dataclasses
import os

from IPython.display import Markdown, display
import pandas as pd
import torch

from src.core.model_state import (
    assert_matches_shipped_adapter,
    build_kev_model,
    free_gpu,
    snapshot_trainable,
)
from src.core.progress import HtmlProgress
from src.datasets.batching import (
    build_question_grouped_epoch_samples,
    question_grouped_steps_per_epoch,
)
from src.evaluation.validation import validate_all_cached
from src.losses.contrast import ContrastLossConfig, make_contrast_step_fn
from src.losses.het_r2 import HetR2LossConfig, make_het_r2_step_fn
from src.pipelines.hints_diag.evaluation import eval_and_cache_het
from src.pipelines.hints_diag.spec import (
    HEAD_TEMPERATURE,
    KEV_BASE_CHECKPOINT,
    LIVE_VALIDATORS,
    TRAIN_DATASET,
    VAL_CROSS_SURVEY,
    VAL_IN_SURVEY,
    WEIGHTS_DTYPE,
    DiagData,
    DiagExperiment,
    ModelContext,
)
from src.training.marginal_trainer import run_marginal_training
from src.training.memory_tune import auto_tune_memory_config


def init_models_and_tune(exp: DiagExperiment, data: DiagData) -> ModelContext:
    """Evaluate off-the-shelf + step-0 baselines, display baseline table, and auto-tune GPU memory."""
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA GPU is required to run Kev-0.8B bf16 training and fused evaluation")

    het_bar = HtmlProgress(total=0, initial=0, description="het_eval", unit="batch")

    # 1. Off-the-shelf shipped Kev-0.8B baseline
    free_gpu()
    assert_matches_shipped_adapter(KEV_BASE_CHECKPOINT, data.shipped_config)
    shipped_model = build_kev_model(
        KEV_BASE_CHECKPOINT,
        data.shipped_config,
        device="cuda",
        weights_dtype=WEIGHTS_DTYPE,
        head_temperature=HEAD_TEMPERATURE,
    )
    shipped_snapshot = snapshot_trainable(shipped_model)
    shipped_validation, _ = validate_all_cached(
        shipped_model,
        data.validators,
        shipped_snapshot,
        model_key=data.shipped_model_key,
        cache_dir=data.paths["cache_dir"],
    )
    eval_and_cache_het(shipped_model, exp, data, "shipped_kev", "Off-the-shelf Kev-0.8B (r16)", {"kind": "shipped"}, het_bar)
    del shipped_model, shipped_snapshot
    free_gpu()

    # 2. Fresh LoRA rank-128 training model + step-0 validation + auto-tune
    torch.manual_seed(exp.seed)
    kev_model = build_kev_model(
        KEV_BASE_CHECKPOINT,
        data.base_train_config,
        device="cuda",
        weights_dtype=WEIGHTS_DTYPE,
        head_temperature=HEAD_TEMPERATURE,
    )
    init_trainable_state = snapshot_trainable(kev_model)
    step0_validation, _ = validate_all_cached(
        kev_model,
        data.validators,
        init_trainable_state,
        model_key=data.model_key,
        cache_dir=data.paths["cache_dir"],
    )
    eval_and_cache_het(kev_model, exp, data, "step0_fresh", "Step 0 (fresh r128)", {"kind": "step0"}, het_bar)
    het_bar.close()

    baseline_rows = []
    for b_label, val_out in (("off_the_shelf", shipped_validation), ("step0_fresh", step0_validation)):
        row: dict[str, object] = {"model": b_label}
        for vname in LIVE_VALIDATORS:
            m = val_out[vname][0]
            row[f"{vname}/dist_kl"] = float(m["dist_kl"])
            row[f"{vname}/R2_het_avg"] = float(m["R2_het_avg"])
            row[f"{vname}/slope_s_avg"] = float(m["slope_s_avg"])
            row[f"{vname}/disp_ratio_avg"] = float(m["disp_ratio_avg"])
        baseline_rows.append(row)
    display(pd.DataFrame(baseline_rows).set_index("model").round(4))

    tuned_config = data.base_train_config
    if exp.auto_tune_memory:
        memory_tune = auto_tune_memory_config(
            model=kev_model,
            init_snapshot=init_trainable_state,
            items_by_dataset=data.train_items_by_dataset,
            config=data.base_train_config,
            run_dir=data.paths["memory_tune_dir"],
            from_scratch=exp.from_scratch,
            max_vram_fraction=exp.auto_tune_max_vram_fraction,
        )
        tuned_config = memory_tune.config
        if not memory_tune.summary_df.empty:
            display(memory_tune.summary_df)

    print(
        f"Active memory settings: micro_chunk={tuned_config.micro_chunk_for(TRAIN_DATASET)}, "
        f"gradient_checkpointing={tuned_config.gradient_checkpointing}"
    )
    return ModelContext(
        kev_model=kev_model,
        init_trainable_state=init_trainable_state,
        shipped_validation=shipped_validation,
        step0_validation=step0_validation,
        tuned_config=tuned_config,
    )


def run_diag_regime(
    exp: DiagExperiment,
    data: DiagData,
    ctx: ModelContext,
    regime_name: str,
) -> object:
    """Train (or reload if already finished) one named `RegimeSpec` from `exp.regimes`."""
    regimes_by_name = {r.name: r for r in exp.regimes}
    if regime_name not in regimes_by_name:
        raise KeyError(f"Unknown regime {regime_name!r}; expected one of {list(regimes_by_name)}")
    regime = regimes_by_name[regime_name]

    rolling_steps = max(1, data.epoch_steps // 20)
    regime_dir = data.paths["run_root"] / regime.name
    regime_config = dataclasses.replace(
        ctx.tuned_config,
        regime_name=f"{exp.notebook_name}_{exp.run_tag}_{regime.name}",
    )
    if isinstance(regime.loss_config, ContrastLossConfig):
        step_fn = make_contrast_step_fn(regime.loss_config)
        loss_meta = regime.loss_config.as_dict()
    elif isinstance(regime.loss_config, HetR2LossConfig):
        if data.het_r2_table is None:
            raise RuntimeError("HetR2Table was not built for het_r2 regime")
        step_fn = make_het_r2_step_fn(
            regime.loss_config,
            data.het_r2_table,
            q_batches_by_qid=data.train_q_batches,
        )
        loss_meta = {
            "kind": "het_r2",
            **regime.loss_config.as_dict(),
            "min_level_n": exp.het_r2_min_level_n,
            "q_batch_weighted": True,
        }
    else:
        raise TypeError(f"Unsupported loss_config type: {type(regime.loss_config).__name__}")

    regime_metadata = {
        **data.base_run_metadata,
        "training_regime": regime_config.regime_name,
        "split_sha256": data.split_sha256,
        "batching": "question_grouped",
        "loss": loss_meta,
    }
    display(Markdown(f"### Regime `{regime.name}`: {regime.label} (`k_schedule={exp.k_schedule}`)"))
    run_result = run_marginal_training(
        model=ctx.kev_model,
        init_snapshot=ctx.init_trainable_state,
        items_by_dataset=data.train_items_by_dataset,
        lookups_by_dataset=data.marginal_lookups_by_dataset,
        validators=data.validators,
        step0_validation=ctx.step0_validation,
        config=regime_config,
        marginal_config=data.marginal_config,
        run_dir=regime_dir,
        run_metadata=regime_metadata,
        from_scratch=exp.from_scratch,
        live_display=True,
        rolling_steps=rolling_steps,
        step_fn=step_fn,
        batch_builder=build_question_grouped_epoch_samples,
        steps_per_epoch_fn=question_grouped_steps_per_epoch,
        skip_stream_a_augmentation=(
            isinstance(regime.loss_config, HetR2LossConfig) and regime.loss_config.w_ce == 0.0
        ),
    )
    best_step = int(run_result.best["step"])
    best_row = run_result.val_history_df.loc[run_result.val_history_df["step"] == best_step].iloc[0]
    print(
        f"[{regime.name}] Done -> {run_result.run_dir} | "
        f"best {exp.best_metric}={run_result.best['value']:.5f} @step {best_step} | "
        f"hints7_val20 R2_het={best_row[f'{VAL_IN_SURVEY}/R2_het_avg']:+.4f} "
        f"(s={best_row[f'{VAL_IN_SURVEY}/slope_s_avg']:.4f}) | "
        f"shed2025 KL={best_row[f'{VAL_CROSS_SURVEY}/dist_kl']:.5f}, "
        f"R2_het={best_row[f'{VAL_CROSS_SURVEY}/R2_het_avg']:+.4f} "
        f"(s={best_row[f'{VAL_CROSS_SURVEY}/slope_s_avg']:.4f})"
    )
    free_gpu()
    return run_result


REGIME_ENV_VAR = "REGIME"


def selected_regimes(exp: DiagExperiment) -> tuple[str, ...]:
    """Regime names this process should train: those in the `REGIME` environment variable, else all of `exp.regimes`.

    `REGIME` holds one name or several separated by commas. It is set by `slurm/train-notebook-narval.sbatch`, so a
    cluster job of a notebook trains only its regime, while the same notebook run locally (no `REGIME`) trains every
    regime. An unknown name raises, so a typo cannot silently skip every regime.
    """
    names = tuple(r.name for r in exp.regimes)
    raw = os.environ.get(REGIME_ENV_VAR, "").strip()
    if not raw:
        return names
    chosen = tuple(dict.fromkeys(n.strip() for n in raw.split(",") if n.strip()))
    unknown = [n for n in chosen if n not in names]
    if unknown or not chosen:
        raise KeyError(f"{REGIME_ENV_VAR}={raw!r}: unknown regime(s) {unknown}; expected some of {list(names)}")
    return chosen


def regime_selected(exp: DiagExperiment, regime_name: str) -> bool:
    """Whether a notebook's cell for `regime_name` should train it in this process (see `selected_regimes`)."""
    if regime_name not in {r.name for r in exp.regimes}:
        raise KeyError(f"Unknown regime {regime_name!r}; expected one of {[r.name for r in exp.regimes]}")
    return regime_name in selected_regimes(exp)


def run_diag_regimes(exp: DiagExperiment, data: DiagData, ctx: ModelContext) -> dict[str, object]:
    """Train every `RegimeSpec` in `exp.regimes` from the identical step-0 initialization."""
    return {regime.name: run_diag_regime(exp, data, ctx, regime.name) for regime in exp.regimes}
