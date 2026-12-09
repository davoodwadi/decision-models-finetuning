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
from src.datasets.schedule import build_balanced_stream_a_df, build_question_grouped_stream_a_df
from src.evaluation.validation import validate_all_cached
from src.losses.contrast import ContrastLossConfig, make_contrast_step_fn
from src.losses.het_r2 import HetR2LossConfig, build_uniform_stream_b_df, compile_stream_b, make_het_r2_step_fn
from src.pipelines.hints_diag.evaluation import eval_and_cache_het
from src.pipelines.hints_diag.spec import (
    HEAD_TEMPERATURE,
    KEV_BASE_CHECKPOINT,
    LIVE_VALIDATORS,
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

    micro_chunks = {dataset_name: tuned_config.micro_chunk_for(dataset_name) for dataset_name in exp.train_datasets}
    print(
        f"Active memory settings: micro_chunk={micro_chunks}, "
        f"gradient_checkpointing={tuned_config.gradient_checkpointing}"
    )
    return ModelContext(
        kev_model=kev_model,
        init_trainable_state=init_trainable_state,
        shipped_validation=shipped_validation,
        step0_validation=step0_validation,
        tuned_config=tuned_config,
    )


# Offset between the Stream A and default Stream B builder seeds, so the two draws use unrelated random streams
STREAM_B_SEED_OFFSET = 1_000_003


def default_stream_a_df(exp: DiagExperiment, data: DiagData) -> pd.DataFrame:
    """The Stream A schedule an experiment trains on when the notebook passes none.

    `exp.rows_per_question=None` gives the same-question full pass; an int gives mixed-question balanced epochs.
    Both are seeded with `exp.seed` and draw each row's `k` from `exp.k_schedule`.
    """
    if exp.rows_per_question is None:
        return build_question_grouped_stream_a_df(
            data.train_items_by_dataset, data.base_train_config, k_schedule=data.marginal_config.k_schedule, seed=exp.seed
        )
    return build_balanced_stream_a_df(
        data.train_items_by_dataset,
        data.base_train_config,
        rows_per_question=exp.rows_per_question,
        k_schedule=data.marginal_config.k_schedule,
        seed=exp.seed,
    )


def default_stream_b_df(exp: DiagExperiment, data: DiagData, loss_config: HetR2LossConfig, stream_a_df: pd.DataFrame) -> pd.DataFrame:
    """Uniform Stream B: `loss_config.attrs_per_step` blocks per step drawn from all of that step's dataset blocks."""
    return build_uniform_stream_b_df(
        stream_a_df,
        data.het_r2_tables,
        blocks_per_step=loss_config.attrs_per_step,
        seed=exp.seed + STREAM_B_SEED_OFFSET,
    )


def run_diag_regime(
    exp: DiagExperiment,
    data: DiagData,
    ctx: ModelContext,
    regime_name: str,
    *,
    stream_a_df: pd.DataFrame | None = None,
    stream_b_df: pd.DataFrame | None = None,
) -> object:
    """Train (or reload if already finished) one named `RegimeSpec` from `exp.regimes` on explicit schedules.

    `stream_a_df` / `stream_b_df` are the exact Stream A rows and Stream B blocks to train on (see
    `src.datasets.schedule`). When the notebook omits them, `default_stream_a_df` and (for `het_r2` regimes that use
    Stream B) `default_stream_b_df` build them, so every regime runs through the same DataFrame path.
    """
    regimes_by_name = {r.name: r for r in exp.regimes}
    if regime_name not in regimes_by_name:
        raise KeyError(f"Unknown regime {regime_name!r}; expected one of {list(regimes_by_name)}")
    regime = regimes_by_name[regime_name]

    regime_dir = data.paths["run_root"] / regime.name
    regime_config = dataclasses.replace(
        ctx.tuned_config,
        regime_name=f"{exp.notebook_name}_{exp.run_tag}_{regime.name}",
    )

    stream_a_source = "notebook" if stream_a_df is not None else (
        "question_grouped" if exp.rows_per_question is None else "mixed_question_balanced"
    )
    if stream_a_df is None:
        stream_a_df = default_stream_a_df(exp, data)

    stream_b_source: str | None = None
    if isinstance(regime.loss_config, ContrastLossConfig):
        if stream_b_df is not None:
            raise ValueError(f"Regime {regime.name!r} uses the contrast loss, which has no Stream B; got stream_b_df")
        questions_per_step = stream_a_df.groupby("step")["question"].nunique()
        if int(questions_per_step.max()) != 1:
            raise ValueError(
                f"Regime {regime.name!r}: the contrast loss needs one question per step, but stream_a_df step "
                f"{int(questions_per_step.idxmax())} has {int(questions_per_step.max())} questions"
            )
        step_fn = make_contrast_step_fn(regime.loss_config)
        loss_meta = regime.loss_config.as_dict()
    elif isinstance(regime.loss_config, HetR2LossConfig):
        uses_stream_b = regime.loss_config.w_r2 > 0.0 or regime.loss_config.w_marginal_ce > 0.0
        if uses_stream_b:
            stream_b_source = "notebook" if stream_b_df is not None else "uniform_dataset_blocks"
            if stream_b_df is None:
                stream_b_df = default_stream_b_df(exp, data, regime.loss_config, stream_a_df)
            stream_b_blocks = compile_stream_b(stream_b_df, data.het_r2_tables, stream_a_df)
        elif stream_b_df is not None:
            raise ValueError(f"Regime {regime.name!r} has w_r2 == 0 and w_marginal_ce == 0, so it takes no stream_b_df")
        else:
            stream_b_blocks = None
        step_fn = make_het_r2_step_fn(regime.loss_config, data.het_r2_tables, stream_b_blocks_by_step=stream_b_blocks)
        loss_meta = {
            "kind": "het_r2",
            **regime.loss_config.as_dict(),
            "min_level_n": exp.het_r2_min_level_n,
        }
    else:
        raise TypeError(f"Unsupported loss_config type: {type(regime.loss_config).__name__}")

    # The schedules themselves are hashed into run.json identity by the trainer; this records where they came from
    regime_metadata = {
        **data.base_run_metadata,
        "training_regime": regime_config.regime_name,
        "split_sha256": data.split_sha256,
        "schedule_source": {"stream_a": stream_a_source, "stream_b": stream_b_source},
        "loss": loss_meta,
    }
    if stream_a_source == "mixed_question_balanced":
        regime_metadata["rows_per_question"] = exp.rows_per_question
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
        stream_a_df=stream_a_df,
        stream_b_df=stream_b_df,
        from_scratch=exp.from_scratch,
        live_display=True,
        step_fn=step_fn,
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
