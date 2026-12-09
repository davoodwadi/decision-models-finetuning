"""Schedule-driven marginal trainer (`run_marginal_training`) and the default soft-CE step (`soft_ce_one_pass_step`).

A run trains on exactly the rows of its Stream A DataFrame (and the `R2_het` blocks of its Stream B DataFrame, bound
into `step_fn`); see `src.datasets.schedule`. Both frames are hashed into `run.json` identity and stored as Parquet
in the run folder.
"""

from __future__ import annotations

from collections.abc import Callable, Mapping
from dataclasses import dataclass
import math
from pathlib import Path
import random
import time

import numpy as np
import pandas as pd
import torch

from data.base import make_view
from src.core import runs
from src.core.config import COMPOSITE_SELECTION_METRICS, EXTRA_VALIDATOR_METRICS, METRIC_NAMES, TrainConfig
from src.core.model_state import (
    assert_model_lora_config,
    free_gpu,
    model_device_str,
    reset_trainable,
    set_checkpointing,
    snapshot_trainable,
    sync_device,
)
from src.core.progress import HtmlProgress, NullProgress, PROGRESS_INTERVAL_SEC
from src.datasets.batching import split_into_chunks
from src.datasets.marginals import DEFAULT_K_SCHEDULE, SIMPLEX_TOL, MarginalLookup, validate_k_schedule
from src.datasets.schedule import (
    STREAM_A_COLUMNS,
    STREAM_B_COLUMNS,
    CompiledStreamA,
    ScheduleIndex,
    canonical_stream_b_frame,
    collate_stream_a_step,
    schedule_sha256,
    validate_and_compile_stream_a,
)
from src.evaluation.validation import PopulationValidator, validate_all
from src.training.display import LiveDisplay, make_val_row
from src.training.trainer import (
    RunResult,
    composite_value,
    json_ready,
    load_run,
    make_optimizer,
    make_scheduler,
    per_dataset_summary,
    sample_num_options,
    task_log_probs,
    validators_due,
)

# `step_fn(model, sample_items, micro_chunk, device, rng, chunk_bar, *, step)`; `step` is the 1-based schedule step
StepFn = Callable[..., tuple[float, dict[str, float]]]

STREAM_A_PARQUET = "stream_a_schedule.parquet"
STREAM_B_PARQUET = "stream_b_schedule.parquet"

# Core columns owned by `run_marginal_training`; custom `step_fn` metrics must not overwrite them.
RESERVED_STEP_COLUMNS: frozenset[str] = frozenset(
    {
        "step",
        "epoch",
        "dataset",
        "sample_items",
        "rows_seen",
        "ce_loss",
        "grad_norm",
        "was_clipped",
        "lr",
        "step_ms",
        "mean_k",
        "frac_full",
        "mean_marginal_n",
        "frac_soft",
    }
)


@dataclass(frozen=True)
class MarginalConfig:
    """Validated marginal augmentation settings recorded into `run.json` identity."""

    k_schedule: tuple[int | str, ...] = DEFAULT_K_SCHEDULE

    def __post_init__(self) -> None:
        normalized = validate_k_schedule(self.k_schedule)
        object.__setattr__(self, "k_schedule", normalized)

    def as_dict(self) -> dict[str, object]:
        """Return a JSON-serializable dict for `run.json` identity tracking."""
        return {"k_schedule": list(self.k_schedule)}


def _validate_soft_target_tensor(
    y_flat: torch.Tensor,
    num_options: list[int],
    *,
    context: str,
    atol: float = SIMPLEX_TOL,
) -> None:
    """Assert `y_flat` is a 1D finite float64 tensor of valid per-question probability simplices."""
    if y_flat.ndim != 1 or int(y_flat.shape[0]) != sum(num_options):
        raise ValueError(
            f"{context}: expected 1D y_flat of length {sum(num_options)}, got shape {tuple(y_flat.shape)}"
        )
    if not bool(torch.isfinite(y_flat).all()):
        raise ValueError(f"{context}: y_flat contains non-finite values")
    if bool((y_flat < 0.0).any()):
        raise ValueError(f"{context}: y_flat contains negative probabilities")
    for task_dist in torch.split(y_flat, num_options):
        mass = float(task_dist.sum())
        if abs(mass - 1.0) > atol:
            raise ValueError(f"{context}: task target sums to {mass:.10f}, expected 1.0 within {atol}")


def forward_chunk_logits_soft(
    model,
    chunk: list[dict],
    device: str,
    rng: random.Random,
    *,
    target_atol: float = SIMPLEX_TOL,
) -> torch.Tensor:
    """Build each item's view (shuffling persona order with `rng`), validate soft targets, and return flat float64 logits."""
    if not chunk:
        raise ValueError("chunk must not be empty")

    encoded_batch = []
    for item in chunk:
        context = f"{item['dataset']}/{item['caseid']}/{item['qids']}"
        item_y_flat = item["y_flat"].to(dtype=torch.float64)
        _validate_soft_target_tensor(item_y_flat, item["num_options"], context=context, atol=target_atol)

        encoded_item, prepared_targets = model.prepare(make_view(item["record"], rng=rng))
        prepared_flat = torch.cat([question["target"].to(dtype=torch.float64) for question in prepared_targets])
        if prepared_flat.shape != item_y_flat.shape or not torch.allclose(
            prepared_flat, item_y_flat, rtol=0.0, atol=target_atol
        ):
            raise AssertionError(
                f"{context}: Kev prepared targets {prepared_flat.tolist()} != item soft target {item_y_flat.tolist()}"
            )
        encoded_batch.append(encoded_item)

    if device == "cuda":
        with torch.autocast("cuda", dtype=torch.bfloat16):
            logits_per_item = model.forward(encoded_batch, shared_prefix=False)
    elif device == "cpu":
        logits_per_item = model.forward(encoded_batch, shared_prefix=False)
    else:
        raise ValueError(f"Unsupported device {device!r}; expected 'cuda' or 'cpu'")
    if len(logits_per_item) != len(chunk):
        raise ValueError(f"model.forward returned {len(logits_per_item)} items, expected {len(chunk)}")

    flat_logit_parts: list[torch.Tensor] = []
    for item, item_logits in zip(chunk, logits_per_item, strict=True):
        observed_option_counts = [int(question_logits.shape[0]) for question_logits in item_logits]
        if observed_option_counts != item["num_options"]:
            raise ValueError(
                f"{item['caseid']}: logits option counts {observed_option_counts} != expected {item['num_options']}"
            )
        for question_logits in item_logits:
            flat_logit_parts.append(question_logits.to(dtype=torch.float64))
    return torch.cat(flat_logit_parts, dim=0)


def soft_ce_one_pass_step(
    model,
    sample_items: list[dict],
    micro_chunk: int,
    device: str,
    rng: random.Random,
    chunk_bar: HtmlProgress | NullProgress | None = None,
    *,
    step: int,
) -> tuple[float, dict[str, float]]:
    """Exact one-pass micro-chunked cross-entropy gradient accumulation over soft probability targets."""
    del step  # Plain soft CE has no per-step schedule beyond the Stream A batch
    total_tasks = len(sample_num_options(sample_items))
    if total_tasks == 0:
        raise ValueError("sample_items has zero tasks")

    active_bar = chunk_bar if chunk_bar is not None else NullProgress()
    micro_chunks = split_into_chunks(sample_items, micro_chunk)
    active_bar.reset(total=len(micro_chunks))
    active_bar.set_description("soft-ce (forward + backward)")
    sync_device(device)
    step_start_time = time.perf_counter()

    total_nll_nats = 0.0
    total_target_entropy_nats = 0.0
    forward_sec = 0.0
    backward_sec = 0.0

    for chunk in micro_chunks:
        forward_start = time.perf_counter()
        chunk_logits = forward_chunk_logits_soft(model, chunk, device, rng)
        chunk_log_probs = task_log_probs(chunk_logits, sample_num_options(chunk))
        chunk_soft_targets = torch.cat([item["y_flat"] for item in chunk]).to(
            device=chunk_log_probs.device, dtype=chunk_log_probs.dtype
        )
        if chunk_log_probs.shape[0] != chunk_soft_targets.shape[0]:
            raise ValueError(
                f"Chunk log_probs length {chunk_log_probs.shape[0]} != targets length {chunk_soft_targets.shape[0]}"
            )

        chunk_nll_sum = -(chunk_soft_targets * chunk_log_probs).sum()
        chunk_loss = chunk_nll_sum / total_tasks
        sync_device(device)
        forward_end = time.perf_counter()
        forward_sec += forward_end - forward_start

        positive_targets = chunk_soft_targets.detach()[chunk_soft_targets.detach() > 0.0]
        total_target_entropy_nats += float(-(positive_targets * torch.log(positive_targets)).sum())

        chunk_loss.backward()
        total_nll_nats += float(chunk_nll_sum.detach())
        del chunk_logits, chunk_log_probs, chunk_soft_targets, chunk_nll_sum, chunk_loss
        sync_device(device)
        backward_sec += time.perf_counter() - forward_end
        active_bar.update(1)

    mean_ce_loss = total_nll_nats / total_tasks
    if not math.isfinite(mean_ce_loss):
        raise ValueError(f"Non-finite training CE loss: {mean_ce_loss}")
    mean_target_entropy_nats = total_target_entropy_nats / total_tasks
    train_kl_nats = max(0.0, mean_ce_loss - mean_target_entropy_nats)
    step_info = {
        "fwd_ms": forward_sec * 1000.0,
        "bwd_ms": backward_sec * 1000.0,
        "total_ms": (time.perf_counter() - step_start_time) * 1000.0,
        "target_entropy_nats": mean_target_entropy_nats,
        "train_kl_nats": train_kl_nats,
    }
    return mean_ce_loss, step_info


def _extract_step_info(step_info: Mapping[str, object], step: int) -> tuple[float, float, dict[str, float]]:
    """Validate required timings and extract extra scalar metrics returned by `step_fn`."""
    for required_key in ("fwd_ms", "bwd_ms"):
        if required_key not in step_info:
            raise KeyError(f"Step {step}: step_fn result is missing required key {required_key!r}")
    fwd_ms = float(step_info["fwd_ms"])
    bwd_ms = float(step_info["bwd_ms"])
    if not (math.isfinite(fwd_ms) and math.isfinite(bwd_ms)):
        raise ValueError(f"Step {step}: non-finite step timings fwd_ms={fwd_ms}, bwd_ms={bwd_ms}")

    extras: dict[str, float] = {}
    for key, value in step_info.items():
        if key in ("fwd_ms", "bwd_ms", "total_ms"):
            continue
        if key in RESERVED_STEP_COLUMNS:
            raise ValueError(
                f"Step {step}: step_fn returned reserved column name {key!r}; "
                f"reserved columns are {sorted(RESERVED_STEP_COLUMNS)}"
            )
        if isinstance(value, bool) or not isinstance(value, (int, float, np.integer, np.floating)):
            raise TypeError(f"Step {step}: extra step_fn metric {key!r} must be a scalar number, got {type(value).__name__}")
        float_val = float(value)
        if math.isinf(float_val):
            raise ValueError(f"Step {step}: extra step_fn metric {key!r} is infinite: {float_val}")
        extras[str(key)] = float_val
    return fwd_ms, bwd_ms, extras


def _marginal_step_stats(augmented_items: list[dict]) -> dict[str, float]:
    """Summarize per-step marginal k, full-persona rate, subgroup size n, and soft-target fraction."""
    effective_ks = [int(item["marginal_effective_k"]) for item in augmented_items]
    is_full_flags = [bool(item["marginal_is_full"]) for item in augmented_items]
    marginal_ns = [int(item["marginal_n"]) for item in augmented_items]
    return {
        "mean_k": float(np.mean(effective_ks)),
        "frac_full": float(np.mean(is_full_flags)),
        "mean_marginal_n": float(np.mean(marginal_ns)),
        "frac_soft": float(np.mean([n > 1 for n in marginal_ns])),
    }


def _build_resume_state(
    *,
    step: int,
    model,
    optimizer,
    scheduler,
    rng: random.Random,
    rows_seen: int,
    train_elapsed_sec: float,
    step_rows: list[dict],
    val_rows: list[dict],
    best: dict,
    best_validation: dict,
    best_row: dict,
    last_validation: dict,
) -> dict:
    """Package the resumable state written to `last.pt`; the schedule itself is fixed by `run.json` identity."""
    return {
        "step": step,
        "trainable": snapshot_trainable(model),
        "optimizer": optimizer.state_dict(),
        "scheduler": scheduler.state_dict(),
        "rng": runs.rng_states(rng),
        "rows_seen": rows_seen,
        "train_elapsed_sec": train_elapsed_sec,
        "step_rows": step_rows,
        "val_rows": val_rows,
        "best": best,
        "best_validation": best_validation,
        "best_row": best_row,
        "last_validation": last_validation,
    }


def _validate_schedule_against_config(
    compiled_a: CompiledStreamA,
    config: TrainConfig,
    marginal_config: MarginalConfig,
) -> None:
    """Require the Stream A schedule to agree with the run config recorded in `run.json`."""
    unknown_datasets = sorted(compiled_a.datasets - set(config.train_datasets))
    if unknown_datasets:
        raise ValueError(f"stream_a_df uses datasets {unknown_datasets} outside config.train_datasets {list(config.train_datasets)}")
    if compiled_a.num_epochs != config.epochs:
        raise ValueError(f"stream_a_df spans {compiled_a.num_epochs} epoch(s), but config.epochs={config.epochs}")
    unknown_ks = sorted(map(str, compiled_a.k_values - set(marginal_config.k_schedule)))
    if unknown_ks:
        raise ValueError(
            f"stream_a_df uses k values {unknown_ks} outside marginal_config.k_schedule {list(marginal_config.k_schedule)}; "
            "widen k_schedule so run.json records every k that is trained"
        )


def run_marginal_training(
    model,
    init_snapshot: dict[str, torch.Tensor],
    items_by_dataset: Mapping[str, list[dict]],
    lookups_by_dataset: Mapping[str, MarginalLookup],
    validators: Mapping[str, PopulationValidator],
    step0_validation: Mapping[str, tuple[dict[str, float], pd.DataFrame]],
    config: TrainConfig,
    marginal_config: MarginalConfig,
    run_dir: Path,
    run_metadata: dict,
    *,
    stream_a_df: pd.DataFrame,
    stream_b_df: pd.DataFrame | None,
    from_scratch: bool,
    live_display: bool,
    rolling_steps: int | None = None,
    step_fn: StepFn = soft_ce_one_pass_step,
    skip_stream_a_augmentation: bool = False,
) -> RunResult:
    """Run (or resume, or reload if finished) one marginal training run over an explicit schedule.

    `stream_a_df` lists every training row in order (see `src.datasets.schedule`); step `t` trains on exactly its
    rows. `stream_b_df` is the Stream B schedule already compiled into `step_fn` (e.g. by `make_het_r2_step_fn`);
    here it is only validated against Stream A, hashed into `run.json` identity, and stored. Both frames are written
    to `stream_a_schedule.parquet` / `stream_b_schedule.parquet` when the run folder is created. With
    `skip_stream_a_augmentation=True` (Stream B only), Stream A still fixes each step's dataset and question set, but
    items reach `step_fn` without targets or respondent records.
    """
    if not isinstance(skip_stream_a_augmentation, bool):
        raise TypeError(f"skip_stream_a_augmentation must be bool, got {skip_stream_a_augmentation!r}")
    run_dir = Path(run_dir)
    assert_model_lora_config(model, config)

    validator_names = list(validators)
    if set(validator_names) != set(config.val_datasets):
        raise ValueError(
            f"validators keys {sorted(validator_names)} != config.val_datasets {sorted(config.val_datasets)}"
        )
    if set(step0_validation) != set(validator_names):
        raise ValueError(
            f"step0_validation keys {sorted(step0_validation)} != validators {sorted(validator_names)}"
        )
    if set(items_by_dataset) != set(config.train_datasets):
        raise ValueError(
            f"items_by_dataset keys {sorted(items_by_dataset)} != config.train_datasets {sorted(config.train_datasets)}"
        )
    if set(lookups_by_dataset) != set(config.train_datasets):
        raise ValueError(
            f"lookups_by_dataset keys {sorted(lookups_by_dataset)} != config.train_datasets {sorted(config.train_datasets)}"
        )
    for dataset_name in config.train_datasets:
        lookup = lookups_by_dataset[dataset_name]
        if lookup.dataset_name != dataset_name:
            raise ValueError(
                f"lookups_by_dataset[{dataset_name!r}] has dataset_name={lookup.dataset_name!r}"
            )
        if lookup.include_country != config.include_country:
            raise ValueError(
                f"lookups_by_dataset[{dataset_name!r}].include_country={lookup.include_country} != "
                f"config.include_country={config.include_country}"
            )

    selected_metric = config.best_metric
    selected_mode = config.best_mode
    is_composite_best = selected_metric in COMPOSITE_SELECTION_METRICS
    null_ce_by_validator = {name: float(validators[name].null_ce) for name in validator_names}
    step0_row = make_val_row(
        step=0,
        epoch=0,
        rows_seen=0,
        train_ce=float("nan"),
        validator_names=validator_names,
        validation=dict(step0_validation),
        lr=float("nan"),
        train_elapsed_sec=0.0,
        null_ce_by_validator=null_ce_by_validator,
    )
    runs.check_best_rule(selected_metric, selected_mode, step0_row, validator_names)
    best_validator = None if is_composite_best else selected_metric.split("/", 1)[0]

    # Compile the explicit schedules once; the training loop below touches no DataFrame
    compiled_a = validate_and_compile_stream_a(stream_a_df, ScheduleIndex.from_items(items_by_dataset))
    _validate_schedule_against_config(compiled_a, config, marginal_config)
    if stream_b_df is None:
        stream_b_frame = None
        stream_b_sha256 = None
    else:
        stream_b_frame = canonical_stream_b_frame(stream_b_df, tuple(step.dataset for step in compiled_a.steps))
        stream_b_sha256 = schedule_sha256(stream_b_frame, STREAM_B_COLUMNS)

    total_steps = compiled_a.total_steps
    first_epoch_steps = compiled_a.steps_in_epoch(1)
    postfix_every = max(1, first_epoch_steps // 30)
    effective_rolling_steps = max(1, first_epoch_steps // 20) if rolling_steps is None else rolling_steps
    device = model_device_str(model)

    effective_run_metadata = {
        **run_metadata,
        "marginal": marginal_config.as_dict(),
        "skip_stream_a_augmentation": skip_stream_a_augmentation,
    }
    config_dict = config.as_dict()
    identity = {
        **runs.run_identity(
            config_dict, effective_run_metadata, items_by_dataset, validators, init_snapshot, selected_metric, selected_mode
        ),
        "schedule": {
            "stream_a_sha256": compiled_a.sha256,
            "stream_b_sha256": stream_b_sha256,
            "total_steps": total_steps,
            "total_rows": compiled_a.total_rows,
        },
    }

    if from_scratch and run_dir.exists():
        runs.delete_run_folder(run_dir)

    resuming = (run_dir / "run.json").exists()
    if resuming:
        run_info = runs.open_run_for_resume(run_dir, identity)
        if run_info["status"] == runs.STATUS_FINISHED:
            return load_run(run_dir)

    if device == "cuda":
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True

    reset_trainable(model, init_snapshot)
    set_checkpointing(model, config.gradient_checkpointing)
    trainable_params = list(model.trainable_parameters())
    optimizer = make_optimizer(model, config, device)
    scheduler = make_scheduler(optimizer, config, total_steps)
    rng = random.Random(config.seed)

    if resuming:
        saved_state = runs.load_last(run_dir)
        reset_trainable(model, saved_state["trainable"])
        optimizer.load_state_dict(saved_state["optimizer"])
        scheduler.load_state_dict(saved_state["scheduler"])
        runs.restore_rng_states(rng, saved_state["rng"])
        step = int(saved_state["step"])
        rows_seen = int(saved_state["rows_seen"])
        train_elapsed_sec = float(saved_state["train_elapsed_sec"])
        step_rows: list[dict] = list(saved_state["step_rows"])
        val_rows: list[dict] = list(saved_state["val_rows"])
        best: dict = dict(saved_state["best"])
        best_validation: dict = dict(saved_state["best_validation"])
        best_row: dict = dict(saved_state["best_row"])
        last_validation: dict = dict(saved_state["last_validation"])
        runs.reconcile_best_on_resume(run_dir, best)
        runs.record_resume(run_dir, run_info, identity, resumed_from_step=step)
    else:
        torch.manual_seed(config.seed)
        if device == "cuda":
            torch.cuda.manual_seed_all(config.seed)
        step = 0
        rows_seen = 0
        train_elapsed_sec = 0.0
        step_rows = []
        val_rows = [step0_row]
        best = {
            "metric": selected_metric,
            "mode": selected_mode,
            "step": 0,
            "value": float(step0_row[selected_metric]),
        }
        best_validation = dict(step0_validation)
        best_row = dict(step0_row)
        last_validation = dict(step0_validation)

        runs.create_run_folder(run_dir, identity)
        # Permanent audit trail: the exact schedules this run trains on
        runs.write_parquet_atomic(run_dir / STREAM_A_PARQUET, compiled_a.canonical_frame.loc[:, list(STREAM_A_COLUMNS)])
        if stream_b_frame is not None:
            runs.write_parquet_atomic(run_dir / STREAM_B_PARQUET, stream_b_frame)
        runs.write_tables(run_dir, step_rows, val_rows)
        runs.write_validation_tables(run_dir, 0, step0_validation)
        runs.save_pending_best(run_dir, model, best)
        runs.save_last(
            run_dir,
            _build_resume_state(
                step=0,
                model=model,
                optimizer=optimizer,
                scheduler=scheduler,
                rng=rng,
                rows_seen=0,
                train_elapsed_sec=0.0,
                step_rows=step_rows,
                val_rows=val_rows,
                best=best,
                best_validation=best_validation,
                best_row=best_row,
                last_validation=last_validation,
            ),
        )
        runs.promote_pending_best(run_dir)

    display_ui = (
        LiveDisplay(
            validator_names,
            steps_per_epoch=first_epoch_steps,
            rolling_steps=effective_rolling_steps,
            option_texts_by_validator={
                name: validator.single_question_option_texts for name, validator in validators.items()
            },
            question_text_by_validator={name: validator.single_question_text for name, validator in validators.items()},
        )
        if live_display
        else None
    )
    if display_ui is not None:
        display_ui.update_table(val_rows, best)
        display_ui.redraw(step_rows, val_rows, best)

    if live_display:
        step_bar = HtmlProgress(
            total=total_steps,
            initial=step,
            description=f"{config.regime_name} (marginal)",
            unit="step",
            min_interval_sec=PROGRESS_INTERVAL_SEC,
        )
        chunk_bar = HtmlProgress(
            total=0,
            initial=0,
            description="waiting for step",
            unit="chunk",
            min_interval_sec=PROGRESS_INTERVAL_SEC,
        )
        val_bar = HtmlProgress(
            total=0,
            initial=0,
            description="validation (idle)",
            unit="batch",
            min_interval_sec=PROGRESS_INTERVAL_SEC,
        )
    else:
        step_bar = NullProgress(total=total_steps, initial=step)
        chunk_bar = NullProgress()
        val_bar = NullProgress()

    try:
        # `step` is the number of completed steps (0 on a fresh run, the saved step on resume)
        for scheduled in compiled_a.steps[step:]:
            step = scheduled.step
            epoch = scheduled.epoch
            dataset_name = scheduled.dataset
            step_start_time = time.perf_counter()
            current_lr = float(optimizer.param_groups[0]["lr"])
            optimizer.zero_grad(set_to_none=True)

            if skip_stream_a_augmentation:
                # Strip targets and respondent records so any step_fn attempting Stream A CE fails fast with KeyError
                step_items = [
                    {
                        "dataset": item["dataset"],
                        "qids": item["qids"],
                        "num_options": item["num_options"],
                    }
                    for item in scheduled.items
                ]
                marginal_stats = {
                    "mean_k": float("nan"),
                    "frac_full": float("nan"),
                    "mean_marginal_n": float("nan"),
                    "frac_soft": float("nan"),
                }
            else:
                step_items = collate_stream_a_step(
                    scheduled.items, scheduled.ks, lookups_by_dataset[dataset_name], rng
                )
                marginal_stats = _marginal_step_stats(step_items)

            step_ce_loss, step_info = step_fn(
                model, step_items, config.micro_chunk_for(dataset_name), device, rng, chunk_bar, step=step
            )
            step_ce_loss = float(step_ce_loss)
            if not math.isfinite(step_ce_loss):
                raise ValueError(f"Step {step}: non-finite step_ce_loss={step_ce_loss}")
            fwd_ms, bwd_ms, extra_metrics = _extract_step_info(step_info, step)

            grad_norm = float(torch.nn.utils.clip_grad_norm_(trainable_params, config.grad_clip))
            if not math.isfinite(grad_norm):
                raise ValueError(f"Step {step}: non-finite gradient norm {grad_norm}")
            optimizer.step()
            if step < total_steps:
                scheduler.step()
            optimizer.zero_grad(set_to_none=True)
            sync_device(device)
            step_elapsed_sec = time.perf_counter() - step_start_time
            train_elapsed_sec += step_elapsed_sec
            if skip_stream_a_augmentation:
                if "n_r2_cells" not in extra_metrics:
                    raise KeyError(
                        f"Step {step}: skip_stream_a_augmentation=True requires step_fn to report 'n_r2_cells'"
                    )
                n_r2_cells = float(extra_metrics["n_r2_cells"])
                if not math.isfinite(n_r2_cells) or int(round(n_r2_cells)) < 1:
                    raise ValueError(f"Step {step}: invalid n_r2_cells={n_r2_cells!r}")
                step_sample_count = int(round(n_r2_cells))
            else:
                step_sample_count = len(step_items)
            rows_seen += step_sample_count

            step_rows.append(
                {
                    "step": step,
                    "epoch": epoch,
                    "dataset": dataset_name,
                    "sample_items": step_sample_count,
                    "rows_seen": rows_seen,
                    "ce_loss": step_ce_loss,
                    "grad_norm": grad_norm,
                    "was_clipped": float(grad_norm > config.grad_clip),
                    "lr": current_lr,
                    "fwd_ms": fwd_ms,
                    "bwd_ms": bwd_ms,
                    "step_ms": step_elapsed_sec * 1000.0,
                    **marginal_stats,
                    **extra_metrics,
                }
            )
            step_bar.update(1)
            if step % postfix_every == 0 or step == total_steps:
                recent_steps = step_rows[-effective_rolling_steps:]
                postfix_fields = {
                    "ds": dataset_name,
                    "ce": f"{float(np.mean([row['ce_loss'] for row in recent_steps])):.4f}",
                }
                if skip_stream_a_augmentation:
                    postfix_fields["r2_cells"] = f"{float(np.mean([row['sample_items'] for row in recent_steps])):.1f}"
                else:
                    postfix_fields["mean_n"] = f"{float(np.mean([row['mean_marginal_n'] for row in recent_steps])):.1f}"
                postfix_fields["step_ms"] = f"{float(np.mean([row['step_ms'] for row in recent_steps])):.1f}"
                step_bar.set_postfix(**postfix_fields)

            due_validator_names = validators_due(step, total_steps, validator_names, config)
            if due_validator_names:
                due_validators = {name: validators[name] for name in due_validator_names}
                last_validation = validate_all(model, due_validators, val_bar)
                val_bar.set_description("validation (idle)")

                prev_val_step = int(val_rows[-1]["step"])
                interval_ces = [row["ce_loss"] for row in step_rows if row["step"] > prev_val_step]
                interval_train_ce = float(np.mean(interval_ces)) if interval_ces else float("nan")

                val_row = make_val_row(
                    step=step,
                    epoch=epoch,
                    rows_seen=rows_seen,
                    train_ce=interval_train_ce,
                    validator_names=validator_names,
                    validation=last_validation,
                    lr=current_lr,
                    train_elapsed_sec=train_elapsed_sec,
                    null_ce_by_validator=null_ce_by_validator,
                )
                val_rows.append(val_row)

                new_best_staged = False
                best_eligible = (
                    set(due_validator_names) == set(validator_names)
                    if is_composite_best
                    else best_validator in due_validator_names
                )
                if best_eligible:
                    selection_value = float(val_row[selected_metric])
                    if not math.isfinite(selection_value):
                        raise ValueError(
                            f"Step {step}: non-finite selection metric {selected_metric}={selection_value}"
                        )
                    if runs.is_better(selection_value, best["value"], selected_mode):
                        best = {
                            "metric": selected_metric,
                            "mode": selected_mode,
                            "step": step,
                            "value": selection_value,
                        }
                        best_validation = dict(last_validation)
                        best_row = dict(val_row)
                        runs.save_pending_best(run_dir, model, best)
                        new_best_staged = True

                runs.write_tables(run_dir, step_rows, val_rows)
                runs.write_validation_tables(run_dir, step, last_validation)

                runs.save_last(
                    run_dir,
                    _build_resume_state(
                        step=step,
                        model=model,
                        optimizer=optimizer,
                        scheduler=scheduler,
                        rng=rng,
                        rows_seen=rows_seen,
                        train_elapsed_sec=train_elapsed_sec,
                        step_rows=step_rows,
                        val_rows=val_rows,
                        best=best,
                        best_validation=best_validation,
                        best_row=best_row,
                        last_validation=last_validation,
                    ),
                )
                if new_best_staged:
                    runs.promote_pending_best(run_dir)
                if display_ui is not None:
                    display_ui.update_table(val_rows, best)
                    display_ui.redraw(step_rows, val_rows, best)
                else:
                    metric_bits = " ".join(
                        f"{name}[ce={val_row[f'{name}/ce']:.5f}, "
                        f"ce/null={val_row[f'{name}/ce_over_null']:.5f}, "
                        f"dist_kl={val_row[f'{name}/dist_kl']:.5f}]"
                        for name in due_validator_names
                    )
                    print(
                        f"[step {step:4d}/{total_steps} | ep {epoch}/{config.epochs}] "
                        f"train_ce={interval_train_ce:.5f} lr={current_lr:.2e} {metric_bits} | "
                        f"best {best['metric']}={best['value']:.5f} @{best['step']} | "
                        f"elapsed={train_elapsed_sec:.0f}s",
                        flush=True,
                    )

        missing_for_best = [name for name in validator_names if name not in best_validation]
        if missing_for_best:
            final_snapshot = snapshot_trainable(model)
            reset_trainable(model, runs.load_best(run_dir)["trainable"])
            extra_validations = validate_all(
                model, {name: validators[name] for name in missing_for_best}, val_bar
            )
            reset_trainable(model, final_snapshot)
            best_validation.update(extra_validations)
            for validator_name, (validator_metrics, _) in extra_validations.items():
                best_row[f"{validator_name}/ce_over_null"] = (
                    float(validator_metrics["ce"]) / null_ce_by_validator[validator_name]
                )
                for metric_name in METRIC_NAMES:
                    best_row[f"{validator_name}/{metric_name}"] = validator_metrics[metric_name]
                for extra_name in EXTRA_VALIDATOR_METRICS:
                    if extra_name in validator_metrics:
                        best_row[f"{validator_name}/{extra_name}"] = float(validator_metrics[extra_name])
                best_row[f"{validator_name}/eval_wall_sec"] = validator_metrics["eval_wall_sec"]
            for composite_metric in COMPOSITE_SELECTION_METRICS:
                best_row[composite_metric] = composite_value(best_row, composite_metric, validator_names)

        runs.write_best_validation_tables(run_dir, int(best["step"]), best_validation)
        runs.write_best_row(run_dir, best_row)

        step_df = pd.DataFrame(step_rows)
        val_history_df = pd.DataFrame(val_rows)
        summary_dict: dict[str, object] = {
            "regime_name": config.regime_name,
            "total_steps": total_steps,
            "epochs": config.epochs,
            "stream_a_sha256": compiled_a.sha256,
            "stream_b_sha256": stream_b_sha256,
            "rows_seen": rows_seen,
            "train_elapsed_sec": round(train_elapsed_sec, 3),
            "mean_step_ms": round(float(step_df["step_ms"].mean()), 2),
            "mean_grad_norm": round(float(step_df["grad_norm"].mean()), 4),
            "mean_marginal_k": round(float(step_df["mean_k"].mean()), 3),
            "mean_marginal_n": round(float(step_df["mean_marginal_n"].mean()), 2),
            "mean_frac_soft": round(float(step_df["frac_soft"].mean()), 4),
            "best_metric": best["metric"],
            "best_mode": best["mode"],
            "best_step": int(best["step"]),
            "best_value": float(best["value"]),
        }
        for validator_name in validator_names:
            for metric_name in (*METRIC_NAMES, "ce_over_null"):
                summary_dict[f"step0_{validator_name}_{metric_name}"] = float(
                    val_rows[0][f"{validator_name}/{metric_name}"]
                )
                summary_dict[f"best_{validator_name}_{metric_name}"] = float(
                    best_row[f"{validator_name}/{metric_name}"]
                )
                summary_dict[f"final_{validator_name}_{metric_name}"] = float(
                    val_rows[-1][f"{validator_name}/{metric_name}"]
                )

        runs.set_status(run_dir, runs.STATUS_FINISHED, json_ready(summary_dict))
        return RunResult(
            config=config_dict,
            summary=pd.Series(summary_dict),
            step_df=step_df,
            val_history_df=val_history_df,
            per_dataset_df=per_dataset_summary(step_df, config),
            final_validation=last_validation,
            best=best,
            best_validation=best_validation,
            best_row=best_row,
            run_dir=run_dir,
        )
    except KeyboardInterrupt:
        runs.set_status(run_dir, runs.STATUS_INTERRUPTED, None)
        raise
    finally:
        for param in trainable_params:
            param.grad = None
        step_bar.close()
        chunk_bar.close()
        val_bar.close()
        free_gpu()
