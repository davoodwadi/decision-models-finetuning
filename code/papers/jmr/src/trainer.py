"""One-pass respondent cross-entropy trainer for jmr survey-answer training (`run_training`, `load_run`).

Copied from `sim-respondents-v2/exp1/src/trainer.py`. Every training step runs exact micro-chunked cross-entropy over
(respondent, question) rows (`ce_one_pass_step`), clips gradients, and steps `AdamW` + `OneCycleLR` (or constant LR).
Periodic validation computes `ce` and `dist_kl` (bits) plus chance-normalized `ce_over_null`, and checkpoints
`best.pt` on `config.best_metric`.

Differences from exp1:
  - items are tokenized inside the step, because each view shuffles persona attribute order with the run's `rng`
    (as the earlier jmr IID trainer did); `rng` is saved in `last.pt`, so a resumed run draws the same orders
  - validation tuples are `(metrics, segment_df)`; `segments/` replaces exp1's `betas/` and `partworths/`
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
import math
from pathlib import Path
import random
import time

import numpy as np
import pandas as pd
import torch

from data.base import make_view
from src import runs
from src.batching import build_epoch_samples, split_into_chunks, steps_per_epoch
from src.config import (
    COMPOSITE_SELECTION_METRICS,
    METRIC_NAMES,
    ONECYCLE_DIV_FACTOR,
    ONECYCLE_FINAL_DIV_FACTOR,
    ONECYCLE_PCT_START,
    TrainConfig,
)
from src.display import HtmlProgress, LiveDisplay, NullProgress, PROGRESS_INTERVAL_SEC, make_val_row
from src.model_state import (
    assert_model_lora_config,
    free_gpu,
    reset_trainable,
    set_checkpointing,
    snapshot_trainable,
)
from src.validation import PopulationValidator, model_device_str, sync_device, validate_all


@dataclass
class RunResult:
    """Complete artifacts and tables produced by one training run."""

    config: dict
    summary: pd.Series
    step_df: pd.DataFrame
    val_history_df: pd.DataFrame
    per_dataset_df: pd.DataFrame
    final_validation: dict[str, tuple[dict[str, float], pd.DataFrame]]
    best: dict
    best_validation: dict[str, tuple[dict[str, float], pd.DataFrame]]
    best_row: dict
    run_dir: Path


def sample_num_options(sample_items: list[dict]) -> list[int]:
    """Flatten the per-question option counts across all items in a mini-batch or micro-chunk."""
    option_counts: list[int] = []
    for item in sample_items:
        option_counts.extend(item["num_options"])
    return option_counts


def task_log_probs(flat_logits: torch.Tensor, num_options: list[int]) -> torch.Tensor:
    """Compute per-task log-softmax in float64; tasks sharing an option count are batched together."""
    if len(num_options) == 0:
        raise ValueError("num_options must be non-empty")
    expected_length = sum(num_options)
    if flat_logits.ndim != 1 or int(flat_logits.shape[0]) != expected_length:
        raise ValueError(
            f"Expected 1D flat_logits of length {expected_length}, got shape {tuple(flat_logits.shape)}"
        )
    if not bool(torch.isfinite(flat_logits).all()):
        raise ValueError("Non-finite logits encountered during forward pass")

    # Group tasks by option count (e.g., all 5-option questions together) so log_softmax runs as a single 2D op
    per_task_logits = torch.split(flat_logits, num_options)
    task_indices_by_option_count: dict[int, list[int]] = {}
    for task_idx, option_count in enumerate(num_options):
        task_indices_by_option_count.setdefault(option_count, []).append(task_idx)

    log_probs_by_task: dict[int, torch.Tensor] = {}
    for task_indices in task_indices_by_option_count.values():
        stacked_logits = torch.stack([per_task_logits[idx] for idx in task_indices], dim=0)
        stacked_log_probs = torch.log_softmax(stacked_logits, dim=-1)
        for row_idx, task_idx in enumerate(task_indices):
            log_probs_by_task[task_idx] = stacked_log_probs[row_idx]
    return torch.cat([log_probs_by_task[idx] for idx in range(len(num_options))])


def forward_chunk_logits(model, chunk: list[dict], device: str, rng: random.Random) -> torch.Tensor:
    """Build each item's view (persona order shuffled by `rng`), tokenize, forward, and return flat float64 logits."""
    # 1. Render and tokenize; Kev's prepared targets must equal the item's one-hot answer
    encoded_batch = []
    for item in chunk:
        encoded_item, prepared_targets = model.prepare(make_view(item["record"], rng=rng))
        prepared_flat = torch.cat([question["target"].to(dtype=torch.float64) for question in prepared_targets])
        if not torch.equal(prepared_flat, item["y_flat"]):
            raise AssertionError(f"{item['dataset']}/{item['caseid']}/{item['qids']}: Kev targets != item one-hot")
        encoded_batch.append(encoded_item)

    # 2. Forward in bf16 on CUDA (one question per view, so no shared prefix) and upcast logits to float64
    if device == "cuda":
        with torch.autocast("cuda", dtype=torch.bfloat16):
            logits_per_item = model.forward(encoded_batch, shared_prefix=False)
    elif device == "cpu":
        logits_per_item = model.forward(encoded_batch, shared_prefix=False)
    else:
        raise ValueError(f"Unsupported device {device!r}; expected 'cuda' or 'cpu'")
    if len(logits_per_item) != len(chunk):
        raise ValueError(f"model.forward returned {len(logits_per_item)} items, expected {len(chunk)}")

    # 3. Verify per-question option counts before flattening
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


def ce_one_pass_step(
    model,
    sample_items: list[dict],
    micro_chunk: int,
    device: str,
    rng: random.Random,
    chunk_bar: HtmlProgress | NullProgress | None = None,
) -> tuple[float, dict[str, float]]:
    """Exact one-pass micro-chunked cross-entropy gradient accumulation.

    Because question-level cross-entropy is additive across questions, accumulating
    `-(y_chunk * log_p_chunk).sum() / total_tasks` chunk by chunk produces the exact
    full-sample CE gradient in one forward+backward pass per chunk. Returns `(mean CE in nats, timings in ms)`.
    """
    total_tasks = len(sample_num_options(sample_items))
    if total_tasks == 0:
        raise ValueError("sample_items has zero tasks")

    active_bar = chunk_bar if chunk_bar is not None else NullProgress()
    micro_chunks = split_into_chunks(sample_items, micro_chunk)
    active_bar.reset(total=len(micro_chunks))
    active_bar.set_description("ce (forward + backward)")
    sync_device(device)
    step_start_time = time.perf_counter()

    total_nll_nats = 0.0
    forward_sec = 0.0
    backward_sec = 0.0
    for chunk in micro_chunks:
        # 1. Forward -> float64 log-probabilities
        forward_start = time.perf_counter()
        chunk_logits = forward_chunk_logits(model, chunk, device, rng)
        chunk_log_probs = task_log_probs(chunk_logits, sample_num_options(chunk))
        chunk_one_hot_targets = torch.cat([item["y_flat"] for item in chunk]).to(
            device=chunk_log_probs.device, dtype=chunk_log_probs.dtype
        )
        if chunk_log_probs.shape[0] != chunk_one_hot_targets.shape[0]:
            raise ValueError(
                f"Chunk log_probs length {chunk_log_probs.shape[0]} != targets length {chunk_one_hot_targets.shape[0]}"
            )
        # Scale by 1/total_tasks (not 1/len(chunk)) so accumulated gradients equal the exact full-batch CE mean
        chunk_nll_sum = -(chunk_one_hot_targets * chunk_log_probs).sum()
        chunk_loss = chunk_nll_sum / total_tasks
        sync_device(device)
        forward_end = time.perf_counter()
        forward_sec += forward_end - forward_start

        # 2. Backward immediately and release chunk activations before processing the next micro-chunk
        chunk_loss.backward()
        total_nll_nats += float(chunk_nll_sum.detach())
        del chunk_logits, chunk_log_probs, chunk_nll_sum, chunk_loss
        sync_device(device)
        backward_sec += time.perf_counter() - forward_end
        active_bar.update(1)

    mean_ce_loss = total_nll_nats / total_tasks
    if not np.isfinite(mean_ce_loss):
        raise ValueError(f"Non-finite training CE loss: {mean_ce_loss}")
    timings_ms = {
        "fwd_ms": forward_sec * 1000.0,
        "bwd_ms": backward_sec * 1000.0,
        "total_ms": (time.perf_counter() - step_start_time) * 1000.0,
    }
    return mean_ce_loss, timings_ms


def _constant_lr_factor(_step: int) -> float:
    return 1.0


def make_optimizer(model, config: TrainConfig, device: str) -> torch.optim.AdamW:
    """Create AdamW over trainable parameters, using PyTorch's fused CUDA kernel when on GPU."""
    optimizer_kwargs: dict[str, object] = {"lr": config.lr, "weight_decay": config.weight_decay}
    if device == "cuda":
        optimizer_kwargs["fused"] = True
    return torch.optim.AdamW(model.trainable_parameters(), **optimizer_kwargs)


def make_scheduler(optimizer, config: TrainConfig, total_steps: int):
    """Create OneCycleLR (10% warmup, cosine decay) or constant LambdaLR."""
    if config.lr_schedule == "onecycle" and total_steps > 1:
        return torch.optim.lr_scheduler.OneCycleLR(
            optimizer,
            max_lr=config.lr,
            total_steps=total_steps,
            pct_start=ONECYCLE_PCT_START,
            div_factor=ONECYCLE_DIV_FACTOR,
            final_div_factor=ONECYCLE_FINAL_DIV_FACTOR,
        )
    return torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda=_constant_lr_factor)


def validators_due(step: int, total_steps: int, validator_names: list[str], config: TrainConfig) -> list[str]:
    """Return every validator scheduled at `step` (always runs all validators at `total_steps`)."""
    return [
        validator_name
        for validator_name in validator_names
        if step % config.eval_every_by_validator[validator_name] == 0 or step == total_steps
    ]


def _json_ready(values: Mapping) -> dict:
    """Convert numpy scalars, NaNs, and Paths into strict JSON-serializable Python values."""
    serialized = {}
    for key, value in values.items():
        if isinstance(value, (np.floating, float)):
            float_value = float(value)
            serialized[key] = None if np.isnan(float_value) else float_value
        elif isinstance(value, (np.integer, int)):
            serialized[key] = int(value)
        elif isinstance(value, Path):
            serialized[key] = str(value)
        else:
            serialized[key] = value
    return serialized


def _per_dataset_summary(step_df: pd.DataFrame, config: TrainConfig) -> pd.DataFrame:
    """Summarize early vs late training CE (first 15% vs last 15% of steps) for each training dataset."""
    summary_rows = []
    for dataset_name in config.train_datasets:
        dataset_steps = step_df[step_df["dataset"] == dataset_name]
        window_size = max(1, round(0.15 * len(dataset_steps)))
        summary_rows.append(
            {
                "dataset": dataset_name,
                "sample_size": config.sample_size_by_dataset[dataset_name],
                "steps": len(dataset_steps),
                "train_ce_first15pct": float(dataset_steps["ce_loss"].iloc[:window_size].mean()),
                "train_ce_last15pct": float(dataset_steps["ce_loss"].iloc[-window_size:].mean()),
            }
        )
    return pd.DataFrame(summary_rows).set_index("dataset")


def _build_resume_state(
    *,
    step: int,
    model,
    optimizer,
    scheduler,
    rng: random.Random,
    epoch: int,
    sample_index: int,
    epoch_plan: list,
    rows_seen: int,
    train_elapsed_sec: float,
    step_rows: list[dict],
    val_rows: list[dict],
    best: dict,
    best_validation: dict,
    best_row: dict,
    last_validation: dict,
) -> dict:
    return {
        "step": step,
        "trainable": snapshot_trainable(model),
        "optimizer": optimizer.state_dict(),
        "scheduler": scheduler.state_dict(),
        "rng": runs.rng_states(rng),
        "epoch": epoch,
        "sample_index": sample_index,
        "epoch_plan": epoch_plan,
        "rows_seen": rows_seen,
        "train_elapsed_sec": train_elapsed_sec,
        "step_rows": step_rows,
        "val_rows": val_rows,
        "best": best,
        "best_validation": best_validation,
        "best_row": best_row,
        "last_validation": last_validation,
    }


def _reconstruct_validation(
    val_row: Mapping[str, object],
    segment_dfs: Mapping[str, pd.DataFrame],
) -> dict[str, tuple[dict[str, float], pd.DataFrame]]:
    validation = {}
    for name in segment_dfs:
        metrics = {metric: float(val_row[f"{name}/{metric}"]) for metric in METRIC_NAMES}
        metrics["eval_wall_sec"] = float(val_row[f"{name}/eval_wall_sec"])
        validation[name] = (metrics, segment_dfs[name])
    return validation


def _composite_value(row: Mapping[str, object], composite_metric: str, validator_names: list[str]) -> float:
    """Average the per-validator metric behind `composite_metric` (e.g. `val/dist_kl`) over `validator_names`."""
    metric_name = composite_metric.split("/", 1)[1]
    return float(sum(float(row[f"{name}/{metric_name}"]) for name in validator_names) / len(validator_names))


def load_run(run_dir: Path) -> RunResult:
    """Load a finished run folder from disk (CPU-only, no model needed)."""
    run_dir = Path(run_dir)
    run_info = runs.read_run_json(run_dir)
    if run_info["status"] != runs.STATUS_FINISHED:
        raise ValueError(f"{run_dir} has status {run_info['status']!r}; only finished runs can be loaded")
    config_dict = run_info["identity"]["config"]
    step_df = pd.read_csv(run_dir / "steps.csv")
    val_history_df = pd.read_csv(run_dir / "val_history.csv")

    final_row = val_history_df.iloc[-1].to_dict()
    final_step = int(final_row["step"])
    final_validation = _reconstruct_validation(final_row, runs.read_segments(run_dir, final_step))

    best_row = runs.read_best_row(run_dir)
    best_step = int(best_row["step"])
    best_metric = run_info["identity"]["best_metric"]
    best = {
        "metric": best_metric,
        "mode": run_info["identity"]["best_mode"],
        "step": best_step,
        "value": float(best_row[best_metric]),
    }
    best_validation = _reconstruct_validation(best_row, runs.read_best_segments(run_dir, best_step))

    cfg = TrainConfig(
        regime_name=config_dict["regime_name"],
        train_datasets=tuple(config_dict["train_datasets"]),
        sample_size_by_dataset=dict(config_dict["sample_size_by_dataset"]),
        val_datasets=tuple(config_dict["val_datasets"]),
        eval_every_by_validator=dict(config_dict["eval_every_by_validator"]),
        best_metric=config_dict["best_metric"],
        best_mode=config_dict["best_mode"],
        persona_cols=config_dict["persona_cols"],
        include_country=config_dict["include_country"],
        epochs=config_dict["epochs"],
        lr=config_dict["lr"],
        lr_schedule=config_dict["lr_schedule"],
        weight_decay=config_dict["weight_decay"],
        grad_clip=config_dict["grad_clip"],
        micro_chunk=config_dict["micro_chunk"],
        gradient_checkpointing=config_dict["gradient_checkpointing"],
        seed=config_dict["seed"],
        lora_rank=config_dict["lora_rank"],
        lora_alpha=config_dict["lora_alpha"],
    )
    return RunResult(
        config=config_dict,
        summary=pd.Series(run_info["summary"]),
        step_df=step_df,
        val_history_df=val_history_df,
        per_dataset_df=_per_dataset_summary(step_df, cfg),
        final_validation=final_validation,
        best=best,
        best_validation=best_validation,
        best_row=best_row,
        run_dir=run_dir,
    )


def run_training(
    model,
    init_snapshot: dict[str, torch.Tensor],
    items_by_dataset: Mapping[str, list[dict]],
    validators: Mapping[str, PopulationValidator],
    step0_validation: Mapping[str, tuple[dict[str, float], pd.DataFrame]],
    config: TrainConfig,
    run_dir: Path,
    run_metadata: dict,
    *,
    from_scratch: bool,
    live_display: bool,
    rolling_steps: int | None = None,
) -> RunResult:
    """Run (or resume, or reload if finished) one training run with full atomic checkpointing.

    `config.best_metric` is either a composite metric (`val/ce_over_null`, `val/dist_kl`) or a single-validator
    metric `<validator>/<ce|ce_over_null|dist_kl>`.
    """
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

    # 1. Validate checkpoint selection rule against the step-0 row before starting any training work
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

    epoch_steps = steps_per_epoch(dict(items_by_dataset), config)
    total_steps = epoch_steps * config.epochs
    postfix_every = max(1, epoch_steps // 30)
    effective_rolling_steps = max(1, epoch_steps // 20) if rolling_steps is None else rolling_steps
    device = model_device_str(model)

    # 2. Check whether we are creating a fresh run folder, resuming an interrupted run, or returning a finished run
    config_dict = config.as_dict()
    identity = runs.run_identity(
        config_dict, run_metadata, items_by_dataset, validators, init_snapshot, selected_metric, selected_mode
    )

    if from_scratch and run_dir.exists():
        runs.delete_run_folder(run_dir)

    resuming = (run_dir / "run.json").exists()
    if resuming:
        run_info = runs.open_run_for_resume(run_dir, identity)
        if run_info["status"] == runs.STATUS_FINISHED:
            return load_run(run_dir)

    # Enable TF32 matmuls on Ampere+ GPUs
    if device == "cuda":
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True

    # 3. Initialize model weights, optimizer, scheduler, and RNG (or restore exact resume state from last.pt)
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
        start_epoch = int(saved_state["epoch"])
        start_sample = int(saved_state["sample_index"])
        saved_epoch_plan = saved_state["epoch_plan"]
        rows_seen = int(saved_state["rows_seen"])
        train_elapsed_sec = float(saved_state["train_elapsed_sec"])
        step_rows: list[dict] = list(saved_state["step_rows"])
        val_rows: list[dict] = list(saved_state["val_rows"])
        best: dict = dict(saved_state["best"])
        best_validation: dict = dict(saved_state["best_validation"])
        best_row: dict = dict(saved_state["best_row"])
        last_validation: dict = dict(saved_state["last_validation"])
        # Finish or discard a best.pt promotion cut off by a crash, then require best.pt to match last.pt
        runs.reconcile_best_on_resume(run_dir, best)
        runs.record_resume(run_dir, run_info, identity, resumed_from_step=step)
    else:
        torch.manual_seed(config.seed)
        if device == "cuda":
            torch.cuda.manual_seed_all(config.seed)
        step = 0
        start_epoch = 1
        start_sample = 0
        saved_epoch_plan = None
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
        runs.write_tables(run_dir, step_rows, val_rows)
        runs.write_validation_tables(run_dir, 0, step0_validation)
        # Stage best.pt first and promote it only after last.pt records it, so the two never disagree on disk
        runs.save_pending_best(run_dir, model, best)
        runs.save_last(
            run_dir,
            _build_resume_state(
                step=0,
                model=model,
                optimizer=optimizer,
                scheduler=scheduler,
                rng=rng,
                epoch=1,
                sample_index=0,
                epoch_plan=None,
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

    # 4. Set up live notebook display (validation table + KDE and curves) and three progress bars
    display_ui = (
        LiveDisplay(
            validator_names,
            steps_per_epoch=epoch_steps,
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
            description=f"{config.regime_name} (ce)",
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

    # 5. Main epoch / step training loop
    try:
        for epoch in range(start_epoch, config.epochs + 1):
            if epoch == start_epoch and saved_epoch_plan is not None:
                epoch_samples = runs.epoch_plan_from_positions(saved_epoch_plan, items_by_dataset)
                epoch_plan = saved_epoch_plan
                first_sample_idx = start_sample
            else:
                epoch_samples = build_epoch_samples(rng, dict(items_by_dataset), config)
                epoch_plan = runs.epoch_plan_positions(epoch_samples, items_by_dataset)
                first_sample_idx = 0

            for sample_idx in range(first_sample_idx, len(epoch_samples)):
                dataset_name, sample_items = epoch_samples[sample_idx]
                step += 1
                step_start_time = time.perf_counter()
                current_lr = float(optimizer.param_groups[0]["lr"])
                optimizer.zero_grad(set_to_none=True)

                # One-pass micro-chunked CE forward + backward, then clip, step, and clear grads immediately
                step_ce_loss, timings_ms = ce_one_pass_step(
                    model, sample_items, config.micro_chunk_for(dataset_name), device, rng, chunk_bar
                )

                grad_norm = float(torch.nn.utils.clip_grad_norm_(trainable_params, config.grad_clip))
                if not np.isfinite(grad_norm):
                    raise ValueError(f"Step {step}: non-finite gradient norm {grad_norm}")
                optimizer.step()
                # Guard final step so PyTorch OneCycleLR never raises on step == total_steps
                if step < total_steps:
                    scheduler.step()
                optimizer.zero_grad(set_to_none=True)
                sync_device(device)
                step_elapsed_sec = time.perf_counter() - step_start_time
                train_elapsed_sec += step_elapsed_sec
                rows_seen += len(sample_items)

                step_rows.append(
                    {
                        "step": step,
                        "epoch": epoch,
                        "dataset": dataset_name,
                        "sample_items": len(sample_items),
                        "rows_seen": rows_seen,
                        "ce_loss": step_ce_loss,
                        "grad_norm": grad_norm,
                        "lr": current_lr,
                        "fwd_ms": timings_ms["fwd_ms"],
                        "bwd_ms": timings_ms["bwd_ms"],
                        "step_ms": step_elapsed_sec * 1000.0,
                    }
                )
                step_bar.update(1)
                if step % postfix_every == 0 or step == total_steps:
                    recent_steps = step_rows[-effective_rolling_steps:]
                    step_bar.set_postfix(
                        ds=dataset_name,
                        ce=f"{float(np.mean([row['ce_loss'] for row in recent_steps])):.4f}",
                        step_ms=f"{float(np.mean([row['step_ms'] for row in recent_steps])):.1f}",
                    )

                # 6. Periodic validation, best-checkpoint update, atomic persistence, and live UI redraw
                due_validator_names = validators_due(step, total_steps, validator_names, config)
                if due_validator_names:
                    due_validators = {name: validators[name] for name in due_validator_names}
                    last_validation = validate_all(model, due_validators, val_bar)
                    val_bar.set_description("validation (idle)")

                    # Mean training CE across the steps since the previous validation point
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
                        if not np.isfinite(selection_value):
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
                            # Staged as best.pt.new; promoted to best.pt only after last.pt records this best
                            runs.save_pending_best(run_dir, model, best)
                            new_best_staged = True

                    runs.write_tables(run_dir, step_rows, val_rows)
                    runs.write_validation_tables(run_dir, step, last_validation)

                    # Compute exact next-step cursor for resume state saved in last.pt
                    next_sample_idx = sample_idx + 1
                    finished_epoch = next_sample_idx == len(epoch_samples)
                    next_epoch = epoch + 1 if finished_epoch else epoch
                    next_plan = None if finished_epoch else epoch_plan
                    next_idx = 0 if finished_epoch else next_sample_idx

                    runs.save_last(
                        run_dir,
                        _build_resume_state(
                            step=step,
                            model=model,
                            optimizer=optimizer,
                            scheduler=scheduler,
                            rng=rng,
                            epoch=next_epoch,
                            sample_index=next_idx,
                            epoch_plan=next_plan,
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

        # 7. Backfill any staggered validator that was not due at best["step"], then finalize run.json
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
                best_row[f"{validator_name}/eval_wall_sec"] = validator_metrics["eval_wall_sec"]
            for composite_metric in COMPOSITE_SELECTION_METRICS:
                best_row[composite_metric] = _composite_value(best_row, composite_metric, validator_names)

        runs.write_best_validation_tables(run_dir, int(best["step"]), best_validation)
        runs.write_best_row(run_dir, best_row)

        step_df = pd.DataFrame(step_rows)
        val_history_df = pd.DataFrame(val_rows)
        summary_dict: dict[str, object] = {
            "regime_name": config.regime_name,
            "total_steps": total_steps,
            "epochs": config.epochs,
            "rows_seen": rows_seen,
            "train_elapsed_sec": round(train_elapsed_sec, 3),
            "mean_step_ms": round(float(step_df["step_ms"].mean()), 2),
            "mean_grad_norm": round(float(step_df["grad_norm"].mean()), 4),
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

        runs.set_status(run_dir, runs.STATUS_FINISHED, _json_ready(summary_dict))
        return RunResult(
            config=config_dict,
            summary=pd.Series(summary_dict),
            step_df=step_df,
            val_history_df=val_history_df,
            per_dataset_df=_per_dataset_summary(step_df, config),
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
