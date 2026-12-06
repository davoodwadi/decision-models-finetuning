"""Automatic selection of GPU memory settings (`gradient_checkpointing` and the micro-batch size `micro_chunk` per dataset).

The settings `micro_chunk` and `gradient_checkpointing` affect memory use and speed only. They leave the
respondent-level cross-entropy gradients unchanged and are not part of the identity of a run in `run.json`. Before
training, `auto_tune_memory_config` evaluates the longest items of each training dataset on the active GPU. It
determines the largest feasible `micro_chunk` for each dataset with gradient checkpointing disabled and enabled,
times one complete step under each feasible setting, and selects the setting with the lower step-weighted time.
"""

from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, replace
import math
from pathlib import Path
import time

import pandas as pd
import torch

from src import runs
from src.config import Exp1TrainConfig
from src.model_state import free_gpu, reset_trainable, set_checkpointing
from src.trainer import ce_one_pass_step
from src.validation import model_device_str, sync_device

DEFAULT_MAX_VRAM_FRACTION = 0.82
DEFAULT_MAX_RESERVED_FRACTION = 0.94


@dataclass(frozen=True)
class MemoryTuneResult:
    """Selected memory configuration and the measurements of the probe for each dataset."""

    config: Exp1TrainConfig
    gradient_checkpointing: bool
    micro_chunk_by_dataset: dict[str, int]
    weighted_step_ms: float
    summary_df: pd.DataFrame
    device_name: str
    total_vram_gib: float
    skipped_reason: str | None = None


def item_token_cost(item: Mapping[str, object]) -> int:
    """Return the total token length of an item (`len(item['enc']['ids'])`), which determines its activation memory."""
    return len(item["enc"]["ids"])


def candidate_micro_chunks(sample_size: int) -> list[int]:
    """Return the divisors of `sample_size` in descending order (e.g., 40 gives [40, 20, 10, 8, 5, 4, 2, 1])."""
    if not isinstance(sample_size, int) or isinstance(sample_size, bool) or sample_size < 1:
        raise ValueError(f"sample_size must be a positive int, got {sample_size!r}")
    return [divisor for divisor in range(sample_size, 0, -1) if sample_size % divisor == 0]


def worst_case_batch(items: Sequence[dict], sample_size: int) -> list[dict]:
    """Return the `min(sample_size, len(items))` longest items in descending order of token length."""
    if not items:
        raise ValueError("items must be non-empty")
    sorted_items = sorted(items, key=item_token_cost, reverse=True)
    return sorted_items[: min(sample_size, len(sorted_items))]


def _is_oom_error(exc: BaseException) -> bool:
    """Return True only for CUDA out-of-memory errors; all other runtime errors are propagated."""
    if isinstance(exc, torch.OutOfMemoryError):
        return True
    if isinstance(exc, RuntimeError) and "out of memory" in str(exc).lower():
        return True
    return False


def _clear_grads_and_cache(
    trainable_params: Sequence[torch.nn.Parameter], *, collect_gc: bool = False
) -> None:
    """Release the parameter gradients and the cached CUDA blocks; full garbage collection runs only after an out-of-memory error or on exit."""
    for param in trainable_params:
        param.grad = None
    if collect_gc:
        free_gpu()
    elif torch.cuda.is_available():
        torch.cuda.empty_cache()


def _adamw_state_reserve_bytes(trainable_params: Sequence[torch.nn.Parameter]) -> int:
    """Return the memory reserved for the first and second moments of AdamW in fp32 (`exp_avg` and `exp_avg_sq`), allocated at the first step."""
    return sum(int(param.numel()) * 4 * 2 for param in trainable_params)


def _probe_cuda_chunk(
    model,
    trainable_params: Sequence[torch.nn.Parameter],
    chunk_items: list[dict],
    *,
    optimizer_reserve_bytes: int,
    total_vram_bytes: int,
    max_vram_fraction: float,
    max_reserved_fraction: float,
) -> tuple[bool, float, float]:
    """Run one forward and backward pass of the most demanding micro-batch and compare the peak memory with the limits."""
    _clear_grads_and_cache(trainable_params)
    torch.cuda.reset_peak_memory_stats()
    oom_hit = False
    peak_alloc_bytes = 0
    peak_reserved_bytes = 0
    try:
        ce_one_pass_step(model, chunk_items, len(chunk_items), "cuda")
        sync_device("cuda")
        peak_alloc_bytes = int(torch.cuda.max_memory_allocated())
        peak_reserved_bytes = int(torch.cuda.max_memory_reserved())
    except (torch.OutOfMemoryError, RuntimeError) as exc:
        if not _is_oom_error(exc):
            _clear_grads_and_cache(trainable_params)
            raise
        oom_hit = True

    # Run garbage collection and empty_cache after leaving the except block, so that exc.__traceback__ releases all GPU tensors it holds
    _clear_grads_and_cache(trainable_params, collect_gc=oom_hit)
    if oom_hit:
        return False, float("inf"), float("inf")

    alloc_with_opt = peak_alloc_bytes + optimizer_reserve_bytes
    reserved_with_opt = peak_reserved_bytes + optimizer_reserve_bytes
    fits = (
        alloc_with_opt <= max_vram_fraction * total_vram_bytes
        and reserved_with_opt <= max_reserved_fraction * total_vram_bytes
    )
    return fits, alloc_with_opt / (1024**3), reserved_with_opt / (1024**3)


def _time_cuda_full_step(
    model,
    trainable_params: Sequence[torch.nn.Parameter],
    batch_items: list[dict],
    micro_chunk: int,
    *,
    optimizer_reserve_bytes: int,
    total_vram_bytes: int,
    max_vram_fraction: float,
    max_reserved_fraction: float,
) -> tuple[bool, float, float, float]:
    """Time one complete step of `ce_one_pass_step` on the most demanding `sample_size` items at `micro_chunk`, and verify the peak memory again."""
    _clear_grads_and_cache(trainable_params)
    torch.cuda.reset_peak_memory_stats()
    oom_hit = False
    elapsed_ms = float("inf")
    peak_alloc_bytes = 0
    peak_reserved_bytes = 0
    start_time = time.perf_counter()
    try:
        ce_one_pass_step(model, batch_items, micro_chunk, "cuda")
        sync_device("cuda")
        elapsed_ms = (time.perf_counter() - start_time) * 1000.0
        peak_alloc_bytes = int(torch.cuda.max_memory_allocated())
        peak_reserved_bytes = int(torch.cuda.max_memory_reserved())
    except (torch.OutOfMemoryError, RuntimeError) as exc:
        if not _is_oom_error(exc):
            _clear_grads_and_cache(trainable_params)
            raise
        oom_hit = True

    _clear_grads_and_cache(trainable_params, collect_gc=oom_hit)
    if oom_hit:
        return False, float("inf"), float("inf"), float("inf")

    alloc_with_opt = peak_alloc_bytes + optimizer_reserve_bytes
    reserved_with_opt = peak_reserved_bytes + optimizer_reserve_bytes
    fits = (
        alloc_with_opt <= max_vram_fraction * total_vram_bytes
        and reserved_with_opt <= max_reserved_fraction * total_vram_bytes
    )
    return fits, elapsed_ms, alloc_with_opt / (1024**3), reserved_with_opt / (1024**3)


def _find_best_cuda_chunk(
    model,
    trainable_params: Sequence[torch.nn.Parameter],
    batch_items: list[dict],
    sample_size: int,
    *,
    base_alloc_gib: float,
    optimizer_reserve_bytes: int,
    total_vram_bytes: int,
    max_vram_fraction: float,
    max_reserved_fraction: float,
) -> tuple[int | None, tuple[float, float, float]]:
    """Find the largest feasible divisor of `sample_size` while avoiding repeated out-of-memory errors.

    The function first probes `k=1` to measure the activation memory per item, then proceeds directly to the divisor
    estimated by linear scaling, tests the next larger divisor if the refined estimate suggests that it may also fit,
    and finally times one complete step of `sample_size` items at the selected micro-batch size.
    """
    divisors_desc = candidate_micro_chunks(sample_size)
    divisors_asc = list(reversed(divisors_desc))
    budget_gib = max_vram_fraction * (total_vram_bytes / (1024**3))

    # 1. Probe k = 1 first: this is fast (about 50 ms), identifies infeasible modes, and estimates the memory per item
    fits_1, alloc_1_gib, _ = _probe_cuda_chunk(
        model,
        trainable_params,
        batch_items[:1],
        optimizer_reserve_bytes=optimizer_reserve_bytes,
        total_vram_bytes=total_vram_bytes,
        max_vram_fraction=max_vram_fraction,
        max_reserved_fraction=max_reserved_fraction,
    )
    if not fits_1:
        return None, (float("inf"), float("inf"), float("inf"))

    # 2. Estimate the largest feasible divisor by scaling the activation memory linearly from k = 1
    per_item_gib = max(alloc_1_gib - base_alloc_gib, 1e-4)
    headroom_gib = max(budget_gib - base_alloc_gib, 0.0)
    est_max_k = max(1, int(headroom_gib / per_item_gib))

    # Choose the largest divisor not exceeding est_max_k (such a divisor exists, since 1 is in divisors_asc)
    start_idx = 0
    for idx, div in enumerate(divisors_asc):
        if div <= est_max_k:
            start_idx = idx

    # 3. Verify `start_idx`, moving up while the refined extrapolation remains plausible, or moving down if necessary
    best_single_idx = 0
    best_single_alloc = alloc_1_gib
    if start_idx > 0:
        fits_start, alloc_start, _ = _probe_cuda_chunk(
            model,
            trainable_params,
            batch_items[: divisors_asc[start_idx]],
            optimizer_reserve_bytes=optimizer_reserve_bytes,
            total_vram_bytes=total_vram_bytes,
            max_vram_fraction=max_vram_fraction,
            max_reserved_fraction=max_reserved_fraction,
        )
        if fits_start:
            best_single_idx = start_idx
            best_single_alloc = alloc_start
        else:
            # Move down until a divisor fits (index 0, i.e., k = 1, has already succeeded)
            for idx in range(start_idx - 1, 0, -1):
                fits_down, alloc_down, _ = _probe_cuda_chunk(
                    model,
                    trainable_params,
                    batch_items[: divisors_asc[idx]],
                    optimizer_reserve_bytes=optimizer_reserve_bytes,
                    total_vram_bytes=total_vram_bytes,
                    max_vram_fraction=max_vram_fraction,
                    max_reserved_fraction=max_reserved_fraction,
                )
                if fits_down:
                    best_single_idx = idx
                    best_single_alloc = alloc_down
                    break

    # Try the next larger divisor if the refined cost per item indicates that it may also fit
    while best_single_idx + 1 < len(divisors_asc):
        next_k = divisors_asc[best_single_idx + 1]
        cur_k = divisors_asc[best_single_idx]
        refined_per_item = max((best_single_alloc - base_alloc_gib) / cur_k, 1e-4)
        projected_gib = base_alloc_gib + next_k * refined_per_item
        if projected_gib > budget_gib * 1.10:
            break
        fits_up, alloc_up, _ = _probe_cuda_chunk(
            model,
            trainable_params,
            batch_items[:next_k],
            optimizer_reserve_bytes=optimizer_reserve_bytes,
            total_vram_bytes=total_vram_bytes,
            max_vram_fraction=max_vram_fraction,
            max_reserved_fraction=max_reserved_fraction,
        )
        if not fits_up:
            break
        best_single_idx += 1
        best_single_alloc = alloc_up

    # 4. Time one complete step of `sample_size` items at the selected divisor (moving down only if the full step exceeds the limit)
    for idx in range(best_single_idx, -1, -1):
        candidate_k = divisors_asc[idx]
        fits_full, step_ms, peak_alloc_gib, peak_res_gib = _time_cuda_full_step(
            model,
            trainable_params,
            batch_items,
            candidate_k,
            optimizer_reserve_bytes=optimizer_reserve_bytes,
            total_vram_bytes=total_vram_bytes,
            max_vram_fraction=max_vram_fraction,
            max_reserved_fraction=max_reserved_fraction,
        )
        if fits_full:
            return candidate_k, (step_ms, peak_alloc_gib, peak_res_gib)

    return None, (float("inf"), float("inf"), float("inf"))


def auto_tune_memory_config(
    model,
    init_snapshot: dict[str, torch.Tensor],
    items_by_dataset: Mapping[str, list[dict]],
    config: Exp1TrainConfig,
    *,
    run_dir: Path | None = None,
    from_scratch: bool = False,
    max_vram_fraction: float = DEFAULT_MAX_VRAM_FRACTION,
    max_reserved_fraction: float = DEFAULT_MAX_RESERVED_FRACTION,
    candidate_checkpointing: Sequence[bool] = (False, True),
    vram_budget_bytes: int | None = None,
    verbose: bool = True,
    _probe_override: Callable[[bool, str, int], tuple[bool, float, float, float]] | None = None,
) -> MemoryTuneResult:
    """Select the fastest feasible combination of `gradient_checkpointing` and `micro_chunk` per dataset for the current GPU.

    Parameters
    ----------
    model, init_snapshot, items_by_dataset, config:
        The same inputs as those passed to `run_training`. The state `init_snapshot` is restored after probing.
    run_dir, from_scratch:
        If `run_dir` already contains a finished run and `from_scratch` is False, probing is skipped, so that
        reloading a completed notebook requires no GPU.
    max_vram_fraction:
        Upper bound on `(peak_allocated + AdamW_state) / available_vram` (default 0.82, i.e., a margin of 18%).
    candidate_checkpointing:
        The settings of `gradient_checkpointing` to compare (default `(False, True)`).
    vram_budget_bytes:
        Optional upper limit on GPU memory in bytes, e.g., to emulate a smaller MIG partition. When it is omitted, the
        memory available on the device (`current_reserved + free_bytes`) is used, which accounts for memory held by
        other processes on a shared GPU.
    _probe_override:
        Internal hook for deterministic CPU unit tests, with signature `(grad_ckpt, dataset_name, micro_chunk) ->
        (fits, step_ms, peak_alloc_gib, peak_reserved_gib)`.
    """
    if not (0.2 <= max_vram_fraction <= 0.95):
        raise ValueError(f"max_vram_fraction must be in [0.2, 0.95], got {max_vram_fraction}")
    if not candidate_checkpointing:
        raise ValueError("candidate_checkpointing must be non-empty")

    # 1. Skip the probe if the target run has already finished, since reloading a completed notebook requires no GPU
    if run_dir is not None and not from_scratch and (Path(run_dir) / "run.json").is_file():
        existing = runs.read_run_json(Path(run_dir))
        if existing["status"] == runs.STATUS_FINISHED:
            current_map = {ds: config.micro_chunk_for(ds) for ds in config.train_datasets}
            return MemoryTuneResult(
                config=config,
                gradient_checkpointing=config.gradient_checkpointing,
                micro_chunk_by_dataset=current_map,
                weighted_step_ms=float("nan"),
                summary_df=pd.DataFrame(),
                device_name="skipped (finished run)",
                total_vram_gib=0.0,
                skipped_reason="run already finished",
            )

    device = model_device_str(model)
    if device != "cuda" and _probe_override is None:
        current_map = {ds: config.micro_chunk_for(ds) for ds in config.train_datasets}
        return MemoryTuneResult(
            config=config,
            gradient_checkpointing=config.gradient_checkpointing,
            micro_chunk_by_dataset=current_map,
            weighted_step_ms=float("nan"),
            summary_df=pd.DataFrame(),
            device_name=device,
            total_vram_gib=0.0,
            skipped_reason="non-CUDA device",
        )

    # 2. Build the most demanding batches and the step-frequency weights of every training piece of the regime
    worst_batches: dict[str, list[dict]] = {}
    step_weights: dict[str, int] = {}
    for dataset_name in config.train_datasets:
        sample_size = config.sample_size_by_dataset[dataset_name]
        ds_items = items_by_dataset[dataset_name]
        worst_batches[dataset_name] = worst_case_batch(ds_items, sample_size)
        step_weights[dataset_name] = math.ceil(len(ds_items) / sample_size)
    total_epoch_steps = sum(step_weights.values())

    if _probe_override is None:
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True
        trainable_params = list(model.trainable_parameters())
        _clear_grads_and_cache(trainable_params)
        device_props = torch.cuda.get_device_properties(0)
        device_name = str(device_props.name)
        free_bytes, device_total_bytes = torch.cuda.mem_get_info(0)
        available_vram_bytes = min(device_total_bytes, int(torch.cuda.memory_reserved(0)) + int(free_bytes))
        total_vram_bytes = (
            min(available_vram_bytes, int(vram_budget_bytes))
            if vram_budget_bytes is not None
            else available_vram_bytes
        )
        total_vram_gib = total_vram_bytes / (1024**3)
        optimizer_reserve_bytes = _adamw_state_reserve_bytes(trainable_params)
        base_alloc_gib = (int(torch.cuda.memory_allocated(0)) + optimizer_reserve_bytes) / (1024**3)
    else:
        device_name = "mock-cuda"
        total_vram_bytes = int(vram_budget_bytes) if vram_budget_bytes is not None else int(20 * (1024**3))
        total_vram_gib = total_vram_bytes / (1024**3)
        trainable_params = []
        optimizer_reserve_bytes = 0
        base_alloc_gib = 0.0

    probe_start = time.perf_counter()
    mode_results: list[dict] = []
    summary_rows: list[dict] = []

    try:
        for use_grad_ckpt in candidate_checkpointing:
            if _probe_override is None:
                reset_trainable(model, init_snapshot)
                model.train()
                set_checkpointing(model, use_grad_ckpt)

            chosen_chunks: dict[str, int] = {}
            per_dataset_stats: dict[str, tuple[float, float, float]] = {}
            mode_feasible = True

            for dataset_name in config.train_datasets:
                sample_size = config.sample_size_by_dataset[dataset_name]
                batch_items = worst_batches[dataset_name]
                found_chunk: int | None = None
                found_stats = (float("inf"), float("inf"), float("inf"))

                if _probe_override is not None:
                    for candidate_k in candidate_micro_chunks(sample_size):
                        fits, step_ms, peak_alloc_gib, peak_res_gib = _probe_override(
                            use_grad_ckpt, dataset_name, candidate_k
                        )
                        if fits:
                            found_chunk = candidate_k
                            found_stats = (step_ms, peak_alloc_gib, peak_res_gib)
                            break
                else:
                    found_chunk, found_stats = _find_best_cuda_chunk(
                        model,
                        trainable_params,
                        batch_items,
                        sample_size,
                        base_alloc_gib=base_alloc_gib,
                        optimizer_reserve_bytes=optimizer_reserve_bytes,
                        total_vram_bytes=total_vram_bytes,
                        max_vram_fraction=max_vram_fraction,
                        max_reserved_fraction=max_reserved_fraction,
                    )

                if found_chunk is None:
                    mode_feasible = False
                    summary_rows.append(
                        {
                            "gradient_checkpointing": use_grad_ckpt,
                            "dataset": dataset_name,
                            "micro_chunk": 0,
                            "step_ms": float("nan"),
                            "peak_alloc_gib": float("nan"),
                            "peak_reserved_gib": float("nan"),
                            "epoch_weight": step_weights[dataset_name] / total_epoch_steps,
                            "status": "OOM",
                        }
                    )
                    break

                chosen_chunks[dataset_name] = found_chunk
                per_dataset_stats[dataset_name] = found_stats
                summary_rows.append(
                    {
                        "gradient_checkpointing": use_grad_ckpt,
                        "dataset": dataset_name,
                        "micro_chunk": found_chunk,
                        "step_ms": round(found_stats[0], 1),
                        "peak_alloc_gib": round(found_stats[1], 2),
                        "peak_reserved_gib": round(found_stats[2], 2),
                        "epoch_weight": round(step_weights[dataset_name] / total_epoch_steps, 4),
                        "status": "fit",
                    }
                )

            if mode_feasible:
                weighted_ms = sum(
                    (step_weights[ds] / total_epoch_steps) * per_dataset_stats[ds][0]
                    for ds in config.train_datasets
                )
                mode_results.append(
                    {
                        "gradient_checkpointing": use_grad_ckpt,
                        "micro_chunk_by_dataset": chosen_chunks,
                        "weighted_step_ms": weighted_ms,
                    }
                )
    finally:
        # Restore the model weights and clear the gradients and the CUDA cache after probing
        if _probe_override is None:
            _clear_grads_and_cache(trainable_params, collect_gc=True)
            reset_trainable(model, init_snapshot)

    if not mode_results:
        raise RuntimeError(
            f"No feasible (gradient_checkpointing, micro_chunk) fit on {device_name} "
            f"({total_vram_gib:.1f} GiB total, ceiling={max_vram_fraction:.0%}) even at micro_chunk=1."
        )

    winner = min(mode_results, key=lambda entry: entry["weighted_step_ms"])
    winning_grad_ckpt = bool(winner["gradient_checkpointing"])
    winning_chunks = dict(winner["micro_chunk_by_dataset"])
    winning_ms = float(winner["weighted_step_ms"])

    if _probe_override is None:
        set_checkpointing(model, winning_grad_ckpt)

    summary_df = pd.DataFrame(summary_rows)
    summary_df["selected"] = (
        (summary_df["gradient_checkpointing"] == winning_grad_ckpt) & (summary_df["status"] == "fit")
    )

    updated_config = replace(
        config,
        gradient_checkpointing=winning_grad_ckpt,
        micro_chunk=winning_chunks,
    )

    if verbose:
        probe_sec = time.perf_counter() - probe_start
        mode_summary = " | ".join(
            f"grad_ckpt={entry['gradient_checkpointing']}: {entry['weighted_step_ms']:.0f} ms/step"
            for entry in mode_results
        )
        print(
            f"[auto-tune] {device_name} ({total_vram_gib:.1f} GiB) probed in {probe_sec:.1f}s -> "
            f"selected grad_ckpt={winning_grad_ckpt}, micro_chunk={winning_chunks} "
            f"({winning_ms:.0f} ms/step weighted; {mode_summary})",
            flush=True,
        )

    return MemoryTuneResult(
        config=updated_config,
        gradient_checkpointing=winning_grad_ckpt,
        micro_chunk_by_dataset=winning_chunks,
        weighted_step_ms=winning_ms,
        summary_df=summary_df,
        device_name=device_name,
        total_vram_gib=total_vram_gib,
    )
