"""Pure PyTorch choice training and synchronized step-interleaved K-fold CV primitives for Experiment 2.

Contains zero disk I/O and zero hardcoded experimental defaults—every hyperparameter (`learning_rate`,
`weight_decay`, `batch_size`, `micro_batch_size`, `eval_every_steps`, `max_steps`, `patience_evals`,
`grad_clip_norm`, `shuffle_seed`) is passed explicitly from the calling notebook.
"""

from __future__ import annotations

from collections.abc import Iterator
import contextlib
from dataclasses import dataclass
from pathlib import Path
import sys

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from tqdm.auto import tqdm

# Ensure `import data.*` resolves to the frozen local snapshot under `exp2/data/`
EXP2_DIR = Path(__file__).resolve().parents[1]
if str(EXP2_DIR) not in sys.path:
    sys.path.insert(0, str(EXP2_DIR))

from data.base import make_view  # noqa: E402


@dataclass(frozen=True)
class SyncKFoldResult:
    """Structured output of `train_synchronized_kfold` with zero hidden state."""

    pooled_history_df: pd.DataFrame               # Pooled OOF CE + per-fold val CE at every eval step
    fold_history_df: pd.DataFrame                 # Long-format per-fold train & val CE trajectory
    best_oof_step: int                            # Shared step t* minimizing pooled OOF val CE across all K folds
    best_oof_val_ce: float                        # Pooled OOF val CE (nats) at best_oof_step
    last_step: int                                # Final synchronized step reached before stopping
    stopped_early: bool                           # True if halted by pooled-OOF patience before max_steps
    fold_sync_best_weights: dict[int, list[torch.Tensor]]  # CPU weight snapshots for all K folds at best_oof_step
    fold_last_weights: dict[int, list[torch.Tensor]]       # CPU weight snapshots for all K folds at last_step


def _autocast_context(device: torch.device):
    """Enable bf16 autocast on CUDA; run native precision on CPU (for deterministic unit tests)."""
    if device.type == "cuda":
        return torch.autocast("cuda", dtype=torch.bfloat16)
    return contextlib.nullcontext()


def _model_device(model) -> torch.device:
    trainable = model.trainable_parameters()
    if not trainable:
        raise ValueError("Model has zero trainable parameters")
    return trainable[0].device


def prepare_binary_training_items(
    records: list[dict],
    encoder,
    *,
    show_progress: bool = False,
) -> dict[str, list[dict]]:
    """Tokenize binary choice records once on CPU (`strict=True`) and group them by respondent `CASEID`.

    Raises AssertionError immediately if any task does not have exactly 2 options or if KEV's
    prepared target vector disagrees with `record["human_dist"]`.
    """
    items_by_caseid: dict[str, list[dict]] = {}
    iterator = tqdm(records, desc="Pre-tokenizing binary tasks", unit="task", leave=False) if show_progress else records
    for record in iterator:
        encoded_inputs, prepared_questions = encoder.prepare(make_view(record))
        if len(prepared_questions) != 1:
            raise AssertionError(f"Expected 1 question per single-task item, got {len(prepared_questions)}")

        target_vector = prepared_questions[0]["target"].to(dtype=torch.float64)
        expected_one_hot = torch.tensor(record["human_dist"], dtype=torch.float64)
        if target_vector.shape != (2,) or not torch.equal(target_vector, expected_one_hot):
            raise AssertionError(
                f"{record['CASEID']} {record['qid']}: prepared target {target_vector.tolist()} "
                f"does not match human_dist {expected_one_hot.tolist()}"
            )

        respondent_id = str(record["CASEID"])
        if respondent_id not in items_by_caseid:
            items_by_caseid[respondent_id] = []
        items_by_caseid[respondent_id].append(
            {
                "caseid": respondent_id,
                "qid": str(record["qid"]),
                "enc": encoded_inputs,
                "target_idx": int(torch.argmax(target_vector).item()),
            }
        )
    return items_by_caseid


def snapshot_trainable_weights(model) -> list[torch.Tensor]:
    """Clone all trainable parameter tensors (LoRA adapter + pointer head) to CPU memory."""
    return [param.detach().cpu().clone() for param in model.trainable_parameters()]


def restore_trainable_weights(model, weight_snapshot: list[torch.Tensor]) -> None:
    """Copy a CPU trainable-weight snapshot back into `model` in place."""
    trainable_params = model.trainable_parameters()
    if len(trainable_params) != len(weight_snapshot):
        raise ValueError(
            f"Snapshot length {len(weight_snapshot)} != model trainable parameter count {len(trainable_params)}"
        )
    with torch.no_grad():
        for param, saved_tensor in zip(trainable_params, weight_snapshot, strict=True):
            param.copy_(saved_tensor.to(device=param.device, dtype=param.dtype))


def snapshot_optimizer_state(optimizer: torch.optim.Optimizer) -> dict:
    """Deep-copy an optimizer's `state_dict()` onto CPU memory so it can be swapped across folds."""
    raw_state = optimizer.state_dict()
    cpu_state = {
        param_id: {
            key: (val.detach().cpu().clone() if torch.is_tensor(val) else val)
            for key, val in param_state.items()
        }
        for param_id, param_state in raw_state["state"].items()
    }
    return {"state": cpu_state, "param_groups": [dict(group) for group in raw_state["param_groups"]]}


def restore_optimizer_state(optimizer: torch.optim.Optimizer, saved_state: dict) -> None:
    """Restore a CPU optimizer snapshot into `optimizer` without mutating `saved_state`."""
    cloned_state = {
        param_id: {
            key: (val.clone() if torch.is_tensor(val) else val)
            for key, val in param_state.items()
        }
        for param_id, param_state in saved_state["state"].items()
    }
    optimizer.load_state_dict(
        {"state": cloned_state, "param_groups": [dict(group) for group in saved_state["param_groups"]]}
    )


def _infinite_shuffled_batches(
    items: list[dict],
    *,
    batch_size: int,
    base_seed: int,
) -> Iterator[tuple[int, list[dict]]]:
    """Yield `(epoch_num, batch_items)` indefinitely with a deterministic task permutation per epoch."""
    if not items:
        raise ValueError("items must be non-empty")
    if batch_size < 1:
        raise ValueError(f"batch_size must be >= 1, got {batch_size}")

    effective_batch_size = min(batch_size, len(items))
    epoch_num = 0
    while True:
        epoch_num += 1
        permutation = np.random.default_rng(base_seed + epoch_num).permutation(len(items))
        for start in range(0, len(permutation), effective_batch_size):
            yield epoch_num, [items[int(idx)] for idx in permutation[start : start + effective_batch_size]]


@torch.no_grad()
def evaluate_binary_items_ce(
    model,
    items: list[dict],
    *,
    batch_size: int,
) -> float:
    """Compute exact mean cross-entropy (nats) over single-task binary items in eval mode."""
    if not items:
        raise ValueError("items must be non-empty")
    if batch_size < 1:
        raise ValueError(f"batch_size must be >= 1, got {batch_size}")

    device = _model_device(model)
    was_training = model.training
    model.eval()
    total_nll_sum = 0.0
    total_tasks = 0

    try:
        # Sort by sequence length when token IDs exist to minimize right-padding within each batch
        if "ids" in items[0]["enc"]:
            ordered_items = sorted(items, key=lambda item: len(item["enc"]["ids"]))
        else:
            ordered_items = items

        for start in range(0, len(ordered_items), batch_size):
            batch_items = ordered_items[start : start + batch_size]
            with _autocast_context(device):
                logits_per_item = model.forward([item["enc"] for item in batch_items], shared_prefix=True)

            if len(logits_per_item) != len(batch_items):
                raise AssertionError(
                    f"Model returned {len(logits_per_item)} outputs for batch of {len(batch_items)} items"
                )
            batch_logits = torch.stack(
                [item_logits[0].to(dtype=torch.float32) for item_logits in logits_per_item],
                dim=0,
            )
            if batch_logits.shape != (len(batch_items), 2):
                raise AssertionError(f"Expected batch_logits shape ({len(batch_items)}, 2), got {batch_logits.shape}")

            batch_targets = torch.tensor(
                [item["target_idx"] for item in batch_items],
                device=batch_logits.device,
                dtype=torch.long,
            )
            total_nll_sum += float(F.cross_entropy(batch_logits, batch_targets, reduction="sum").item())
            total_tasks += len(batch_items)
    finally:
        if was_training:
            model.train()

    return total_nll_sum / float(total_tasks)


def run_single_optimizer_step(
    model,
    optimizer: torch.optim.Optimizer,
    batch_items: list[dict],
    *,
    micro_batch_size: int,
    grad_clip_norm: float,
) -> tuple[float, float]:
    """Accumulate exact mean binary cross-entropy gradients over `batch_items` and step `optimizer`.

    Returns:
        `(batch_mean_ce_nats, grad_norm_before_clip)`
    """
    if not batch_items:
        raise ValueError("batch_items must be non-empty")
    if micro_batch_size < 1:
        raise ValueError(f"micro_batch_size must be >= 1, got {micro_batch_size}")

    device = _model_device(model)
    batch_size_actual = len(batch_items)
    optimizer.zero_grad(set_to_none=True)
    batch_nll_sum = 0.0

    # Divide each micro-batch's summed NLL by the full batch size so accumulated gradients equal the exact batch mean
    for micro_start in range(0, batch_size_actual, micro_batch_size):
        micro_items = batch_items[micro_start : micro_start + micro_batch_size]
        with _autocast_context(device):
            logits_per_item = model.forward([item["enc"] for item in micro_items], shared_prefix=True)

        if len(logits_per_item) != len(micro_items):
            raise AssertionError(
                f"Model returned {len(logits_per_item)} outputs for micro-batch of {len(micro_items)} items"
            )
        micro_logits = torch.stack(
            [item_logits[0].to(dtype=torch.float32) for item_logits in logits_per_item],
            dim=0,
        )
        if micro_logits.shape != (len(micro_items), 2):
            raise AssertionError(f"Expected micro_logits shape ({len(micro_items)}, 2), got {micro_logits.shape}")

        micro_targets = torch.tensor(
            [item["target_idx"] for item in micro_items],
            device=micro_logits.device,
            dtype=torch.long,
        )
        micro_nll_sum = F.cross_entropy(micro_logits, micro_targets, reduction="sum")
        (micro_nll_sum / float(batch_size_actual)).backward()
        batch_nll_sum += float(micro_nll_sum.detach().item())

    grad_norm = float(torch.nn.utils.clip_grad_norm_(model.trainable_parameters(), max_norm=grad_clip_norm))
    optimizer.step()
    return batch_nll_sum / float(batch_size_actual), grad_norm


def compute_adjusted_refit_steps(
    best_oof_step: int,
    min_fold_train_tasks: int,
    full_train_tasks: int,
    *,
    batch_size: int,
) -> int:
    """Scale `best_oof_step` so a full-`S_n` refit sees the same average epochs per respondent as each fold.

    For `min_fold_train_tasks >= batch_size` and equal-size folds, this reduces to `round(best_oof_step * K / (K - 1))`.
    """
    if best_oof_step < 0:
        raise ValueError(f"best_oof_step must be >= 0, got {best_oof_step}")
    if min_fold_train_tasks < 1 or full_train_tasks < min_fold_train_tasks:
        raise ValueError(
            f"Invalid task counts: min_fold_train_tasks={min_fold_train_tasks}, full_train_tasks={full_train_tasks}"
        )
    if best_oof_step == 0:
        return 0

    effective_bs_fold = min(batch_size, min_fold_train_tasks)
    effective_bs_full = min(batch_size, full_train_tasks)
    fold_epochs_seen = (best_oof_step * effective_bs_fold) / float(min_fold_train_tasks)
    return max(1, int(round(fold_epochs_seen * full_train_tasks / float(effective_bs_full))))


def train_synchronized_kfold(
    model,
    initial_weights: list[torch.Tensor],
    recruited_items: list[dict],
    fold_val_id_sets: list[set[str]],
    *,
    learning_rate: float,
    weight_decay: float,
    batch_size: int,
    micro_batch_size: int,
    eval_batch_size: int,
    eval_every_steps: int,
    max_steps: int,
    patience_evals: int | None,
    grad_clip_norm: float,
    train_shuffle_seed: int,
    progress_label: str = "Sync K-Fold",
    show_progress: bool = True,
) -> SyncKFoldResult:
    """Run synchronized step-interleaved K-fold CV on a single shared model with pooled-OOF early stopping.

    Outer loop advances all K folds together by `eval_every_steps` steps (swapping only trainable weights and
    AdamW state on CPU), evaluates every fold's internal validation CE, computes the task-weighted pooled
    out-of-fold CE across all K folds, and halts all K folds together once pooled OOF CE stops improving.
    """
    num_folds = len(fold_val_id_sets)
    if num_folds < 2:
        raise ValueError(f"Expected at least 2 folds, got {num_folds}")
    if eval_every_steps < 1 or max_steps < 1:
        raise ValueError(f"eval_every_steps ({eval_every_steps}) and max_steps ({max_steps}) must be >= 1")

    # Verify exact disjoint fold partition across recruited_items (fail-fast against leakage)
    fold_train_by_k: dict[int, list[dict]] = {}
    fold_val_by_k: dict[int, list[dict]] = {}
    for fold_idx, val_ids in enumerate(fold_val_id_sets):
        train_slice = [item for item in recruited_items if item["caseid"] not in val_ids]
        val_slice = [item for item in recruited_items if item["caseid"] in val_ids]
        if not train_slice or not val_slice:
            raise ValueError(f"Fold {fold_idx} has empty train ({len(train_slice)}) or val ({len(val_slice)}) slice")
        if len(train_slice) + len(val_slice) != len(recruited_items):
            raise AssertionError(f"Fold {fold_idx} partition mismatch")
        fold_train_by_k[fold_idx] = train_slice
        fold_val_by_k[fold_idx] = val_slice

    total_val_tasks = sum(len(fold_val_by_k[k]) for k in range(num_folds))
    if total_val_tasks != len(recruited_items):
        raise AssertionError(
            f"Sum of fold validation tasks ({total_val_tasks}) != total recruited tasks ({len(recruited_items)})"
        )

    # Single shared AdamW instance whose CPU state dict is swapped cleanly per fold
    shared_optimizer = torch.optim.AdamW(
        model.trainable_parameters(),
        lr=learning_rate,
        weight_decay=weight_decay,
    )
    fold_curr_weights: dict[int, list[torch.Tensor]] = {
        k: [tensor.clone() for tensor in initial_weights] for k in range(num_folds)
    }
    fold_opt_states: dict[int, dict] = {
        k: snapshot_optimizer_state(shared_optimizer) for k in range(num_folds)
    }
    fold_batch_iters = {
        k: _infinite_shuffled_batches(
            fold_train_by_k[k],
            batch_size=batch_size,
            base_seed=train_shuffle_seed + 1000 * k,
        )
        for k in range(num_folds)
    }

    # Step 0 baseline evaluation across all K folds
    restore_trainable_weights(model, initial_weights)
    step0_val_ces = {
        k: evaluate_binary_items_ce(model, fold_val_by_k[k], batch_size=eval_batch_size)
        for k in range(num_folds)
    }
    pooled_val_ce_0 = sum(step0_val_ces[k] * len(fold_val_by_k[k]) for k in range(num_folds)) / float(total_val_tasks)

    best_oof_step = 0
    best_oof_val_ce = pooled_val_ce_0
    evals_without_improvement = 0
    fold_sync_best_weights: dict[int, list[torch.Tensor]] = {
        k: [tensor.clone() for tensor in initial_weights] for k in range(num_folds)
    }

    pooled_rows: list[dict] = [
        {
            "optimizer_steps": 0,
            "mean_train_ce_nats": float("nan"),
            "pooled_oof_val_ce": pooled_val_ce_0,
            "std_fold_val_ce": float(np.std(list(step0_val_ces.values()), ddof=1)),
            **{f"fold_{k}_val_ce": step0_val_ces[k] for k in range(num_folds)},
            "is_pooled_best": True,
        }
    ]
    fold_rows: list[dict] = [
        {
            "fold": k,
            "epoch": 0,
            "optimizer_steps": 0,
            "train_ce_nats": float("nan"),
            "val_ce_nats": step0_val_ces[k],
        }
        for k in range(num_folds)
    ]

    current_step = 0
    stopped_early = False
    progress_bar = tqdm(total=max_steps, desc=progress_label, unit="step", leave=False) if show_progress else None

    try:
        while current_step < max_steps:
            steps_this_interval = min(eval_every_steps, max_steps - current_step)
            interval_train_ces: list[float] = []
            interval_val_ces: dict[int, float] = {}

            for k in range(num_folds):
                restore_trainable_weights(model, fold_curr_weights[k])
                restore_optimizer_state(shared_optimizer, fold_opt_states[k])
                model.train()

                fold_batch_ces: list[float] = []
                fold_epoch_k = 0
                for _ in range(steps_this_interval):
                    fold_epoch_k, batch_items = next(fold_batch_iters[k])
                    batch_ce, _ = run_single_optimizer_step(
                        model,
                        shared_optimizer,
                        batch_items,
                        micro_batch_size=micro_batch_size,
                        grad_clip_norm=grad_clip_norm,
                    )
                    fold_batch_ces.append(batch_ce)

                val_ce_k = evaluate_binary_items_ce(model, fold_val_by_k[k], batch_size=eval_batch_size)
                fold_curr_weights[k] = snapshot_trainable_weights(model)
                fold_opt_states[k] = snapshot_optimizer_state(shared_optimizer)

                train_ce_k = float(np.mean(fold_batch_ces))
                interval_train_ces.append(train_ce_k)
                interval_val_ces[k] = val_ce_k
                fold_rows.append(
                    {
                        "fold": k,
                        "epoch": fold_epoch_k,
                        "optimizer_steps": current_step + steps_this_interval,
                        "train_ce_nats": train_ce_k,
                        "val_ce_nats": val_ce_k,
                    }
                )

            current_step += steps_this_interval
            mean_train_ce = float(np.mean(interval_train_ces))
            pooled_oof_ce = sum(
                interval_val_ces[k] * len(fold_val_by_k[k]) for k in range(num_folds)
            ) / float(total_val_tasks)

            is_pooled_best = pooled_oof_ce < best_oof_val_ce
            if is_pooled_best:
                best_oof_val_ce = pooled_oof_ce
                best_oof_step = current_step
                evals_without_improvement = 0
                fold_sync_best_weights = {
                    k: [tensor.clone() for tensor in fold_curr_weights[k]] for k in range(num_folds)
                }
            else:
                evals_without_improvement += 1

            pooled_rows.append(
                {
                    "optimizer_steps": current_step,
                    "mean_train_ce_nats": mean_train_ce,
                    "pooled_oof_val_ce": pooled_oof_ce,
                    "std_fold_val_ce": float(np.std(list(interval_val_ces.values()), ddof=1)),
                    **{f"fold_{k}_val_ce": interval_val_ces[k] for k in range(num_folds)},
                    "is_pooled_best": is_pooled_best,
                }
            )
            if progress_bar is not None:
                progress_bar.update(steps_this_interval)
                progress_bar.set_postfix(
                    train_ce=f"{mean_train_ce:.4f}",
                    oof_ce=f"{pooled_oof_ce:.4f}",
                    t_star=best_oof_step,
                    no_imp=evals_without_improvement,
                )

            if patience_evals is not None and evals_without_improvement >= patience_evals:
                stopped_early = True
                break
    finally:
        if progress_bar is not None:
            progress_bar.close()

    return SyncKFoldResult(
        pooled_history_df=pd.DataFrame(pooled_rows),
        fold_history_df=pd.DataFrame(fold_rows),
        best_oof_step=best_oof_step,
        best_oof_val_ce=best_oof_val_ce,
        last_step=current_step,
        stopped_early=stopped_early,
        fold_sync_best_weights=fold_sync_best_weights,
        fold_last_weights={k: [tensor.clone() for tensor in fold_curr_weights[k]] for k in range(num_folds)},
    )


def train_full_sample_refit(
    model,
    initial_weights: list[torch.Tensor],
    recruited_items: list[dict],
    *,
    refit_steps: int,
    learning_rate: float,
    weight_decay: float,
    batch_size: int,
    micro_batch_size: int,
    grad_clip_norm: float,
    train_shuffle_seed: int,
    progress_label: str = "Full-sample refit",
    show_progress: bool = True,
) -> tuple[list[torch.Tensor], pd.DataFrame]:
    """Train one single model from `initial_weights` on 100% of `recruited_items` for `refit_steps` steps.

    Returns:
        `(final_weight_snapshot, refit_history_df)`
    """
    if refit_steps < 0:
        raise ValueError(f"refit_steps must be >= 0, got {refit_steps}")

    restore_trainable_weights(model, initial_weights)
    if refit_steps == 0:
        return [tensor.clone() for tensor in initial_weights], pd.DataFrame(
            columns=["optimizer_steps", "epoch", "train_ce_nats", "grad_norm"]
        )

    optimizer = torch.optim.AdamW(
        model.trainable_parameters(),
        lr=learning_rate,
        weight_decay=weight_decay,
    )
    batch_iter = _infinite_shuffled_batches(
        recruited_items,
        batch_size=batch_size,
        base_seed=train_shuffle_seed + 9999,
    )
    model.train()

    history_rows: list[dict] = []
    step_iter = range(1, refit_steps + 1)
    bar = tqdm(step_iter, desc=progress_label, unit="step", leave=False) if show_progress else step_iter
    for step_idx in bar:
        epoch_num, batch_items = next(batch_iter)
        batch_ce, grad_norm = run_single_optimizer_step(
            model,
            optimizer,
            batch_items,
            micro_batch_size=micro_batch_size,
            grad_clip_norm=grad_clip_norm,
        )
        history_rows.append(
            {
                "optimizer_steps": step_idx,
                "epoch": epoch_num,
                "train_ce_nats": batch_ce,
                "grad_norm": grad_norm,
            }
        )
        if show_progress:
            bar.set_postfix(train_ce=f"{batch_ce:.4f}", grad=f"{grad_norm:.2f}")

    return snapshot_trainable_weights(model), pd.DataFrame(history_rows)
