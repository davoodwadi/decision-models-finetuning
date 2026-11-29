"""Pure PyTorch binary choice training and step-based K-fold CV primitives for Experiment 2.

Contains zero disk I/O and zero hardcoded experimental defaults—every hyperparameter (`max_epochs`,
`eval_every_steps`, `learning_rate`, `weight_decay`, `batch_size`, `micro_batch_size`,
`eval_batch_size`, `grad_clip_norm`, `train_shuffle_seed`) is passed explicitly from the calling
notebook or runner.

Training uses a carry-over shuffled batch stream (`CarryOverBatchStream`) so every optimizer step
sees an exact `batch_size` batch with zero small noisy remainder steps and zero dropped tasks.
"""

from __future__ import annotations

from collections.abc import Callable, Sequence
import contextlib
from dataclasses import dataclass
from pathlib import Path
import sys
import time
from typing import Literal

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
from .ols import DesignBundle, compute_subset_partworth_metrics

RefitStepsMode = Literal["raw_steps", "match_epochs"]
VALID_REFIT_STEPS_MODES: tuple[str, ...] = ("raw_steps", "match_epochs")

LRSchedule = Literal["constant", "onecycle"]
VALID_LR_SCHEDULES: tuple[str, ...] = ("constant", "onecycle")

# NOTE — Do NOT add `pooled_heldout_cosine` or `pooled_heldout_mse` for checkpoint selection.
# Stacking all K folds' out-of-fold predictions into a single OLS over S_n suffers from algebraic
# cross-fold target leakage: each respondent in V_k trains the other K - 1 folds, so pure
# memorization yields (1 / K) * sum_k (1 / (K - 1)) * sum_{j != k} beta_{V_j} == beta_{S_n},
# driving pooled OOF cosine -> 1 and pooled OOF MSE -> 0 past the true generalization optimum.
# Both metrics have been intentionally removed from `VALID_SELECTION_METRICS`; use strictly
# per-fold metrics (`mean_fold_heldout_mse`, `mean_fold_heldout_cosine`) or row-wise OOF CE.
SelectionMetric = Literal[
    "pooled_heldout_ce",
    "mean_fold_heldout_mse",
    "mean_fold_heldout_cosine",
]
VALID_SELECTION_METRICS: tuple[str, ...] = (
    "pooled_heldout_ce",
    "mean_fold_heldout_mse",
    "mean_fold_heldout_cosine",
)
SELECTION_METRIC_LABELS: dict[str, str] = {
    "pooled_heldout_ce": "pooled held-out CE",
    "mean_fold_heldout_mse": "mean fold held-out MSE",
    "mean_fold_heldout_cosine": "mean fold held-out cosine",
}
SELECTION_METRIC_HIGHER_IS_BETTER: dict[str, bool] = {
    "pooled_heldout_ce": False,
    "mean_fold_heldout_mse": False,
    "mean_fold_heldout_cosine": True,
}


def is_higher_better_metric(selection_metric: SelectionMetric) -> bool:
    """Return True when higher values of `selection_metric` are better (e.g., cosine similarity)."""
    if selection_metric not in SELECTION_METRIC_HIGHER_IS_BETTER:
        raise ValueError(
            f"Unsupported selection_metric={selection_metric!r}; expected one of {VALID_SELECTION_METRICS}"
        )
    return SELECTION_METRIC_HIGHER_IS_BETTER[selection_metric]


def select_best_step(selection_series: pd.Series, selection_metric: SelectionMetric) -> int:
    """Return the step index optimizing `selection_series` according to `selection_metric`'s direction."""
    if selection_series.empty:
        raise ValueError("selection_series must be non-empty")
    return int(
        selection_series.idxmax() if is_higher_better_metric(selection_metric) else selection_series.idxmin()
    )


@dataclass(frozen=True)
class StepKFoldResult:
    """Structured output of `run_step_kfold_cv` with zero hidden state."""

    cv_df: pd.DataFrame                               # Per-fold step metrics (CE + optional held-out/full-sample MSE)
    pooled_heldout_ce: pd.Series                      # Task-weighted pooled held-out CE indexed by step
    mean_train_ce: pd.Series                          # Mean fold train CE over the preceding eval interval, indexed by step
    best_step: int                                    # Optimizer step minimizing `selection_metric` (0 keeps initial weights)
    best_epoch: float                                 # Equivalent fractional epochs at `best_step` (step * B / mean_fold_tasks)
    best_pooled_heldout_ce: float                     # Pooled held-out CE (nats) at `best_step`
    max_steps: int                                    # Total optimizer steps run per fold
    eval_every_steps: int                             # Evaluation cadence in optimizer steps
    mean_fold_train_tasks: float                      # Mean training tasks per fold (converts steps <-> epochs)
    best_fold_weights: tuple[list[torch.Tensor], ...] # K CPU trainable-weight snapshots at `best_step`
    selection_metric: SelectionMetric = "pooled_heldout_ce"
    best_selection_value: float = float("nan")        # Minimum value of `selection_metric` at `best_step`


class CarryOverBatchStream:
    """Deterministic shuffled batch stream that carries leftover tasks across epoch boundaries.

    Every call to `next_batch()` returns exactly `batch_size` tasks. When the carry-over buffer
    contains fewer than `batch_size` tasks, a fresh shuffled pass of all `items` is appended before
    slicing the next batch. This eliminates small noisy remainder steps while ensuring every task
    appears with uniform frequency and zero tasks are dropped.

    When `group_tasks_per_respondent == 1` (default), each epoch pass is a flat i.i.d. permutation
    across all items. When `group_tasks_per_respondent > 1`, each respondent's tasks are shuffled
    and sliced into consecutive chunks of up to `group_tasks_per_respondent` tasks, and the chunks
    are shuffled across respondents before entering the carry-over buffer.
    """

    def __init__(
        self,
        items: Sequence,
        *,
        batch_size: int,
        shuffle_rng: np.random.Generator,
        group_tasks_per_respondent: int = 1,
        group_keys: Sequence[str] | None = None,
    ) -> None:
        if not items:
            raise ValueError("items must be non-empty")
        if batch_size < 1:
            raise ValueError(f"batch_size must be >= 1, got {batch_size}")
        if group_tasks_per_respondent < 1:
            raise ValueError(
                f"group_tasks_per_respondent must be >= 1, got {group_tasks_per_respondent}"
            )
        self._items = list(items)
        self._batch_size = int(batch_size)
        self._rng = shuffle_rng
        self._group_tasks_per_respondent = int(group_tasks_per_respondent)
        self._grouped_indices: list[list[int]] | None = None
        if self._group_tasks_per_respondent > 1:
            if group_keys is not None:
                if len(group_keys) != len(self._items):
                    raise ValueError(
                        f"group_keys length ({len(group_keys)}) != items length ({len(self._items)})"
                    )
                resolved_keys = [str(k) for k in group_keys]
            else:
                resolved_keys = []
                for idx, item in enumerate(self._items):
                    if not isinstance(item, dict) or "caseid" not in item:
                        raise TypeError(
                            f"items[{idx}] must be a dict containing 'caseid' when "
                            f"group_tasks_per_respondent={self._group_tasks_per_respondent} > 1 "
                            "(or pass explicit group_keys)"
                        )
                    resolved_keys.append(str(item["caseid"]))
            buckets: dict[str, list[int]] = {}
            for idx, key in enumerate(resolved_keys):
                buckets.setdefault(key, []).append(idx)
            self._grouped_indices = [buckets[k] for k in sorted(buckets)]
        self._buffer: list = []

    def _next_epoch_items(self) -> list:
        if self._group_tasks_per_respondent == 1:
            order = self._rng.permutation(len(self._items))
            return [self._items[int(idx)] for idx in order]

        assert self._grouped_indices is not None
        chunk_size = self._group_tasks_per_respondent
        chunks: list[list[int]] = []
        for resp_indices in self._grouped_indices:
            perm = self._rng.permutation(len(resp_indices))
            shuffled = [resp_indices[int(p)] for p in perm]
            for start in range(0, len(shuffled), chunk_size):
                chunks.append(shuffled[start : start + chunk_size])
        chunk_order = self._rng.permutation(len(chunks))
        return [
            self._items[idx]
            for chunk_pos in chunk_order
            for idx in chunks[int(chunk_pos)]
        ]

    def next_batch(self) -> list:
        while len(self._buffer) < self._batch_size:
            self._buffer.extend(self._next_epoch_items())
        batch = self._buffer[: self._batch_size]
        del self._buffer[: self._batch_size]
        return batch


def epochs_to_steps(num_epochs: float, *, num_tasks: int, batch_size: int) -> int:
    """Convert an epoch budget (`num_epochs` passes over `num_tasks`) to an integer step count."""
    if num_epochs < 0:
        raise ValueError(f"num_epochs must be >= 0, got {num_epochs}")
    if num_tasks < 1:
        raise ValueError(f"num_tasks must be >= 1, got {num_tasks}")
    if batch_size < 1:
        raise ValueError(f"batch_size must be >= 1, got {batch_size}")
    if num_epochs == 0:
        return 0
    return max(1, int(round(float(num_epochs) * float(num_tasks) / float(batch_size))))


def resolve_refit_steps(
    best_step: int,
    *,
    mode: RefitStepsMode,
    full_train_tasks: int,
    mean_fold_train_tasks: float,
) -> int:
    """Translate CV's `best_step` ($s^*$) into the optimizer step count for full-$S_n$ retraining.

    Supports two explicit conventions:
      - `"raw_steps"`: retrain on 100% of $S_n$ for the exact same `best_step` optimizer updates
        (matches AdamW parameter update distance / total optimization budget; each task is seen
        `(K - 1) / K` as many times as in fold training).
      - `"match_epochs"`: scale steps by `full_train_tasks / mean_fold_train_tasks` (for balanced
        $K$-fold CV, `round(best_step * K / (K - 1))`, e.g. `1.25 * s*` for $K = 5$) so every task
        in $S_n$ receives the same number of training passes as in fold CV.
    """
    if best_step < 0:
        raise ValueError(f"best_step must be >= 0, got {best_step}")
    if full_train_tasks < 1 or mean_fold_train_tasks <= 0:
        raise ValueError(
            f"Invalid task counts: full_train_tasks={full_train_tasks}, "
            f"mean_fold_train_tasks={mean_fold_train_tasks}"
        )
    if mode not in VALID_REFIT_STEPS_MODES:
        raise ValueError(f"Unknown refit_steps_mode {mode!r}; expected one of {VALID_REFIT_STEPS_MODES}")
    if best_step == 0:
        return 0
    if mode == "raw_steps":
        return int(best_step)
    return max(1, int(round(float(best_step) * float(full_train_tasks) / float(mean_fold_train_tasks))))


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
) -> list[dict]:
    """Tokenize single-task discrete-choice records once on CPU (`strict=True`).

    Supports any fixed number of choice options `K >= 2` (e.g. `K = 2` for Vaccines 2021,
    `K = 3` for Vaccines 2020). Raises AssertionError immediately if any task has fewer than 2
    options, inconsistent option counts across records, or a prepared target vector that disagrees
    with `record["human_dist"]`.
    """
    items: list[dict] = []
    expected_num_options: int | None = None
    iterator = tqdm(records, desc="Tokenizing choice tasks", unit="task", leave=False) if show_progress else records
    for record in iterator:
        encoded_inputs, prepared_questions = encoder.prepare(make_view(record))
        if len(prepared_questions) != 1:
            raise AssertionError(f"Expected 1 question per single-task item, got {len(prepared_questions)}")

        target_vector = prepared_questions[0]["target"].to(dtype=torch.float64)
        expected_one_hot = torch.tensor(record["human_dist"], dtype=torch.float64)
        if target_vector.ndim != 1 or target_vector.shape[0] < 2:
            raise AssertionError(
                f"{record['CASEID']} {record['qid']}: expected 1D target with >= 2 options, got shape {tuple(target_vector.shape)}"
            )
        if expected_num_options is None:
            expected_num_options = int(target_vector.shape[0])
        elif int(target_vector.shape[0]) != expected_num_options:
            raise AssertionError(
                f"{record['CASEID']} {record['qid']}: inconsistent option count "
                f"{int(target_vector.shape[0])} != {expected_num_options}"
            )
        if not torch.equal(target_vector, expected_one_hot):
            raise AssertionError(
                f"{record['CASEID']} {record['qid']}: prepared target {target_vector.tolist()} "
                f"does not match human_dist {expected_one_hot.tolist()}"
            )

        item = {
            "caseid": str(record["CASEID"]),
            "qid": str(record["qid"]),
            "enc": encoded_inputs,
            "target_idx": int(torch.argmax(target_vector).item()),
            "num_options": int(target_vector.shape[0]),
        }
        if "row_idx" in record:
            item["row_idx"] = int(record["row_idx"])
        items.append(item)
    return items


prepare_choice_training_items = prepare_binary_training_items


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


def load_trainable_checkpoint(model, checkpoint_path: Path | str) -> dict:
    """Load an Experiment 1 `checkpoints/best.pt` trainable state dict into `model` in place.

    Validates file existence, dict layout (`payload["trainable"]`), exact trainable parameter name
    equality, exact tensor shape equality, and finiteness before mutating any weight. Returns the
    checkpoint's `best` metadata dictionary (if present).
    """
    resolved_path = Path(checkpoint_path).resolve()
    if not resolved_path.is_file():
        raise FileNotFoundError(f"Trainable checkpoint not found: {resolved_path}")

    payload = torch.load(resolved_path, map_location="cpu", weights_only=False)
    if not isinstance(payload, dict) or "trainable" not in payload or not isinstance(payload["trainable"], dict):
        raise ValueError(
            f"Expected dict with 'trainable' state dict in {resolved_path}, "
            f"got {type(payload).__name__} with keys {list(payload.keys()) if isinstance(payload, dict) else None}"
        )
    trainable_state: dict[str, torch.Tensor] = payload["trainable"]

    named_trainable = [(name, param) for name, param in model.named_parameters() if param.requires_grad]
    expected_names = {name for name, _ in named_trainable}
    provided_names = set(trainable_state)
    if expected_names != provided_names:
        missing = sorted(expected_names - provided_names)
        unexpected = sorted(provided_names - expected_names)
        raise ValueError(
            f"Trainable parameter names in {resolved_path} do not match model "
            f"(missing={len(missing)} e.g. {missing[:3]}, unexpected={len(unexpected)} e.g. {unexpected[:3]})"
        )

    for name, param in named_trainable:
        saved = trainable_state[name]
        if not isinstance(saved, torch.Tensor):
            raise TypeError(f"Checkpoint entry {name!r} in {resolved_path} is not a Tensor: {type(saved).__name__}")
        if tuple(saved.shape) != tuple(param.shape):
            raise ValueError(
                f"Shape mismatch for {name!r} in {resolved_path}: "
                f"checkpoint {tuple(saved.shape)} != model {tuple(param.shape)} "
                "(check LORA_RANK matches the checkpoint)"
            )
        if not torch.isfinite(saved).all():
            raise ValueError(f"Non-finite values in checkpoint tensor {name!r} ({resolved_path})")

    with torch.no_grad():
        for name, param in named_trainable:
            param.copy_(trainable_state[name].to(device=param.device, dtype=param.dtype))
            param.grad = None

    best_meta = payload.get("best", {})
    return dict(best_meta) if isinstance(best_meta, dict) else {}


def _clone_state_obj_to_cpu(obj):
    if isinstance(obj, torch.Tensor):
        return obj.detach().cpu().clone()
    if isinstance(obj, dict):
        return {key: _clone_state_obj_to_cpu(val) for key, val in obj.items()}
    if isinstance(obj, list):
        return [_clone_state_obj_to_cpu(val) for val in obj]
    if isinstance(obj, tuple):
        return tuple(_clone_state_obj_to_cpu(val) for val in obj)
    return obj


def snapshot_optimizer_state(optimizer: torch.optim.Optimizer) -> dict:
    """Clone `optimizer.state_dict()` to CPU memory so folds can advance epoch-by-epoch on one model."""
    return _clone_state_obj_to_cpu(optimizer.state_dict())


def restore_optimizer_state(optimizer: torch.optim.Optimizer, state_snapshot: dict) -> None:
    """Restore a CPU optimizer snapshot into `optimizer` without aliasing `state_snapshot`."""
    optimizer.load_state_dict(_clone_state_obj_to_cpu(state_snapshot))


def build_lr_scheduler(
    optimizer: torch.optim.Optimizer,
    *,
    lr_schedule: LRSchedule,
    max_lr: float,
    total_steps: int,
    pct_start: float = 0.1,
    div_factor: float = 25.0,
    final_div_factor: float = 1e4,
) -> torch.optim.lr_scheduler.LRScheduler | None:
    """Build an optional per-step LR scheduler matching Experiment 1 (`OneCycleLR`) or constant LR.

    Fails fast on invalid schedule names or `OneCycleLR` configurations where `pct_start * total_steps <= 1`
    (which would either raise `ZeroDivisionError` inside PyTorch or skip warmup entirely).
    """
    if lr_schedule not in VALID_LR_SCHEDULES:
        raise ValueError(
            f"Unsupported lr_schedule={lr_schedule!r}; expected one of {VALID_LR_SCHEDULES}"
        )
    if max_lr <= 0.0:
        raise ValueError(f"max_lr must be > 0, got {max_lr}")
    if total_steps < 1:
        raise ValueError(f"total_steps must be >= 1, got {total_steps}")
    if lr_schedule == "constant":
        return None

    if not (0.0 < pct_start < 1.0):
        raise ValueError(f"onecycle pct_start must lie in (0, 1), got {pct_start}")
    if div_factor <= 0.0:
        raise ValueError(f"onecycle div_factor must be > 0, got {div_factor}")
    if final_div_factor <= 0.0:
        raise ValueError(f"onecycle final_div_factor must be > 0, got {final_div_factor}")
    if pct_start * float(total_steps) <= 1.0:
        raise ValueError(
            f"OneCycleLR requires pct_start * total_steps > 1.0 for a valid warmup phase "
            f"(got pct_start={pct_start}, total_steps={total_steps}, product={pct_start * total_steps:.3g})"
        )

    return torch.optim.lr_scheduler.OneCycleLR(
        optimizer,
        max_lr=float(max_lr),
        total_steps=int(total_steps),
        pct_start=float(pct_start),
        div_factor=float(div_factor),
        final_div_factor=float(final_div_factor),
    )


def _snapshot_rng_state(device: torch.device) -> tuple[torch.Tensor, torch.Tensor | None]:
    """Snapshot PyTorch CPU (and CUDA if applicable) RNG state for deterministic fold/refit isolation."""
    cpu_state = torch.get_rng_state().clone()
    cuda_state = torch.cuda.get_rng_state(device).clone() if device.type == "cuda" else None
    return cpu_state, cuda_state


def _restore_rng_state(state: tuple[torch.Tensor, torch.Tensor | None], device: torch.device) -> None:
    """Restore a PyTorch RNG snapshot captured by `_snapshot_rng_state`."""
    cpu_state, cuda_state = state
    torch.set_rng_state(cpu_state)
    if device.type == "cuda" and cuda_state is not None:
        torch.cuda.set_rng_state(cuda_state, device)


def _seed_torch_rng(seed: int, device: torch.device) -> None:
    """Deterministically seed PyTorch CPU (and CUDA if applicable) RNG."""
    torch.manual_seed(seed)
    if device.type == "cuda":
        torch.cuda.manual_seed(seed)


def summed_nll(model, items: list[dict]) -> torch.Tensor:
    """Sum over binary tasks of `-log P(chosen option)` in float32 nats (retains grad outside `no_grad`)."""
    if not items:
        raise ValueError("items must be non-empty")
    device = _model_device(model)
    with _autocast_context(device):
        # Single-question items have 1 branch per state, so single-pass causal rows avoid 2-pass prefix overhead
        logits_per_item = model.forward([item["enc"] for item in items], shared_prefix=False)
    if len(logits_per_item) != len(items):
        raise AssertionError(f"Model returned {len(logits_per_item)} outputs for batch of {len(items)} items")

    batch_logits = torch.stack(
        [item_logits[0].to(dtype=torch.float32) for item_logits in logits_per_item],
        dim=0,
    )
    if batch_logits.ndim != 2 or batch_logits.shape[0] != len(items) or batch_logits.shape[1] < 2:
        raise AssertionError(
            f"Expected logits shape ({len(items)}, num_options>=2), got {tuple(batch_logits.shape)}"
        )
    expected_opts = items[0].get("num_options")
    if expected_opts is not None and batch_logits.shape[1] != int(expected_opts):
        raise AssertionError(
            f"Expected logits shape ({len(items)}, {int(expected_opts)}), got {tuple(batch_logits.shape)}"
        )

    chosen_options = torch.tensor(
        [item["target_idx"] for item in items],
        device=batch_logits.device,
        dtype=torch.long,
    )
    if int(chosen_options.min().item()) < 0 or int(chosen_options.max().item()) >= batch_logits.shape[1]:
        raise AssertionError(
            f"target_idx out of bounds for {batch_logits.shape[1]} options: "
            f"[{int(chosen_options.min().item())}, {int(chosen_options.max().item())}]"
        )
    return F.cross_entropy(batch_logits, chosen_options, reduction="sum")


@torch.no_grad()
def evaluate_binary_items_ce_and_probs(
    model,
    items: list[dict],
    *,
    batch_size: int,
) -> tuple[float, np.ndarray]:
    """Compute exact mean cross-entropy (nats) and choice probabilities `(len(items), num_options)` in one eval pass.

    Length-sorts internally for padding efficiency and restores probabilities to the exact input
    order of `items`, adding zero extra forward passes compared to `evaluate_binary_items_ce`.
    """
    if not items:
        raise ValueError("items must be non-empty")
    if batch_size < 1:
        raise ValueError(f"batch_size must be >= 1, got {batch_size}")

    was_training = model.training
    model.eval()
    device = _model_device(model)
    total_nll_sum = 0.0
    expected_num_options: int | None = (
        int(items[0]["num_options"]) if "num_options" in items[0] else None
    )
    probs_out: np.ndarray | None = None
    try:
        indexed_items = list(enumerate(items))
        if "ids" in items[0]["enc"]:
            indexed_items.sort(key=lambda pair: len(pair[1]["enc"]["ids"]))

        for start in range(0, len(indexed_items), batch_size):
            batch_pairs = indexed_items[start : start + batch_size]
            batch_items = [pair[1] for pair in batch_pairs]
            with _autocast_context(device):
                logits_per_item = model.forward([item["enc"] for item in batch_items], shared_prefix=False)
            if len(logits_per_item) != len(batch_items):
                raise AssertionError(
                    f"Model returned {len(logits_per_item)} outputs for batch of {len(batch_items)} items"
                )
            batch_logits = torch.stack(
                [item_logits[0].to(dtype=torch.float32) for item_logits in logits_per_item],
                dim=0,
            )
            if batch_logits.ndim != 2 or batch_logits.shape[0] != len(batch_items) or batch_logits.shape[1] < 2:
                raise AssertionError(
                    f"Expected logits shape ({len(batch_items)}, num_options>=2), got {tuple(batch_logits.shape)}"
                )
            if expected_num_options is None:
                expected_num_options = int(batch_logits.shape[1])
            elif batch_logits.shape[1] != expected_num_options:
                raise AssertionError(
                    f"Expected logits shape ({len(batch_items)}, {expected_num_options}), "
                    f"got {tuple(batch_logits.shape)}"
                )
            if probs_out is None:
                probs_out = np.empty((len(items), expected_num_options), dtype=np.float64)
            chosen_options = torch.tensor(
                [item["target_idx"] for item in batch_items],
                device=batch_logits.device,
                dtype=torch.long,
            )
            total_nll_sum += float(F.cross_entropy(batch_logits, chosen_options, reduction="sum").item())
            batch_probs = F.softmax(batch_logits, dim=-1).detach().cpu().numpy().astype(np.float64)
            for local_idx, (orig_idx, _) in enumerate(batch_pairs):
                probs_out[orig_idx] = batch_probs[local_idx]
    finally:
        if was_training:
            model.train()

    assert probs_out is not None
    return total_nll_sum / float(len(items)), probs_out


@torch.no_grad()
def evaluate_binary_items_ce(
    model,
    items: list[dict],
    *,
    batch_size: int,
) -> float:
    """Compute exact mean cross-entropy (nats) over single-task binary items in eval mode."""
    mean_ce, _ = evaluate_binary_items_ce_and_probs(model, items, batch_size=batch_size)
    return mean_ce


def train_one_step(
    model,
    optimizer: torch.optim.Optimizer,
    batch_items: list[dict],
    *,
    micro_batch_size: int,
    grad_clip_norm: float,
) -> float:
    """Run one optimizer step on `batch_items` with exact batch-mean gradient accumulation.

    Returns:
        Mean train CE (nats) across `batch_items` before the optimizer update.
    """
    if not batch_items:
        raise ValueError("batch_items must be non-empty")
    if micro_batch_size < 1:
        raise ValueError(f"micro_batch_size must be >= 1, got {micro_batch_size}")

    model.train()
    optimizer.zero_grad(set_to_none=True)
    nll_sum = 0.0
    batch_len = float(len(batch_items))
    for micro_start in range(0, len(batch_items), micro_batch_size):
        micro_items = batch_items[micro_start : micro_start + micro_batch_size]
        micro_nll = summed_nll(model, micro_items)
        (micro_nll / batch_len).backward()
        nll_sum += float(micro_nll.detach().item())
    torch.nn.utils.clip_grad_norm_(model.trainable_parameters(), max_norm=grad_clip_norm)
    optimizer.step()
    return nll_sum / batch_len


def get_cv_selection_series(
    cv_df: pd.DataFrame,
    selection_metric: SelectionMetric = "pooled_heldout_ce",
) -> pd.Series:
    """Return the step-indexed series optimized to choose `best_step` under `selection_metric`."""
    if selection_metric not in VALID_SELECTION_METRICS:
        raise ValueError(
            f"Unsupported selection_metric={selection_metric!r}; expected one of {VALID_SELECTION_METRICS}"
        )
    if cv_df.empty:
        raise ValueError("cv_df must be non-empty")

    if selection_metric == "pooled_heldout_ce":
        required = {"step", "heldout_ce", "heldout_tasks"}
        missing = required - set(cv_df.columns)
        if missing:
            raise KeyError(f"cv_df is missing required columns: {sorted(missing)}")
        work = cv_df[["step", "heldout_ce", "heldout_tasks"]].copy()
        work["heldout_nll_sum"] = work["heldout_ce"].astype(float) * work["heldout_tasks"].astype(float)
        totals = work.groupby("step", sort=True)[["heldout_nll_sum", "heldout_tasks"]].sum()
        series = totals["heldout_nll_sum"] / totals["heldout_tasks"]
    elif selection_metric == "mean_fold_heldout_mse":
        if "heldout_mse" not in cv_df.columns:
            raise KeyError(
                "cv_df is missing 'heldout_mse'; pass `design` to run_step_kfold_cv to record held-out MSE"
            )
        if not np.all(np.isfinite(cv_df["heldout_mse"].to_numpy(dtype=float))):
            raise ValueError(
                "selection_metric='mean_fold_heldout_mse' requires finite per-fold heldout_mse at every step"
            )
        series = cv_df.groupby("step", sort=True)["heldout_mse"].mean().astype(float)
    else:  # mean_fold_heldout_cosine
        if "heldout_cosine" not in cv_df.columns:
            raise KeyError(
                "cv_df is missing 'heldout_cosine'; pass `design` to run_step_kfold_cv to record held-out cosine"
            )
        if not np.all(np.isfinite(cv_df["heldout_cosine"].to_numpy(dtype=float))):
            raise ValueError(
                "selection_metric='mean_fold_heldout_cosine' requires finite per-fold heldout_cosine at every step"
            )
        series = cv_df.groupby("step", sort=True)["heldout_cosine"].mean().astype(float)

    if series.empty or not np.all(np.isfinite(series.to_numpy(dtype=float))):
        raise ValueError(f"Selection series for {selection_metric!r} contains non-finite values")
    return series


def summarize_cv_history(
    cv_df: pd.DataFrame,
    *,
    selection_metric: SelectionMetric = "pooled_heldout_ce",
) -> tuple[pd.Series, pd.Series, int, float, float]:
    """Compute task-weighted pooled held-out CE, mean train CE, `best_step`, `best_epoch`, and CE at `best_step`.

    Returns:
        `(pooled_heldout_ce, mean_train_ce, best_step, best_epoch, best_pooled_heldout_ce)`
        where the two Series are indexed by `step` (sorted ascending) and `best_step` optimizes
        `selection_metric` (default `"pooled_heldout_ce"`).
    """
    required_cols = {"fold", "step", "epoch", "train_ce", "heldout_ce", "heldout_tasks"}
    missing = required_cols - set(cv_df.columns)
    if missing:
        raise KeyError(f"cv_df is missing required columns: {sorted(missing)}")
    if cv_df.empty:
        raise ValueError("cv_df must be non-empty")

    pooled_heldout_ce = get_cv_selection_series(cv_df, "pooled_heldout_ce")
    selection_series = (
        pooled_heldout_ce
        if selection_metric == "pooled_heldout_ce"
        else get_cv_selection_series(cv_df, selection_metric)
    )
    mean_train_ce = cv_df.groupby("step", sort=True)["train_ce"].mean()
    mean_epoch_by_step = cv_df.groupby("step", sort=True)["epoch"].mean()
    best_step = select_best_step(selection_series, selection_metric)
    best_epoch = float(mean_epoch_by_step.loc[best_step])
    best_pooled_heldout_ce = float(pooled_heldout_ce.loc[best_step])
    return pooled_heldout_ce, mean_train_ce, best_step, best_epoch, best_pooled_heldout_ce


def run_step_kfold_cv(
    model,
    initial_weights: list[torch.Tensor],
    recruited_items: list[dict],
    fold_val_id_sets: Sequence[set[str] | frozenset[str]],
    *,
    max_epochs: float,
    eval_every_steps: int,
    learning_rate: float,
    weight_decay: float,
    batch_size: int,
    micro_batch_size: int,
    eval_batch_size: int,
    grad_clip_norm: float,
    train_shuffle_seed: int,
    group_tasks_per_respondent: int = 1,
    max_steps: int | None = None,
    lr_schedule: LRSchedule = "constant",
    onecycle_pct_start: float = 0.1,
    onecycle_div_factor: float = 25.0,
    onecycle_final_div_factor: float = 1e4,
    show_progress: bool = True,
    verbose: bool = False,
    on_eval_end: Callable[[pd.DataFrame], None] | None = None,
    design: DesignBundle | None = None,
    selection_metric: SelectionMetric = "pooled_heldout_ce",
    full_sample_predict_fn: Callable[[object], np.ndarray] | None = None,
    full_sample_mse_fn: Callable[[np.ndarray], float] | None = None,
    step0_full_probs: np.ndarray | None = None,
) -> StepKFoldResult:
    """Train `K` respondent-level folds in lockstep with a carry-over batch stream and capture `best_fold_weights` at `best_step`.

    Budget can be specified via `max_epochs` (converted to `max_steps = epochs_to_steps(max_epochs,
    mean_fold_train_tasks, batch_size)`) or overridden explicitly via `max_steps`. Every optimizer
    step uses an exact `batch_size` batch drawn from each fold's deterministic `CarryOverBatchStream`,
    and every fold keeps its own isolated `AdamW` and PyTorch/NumPy RNG states—giving bit-for-bit
    parity with independent sequential fold training while supporting live cross-fold inspection and
    O(K) memory for `best_fold_weights`.

    Out-of-fold part-worth tracking & selection: when `design` is provided, every eval step
    captures both cross-entropy and predicted choice probabilities in a single forward pass (zero
    extra inference passes) and records strictly per-fold `heldout_mse` and `heldout_cosine` (OLS
    on fold `V_k` only). `selection_metric` controls which metric selects `best_step` and
    `best_fold_weights`: `"pooled_heldout_ce"` (default), `"mean_fold_heldout_mse"`, or
    `"mean_fold_heldout_cosine"`.

    Optional diagnostic tracking: when both `full_sample_predict_fn` and `full_sample_mse_fn` are
    supplied, each eval checkpoint also records per-fold `full_sample_mse` and ensemble
    `pooled_full_sample_mse` in `cv_df` after snapshotting fold weights/optimizer/RNG state (so the
    training trajectory is unaffected). Full-sample MSE is strictly diagnostic and never enters
    checkpoint selection.
    """
    num_folds = len(fold_val_id_sets)
    if num_folds < 2:
        raise ValueError(f"Expected at least 2 folds, got {num_folds}")
    if eval_every_steps < 1:
        raise ValueError(f"eval_every_steps must be >= 1, got {eval_every_steps}")
    if batch_size < 1 or micro_batch_size < 1 or eval_batch_size < 1:
        raise ValueError("batch_size, micro_batch_size, and eval_batch_size must all be >= 1")
    if not recruited_items:
        raise ValueError("recruited_items must be non-empty")
    if selection_metric not in VALID_SELECTION_METRICS:
        raise ValueError(
            f"Unsupported selection_metric={selection_metric!r}; expected one of {VALID_SELECTION_METRICS}"
        )
    if selection_metric != "pooled_heldout_ce" and design is None:
        raise ValueError(
            f"design is required when selection_metric={selection_metric!r}"
        )

    track_heldout_mse = design is not None
    if design is not None:
        num_design_tasks = design.num_tasks
        seen_row_indices: set[int] = set()
        for item_pos, item in enumerate(recruited_items):
            if "row_idx" not in item:
                raise KeyError(
                    f"recruited_items[{item_pos}] is missing 'row_idx', which is required for exact "
                    "OLS alignment when `design` is provided (rebuild records via build_long_records)"
                )
            row_idx = int(item["row_idx"])
            if row_idx < 0 or row_idx >= num_design_tasks:
                raise ValueError(
                    f"recruited_items[{item_pos}] has out-of-bounds row_idx={row_idx} "
                    f"for design with {num_design_tasks} tasks"
                )
            if row_idx in seen_row_indices:
                raise ValueError(f"Duplicate row_idx={row_idx} in recruited_items")
            seen_row_indices.add(row_idx)
            ols_start = row_idx * design.rows_per_task
            for offset in range(design.rows_per_task):
                ols_idx = ols_start + offset
                if str(design.row_respondent_ids[ols_idx]) != str(item["caseid"]):
                    raise ValueError(
                        f"row_idx={row_idx} CASEID mismatch: design has {design.row_respondent_ids[ols_idx]!r}, "
                        f"item has {item['caseid']!r}"
                    )
                if str(design.row_question_ids[ols_idx]) != str(item["qid"]):
                    raise ValueError(
                        f"row_idx={row_idx} qid mismatch: design has {design.row_question_ids[ols_idx]!r}, "
                        f"item has {item['qid']!r}"
                    )
                expected_outcome = 1.0 if int(item["target_idx"]) == offset else 0.0
                if float(design.human_outcomes[ols_idx]) != expected_outcome:
                    raise ValueError(
                        f"row_idx={row_idx} (offset {offset}) outcome mismatch: design has "
                        f"{design.human_outcomes[ols_idx]}, item target_idx={item['target_idx']} "
                        f"implies {expected_outcome}"
                    )

    track_full_sample_mse = full_sample_predict_fn is not None or full_sample_mse_fn is not None
    if track_full_sample_mse and (full_sample_predict_fn is None or full_sample_mse_fn is None):
        raise ValueError(
            "full_sample_predict_fn and full_sample_mse_fn must both be provided or both be None"
        )
    if step0_full_probs is not None and not track_full_sample_mse:
        raise ValueError(
            "step0_full_probs requires both full_sample_predict_fn and full_sample_mse_fn"
        )

    expected_num_options: int | None = (
        int(design.num_options)
        if design is not None
        else (int(recruited_items[0]["num_options"]) if "num_options" in recruited_items[0] else None)
    )
    expected_full_shape: tuple[int, int] | None = None

    def _validate_full_probs(probs_obj: np.ndarray, *, label: str) -> np.ndarray:
        nonlocal expected_full_shape
        probs = np.asarray(probs_obj, dtype=np.float64)
        if probs.ndim != 2 or probs.shape[1] < 2 or not np.all(np.isfinite(probs)):
            raise ValueError(
                f"{label} returned invalid probabilities: expected finite 2D array (num_tasks, num_options>=2), "
                f"got shape {probs.shape}"
            )
        if expected_num_options is not None and probs.shape[1] != expected_num_options:
            raise ValueError(
                f"{label} returned {probs.shape[1]} option columns, expected {expected_num_options}"
            )
        if expected_full_shape is None:
            expected_full_shape = (int(probs.shape[0]), int(probs.shape[1]))
        elif probs.shape != expected_full_shape:
            raise ValueError(f"{label} returned shape {probs.shape}, expected {expected_full_shape}")
        return probs

    def _compute_full_mse(probs: np.ndarray, *, label: str) -> float:
        assert full_sample_mse_fn is not None
        mse_val = float(full_sample_mse_fn(probs))
        if not np.isfinite(mse_val):
            raise ValueError(f"Non-finite full-sample MSE for {label}: {mse_val}")
        return mse_val

    # Verify exact pairwise-disjoint fold partition covering 100% of recruited respondents (fail-fast)
    recruited_caseids = {item["caseid"] for item in recruited_items}
    normalized_folds = [frozenset(str(cid) for cid in fold_ids) for fold_ids in fold_val_id_sets]
    if any(len(fold_ids) == 0 for fold_ids in normalized_folds):
        raise ValueError("Every fold must hold out at least one respondent")
    union_fold_ids = frozenset().union(*normalized_folds)
    if sum(len(fold_ids) for fold_ids in normalized_folds) != len(union_fold_ids):
        raise ValueError("fold_val_id_sets overlap: respondent IDs must be pairwise disjoint across folds")
    if union_fold_ids != recruited_caseids:
        raise ValueError(
            "fold_val_id_sets must exactly partition recruited_items respondents "
            f"(missing={len(recruited_caseids - union_fold_ids)}, extra={len(union_fold_ids - recruited_caseids)})"
        )

    fold_train_items: list[list[dict]] = []
    fold_heldout_items: list[list[dict]] = []
    fold_heldout_row_indices: list[np.ndarray] = []
    for fold_index, heldout_ids in enumerate(normalized_folds):
        train_items = [item for item in recruited_items if item["caseid"] not in heldout_ids]
        heldout_items = [item for item in recruited_items if item["caseid"] in heldout_ids]
        if not train_items or not heldout_items:
            raise AssertionError(
                f"Fold {fold_index} has empty train ({len(train_items)}) or held-out ({len(heldout_items)}) slice"
            )
        fold_train_items.append(train_items)
        fold_heldout_items.append(heldout_items)
        if track_heldout_mse:
            fold_heldout_row_indices.append(
                np.asarray([int(item["row_idx"]) for item in heldout_items], dtype=np.int64)
            )

    def _compute_fold_heldout_partworth_metrics(
        fold_idx: int,
        heldout_probs: np.ndarray,
        *,
        step_label: str,
    ) -> tuple[float, float]:
        assert design is not None
        try:
            mse_val, cos_val = compute_subset_partworth_metrics(
                design, fold_heldout_row_indices[fold_idx], heldout_probs
            )
        except np.linalg.LinAlgError:
            if selection_metric in {"mean_fold_heldout_mse", "mean_fold_heldout_cosine"}:
                raise
            return float("nan"), float("nan")
        if not np.isfinite(mse_val):
            raise ValueError(f"Non-finite held-out MSE at {step_label} fold {fold_idx}: {mse_val}")
        if not np.isfinite(cos_val):
            raise ValueError(f"Non-finite held-out cosine at {step_label} fold {fold_idx}: {cos_val}")
        return mse_val, cos_val

    higher_is_better = is_higher_better_metric(selection_metric)

    def _step_selection_value(
        *,
        pooled_ce: float,
        fold_ho_mses: list[float],
        fold_ho_cosines: list[float],
    ) -> float:
        if selection_metric == "pooled_heldout_ce":
            return pooled_ce
        if selection_metric == "mean_fold_heldout_mse":
            val = float(np.mean(fold_ho_mses))
            if not np.isfinite(val):
                raise ValueError(
                    f"Non-finite mean fold held-out MSE ({val}); fold values={fold_ho_mses}"
                )
            return val
        # mean_fold_heldout_cosine
        val = float(np.mean(fold_ho_cosines))
        if not np.isfinite(val):
            raise ValueError(
                f"Non-finite mean fold held-out cosine ({val}); fold values={fold_ho_cosines}"
            )
        return val

    mean_fold_train_tasks = float(np.mean([len(items) for items in fold_train_items]))
    if max_steps is None:
        if max_epochs <= 0:
            raise ValueError(f"max_epochs must be > 0 when max_steps is None, got {max_epochs}")
        resolved_max_steps = epochs_to_steps(
            max_epochs,
            num_tasks=int(round(mean_fold_train_tasks)),
            batch_size=batch_size,
        )
    else:
        if max_steps < 1:
            raise ValueError(f"max_steps must be >= 1, got {max_steps}")
        resolved_max_steps = int(max_steps)

    eval_checkpoints = list(range(eval_every_steps, resolved_max_steps + 1, eval_every_steps))
    if not eval_checkpoints or eval_checkpoints[-1] != resolved_max_steps:
        eval_checkpoints.append(resolved_max_steps)

    device = _model_device(model)
    caller_rng_state = _snapshot_rng_state(device)
    cv_rows: list[dict] = []

    optimizer = torch.optim.AdamW(
        model.trainable_parameters(),
        lr=learning_rate,
        weight_decay=weight_decay,
    )
    scheduler = build_lr_scheduler(
        optimizer,
        lr_schedule=lr_schedule,
        max_lr=learning_rate,
        total_steps=resolved_max_steps,
        pct_start=onecycle_pct_start,
        div_factor=onecycle_div_factor,
        final_div_factor=onecycle_final_div_factor,
    )
    empty_opt_state = snapshot_optimizer_state(optimizer)
    empty_sched_state = (
        _clone_state_obj_to_cpu(scheduler.state_dict()) if scheduler is not None else None
    )
    fold_weights: list[list[torch.Tensor]] = [
        [tensor.clone() for tensor in initial_weights] for _ in range(num_folds)
    ]
    fold_opt_states: list[dict] = [_clone_state_obj_to_cpu(empty_opt_state) for _ in range(num_folds)]
    fold_sched_states: list[dict] | None = (
        [_clone_state_obj_to_cpu(empty_sched_state) for _ in range(num_folds)]
        if empty_sched_state is not None
        else None
    )
    fold_streams: list[CarryOverBatchStream] = [
        CarryOverBatchStream(
            fold_train_items[k],
            batch_size=batch_size,
            shuffle_rng=np.random.default_rng(train_shuffle_seed + k),
            group_tasks_per_respondent=group_tasks_per_respondent,
        )
        for k in range(num_folds)
    ]
    fold_torch_rng_states: list[tuple[torch.Tensor, torch.Tensor | None]] = []

    progress_bar = (
        tqdm(total=num_folds * resolved_max_steps, desc=f"{num_folds}-fold CV", unit="fold-step")
        if show_progress
        else None
    )

    try:
        for k in range(num_folds):
            _seed_torch_rng(train_shuffle_seed + k, device)
            fold_torch_rng_states.append(_snapshot_rng_state(device))

        # Step 0: evaluate initial weights across all K folds
        t_step0 = time.perf_counter()
        restore_trainable_weights(model, initial_weights)
        step0_rows: list[dict] = []
        step0_nll_sum = 0.0
        step0_tasks = 0
        step0_fold_ho_mses: list[float] = []
        step0_fold_ho_cosines: list[float] = []
        for fold_index in range(num_folds):
            heldout_items = fold_heldout_items[fold_index]
            if track_heldout_mse:
                heldout_ce, heldout_probs = evaluate_binary_items_ce_and_probs(
                    model, heldout_items, batch_size=eval_batch_size
                )
                fold_ho_mse, fold_ho_cos = _compute_fold_heldout_partworth_metrics(
                    fold_index, heldout_probs, step_label="step 0"
                )
                step0_fold_ho_mses.append(fold_ho_mse)
                step0_fold_ho_cosines.append(fold_ho_cos)
            else:
                heldout_ce = evaluate_binary_items_ce(model, heldout_items, batch_size=eval_batch_size)
                fold_ho_mse = None
                fold_ho_cos = None
            step0_nll_sum += heldout_ce * float(len(heldout_items))
            step0_tasks += len(heldout_items)
            row_entry = {
                "fold": fold_index,
                "step": 0,
                "epoch": 0.0,
                "train_ce": float("nan"),
                "heldout_ce": heldout_ce,
                "heldout_tasks": len(heldout_items),
            }
            if scheduler is not None:
                row_entry["lr"] = float("nan")
            if fold_ho_mse is not None:
                row_entry["heldout_mse"] = fold_ho_mse
            if fold_ho_cos is not None:
                row_entry["heldout_cosine"] = fold_ho_cos
            step0_rows.append(row_entry)

        step0_full_mse: float | None = None
        if track_full_sample_mse:
            assert full_sample_predict_fn is not None
            if step0_full_probs is not None:
                step0_probs = _validate_full_probs(step0_full_probs, label="step0_full_probs")
            else:
                step0_probs = _validate_full_probs(
                    full_sample_predict_fn(model), label="full_sample_predict_fn(step=0)"
                )
            step0_full_mse = _compute_full_mse(step0_probs, label="step 0")
            for row in step0_rows:
                row["full_sample_mse"] = step0_full_mse
                row["pooled_full_sample_mse"] = step0_full_mse

        step0_sec = time.perf_counter() - t_step0
        for row in step0_rows:
            row["step_sec"] = step0_sec
        cv_rows.extend(step0_rows)

        best_step = 0
        step0_pooled_ce = step0_nll_sum / float(step0_tasks)
        best_selection_val = _step_selection_value(
            pooled_ce=step0_pooled_ce,
            fold_ho_mses=step0_fold_ho_mses,
            fold_ho_cosines=step0_fold_ho_cosines,
        )
        best_fold_weights: tuple[list[torch.Tensor], ...] = tuple(
            [tensor.clone() for tensor in initial_weights] for _ in range(num_folds)
        )
        step0_mean_ho_mse = (
            float(np.mean(step0_fold_ho_mses))
            if step0_fold_ho_mses and np.all(np.isfinite(step0_fold_ho_mses))
            else None
        )
        if progress_bar is not None:
            step0_postfix = {
                "step": f"0/{resolved_max_steps}",
                "pooled_ce": f"{step0_pooled_ce:.4f}",
                "best_s": best_step,
            }
            if step0_fold_ho_cosines and np.all(np.isfinite(step0_fold_ho_cosines)):
                step0_postfix["ho_cos"] = f"{float(np.mean(step0_fold_ho_cosines)):.4f}"
            if step0_mean_ho_mse is not None and selection_metric != "mean_fold_heldout_cosine":
                step0_postfix["ho_mse"] = f"{step0_mean_ho_mse:.4f}"
            if step0_full_mse is not None:
                step0_postfix["full_mse"] = f"{step0_full_mse:.4f}"
            progress_bar.set_postfix(**step0_postfix)
        if verbose:
            ho_cos_suffix = (
                f"   mean fold held-out cosine {float(np.mean(step0_fold_ho_cosines)):.4f}"
                if step0_fold_ho_cosines and np.all(np.isfinite(step0_fold_ho_cosines))
                else ""
            )
            ho_mse_suffix = (
                f"   mean fold held-out MSE {step0_mean_ho_mse:.4f}"
                if step0_mean_ho_mse is not None
                else ""
            )
            full_mse_suffix = (
                f"   pooled full MSE {step0_full_mse:.4f}"
                if step0_full_mse is not None
                else ""
            )
            print(
                f"step 0/{resolved_max_steps} (0.00 ep):  "
                f"pooled held-out CE {step0_pooled_ce:.4f}{ho_cos_suffix}{ho_mse_suffix}{full_mse_suffix}  ({step0_sec:.1f}s)"
            )
        if on_eval_end is not None:
            on_eval_end(pd.DataFrame(cv_rows))

        prev_step = 0
        for target_step in eval_checkpoints:
            delta_steps = target_step - prev_step
            t_interval = time.perf_counter()
            interval_rows: list[dict] = []
            interval_nll_sum = 0.0
            interval_tasks = 0
            interval_train_ces: list[float] = []
            interval_fold_ho_mses: list[float] = []
            interval_fold_ho_cosines: list[float] = []
            interval_fold_probs: list[np.ndarray] = []

            for fold_index in range(num_folds):
                restore_trainable_weights(model, fold_weights[fold_index])
                restore_optimizer_state(optimizer, fold_opt_states[fold_index])
                if scheduler is not None:
                    assert fold_sched_states is not None
                    scheduler.load_state_dict(_clone_state_obj_to_cpu(fold_sched_states[fold_index]))
                _restore_rng_state(fold_torch_rng_states[fold_index], device)

                fold_step_ces: list[float] = []
                fold_step_lrs: list[float] = []
                for _ in range(delta_steps):
                    batch_items = fold_streams[fold_index].next_batch()
                    fold_step_lrs.append(float(optimizer.param_groups[0]["lr"]))
                    step_ce = train_one_step(
                        model,
                        optimizer,
                        batch_items,
                        micro_batch_size=micro_batch_size,
                        grad_clip_norm=grad_clip_norm,
                    )
                    if scheduler is not None:
                        scheduler.step()
                    fold_step_ces.append(step_ce)
                    if progress_bar is not None:
                        progress_bar.update(1)

                heldout_items = fold_heldout_items[fold_index]
                if track_heldout_mse:
                    heldout_ce, heldout_probs = evaluate_binary_items_ce_and_probs(
                        model, heldout_items, batch_size=eval_batch_size
                    )
                    fold_ho_mse, fold_ho_cos = _compute_fold_heldout_partworth_metrics(
                        fold_index, heldout_probs, step_label=f"step {target_step}"
                    )
                    interval_fold_ho_mses.append(fold_ho_mse)
                    interval_fold_ho_cosines.append(fold_ho_cos)
                else:
                    heldout_ce = evaluate_binary_items_ce(model, heldout_items, batch_size=eval_batch_size)
                    fold_ho_mse = None
                    fold_ho_cos = None

                # Snapshot training state before optional full-sample diagnostic evaluation so
                # diagnostic inference never alters weights, optimizer state, or RNG trajectories
                fold_weights[fold_index] = snapshot_trainable_weights(model)
                fold_opt_states[fold_index] = snapshot_optimizer_state(optimizer)
                if scheduler is not None:
                    assert fold_sched_states is not None
                    fold_sched_states[fold_index] = _clone_state_obj_to_cpu(scheduler.state_dict())
                fold_torch_rng_states[fold_index] = _snapshot_rng_state(device)

                fold_full_mse: float | None = None
                if track_full_sample_mse:
                    assert full_sample_predict_fn is not None
                    fold_full_probs = _validate_full_probs(
                        full_sample_predict_fn(model),
                        label=f"full_sample_predict_fn(step={target_step}, fold={fold_index})",
                    )
                    fold_full_mse = _compute_full_mse(
                        fold_full_probs, label=f"step {target_step} fold {fold_index}"
                    )
                    interval_fold_probs.append(fold_full_probs)

                mean_fold_train_ce = float(np.mean(fold_step_ces))
                fold_epoch_equiv = float(target_step * batch_size) / float(len(fold_train_items[fold_index]))
                interval_nll_sum += heldout_ce * float(len(heldout_items))
                interval_tasks += len(heldout_items)
                interval_train_ces.append(mean_fold_train_ce)
                row_entry = {
                    "fold": fold_index,
                    "step": target_step,
                    "epoch": fold_epoch_equiv,
                    "train_ce": mean_fold_train_ce,
                    "heldout_ce": heldout_ce,
                    "heldout_tasks": len(heldout_items),
                }
                if scheduler is not None:
                    row_entry["lr"] = float(fold_step_lrs[-1])
                if fold_ho_mse is not None:
                    row_entry["heldout_mse"] = fold_ho_mse
                if fold_ho_cos is not None:
                    row_entry["heldout_cosine"] = fold_ho_cos
                if fold_full_mse is not None:
                    row_entry["full_sample_mse"] = fold_full_mse
                interval_rows.append(row_entry)
                if progress_bar is not None:
                    fold_postfix = {
                        "step": f"{target_step}/{resolved_max_steps}",
                        "fold": f"{fold_index + 1}/{num_folds}",
                        "train": f"{mean_fold_train_ce:.4f}",
                        "val_ce": f"{heldout_ce:.4f}",
                        "best_s": best_step,
                        "best": f"{best_selection_val:.4f}",
                    }
                    if fold_ho_cos is not None and np.isfinite(fold_ho_cos):
                        fold_postfix["val_cos"] = f"{fold_ho_cos:.4f}"
                    elif fold_ho_mse is not None and np.isfinite(fold_ho_mse):
                        fold_postfix["val_mse"] = f"{fold_ho_mse:.4f}"
                    if fold_full_mse is not None:
                        fold_postfix["full_mse"] = f"{fold_full_mse:.4f}"
                    progress_bar.set_postfix(**fold_postfix)

            pooled_full_mse_step: float | None = None
            if track_full_sample_mse:
                pooled_probs_step = np.mean(np.stack(interval_fold_probs, axis=0), axis=0)
                pooled_full_mse_step = _compute_full_mse(
                    pooled_probs_step, label=f"step {target_step} pooled"
                )
                for row in interval_rows:
                    row["pooled_full_sample_mse"] = pooled_full_mse_step

            interval_sec = time.perf_counter() - t_interval
            for row in interval_rows:
                row["step_sec"] = interval_sec
            cv_rows.extend(interval_rows)

            pooled_ce_step = interval_nll_sum / float(interval_tasks)
            mean_train_ce_step = float(np.mean(interval_train_ces))
            step_selection_val = _step_selection_value(
                pooled_ce=pooled_ce_step,
                fold_ho_mses=interval_fold_ho_mses,
                fold_ho_cosines=interval_fold_ho_cosines,
            )
            is_better = (
                step_selection_val > best_selection_val
                if higher_is_better
                else step_selection_val < best_selection_val
            )
            if is_better:
                best_selection_val = step_selection_val
                best_step = target_step
                best_fold_weights = tuple(
                    [tensor.clone() for tensor in fold_weights[k]] for k in range(num_folds)
                )

            mean_ho_mse_step = (
                float(np.mean(interval_fold_ho_mses))
                if interval_fold_ho_mses and np.all(np.isfinite(interval_fold_ho_mses))
                else None
            )
            if progress_bar is not None:
                step_postfix = {
                    "step": f"{target_step}/{resolved_max_steps}",
                    "ep": f"{target_step * batch_size / mean_fold_train_tasks:.2f}",
                    "train": f"{mean_train_ce_step:.4f}",
                    "pooled_ce": f"{pooled_ce_step:.4f}",
                    "best_s": best_step,
                    "best": f"{best_selection_val:.4f}",
                }
                if interval_fold_ho_cosines and np.all(np.isfinite(interval_fold_ho_cosines)):
                    step_postfix["ho_cos"] = f"{float(np.mean(interval_fold_ho_cosines)):.4f}"
                if mean_ho_mse_step is not None and selection_metric != "mean_fold_heldout_cosine":
                    step_postfix["ho_mse"] = f"{mean_ho_mse_step:.4f}"
                if pooled_full_mse_step is not None:
                    step_postfix["full_mse"] = f"{pooled_full_mse_step:.4f}"
                progress_bar.set_postfix(**step_postfix)
            if verbose:
                ep_str = f"{target_step * batch_size / mean_fold_train_tasks:.2f}"
                ho_cos_suffix = (
                    f"   mean fold held-out cosine {float(np.mean(interval_fold_ho_cosines)):.4f}"
                    if interval_fold_ho_cosines and np.all(np.isfinite(interval_fold_ho_cosines))
                    else ""
                )
                ho_mse_suffix = (
                    f"   mean fold held-out MSE {mean_ho_mse_step:.4f}"
                    if mean_ho_mse_step is not None
                    else ""
                )
                full_mse_suffix = (
                    f"   pooled full MSE {pooled_full_mse_step:.4f}"
                    if pooled_full_mse_step is not None
                    else ""
                )
                print(
                    f"step {target_step}/{resolved_max_steps} ({ep_str} ep):  "
                    f"mean train CE {mean_train_ce_step:.4f}   "
                    f"pooled held-out CE {pooled_ce_step:.4f}{ho_cos_suffix}{ho_mse_suffix}{full_mse_suffix}   "
                    f"best step {best_step}  ({interval_sec:.1f}s)"
                )
            if on_eval_end is not None:
                on_eval_end(pd.DataFrame(cv_rows))
            prev_step = target_step
    finally:
        if progress_bar is not None:
            progress_bar.close()
        _restore_rng_state(caller_rng_state, device)

    cv_df = pd.DataFrame(cv_rows)
    pooled_heldout_ce, mean_train_ce, summarized_best_step, summarized_best_epoch, summarized_best_ce = (
        summarize_cv_history(cv_df, selection_metric=selection_metric)
    )
    summarized_selection_series = get_cv_selection_series(cv_df, selection_metric)
    summarized_best_sel = float(summarized_selection_series.loc[summarized_best_step])
    if summarized_best_step != best_step or not np.isclose(summarized_best_sel, best_selection_val, atol=1e-12):
        raise AssertionError(
            f"Best-step tracking mismatch for {selection_metric!r}: "
            f"tracked ({best_step}, {best_selection_val:.8f}) "
            f"!= summarized ({summarized_best_step}, {summarized_best_sel:.8f})"
        )

    return StepKFoldResult(
        cv_df=cv_df,
        pooled_heldout_ce=pooled_heldout_ce,
        mean_train_ce=mean_train_ce,
        best_step=summarized_best_step,
        best_epoch=summarized_best_epoch,
        best_pooled_heldout_ce=summarized_best_ce,
        max_steps=resolved_max_steps,
        eval_every_steps=eval_every_steps,
        mean_fold_train_tasks=mean_fold_train_tasks,
        best_fold_weights=best_fold_weights,
        selection_metric=selection_metric,
        best_selection_value=summarized_best_sel,
    )


def train_full_sample_steps(
    model,
    initial_weights: list[torch.Tensor],
    recruited_items: list[dict],
    *,
    num_steps: int,
    learning_rate: float,
    weight_decay: float,
    batch_size: int,
    micro_batch_size: int,
    grad_clip_norm: float,
    train_shuffle_seed: int,
    group_tasks_per_respondent: int = 1,
    lr_schedule: LRSchedule = "constant",
    scheduler_total_steps: int | None = None,
    onecycle_pct_start: float = 0.1,
    onecycle_div_factor: float = 25.0,
    onecycle_final_div_factor: float = 1e4,
    show_progress: bool = True,
    verbose: bool = False,
) -> tuple[list[torch.Tensor], pd.DataFrame]:
    """Train one final model from `initial_weights` on 100% of `recruited_items` for `num_steps` steps.

    Uses `CarryOverBatchStream` so every optimizer step sees an exact `batch_size` batch with zero
    small remainder steps and zero dropped tasks. When `lr_schedule="onecycle"`, pass
    `scheduler_total_steps=max_steps` to replay the exact CV schedule prefix up to `num_steps`, or
    omit it to run a complete cycle over `num_steps`.

    Returns:
        `(final_weight_snapshot, refit_history_df)` with columns `["step", "epoch", "train_ce"]`
        (plus `"lr"` when `lr_schedule != "constant"`).
    """
    if num_steps < 0:
        raise ValueError(f"num_steps must be >= 0, got {num_steps}")
    if not recruited_items:
        raise ValueError("recruited_items must be non-empty")
    if lr_schedule not in VALID_LR_SCHEDULES:
        raise ValueError(
            f"Unsupported lr_schedule={lr_schedule!r}; expected one of {VALID_LR_SCHEDULES}"
        )

    restore_trainable_weights(model, initial_weights)
    if num_steps == 0:
        cols = ["step", "epoch", "train_ce"] + (["lr"] if lr_schedule != "constant" else [])
        return [tensor.clone() for tensor in initial_weights], pd.DataFrame(columns=cols)

    resolved_sched_steps = num_steps if scheduler_total_steps is None else int(scheduler_total_steps)
    if resolved_sched_steps < num_steps:
        raise ValueError(
            f"scheduler_total_steps ({resolved_sched_steps}) must be >= num_steps ({num_steps})"
        )

    device = _model_device(model)
    caller_rng_state = _snapshot_rng_state(device)
    history_rows: list[dict] = []
    progress_bar = (
        tqdm(total=num_steps, desc="Retrain on full S_n", unit="step")
        if show_progress
        else None
    )
    try:
        _seed_torch_rng(train_shuffle_seed, device)
        optimizer = torch.optim.AdamW(
            model.trainable_parameters(),
            lr=learning_rate,
            weight_decay=weight_decay,
        )
        scheduler = build_lr_scheduler(
            optimizer,
            lr_schedule=lr_schedule,
            max_lr=learning_rate,
            total_steps=resolved_sched_steps,
            pct_start=onecycle_pct_start,
            div_factor=onecycle_div_factor,
            final_div_factor=onecycle_final_div_factor,
        )
        stream = CarryOverBatchStream(
            recruited_items,
            batch_size=batch_size,
            shuffle_rng=np.random.default_rng(train_shuffle_seed),
            group_tasks_per_respondent=group_tasks_per_respondent,
        )
        num_tasks = float(len(recruited_items))
        for step in range(1, num_steps + 1):
            batch_items = stream.next_batch()
            step_lr = float(optimizer.param_groups[0]["lr"])
            train_ce = train_one_step(
                model,
                optimizer,
                batch_items,
                micro_batch_size=micro_batch_size,
                grad_clip_norm=grad_clip_norm,
            )
            if scheduler is not None:
                scheduler.step()
            epoch_equiv = float(step * batch_size) / num_tasks
            row = {"step": step, "epoch": epoch_equiv, "train_ce": train_ce}
            if scheduler is not None:
                row["lr"] = step_lr
            history_rows.append(row)
            if progress_bar is not None:
                progress_bar.update(1)
                postfix = {"step": f"{step}/{num_steps}", "ep": f"{epoch_equiv:.2f}", "train_ce": f"{train_ce:.4f}"}
                if scheduler is not None:
                    postfix["lr"] = f"{step_lr:.2e}"
                progress_bar.set_postfix(**postfix)
            if verbose:
                lr_suffix = f"   lr {step_lr:.2e}" if scheduler is not None else ""
                print(
                    f"retrained model  step {step}/{num_steps} ({epoch_equiv:.2f} ep):  "
                    f"train CE {train_ce:.4f}{lr_suffix}"
                )
    finally:
        if progress_bar is not None:
            progress_bar.close()
        _restore_rng_state(caller_rng_state, device)

    return snapshot_trainable_weights(model), pd.DataFrame(history_rows)
