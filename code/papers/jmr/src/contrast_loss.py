"""Reusable soft-target CE + within-question contrast loss and same-question batching for jmr trainers.

Designed as a drop-in plugin for `src.marginal_trainer.run_marginal_training` (via `step_fn`, `batch_builder`,
and `steps_per_epoch_fn`) and standalone exploration notebooks without modifying the IID trainer modules.

Loss formulation for a same-question mini-batch of M respondents answering question q with K options:
  - Soft-target cross-entropy over all M items:
      L_ce = -(1 / M) * sum_{i=1}^M sum_{k=1}^K T_{ik} log P_{ik}
  - Centered within-question L2 contrast over the active subset A (size M_A >= 2):
      L_contrast = (1 / (M_A - 1)) * sum_{i in A} ||(P_i - P_bar_A) - (T_i - T_bar_A)||_2^2
    where `contrast_scope` selects A:
      - "all": all M items in the batch
      - "soft_only": only multi-respondent empirical marginal items (`item["marginal_n"] > 1`),
        preventing k="full" one-hot items (`marginal_n == 1`) from injecting individual noise into contrasts
        while still supervising all M items with L_ce.

Two-pass micro-chunked backpropagation computes g_i = d L_contrast / d P_i in a `no_grad` Pass 1 and
backpropagates the linear surrogate sum_i <P_i, w_contrast * g_i> in a micro-chunked Pass 2, reproducing
exact full-batch parameter gradients in bounded GPU memory.
"""

from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
import math
import random
import time
from typing import Literal

import torch
import torch.nn.functional as F

from data.base import make_view
from src.config import TrainConfig
from src.display import HtmlProgress, NullProgress
from src.validation import sync_device

ContrastScope = Literal["all", "soft_only"]
VALID_CONTRAST_SCOPES: tuple[str, ...] = ("all", "soft_only")
TARGET_TOLERANCE = 1e-6


@dataclass(frozen=True)
class ContrastLossConfig:
    """Validated loss-weighting and contrast-scope configuration for `contrast_loss_step`."""

    w_ce: float = 1.0
    w_contrast: float = 0.0
    contrast_scope: ContrastScope = "soft_only"

    def __post_init__(self) -> None:
        if not math.isfinite(self.w_ce) or self.w_ce < 0.0:
            raise ValueError(f"w_ce must be finite and >= 0, got {self.w_ce!r}")
        if not math.isfinite(self.w_contrast) or self.w_contrast < 0.0:
            raise ValueError(f"w_contrast must be finite and >= 0, got {self.w_contrast!r}")
        if self.w_ce == 0.0 and self.w_contrast == 0.0:
            raise ValueError("At least one of w_ce or w_contrast must be > 0")
        if self.contrast_scope not in VALID_CONTRAST_SCOPES:
            raise ValueError(
                f"contrast_scope must be one of {VALID_CONTRAST_SCOPES}, got {self.contrast_scope!r}"
            )

    def as_dict(self) -> dict[str, float | str]:
        """Serialize loss configuration to JSON-ready form for `run_metadata` resume identity."""
        return {
            "w_ce": float(self.w_ce),
            "w_contrast": float(self.w_contrast),
            "contrast_scope": str(self.contrast_scope),
        }


# ---------------------------------------------------------------- same-question batching


def _balanced_chunk_sizes(num_items: int, target_batch_size: int) -> list[int]:
    """Split `num_items` into balanced chunk sizes near `target_batch_size` with every chunk >= 2."""
    if not isinstance(target_batch_size, int) or isinstance(target_batch_size, bool) or target_batch_size < 2:
        raise ValueError(f"target_batch_size must be an int >= 2 for within-question contrast, got {target_batch_size!r}")
    if num_items < 2:
        raise ValueError(f"Need at least 2 items per question for within-question contrast, got {num_items}")

    num_chunks = max(1, round(num_items / target_batch_size))
    base_size, remainder = divmod(num_items, num_chunks)
    sizes = [base_size + (1 if idx < remainder else 0) for idx in range(num_chunks)]
    if min(sizes) < 2:
        raise ValueError(
            f"Balanced chunking for num_items={num_items}, target_batch_size={target_batch_size} "
            f"produced chunk smaller than 2: {sizes}"
        )
    return sizes


def _group_dataset_items_by_qid(dataset_name: str, dataset_items: Sequence[dict]) -> dict[str, list[dict]]:
    """Group single-question items by `qid` while validating uniform option counts per question."""
    items_by_qid: dict[str, list[dict]] = {}
    for item in dataset_items:
        qids = item["qids"]
        num_options = item["num_options"]
        if len(qids) != 1 or len(num_options) != 1:
            raise ValueError(f"{dataset_name}: expected single-question item, got qids={qids!r}")
        items_by_qid.setdefault(str(qids[0]), []).append(item)

    for qid, q_items in items_by_qid.items():
        if len(q_items) < 2:
            raise ValueError(f"{dataset_name}/{qid}: has {len(q_items)} items, need >= 2 for contrast")
        option_counts = {int(item["num_options"][0]) for item in q_items}
        if len(option_counts) != 1:
            raise ValueError(f"{dataset_name}/{qid}: inconsistent option counts {sorted(option_counts)}")
    return items_by_qid


def question_grouped_steps_per_epoch(
    items_by_dataset: Mapping[str, list[dict]],
    config: TrainConfig,
) -> int:
    """Count exact deterministic same-question optimizer steps in one epoch across `config.train_datasets`."""
    total_steps = 0
    for dataset_name in config.train_datasets:
        target_batch_size = config.sample_size_by_dataset[dataset_name]
        items_by_qid = _group_dataset_items_by_qid(dataset_name, items_by_dataset[dataset_name])
        for q_items in items_by_qid.values():
            total_steps += len(_balanced_chunk_sizes(len(q_items), target_batch_size))
    return total_steps


def build_question_grouped_epoch_samples(
    rng: random.Random,
    items_by_dataset: Mapping[str, list[dict]],
    config: TrainConfig,
) -> list[tuple[str, list[dict]]]:
    """Partition each training dataset into balanced same-question batches preserving original item objects.

    Every returned batch holds exact item-dict references from `items_by_dataset[dataset_name]` (not copies),
    satisfying `src.runs.epoch_plan_positions`'s `id(item)` lookup for atomic mid-epoch resume.
    """
    epoch_samples: list[tuple[str, list[dict]]] = []

    for dataset_name in config.train_datasets:
        dataset_items = items_by_dataset[dataset_name]
        target_batch_size = config.sample_size_by_dataset[dataset_name]
        items_by_qid = _group_dataset_items_by_qid(dataset_name, dataset_items)

        dataset_rows_covered = 0
        for qid in sorted(items_by_qid):
            q_items = list(items_by_qid[qid])
            rng.shuffle(q_items)
            start = 0
            for chunk_size in _balanced_chunk_sizes(len(q_items), target_batch_size):
                batch = q_items[start : start + chunk_size]
                epoch_samples.append((dataset_name, batch))
                dataset_rows_covered += len(batch)
                start += chunk_size

        if dataset_rows_covered != len(dataset_items):
            raise AssertionError(
                f"{dataset_name}: same-question batches covered {dataset_rows_covered} items, "
                f"expected {len(dataset_items)}"
            )

    rng.shuffle(epoch_samples)
    return epoch_samples


# ---------------------------------------------------------------- soft-target CE + scoped contrast loss


def validate_simplex_targets(targets: torch.Tensor, *, atol: float = TARGET_TOLERANCE) -> None:
    """Assert `targets` is a finite 2D probability-simplex tensor `(M, K)` with non-negative rows summing to 1."""
    if targets.ndim != 2 or int(targets.shape[0]) < 1 or int(targets.shape[1]) < 2:
        raise ValueError(f"Expected 2D targets (M>=1, K>=2), got shape {tuple(targets.shape)}")
    if not bool(torch.isfinite(targets).all()):
        raise ValueError("Non-finite target probabilities encountered")
    min_val = float(targets.min().item())
    if min_val < -atol:
        raise ValueError(f"Target probabilities contain negative entry: min={min_val:.3e}")
    row_sum_err = float((targets.sum(dim=-1) - 1.0).abs().max().item())
    if row_sum_err > atol:
        raise ValueError(f"Target probability rows do not sum to 1.0 (max |sum - 1| = {row_sum_err:.3e})")


def select_contrast_mask(
    sample_items: Sequence[dict],
    contrast_scope: ContrastScope,
    *,
    device: torch.device | str,
) -> torch.Tensor:
    """Return a boolean mask of shape `(M,)` marking which items enter the within-question contrast loss."""
    if contrast_scope == "all":
        return torch.ones(len(sample_items), dtype=torch.bool, device=device)
    if contrast_scope == "soft_only":
        flags = []
        for idx, item in enumerate(sample_items):
            marginal_n = item["marginal_n"]
            if not isinstance(marginal_n, int) or isinstance(marginal_n, bool) or marginal_n < 1:
                raise ValueError(f"sample_items[{idx}]['marginal_n'] must be int >= 1, got {marginal_n!r}")
            flags.append(marginal_n > 1)
        return torch.tensor(flags, dtype=torch.bool, device=device)
    raise ValueError(f"Unknown contrast_scope {contrast_scope!r}; expected one of {VALID_CONTRAST_SCOPES}")


def compute_batch_losses(
    logits: torch.Tensor,
    targets: torch.Tensor,
    *,
    contrast_mask: torch.Tensor | None = None,
    require_contrast: bool = True,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Compute `(ce_nats, kl_bits, contrast_loss, d_contrast_d_probs)` for a same-question batch `(M, K)` in float64.

    CE and KL are averaged across all M items. Contrast and its probability-space gradient `d_contrast_d_probs`
    (shape `(M, K)`, zero on inactive rows) are computed over the active rows selected by `contrast_mask`.
    When `require_contrast=False` and fewer than 2 rows are active, `contrast_loss` is NaN and gradient is zero.
    """
    if logits.ndim != 2 or targets.ndim != 2 or logits.shape != targets.shape:
        raise ValueError(f"Expected matching 2D (M, K) tensors, got logits={logits.shape}, targets={targets.shape}")
    batch_size = int(logits.shape[0])
    if batch_size < 2:
        raise ValueError(f"Same-question batch needs >= 2 items, got {batch_size}")
    if not bool(torch.isfinite(logits).all()):
        raise ValueError("Non-finite logits encountered")
    validate_simplex_targets(targets)

    # 1. Soft-target CE (nats) and forward KL(target || model) in bits across all M items
    log_probs = F.log_softmax(logits, dim=-1)
    probs = log_probs.exp()
    ce_nats = -(targets * log_probs).sum(dim=-1).mean()

    safe_log_targets = targets.clamp_min(1e-30).log()
    kl_terms = torch.where(targets > 0.0, targets * (safe_log_targets - log_probs), torch.zeros_like(targets))
    kl_bits = kl_terms.sum(dim=-1).mean() / math.log(2.0)

    # 2. Centered within-question contrast over active subset
    if contrast_mask is None:
        active_mask = torch.ones(batch_size, dtype=torch.bool, device=logits.device)
    else:
        if contrast_mask.ndim != 1 or int(contrast_mask.shape[0]) != batch_size or contrast_mask.dtype != torch.bool:
            raise ValueError(
                f"contrast_mask must be 1D bool tensor of length {batch_size}, "
                f"got shape={tuple(contrast_mask.shape)}, dtype={contrast_mask.dtype}"
            )
        active_mask = contrast_mask.to(device=logits.device)

    active_indices = active_mask.nonzero(as_tuple=True)[0]
    num_active = int(active_indices.numel())
    d_contrast_d_probs = torch.zeros_like(probs, dtype=torch.float64)

    if num_active < 2:
        if require_contrast:
            raise ValueError(
                f"Within-question contrast requires >= 2 active items, got {num_active} out of {batch_size}"
            )
        contrast_loss = torch.tensor(float("nan"), device=logits.device, dtype=torch.float64)
        return ce_nats, kl_bits, contrast_loss, d_contrast_d_probs

    active_probs = probs.index_select(0, active_indices)
    active_targets = targets.index_select(0, active_indices)
    pred_centered = active_probs - active_probs.mean(dim=0, keepdim=True)
    true_centered = active_targets - active_targets.mean(dim=0, keepdim=True)
    residual = pred_centered - true_centered

    contrast_loss = (residual ** 2).sum() / (num_active - 1)
    d_contrast_d_probs.index_copy_(0, active_indices, (2.0 / (num_active - 1)) * residual)
    return ce_nats, kl_bits, contrast_loss, d_contrast_d_probs


# ---------------------------------------------------------------- micro-chunked step & trainer hook


def encode_batch_views_soft(model, sample_items: Sequence[dict], rng: random.Random) -> list:
    """Render and tokenize each item once with `rng`-shuffled persona order and validate soft targets."""
    encoded_batch = []
    for item in sample_items:
        encoded_item, prepared_targets = model.prepare(make_view(item["record"], rng=rng))
        prepared_flat = torch.cat([question["target"].to(dtype=torch.float64) for question in prepared_targets])
        expected_flat = item["y_flat"].to(dtype=torch.float64)
        if prepared_flat.shape != expected_flat.shape or not torch.allclose(
            prepared_flat, expected_flat, rtol=0.0, atol=TARGET_TOLERANCE
        ):
            max_err = float((prepared_flat - expected_flat).abs().max().item()) if prepared_flat.shape == expected_flat.shape else float("inf")
            raise AssertionError(
                f"{item['dataset']}/{item['caseid']}/{item['qids']}: "
                f"Kev prepared targets != item y_flat (max abs diff = {max_err:.3e})"
            )
        encoded_batch.append(encoded_item)
    return encoded_batch


def forward_encoded_chunk_logits(
    model,
    encoded_chunk: Sequence,
    expected_options: int,
    device: str,
) -> torch.Tensor:
    """Run `model.forward` on pre-encoded single-question items and return `(len(chunk), K)` float64 logits."""
    if device == "cuda":
        with torch.autocast("cuda", dtype=torch.bfloat16):
            logits_per_item = model.forward(list(encoded_chunk), shared_prefix=False)
    elif device == "cpu":
        logits_per_item = model.forward(list(encoded_chunk), shared_prefix=False)
    else:
        raise ValueError(f"Unsupported device {device!r}; expected 'cuda' or 'cpu'")

    if len(logits_per_item) != len(encoded_chunk):
        raise ValueError(f"model.forward returned {len(logits_per_item)} items, expected {len(encoded_chunk)}")

    rows: list[torch.Tensor] = []
    for item_logits in logits_per_item:
        if len(item_logits) != 1 or int(item_logits[0].shape[0]) != expected_options:
            raise ValueError(
                f"Expected 1 question with {expected_options} options, got {[int(t.shape[0]) for t in item_logits]}"
            )
        rows.append(item_logits[0].to(dtype=torch.float64))
    return torch.stack(rows, dim=0)


def _validate_same_question_batch(sample_items: Sequence[dict]) -> int:
    """Validate that `sample_items` contains >= 2 single-question items sharing one `qid` and option count."""
    batch_size = len(sample_items)
    if batch_size < 2:
        raise ValueError(f"Same-question batch must have >= 2 items, got {batch_size}")

    first_qids = sample_items[0]["qids"]
    first_num_options = sample_items[0]["num_options"]
    if len(first_qids) != 1 or len(first_num_options) != 1:
        raise ValueError(f"Expected single-question items, got qids={first_qids!r}")
    shared_qid = str(first_qids[0])
    num_options = int(first_num_options[0])

    for idx, item in enumerate(sample_items[1:], start=1):
        if len(item["qids"]) != 1 or str(item["qids"][0]) != shared_qid:
            raise ValueError(
                f"Same-question batch violated at index {idx}: got qids={item['qids']!r}, expected [{shared_qid!r}]"
            )
        if len(item["num_options"]) != 1 or int(item["num_options"][0]) != num_options:
            raise ValueError(
                f"Inconsistent option count at index {idx}: got {item['num_options']!r}, expected [{num_options}]"
            )
    return num_options


def contrast_loss_step(
    model,
    sample_items: list[dict],
    micro_chunk: int,
    device: str,
    rng: random.Random,
    *,
    loss_config: ContrastLossConfig,
    chunk_bar: HtmlProgress | NullProgress | None = None,
) -> tuple[float, dict[str, float]]:
    """Exact micro-chunked forward + backward for `w_ce * CE + w_contrast * Contrast` on a same-question batch.

    Returns `(ce_loss_nats, step_info)` matching `src.marginal_trainer.run_marginal_training`'s `step_fn` contract,
    populating `step_info` with `fwd_ms`, `bwd_ms`, `total_ms`, `train_kl`, `contrast_loss`, `total_loss`, and
    `n_contrast_items`.
    """
    if not isinstance(micro_chunk, int) or isinstance(micro_chunk, bool) or micro_chunk < 1:
        raise ValueError(f"micro_chunk must be a positive int, got {micro_chunk!r}")

    num_options = _validate_same_question_batch(sample_items)
    batch_size = len(sample_items)
    chunk_slices = [(start, min(start + micro_chunk, batch_size)) for start in range(0, batch_size, micro_chunk)]
    active_bar = chunk_bar if chunk_bar is not None else NullProgress()

    sync_device(device)
    step_start = time.perf_counter()

    # 1. Encode each view once so Pass 1 and Pass 2 see identical persona attribute permutations
    encoded_items = encode_batch_views_soft(model, sample_items, rng)
    targets_all = torch.stack(
        [item["y_flat"].to(dtype=torch.float64) for item in sample_items],
        dim=0,
    ).to(device=device, dtype=torch.float64)
    validate_simplex_targets(targets_all)

    contrast_mask = select_contrast_mask(sample_items, loss_config.contrast_scope, device=targets_all.device)
    n_contrast_items = int(contrast_mask.sum().item())

    fwd_sec = 0.0
    bwd_sec = 0.0
    w_ce = float(loss_config.w_ce)
    w_contrast = float(loss_config.w_contrast)

    if w_contrast == 0.0:
        # Fast exact 1-pass micro-chunked soft-target CE; compute KL and scoped contrast detached for logging
        active_bar.reset(total=len(chunk_slices))
        detached_logits_parts: list[torch.Tensor] = []
        for start, end in chunk_slices:
            sync_device(device)
            t0 = time.perf_counter()
            chunk_logits = forward_encoded_chunk_logits(model, encoded_items[start:end], num_options, device)
            chunk_log_probs = F.log_softmax(chunk_logits, dim=-1)
            chunk_obj = w_ce * (-(targets_all[start:end] * chunk_log_probs).sum() / batch_size)
            sync_device(device)
            t1 = time.perf_counter()
            chunk_obj.backward()
            sync_device(device)
            t2 = time.perf_counter()

            fwd_sec += t1 - t0
            bwd_sec += t2 - t1
            detached_logits_parts.append(chunk_logits.detach())
            del chunk_logits, chunk_log_probs, chunk_obj
            active_bar.update(1)

        with torch.no_grad():
            full_logits = torch.cat(detached_logits_parts, dim=0)
            ce_t, kl_t, contrast_t, _ = compute_batch_losses(
                full_logits,
                targets_all,
                contrast_mask=contrast_mask,
                require_contrast=False,
            )
            ce_loss = float(ce_t.item())
            train_kl = float(kl_t.item())
            contrast_loss = float(contrast_t.item())
    else:
        # Synchronize PyTorch RNG across Pass 1 and Pass 2 so any active dropout matches identically
        cpu_rng_state = torch.get_rng_state()
        cuda_rng_state = torch.cuda.get_rng_state() if device == "cuda" else None
        active_bar.reset(total=2 * len(chunk_slices))

        # Pass 1 (no_grad): gather full-batch logits to compute exact probability-space contrast gradient
        pass1_logits_parts: list[torch.Tensor] = []
        with torch.no_grad():
            for start, end in chunk_slices:
                sync_device(device)
                t0 = time.perf_counter()
                chunk_logits = forward_encoded_chunk_logits(model, encoded_items[start:end], num_options, device)
                sync_device(device)
                fwd_sec += time.perf_counter() - t0
                pass1_logits_parts.append(chunk_logits)
                active_bar.update(1)

            full_logits = torch.cat(pass1_logits_parts, dim=0)
            ce_t, kl_t, contrast_t, d_contrast_d_probs = compute_batch_losses(
                full_logits,
                targets_all,
                contrast_mask=contrast_mask,
                require_contrast=True,
            )
            ce_loss = float(ce_t.item())
            train_kl = float(kl_t.item())
            contrast_loss = float(contrast_t.item())
            g_probs = w_contrast * d_contrast_d_probs
            del pass1_logits_parts, full_logits, d_contrast_d_probs

        # Restore RNG state so Pass 2 matches Pass 1 identically
        torch.set_rng_state(cpu_rng_state)
        if cuda_rng_state is not None:
            torch.cuda.set_rng_state(cuda_rng_state)

        # Pass 2 (with grad): exact micro-chunked backward via linear surrogate <p_i, w_contrast * g_i>
        for start, end in chunk_slices:
            sync_device(device)
            t0 = time.perf_counter()
            chunk_logits = forward_encoded_chunk_logits(model, encoded_items[start:end], num_options, device)
            chunk_log_probs = F.log_softmax(chunk_logits, dim=-1)
            chunk_probs = chunk_log_probs.exp()
            chunk_obj = (chunk_probs * g_probs[start:end]).sum()
            if w_ce != 0.0:
                chunk_obj = chunk_obj + w_ce * (-(targets_all[start:end] * chunk_log_probs).sum() / batch_size)
            sync_device(device)
            t1 = time.perf_counter()
            chunk_obj.backward()
            sync_device(device)
            t2 = time.perf_counter()

            fwd_sec += t1 - t0
            bwd_sec += t2 - t1
            del chunk_logits, chunk_log_probs, chunk_probs, chunk_obj
            active_bar.update(1)

    total_loss = w_ce * ce_loss + (0.0 if w_contrast == 0.0 else w_contrast * contrast_loss)
    if not (math.isfinite(ce_loss) and math.isfinite(train_kl) and math.isfinite(total_loss)):
        raise ValueError(f"Non-finite loss: ce={ce_loss}, kl={train_kl}, total={total_loss}")
    if w_contrast > 0.0 and not math.isfinite(contrast_loss):
        raise ValueError(f"Non-finite contrast_loss={contrast_loss} with w_contrast={w_contrast}")

    sync_device(device)
    total_ms = (time.perf_counter() - step_start) * 1000.0
    step_info = {
        "fwd_ms": fwd_sec * 1000.0,
        "bwd_ms": bwd_sec * 1000.0,
        "total_ms": total_ms,
        "train_kl": train_kl,
        "contrast_loss": contrast_loss,
        "total_loss": total_loss,
        "n_contrast_items": float(n_contrast_items),
    }
    return ce_loss, step_info


def make_contrast_step_fn(
    loss_config: ContrastLossConfig,
) -> Callable[
    [object, list[dict], int, str, random.Random, HtmlProgress | NullProgress | None],
    tuple[float, dict[str, float]],
]:
    """Bind `loss_config` into a drop-in `step_fn` matching `src.marginal_trainer.run_marginal_training`."""
    if not isinstance(loss_config, ContrastLossConfig):
        raise TypeError(f"Expected ContrastLossConfig, got {type(loss_config).__name__}")

    def _step_fn(
        model,
        sample_items: list[dict],
        micro_chunk: int,
        device: str,
        rng: random.Random,
        chunk_bar: HtmlProgress | NullProgress | None = None,
    ) -> tuple[float, dict[str, float]]:
        return contrast_loss_step(
            model,
            sample_items,
            micro_chunk,
            device,
            rng,
            loss_config=loss_config,
            chunk_bar=chunk_bar,
        )

    return _step_fn


# ---------------------------------------------------------------- CPU exactness self-check


def verify_contrast_two_pass_exact(
    *,
    w_ce: float = 1.0,
    w_contrast: float = 3.0,
    seed: int = 42,
) -> dict[str, float]:
    """Verify two-pass micro-chunked gradients match full-batch autograd on CPU for both contrast scopes."""
    gen = torch.Generator().manual_seed(seed)
    batch_size, num_options, chunk_size = 24, 5, 7
    raw_logits = torch.randn(batch_size, num_options, generator=gen, dtype=torch.float64)

    # Mix soft empirical marginal targets (marginal_n > 1) and one-hot k="full" targets (marginal_n == 1)
    soft_probs = F.softmax(torch.randn(batch_size, num_options, generator=gen, dtype=torch.float64), dim=-1)
    one_hots = F.one_hot(
        torch.randint(0, num_options, (batch_size,), generator=gen),
        num_classes=num_options,
    ).to(dtype=torch.float64)
    is_soft = torch.tensor([i % 3 != 0 for i in range(batch_size)], dtype=torch.bool)
    targets = torch.where(is_soft.unsqueeze(-1), soft_probs, one_hots)
    sample_items = [{"marginal_n": 25 if bool(flag) else 1} for flag in is_soft]

    max_diffs: dict[str, float] = {}
    for scope in VALID_CONTRAST_SCOPES:
        mask = select_contrast_mask(sample_items, scope, device=raw_logits.device)

        # Single full-batch autograd reference
        logits_ref = raw_logits.clone().requires_grad_(True)
        ce_ref, kl_ref, contrast_ref, _ = compute_batch_losses(logits_ref, targets, contrast_mask=mask)
        (w_ce * ce_ref + w_contrast * contrast_ref).backward()

        # Two-pass micro-chunked surrogate
        with torch.no_grad():
            ce_p1, kl_p1, contrast_p1, d_contrast = compute_batch_losses(raw_logits, targets, contrast_mask=mask)
            g_probs = w_contrast * d_contrast

        logits_chunked = raw_logits.clone().requires_grad_(True)
        for start in range(0, batch_size, chunk_size):
            end = min(start + chunk_size, batch_size)
            chunk_logits = logits_chunked[start:end]
            chunk_log_probs = F.log_softmax(chunk_logits, dim=-1)
            chunk_probs = chunk_log_probs.exp()
            chunk_ce = -(targets[start:end] * chunk_log_probs).sum() / batch_size
            chunk_surrogate = (chunk_probs * g_probs[start:end]).sum()
            (w_ce * chunk_ce + chunk_surrogate).backward()

        torch.testing.assert_close(ce_p1, ce_ref.detach(), rtol=1e-12, atol=1e-12)
        torch.testing.assert_close(kl_p1, kl_ref.detach(), rtol=1e-12, atol=1e-12)
        torch.testing.assert_close(contrast_p1, contrast_ref.detach(), rtol=1e-12, atol=1e-12)
        torch.testing.assert_close(logits_chunked.grad, logits_ref.grad, rtol=1e-10, atol=1e-10)
        max_diffs[scope] = float((logits_chunked.grad - logits_ref.grad).abs().max().item())

    return max_diffs
