"""Shared soft-target validation, view encoding, (ragged) chunk forward, soft CE/KL, and gradient telemetry primitives."""

from __future__ import annotations

from collections.abc import Sequence
import math
import random

import torch
import torch.nn.functional as F

from data.base import make_view

TARGET_TOLERANCE = 1e-6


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


def validate_same_question_batch(
    sample_items: Sequence[dict],
    *,
    min_batch_size: int = 1,
) -> tuple[str, int]:
    """Validate `sample_items` is a single-question batch of size >= `min_batch_size` and return `(qid, num_options)`."""
    if isinstance(min_batch_size, bool) or not isinstance(min_batch_size, int) or min_batch_size < 1:
        raise ValueError(f"min_batch_size must be an int >= 1, got {min_batch_size!r}")
    batch_size = len(sample_items)
    if batch_size < min_batch_size:
        raise ValueError(f"Same-question batch must have >= {min_batch_size} items, got {batch_size}")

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
    return shared_qid, num_options


def validate_single_dataset_batch(sample_items: Sequence[dict]) -> tuple[str, list[int]]:
    """Validate a non-empty batch of single-question items from one dataset; questions and option counts may mix.

    Returns `(dataset_name, per-item option counts)`.
    """
    if len(sample_items) == 0:
        raise ValueError("sample_items must not be empty")
    dataset_name = str(sample_items[0]["dataset"])
    option_counts: list[int] = []
    for idx, item in enumerate(sample_items):
        if str(item["dataset"]) != dataset_name:
            raise ValueError(
                f"Mixed-dataset batch at index {idx}: got dataset {item['dataset']!r}, expected {dataset_name!r}"
            )
        if len(item["qids"]) != 1 or len(item["num_options"]) != 1:
            raise ValueError(f"Expected single-question items, got qids={item['qids']!r} at index {idx}")
        num_options = int(item["num_options"][0])
        if num_options < 2:
            raise ValueError(f"Item at index {idx} has num_options={num_options}, expected >= 2")
        option_counts.append(num_options)
    return dataset_name, option_counts


def validate_ragged_simplex_targets(target_rows: Sequence[torch.Tensor], *, atol: float = TARGET_TOLERANCE) -> None:
    """Validate 1D per-item probability simplices of possibly different lengths, batched by length."""
    if len(target_rows) == 0:
        raise ValueError("target_rows must not be empty")
    rows_by_len: dict[int, list[torch.Tensor]] = {}
    for idx, row in enumerate(target_rows):
        if row.ndim != 1:
            raise ValueError(f"Expected 1D target row at index {idx}, got shape {tuple(row.shape)}")
        rows_by_len.setdefault(int(row.shape[0]), []).append(row)
    for rows in rows_by_len.values():
        validate_simplex_targets(torch.stack(rows, dim=0), atol=atol)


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
            max_err = (
                float((prepared_flat - expected_flat).abs().max().item())
                if prepared_flat.shape == expected_flat.shape
                else float("inf")
            )
            raise AssertionError(
                f"{item['dataset']}/{item['caseid']}/{item['qids']}: "
                f"Kev prepared targets != item y_flat (max abs diff = {max_err:.3e})"
            )
        encoded_batch.append(encoded_item)
    return encoded_batch


def forward_encoded_chunk_logits_ragged(
    model,
    encoded_chunk: Sequence,
    expected_options: Sequence[int],
    device: str,
) -> list[torch.Tensor]:
    """Run `model.forward` on pre-encoded single-question items with per-item option counts.

    Returns one 1D float64 logit vector of length `expected_options[i]` per item, so a chunk may mix questions
    and option counts.
    """
    if len(expected_options) != len(encoded_chunk):
        raise ValueError(f"expected_options has {len(expected_options)} entries for {len(encoded_chunk)} items")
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
    for item_logits, num_options in zip(logits_per_item, expected_options, strict=True):
        if len(item_logits) != 1 or int(item_logits[0].shape[0]) != int(num_options):
            raise ValueError(
                f"Expected 1 question with {num_options} options, got {[int(t.shape[0]) for t in item_logits]}"
            )
        rows.append(item_logits[0].to(dtype=torch.float64))
    return rows


def forward_encoded_chunk_logits(
    model,
    encoded_chunk: Sequence,
    expected_options: int,
    device: str,
) -> torch.Tensor:
    """Run `model.forward` on pre-encoded single-question items sharing one option count; return `(len, K)` logits."""
    rows = forward_encoded_chunk_logits_ragged(model, encoded_chunk, [expected_options] * len(encoded_chunk), device)
    return torch.stack(rows, dim=0)


def log_softmax_ragged(logit_rows: Sequence[torch.Tensor]) -> list[torch.Tensor]:
    """Per-row log-softmax for 1D logit vectors of possibly different lengths; equal-length rows are batched."""
    if len(logit_rows) == 0:
        raise ValueError("logit_rows must not be empty")
    indices_by_len: dict[int, list[int]] = {}
    for idx, row in enumerate(logit_rows):
        if row.ndim != 1 or int(row.shape[0]) < 2:
            raise ValueError(f"Expected 1D logits with >= 2 options at index {idx}, got shape {tuple(row.shape)}")
        indices_by_len.setdefault(int(row.shape[0]), []).append(idx)
    out: list[torch.Tensor | None] = [None] * len(logit_rows)
    for indices in indices_by_len.values():
        stacked = F.log_softmax(torch.stack([logit_rows[i] for i in indices], dim=0), dim=-1)
        for pos, idx in enumerate(indices):
            out[idx] = stacked[pos]
    if any(row is None for row in out):
        raise AssertionError("log_softmax_ragged left a row unfilled")
    return [row for row in out if row is not None]


def soft_ce_sum_ragged(log_prob_rows: Sequence[torch.Tensor], target_rows: Sequence[torch.Tensor]) -> torch.Tensor:
    """Sum over rows of `-sum_k target_k * log_prob_k` for ragged rows (0-D tensor, differentiable)."""
    if len(log_prob_rows) != len(target_rows) or len(log_prob_rows) == 0:
        raise ValueError(f"Need equal non-zero row counts, got {len(log_prob_rows)} log-probs, {len(target_rows)} targets")
    return -(torch.cat(list(target_rows)) * torch.cat(list(log_prob_rows))).sum()


def compute_ce_nats_and_kl_bits_ragged(
    logit_rows: Sequence[torch.Tensor], target_rows: Sequence[torch.Tensor]
) -> tuple[torch.Tensor, torch.Tensor]:
    """Mean CE (nats) and KL(target || model) in bits over ragged rows, as detached 0-D float64 tensors."""
    n_rows = float(len(logit_rows))
    ce_nats = soft_ce_sum_ragged(log_softmax_ragged(logit_rows), target_rows) / n_rows
    flat_targets = torch.cat(list(target_rows))
    entropy_nats = -torch.xlogy(flat_targets, flat_targets).sum() / n_rows
    kl_bits = torch.clamp((ce_nats - entropy_nats) / math.log(2.0), min=0.0)
    return ce_nats.detach(), kl_bits.detach()


def compute_ce_nats_and_kl_bits_tensors(
    logits: torch.Tensor, targets: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor]:
    """Compute mean cross-entropy (nats) and KL(target || model) in bits as 0-D float64 tensors without syncing."""
    n_rows = float(logits.shape[0])
    log_probs = F.log_softmax(logits, dim=-1)
    ce_nats = -(targets * log_probs).sum() / n_rows
    # xlogy handles 0 * log(0) == 0 without boolean indexing, avoiding an implicit CUDA nonzero stream sync
    entropy_nats = -torch.xlogy(targets, targets).sum() / n_rows
    kl_bits = torch.clamp((ce_nats - entropy_nats) / math.log(2.0), min=0.0)
    return ce_nats.detach(), kl_bits.detach()


def grad_l2_norm_tensor(model, device: str) -> torch.Tensor:
    """Return global L2 norm of current trainable parameter gradients as a 0-D float64 tensor without syncing."""
    sq_norms = [
        param.grad.detach().to(dtype=torch.float64).pow(2).sum()
        for param in model.trainable_parameters()
        if param.grad is not None
    ]
    if not sq_norms:
        return torch.zeros((), device=device, dtype=torch.float64)
    return torch.stack(sq_norms).sum().sqrt()
