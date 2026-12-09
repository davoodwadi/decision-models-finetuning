"""Shared soft-target validation, view encoding, chunk forward, and gradient telemetry primitives."""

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
