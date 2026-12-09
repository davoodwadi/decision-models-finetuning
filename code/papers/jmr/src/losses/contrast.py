"""Soft-target CE + within-question L2 contrast loss plugin for JMR marginal trainers.

Loss formulation for a same-question mini-batch of M respondents answering question q with K options:
  - Soft-target cross-entropy over all M items:
      L_ce = -(1 / M) * sum_{i=1}^M sum_{k=1}^K T_{ik} log P_{ik}
  - Centered within-question L2 contrast over the active subset A (size M_A >= 2):
      L_contrast = (1 / (M_A - 1)) * sum_{i in A} ||(P_i - P_bar_A) - (T_i - T_bar_A)||_2^2
"""

from __future__ import annotations

from collections.abc import Callable, Sequence
from dataclasses import dataclass
import math
import random
import time
from typing import Literal

import torch
import torch.nn.functional as F

from src.core.model_state import sync_device
from src.core.progress import HtmlProgress, NullProgress
from src.losses.common import (
    encode_batch_views_soft,
    forward_encoded_chunk_logits,
    validate_same_question_batch,
    validate_simplex_targets,
)

ContrastScope = Literal["all", "soft_only"]
VALID_CONTRAST_SCOPES: tuple[str, ...] = ("all", "soft_only")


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
    """Compute `(ce_nats, kl_bits, contrast_loss, d_contrast_d_probs)` for a same-question batch `(M, K)` in float64."""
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
    """Exact micro-chunked forward + backward for `w_ce * CE + w_contrast * Contrast` on a same-question batch."""
    if not isinstance(micro_chunk, int) or isinstance(micro_chunk, bool) or micro_chunk < 1:
        raise ValueError(f"micro_chunk must be a positive int, got {micro_chunk!r}")

    _, num_options = validate_same_question_batch(sample_items, min_batch_size=2)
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
) -> Callable[..., tuple[float, dict[str, float]]]:
    """Bind `loss_config` into a `step_fn(model, items, micro_chunk, device, rng, chunk_bar, *, step)` for the trainer."""
    if not isinstance(loss_config, ContrastLossConfig):
        raise TypeError(f"Expected ContrastLossConfig, got {type(loss_config).__name__}")

    def _step_fn(
        model,
        sample_items: list[dict],
        micro_chunk: int,
        device: str,
        rng: random.Random,
        chunk_bar: HtmlProgress | NullProgress | None = None,
        *,
        step: int,
    ) -> tuple[float, dict[str, float]]:
        del step  # The contrast loss has no per-step schedule beyond the Stream A batch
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

        logits_ref = raw_logits.clone().requires_grad_(True)
        ce_ref, kl_ref, contrast_ref, _ = compute_batch_losses(logits_ref, targets, contrast_mask=mask)
        (w_ce * ce_ref + w_contrast * contrast_ref).backward()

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
