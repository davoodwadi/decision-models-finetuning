"""Exact micro-chunked two-stream `het_r2` loss step and trainer factory."""

from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
import math
import random
import time

import torch
import torch.nn.functional as F

from src.core.model_state import sync_device
from src.core.progress import HtmlProgress, NullProgress
from src.losses.common import (
    compute_ce_nats_and_kl_bits_ragged,
    encode_batch_views_soft,
    forward_encoded_chunk_logits,
    forward_encoded_chunk_logits_ragged,
    grad_l2_norm_tensor,
    log_softmax_ragged,
    soft_ce_sum_ragged,
    validate_ragged_simplex_targets,
    validate_single_dataset_batch,
)
from src.losses.het_r2.config import HetR2LossConfig
from src.losses.het_r2.table import HetR2Block, HetR2Table


def compute_block_het_r2_loss(
    logits: torch.Tensor,
    *,
    option_scores: torch.Tensor,
    weights: torch.Tensor,
    human_deltas: torch.Tensor,
    sigma_q: float,
    block_scale: float,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Compute scaled block heterogeneity loss and exact analytical gradient `d L / d probs`."""
    if logits.ndim != 2 or int(logits.shape[0]) < 2 or int(logits.shape[1]) < 2:
        raise ValueError(f"Expected 2D logits (G>=2, K>=2), got shape {tuple(logits.shape)}")
    if sigma_q <= 0.0 or not math.isfinite(sigma_q):
        raise ValueError(f"sigma_q must be finite and > 0, got {sigma_q!r}")
    if block_scale < 0.0 or not math.isfinite(block_scale):
        raise ValueError(f"block_scale must be finite and >= 0, got {block_scale!r}")

    probs = F.softmax(logits, dim=-1)
    model_means = probs @ option_scores
    centered_means = model_means - torch.dot(weights, model_means)
    model_deltas = centered_means / sigma_q
    residual = model_deltas - human_deltas
    scaled_loss = block_scale * torch.dot(weights, residual ** 2)

    # Analytical gradient w.r.t. probs (used only by the 2-pass fallback when len(block) > micro_chunk)
    with torch.no_grad():
        mean_residual = torch.dot(weights, residual)
        d_loss_d_means = (2.0 * block_scale / sigma_q) * weights * (residual - mean_residual)
        d_loss_d_probs = d_loss_d_means.unsqueeze(-1) * option_scores.unsqueeze(0)
    return scaled_loss, d_loss_d_probs


def _pack_blocks_into_chunks(
    blocks: Sequence[HetR2Block],
    micro_chunk: int,
) -> tuple[list[list[HetR2Block]], list[HetR2Block]]:
    """Pack blocks with `len(block) <= micro_chunk` into 1-pass chunks; isolate oversized blocks for 2-pass."""
    one_pass_chunks: list[list[HetR2Block]] = []
    oversized_blocks: list[HetR2Block] = []
    current_chunk: list[HetR2Block] = []
    current_count = 0

    for block in blocks:
        block_len = len(block.items)
        if block_len > micro_chunk:
            oversized_blocks.append(block)
            continue
        if current_chunk and current_count + block_len > micro_chunk:
            one_pass_chunks.append(current_chunk)
            current_chunk = []
            current_count = 0
        current_chunk.append(block)
        current_count += block_len

    if current_chunk:
        one_pass_chunks.append(current_chunk)
    return one_pass_chunks, oversized_blocks


@dataclass(frozen=True)
class _PreparedHetR2Step:
    """Prevalidated per-dataset constants hoisted out of the per-step hot path by `make_het_r2_step_fn`.

    Stream B samples `blocks_per_step = s` of the dataset's `M` `(qid, attribute)` blocks uniformly without
    replacement, so each block is included with probability `s / M`; weighting a sampled block by
    `M / (s * A * D_d)` makes every step's expected `R2_het` loss equal the full objective
    `(1 / A) * sum_{(q, d)} L_qd / D_d` (and `M / (s * A * Q_d)` does the same for the 1-trait CE).
    """

    all_blocks: tuple[HetR2Block, ...]
    blocks_per_step: int
    block_weight: float
    num_attrs: int
    qids: frozenset[str]
    eff_dens: dict[str, float]
    rms_shift_scale: float


def _prepare_het_r2_step(loss_config: HetR2LossConfig, het_r2_table: HetR2Table) -> _PreparedHetR2Step:
    """Flatten the table's blocks and precompute the uniform block weight, denominators, and RMS shift scale once."""
    all_blocks = tuple(block for blocks in het_r2_table.blocks_by_qid.values() for block in blocks)
    num_blocks = len(all_blocks)
    if num_blocks == 0:
        raise ValueError(f"HetR2Table for {het_r2_table.dataset_name!r} has no blocks")
    blocks_per_step = (
        num_blocks if loss_config.attrs_per_step is None else min(int(loss_config.attrs_per_step), num_blocks)
    )
    num_total_attrs = len(het_r2_table.attributes)
    eff_dens = het_r2_table.effective_denominators(
        den_mode=loss_config.den_mode,
        min_attr_den_ratio=loss_config.min_attr_den_ratio,
    )
    rms_shift_scale = het_r2_table.rms_human_shift() if loss_config.normalize_r2_by_rms_shift else 1.0
    return _PreparedHetR2Step(
        all_blocks=all_blocks,
        blocks_per_step=blocks_per_step,
        block_weight=float(num_blocks) / (float(blocks_per_step) * float(num_total_attrs)),
        num_attrs=num_total_attrs,
        qids=frozenset(het_r2_table.blocks_by_qid),
        eff_dens=eff_dens,
        rms_shift_scale=rms_shift_scale,
    )


def _validate_selected_blocks(
    selected_blocks: Sequence[HetR2Block],
    prepared: _PreparedHetR2Step,
    dataset_name: str,
) -> tuple[HetR2Block, ...]:
    """Require a non-empty sequence of distinct blocks that belong to the prepared table (by object identity)."""
    blocks = tuple(selected_blocks)
    if not blocks:
        raise ValueError("selected_blocks must not be empty")
    table_block_ids = {id(block) for block in prepared.all_blocks}
    foreign = [(block.qid, block.attribute) for block in blocks if id(block) not in table_block_ids]
    if foreign:
        raise KeyError(f"selected_blocks {foreign[:3]} are not blocks of the {dataset_name!r} HetR2Table")
    keys = [(block.qid, block.attribute) for block in blocks]
    if len(set(keys)) != len(keys):
        raise ValueError(f"selected_blocks repeat a (qid, attribute) block: {keys}")
    return blocks


def het_r2_loss_step(
    model,
    sample_items: list[dict],
    micro_chunk: int,
    device: str,
    rng: random.Random,
    *,
    loss_config: HetR2LossConfig,
    het_r2_table: HetR2Table,
    chunk_bar: HtmlProgress | NullProgress | None = None,
    profile_chunks: bool = False,
    selected_blocks: Sequence[HetR2Block] | None = None,
    _prepared: _PreparedHetR2Step | None = None,
) -> tuple[float, dict[str, float]]:
    """Exact micro-chunked step for `w_ce * MarginalCE + w_r2 * r2_backward_scale * R2_het + w_marginal_ce * 1TraitCE`.

    `sample_items` may mix questions and option counts but must come from `het_r2_table`'s dataset. Stream A is the
    marginal CE over `sample_items`. Stream B uses `selected_blocks` when given (a Stream B schedule step: non-empty,
    distinct blocks of this table), else draws `attrs_per_step` blocks uniformly from all of the dataset's blocks with
    `rng` (see `_PreparedHetR2Step`). Either way a step with `s` blocks weights each by `M / (s * A * D_d)`.
    """
    if not isinstance(micro_chunk, int) or isinstance(micro_chunk, bool) or micro_chunk < 1:
        raise ValueError(f"micro_chunk must be a positive int, got {micro_chunk!r}")
    if not isinstance(profile_chunks, bool):
        raise TypeError(f"profile_chunks must be bool, got {profile_chunks!r}")

    dataset_name, item_option_counts = validate_single_dataset_batch(sample_items)
    if dataset_name != het_r2_table.dataset_name:
        raise KeyError(f"Batch dataset {dataset_name!r} != HetR2Table dataset {het_r2_table.dataset_name!r}")

    prepared = _prepared if _prepared is not None else _prepare_het_r2_step(loss_config, het_r2_table)
    for item in sample_items:
        if str(item["qids"][0]) not in prepared.qids:
            raise KeyError(f"Question {item['qids'][0]!r} not found in HetR2Table for {het_r2_table.dataset_name!r}")
    eff_dens = prepared.eff_dens
    r2_backward_scale = prepared.rms_shift_scale

    w_ce = float(loss_config.w_ce)
    w_r2 = float(loss_config.w_r2)
    w_marg_ce = float(loss_config.w_marginal_ce)
    run_r2_stream = (w_r2 > 0.0) or (w_marg_ce > 0.0)

    if selected_blocks is not None:
        selected_blocks = _validate_selected_blocks(selected_blocks, prepared, het_r2_table.dataset_name)
        if not run_r2_stream:
            raise ValueError("selected_blocks were given, but w_r2 == 0 and w_marginal_ce == 0 so Stream B is unused")
        step_attr_factor = float(len(prepared.all_blocks)) / (float(len(selected_blocks)) * float(prepared.num_attrs))
    elif prepared.blocks_per_step < len(prepared.all_blocks):
        selected_blocks = tuple(rng.sample(prepared.all_blocks, k=prepared.blocks_per_step))
        step_attr_factor = prepared.block_weight
    else:
        selected_blocks = prepared.all_blocks
        step_attr_factor = prepared.block_weight

    batch_size = len(sample_items)
    ce_chunk_slices = [(s, min(s + micro_chunk, batch_size)) for s in range(0, batch_size, micro_chunk)]
    one_pass_r2_chunks, oversized_r2_blocks = (
        _pack_blocks_into_chunks(selected_blocks, micro_chunk) if run_r2_stream else ([], [])
    )
    passes_per_oversized = 2 if w_r2 > 0.0 else 1
    oversized_chunk_ops = sum(passes_per_oversized * math.ceil(len(b.items) / micro_chunk) for b in oversized_r2_blocks)
    total_bar_steps = (len(ce_chunk_slices) if w_ce > 0.0 else 0) + len(one_pass_r2_chunks) + oversized_chunk_ops

    active_bar = chunk_bar if chunk_bar is not None else NullProgress()
    active_bar.reset(total=max(1, total_bar_steps))
    active_bar.set_description("het-r2 (forward + backward)")

    sync_device(device)
    step_start = time.perf_counter()
    fwd_sec = 0.0
    bwd_sec = 0.0

    # 1. Stream A: exact 1-pass micro-chunked multi-trait Marginal CE on `sample_items` (questions / K may mix)
    ce_loss_t: torch.Tensor | None = None
    train_kl_t: torch.Tensor | None = None
    grad_norm_stream_a_t: torch.Tensor | None = None
    if w_ce > 0.0:
        encoded_ce_items = encode_batch_views_soft(model, sample_items, rng)
        # Validate targets on CPU before host->device transfer to avoid a CUDA sync inside validate_simplex_targets
        ce_targets_cpu = [item["y_flat"].to(dtype=torch.float64) for item in sample_items]
        validate_ragged_simplex_targets(ce_targets_cpu)
        ce_targets_all = list(
            torch.split(
                torch.cat(ce_targets_cpu).to(device=device, dtype=torch.float64, non_blocking=True),
                item_option_counts,
            )
        )

        detached_ce_logits: list[torch.Tensor] = []
        for start, end in ce_chunk_slices:
            if profile_chunks:
                sync_device(device)
            t0 = time.perf_counter()
            chunk_logits = forward_encoded_chunk_logits_ragged(
                model, encoded_ce_items[start:end], item_option_counts[start:end], device
            )
            chunk_log_probs = log_softmax_ragged(chunk_logits)
            chunk_obj = w_ce * (soft_ce_sum_ragged(chunk_log_probs, ce_targets_all[start:end]) / batch_size)
            if profile_chunks:
                sync_device(device)
            t1 = time.perf_counter()
            chunk_obj.backward()
            if profile_chunks:
                sync_device(device)
            t2 = time.perf_counter()

            fwd_sec += t1 - t0
            bwd_sec += t2 - t1
            detached_ce_logits.extend(row.detach() for row in chunk_logits)
            del chunk_logits, chunk_log_probs, chunk_obj
            active_bar.update(1)

        with torch.no_grad():
            ce_loss_t, train_kl_t = compute_ce_nats_and_kl_bits_ragged(detached_ce_logits, ce_targets_all)
            grad_norm_stream_a_t = grad_l2_norm_tensor(model, device)
        del detached_ce_logits, ce_targets_all, ce_targets_cpu, encoded_ce_items

    # 2. Stream B: exact 1-trait `(qid, attribute)` R2_het loss (+ optional population-weighted 1-trait soft CE)
    r2_loss = float("nan")
    marginal_ce_loss = float("nan")
    step_r2_num = float("nan")
    step_r2_den = float("nan")
    step_r2_unscaled = float("nan")
    r2_loss_accum: torch.Tensor | None = None
    step_r2_num_accum: torch.Tensor | None = None
    step_r2_den_accum = 0.0
    marg_ce_loss_accum: torch.Tensor | None = None
    n_r2_cells = int(sum(len(b.items) for b in selected_blocks))
    if run_r2_stream:
        # Block weight M / (s * A): unbiased for the full-table objective when the s blocks are uniform over all M
        # Accumulate logging scalars as 0-D device tensors and read via .item() only after step-end sync
        r2_loss_accum = torch.zeros((), device=device, dtype=torch.float64)
        step_r2_num_accum = torch.zeros((), device=device, dtype=torch.float64)
        marg_ce_loss_accum = torch.zeros((), device=device, dtype=torch.float64)
        marg_kl_acc_logits: list[torch.Tensor] = []
        marg_kl_acc_targets: list[torch.Tensor] = []

        # 2a. Fast exact 1-pass chunks: every block sits whole inside one micro-chunk
        for chunk_blocks in one_pass_r2_chunks:
            chunk_items = [item for block in chunk_blocks for item in block.items]
            chunk_option_counts = [block.num_options for block in chunk_blocks for _ in block.items]
            encoded_chunk = encode_batch_views_soft(model, chunk_items, rng)

            if profile_chunks:
                sync_device(device)
            t0 = time.perf_counter()
            # Blocks of different questions (and option counts) share one forward pass; each block stacks its rows
            chunk_logit_rows = forward_encoded_chunk_logits_ragged(model, encoded_chunk, chunk_option_counts, device)

            chunk_obj = torch.zeros((), device=device, dtype=torch.float64)
            offset = 0
            for block in chunk_blocks:
                b_len = len(block.items)
                b_logits = torch.stack(chunk_logit_rows[offset : offset + b_len], dim=0)
                b_log_probs = F.log_softmax(b_logits, dim=-1)
                offset += b_len
                option_scores_t = block.option_scores_t.to(device=device, non_blocking=True)

                b_weights = block.weights_t.to(device=device, non_blocking=True)
                b_deltas = block.human_deltas_t.to(device=device, non_blocking=True)
                b_targets = block.target_probs_t.to(device=device, non_blocking=True)

                block_scale = step_attr_factor / eff_dens[block.attribute]
                ce_block_scale = step_attr_factor / float(het_r2_table.attr_question_counts[block.attribute])
                b_r2_loss, _ = compute_block_het_r2_loss(
                    b_logits,
                    option_scores=option_scores_t,
                    weights=b_weights,
                    human_deltas=b_deltas,
                    sigma_q=block.sigma_q,
                    block_scale=block_scale,
                )
                b_r2_detached = b_r2_loss.detach()
                r2_loss_accum = r2_loss_accum + b_r2_detached
                step_r2_num_accum = step_r2_num_accum + b_r2_detached / block_scale
                step_r2_den_accum += float(block.human_den)
                if w_r2 > 0.0:
                    chunk_obj = chunk_obj + (w_r2 * r2_backward_scale) * b_r2_loss

                # Population-weighted 1-trait CE scaled by M / (s * A * Q_d) matches R2_het_avg weighting
                b_pop_ce = -(b_weights.unsqueeze(-1) * b_targets * b_log_probs).sum()
                b_scaled_ce = ce_block_scale * b_pop_ce
                marg_ce_loss_accum = marg_ce_loss_accum + b_scaled_ce.detach()
                if w_marg_ce > 0.0:
                    chunk_obj = chunk_obj + w_marg_ce * b_scaled_ce
                if w_ce == 0.0:
                    marg_kl_acc_logits.extend(b_logits.detach().unbind(0))
                    marg_kl_acc_targets.extend(b_targets.detach().unbind(0))

            if profile_chunks:
                sync_device(device)
            t1 = time.perf_counter()
            chunk_obj.backward()
            if profile_chunks:
                sync_device(device)
            t2 = time.perf_counter()

            fwd_sec += t1 - t0
            bwd_sec += t2 - t1
            del chunk_logit_rows, chunk_obj, encoded_chunk
            active_bar.update(1)

        # 2b. Oversized blocks (`len(block) > micro_chunk`): 1-pass chunked CE when w_r2 == 0, exact 2-pass otherwise
        for block in oversized_r2_blocks:
            encoded_block = encode_batch_views_soft(model, list(block.items), rng)
            b_len = len(block.items)
            sub_slices = [(s, min(s + micro_chunk, b_len)) for s in range(0, b_len, micro_chunk)]
            b_weights = block.weights_t.to(device=device, non_blocking=True)
            b_deltas = block.human_deltas_t.to(device=device, non_blocking=True)
            b_targets = block.target_probs_t.to(device=device, non_blocking=True)
            option_scores_t = block.option_scores_t.to(device=device, non_blocking=True)
            num_options = block.num_options
            block_scale = step_attr_factor / eff_dens[block.attribute]
            ce_block_scale = step_attr_factor / float(het_r2_table.attr_question_counts[block.attribute])

            if w_r2 == 0.0:
                detached_parts: list[torch.Tensor] = []
                for start, end in sub_slices:
                    if profile_chunks:
                        sync_device(device)
                    t0 = time.perf_counter()
                    sub_logits = forward_encoded_chunk_logits(model, encoded_block[start:end], num_options, device)
                    sub_log_probs = F.log_softmax(sub_logits, dim=-1)
                    sub_scaled_ce = ce_block_scale * (
                        -(b_weights[start:end].unsqueeze(-1) * b_targets[start:end] * sub_log_probs).sum()
                    )
                    marg_ce_loss_accum = marg_ce_loss_accum + sub_scaled_ce.detach()
                    sub_obj = w_marg_ce * sub_scaled_ce
                    if profile_chunks:
                        sync_device(device)
                    t1 = time.perf_counter()
                    sub_obj.backward()
                    if profile_chunks:
                        sync_device(device)
                    t2 = time.perf_counter()

                    fwd_sec += t1 - t0
                    bwd_sec += t2 - t1
                    detached_parts.append(sub_logits.detach())
                    del sub_logits, sub_log_probs, sub_scaled_ce, sub_obj
                    active_bar.update(1)

                with torch.no_grad():
                    full_b_logits = torch.cat(detached_parts, dim=0)
                    b_r2_loss, _ = compute_block_het_r2_loss(
                        full_b_logits,
                        option_scores=option_scores_t,
                        weights=b_weights,
                        human_deltas=b_deltas,
                        sigma_q=block.sigma_q,
                        block_scale=block_scale,
                    )
                    b_r2_detached = b_r2_loss.detach()
                    r2_loss_accum = r2_loss_accum + b_r2_detached
                    step_r2_num_accum = step_r2_num_accum + b_r2_detached / block_scale
                    step_r2_den_accum += float(block.human_den)
                    if w_ce == 0.0:
                        marg_kl_acc_logits.extend(full_b_logits.detach().unbind(0))
                        marg_kl_acc_targets.extend(b_targets.detach().unbind(0))
                    del detached_parts, full_b_logits
                continue

            cpu_rng_state = torch.get_rng_state()
            cuda_rng_state = torch.cuda.get_rng_state() if device == "cuda" else None

            pass1_parts: list[torch.Tensor] = []
            with torch.no_grad():
                for start, end in sub_slices:
                    if profile_chunks:
                        sync_device(device)
                    t0 = time.perf_counter()
                    sub_logits = forward_encoded_chunk_logits(model, encoded_block[start:end], num_options, device)
                    if profile_chunks:
                        sync_device(device)
                    fwd_sec += time.perf_counter() - t0
                    pass1_parts.append(sub_logits)
                    active_bar.update(1)

                full_b_logits = torch.cat(pass1_parts, dim=0)
                b_r2_loss, d_r2_d_probs = compute_block_het_r2_loss(
                    full_b_logits,
                    option_scores=option_scores_t,
                    weights=b_weights,
                    human_deltas=b_deltas,
                    sigma_q=block.sigma_q,
                    block_scale=block_scale,
                )
                b_r2_detached = b_r2_loss.detach()
                r2_loss_accum = r2_loss_accum + b_r2_detached
                step_r2_num_accum = step_r2_num_accum + b_r2_detached / block_scale
                step_r2_den_accum += float(block.human_den)
                full_b_log_probs = F.log_softmax(full_b_logits, dim=-1)
                marg_ce_loss_accum = marg_ce_loss_accum + (
                    ce_block_scale * (-(b_weights.unsqueeze(-1) * b_targets * full_b_log_probs).sum())
                ).detach()
                if w_ce == 0.0:
                    marg_kl_acc_logits.extend(full_b_logits.detach().unbind(0))
                    marg_kl_acc_targets.extend(b_targets.detach().unbind(0))
                g_probs = (w_r2 * r2_backward_scale) * d_r2_d_probs
                del pass1_parts, full_b_logits, full_b_log_probs, d_r2_d_probs

            torch.set_rng_state(cpu_rng_state)
            if cuda_rng_state is not None:
                torch.cuda.set_rng_state(cuda_rng_state)

            for start, end in sub_slices:
                if profile_chunks:
                    sync_device(device)
                t0 = time.perf_counter()
                sub_logits = forward_encoded_chunk_logits(model, encoded_block[start:end], num_options, device)
                sub_log_probs = F.log_softmax(sub_logits, dim=-1)
                sub_probs = sub_log_probs.exp()
                sub_obj = (sub_probs * g_probs[start:end]).sum()
                if w_marg_ce > 0.0:
                    sub_obj = sub_obj + (w_marg_ce * ce_block_scale) * (
                        -(b_weights[start:end].unsqueeze(-1) * b_targets[start:end] * sub_log_probs).sum()
                    )
                if profile_chunks:
                    sync_device(device)
                t1 = time.perf_counter()
                sub_obj.backward()
                if profile_chunks:
                    sync_device(device)
                t2 = time.perf_counter()

                fwd_sec += t1 - t0
                bwd_sec += t2 - t1
                del sub_logits, sub_log_probs, sub_probs, sub_obj
                active_bar.update(1)

        if w_ce == 0.0:
            with torch.no_grad():
                ce_loss_t, train_kl_t = compute_ce_nats_and_kl_bits_ragged(marg_kl_acc_logits, marg_kl_acc_targets)
            del marg_kl_acc_logits, marg_kl_acc_targets

    sync_device(device)
    total_ms = (time.perf_counter() - step_start) * 1000.0

    assert ce_loss_t is not None and train_kl_t is not None
    ce_loss = float(ce_loss_t.item())
    train_kl = float(train_kl_t.item())
    grad_norm_stream_a = float(grad_norm_stream_a_t.item()) if grad_norm_stream_a_t is not None else float("nan")
    if run_r2_stream:
        assert r2_loss_accum is not None and step_r2_num_accum is not None and marg_ce_loss_accum is not None
        r2_loss = float(r2_loss_accum.item())
        step_r2_num = float(step_r2_num_accum.item())
        step_r2_den = float(step_r2_den_accum)
        step_r2_unscaled = (1.0 - step_r2_num / step_r2_den) if step_r2_den > 0.0 else float("nan")
        marginal_ce_loss = float(marg_ce_loss_accum.item())

    total_loss = (
        (0.0 if w_ce == 0.0 else w_ce * ce_loss)
        + (0.0 if w_r2 == 0.0 else w_r2 * r2_backward_scale * r2_loss)
        + (0.0 if w_marg_ce == 0.0 else w_marg_ce * marginal_ce_loss)
    )
    if not (math.isfinite(ce_loss) and math.isfinite(train_kl) and math.isfinite(total_loss)):
        raise ValueError(f"Non-finite loss: ce={ce_loss}, kl={train_kl}, total={total_loss}")
    if w_ce > 0.0 and not math.isfinite(grad_norm_stream_a):
        raise ValueError(f"Non-finite Stream A gradient norm: {grad_norm_stream_a}")
    if run_r2_stream and not (math.isfinite(r2_loss) and math.isfinite(marginal_ce_loss)):
        raise ValueError(f"Non-finite R2 stream loss: r2_loss={r2_loss}, marginal_ce_loss={marginal_ce_loss}")
    step_info = {
        "fwd_ms": fwd_sec * 1000.0,
        "bwd_ms": bwd_sec * 1000.0,
        "total_ms": total_ms,
        "train_kl": train_kl,
        "grad_norm_stream_a": grad_norm_stream_a,
        "r2_loss": r2_loss,
        "r2_backward_scale": r2_backward_scale,
        "step_r2_unscaled": step_r2_unscaled,
        "step_r2_num": step_r2_num,
        "step_r2_den": step_r2_den,
        "marginal_ce_loss": marginal_ce_loss,
        "total_loss": total_loss,
        "n_r2_blocks": float(len(selected_blocks) if run_r2_stream else 0),
        "n_r2_cells": float(n_r2_cells if run_r2_stream else 0),
    }
    return ce_loss, step_info


def make_het_r2_step_fn(
    loss_config: HetR2LossConfig,
    het_r2_tables: Mapping[str, HetR2Table],
    *,
    stream_b_blocks_by_step: Sequence[Sequence[HetR2Block]] | None = None,
    profile_chunks: bool = False,
) -> Callable[..., tuple[float, dict[str, float]]]:
    """Bind per-dataset `HetR2Table`s into one `step_fn(model, items, micro_chunk, device, rng, chunk_bar, *, step)`.

    Each dataset is prepared independently (its own blocks, effective attribute denominators, and
    `rms_human_shift`), and a batch is dispatched by its `dataset` to exactly that table. A step on survey `ds` is
    therefore bit-identical to a standalone single-survey run on `ds`. Batches may mix questions within a dataset.

    `stream_b_blocks_by_step` (from `src.losses.het_r2.schedule.compile_stream_b`) fixes the Stream B blocks of each
    1-based `step`; without it Stream B draws `attrs_per_step` blocks uniformly with the step's `rng`.
    """
    if not isinstance(loss_config, HetR2LossConfig):
        raise TypeError(f"Expected HetR2LossConfig, got {type(loss_config).__name__}")
    if not isinstance(het_r2_tables, Mapping):
        raise TypeError(f"het_r2_tables must be a Mapping keyed by dataset name; got {type(het_r2_tables).__name__}")
    if not het_r2_tables:
        raise ValueError("het_r2_tables must be non-empty")
    if not isinstance(profile_chunks, bool):
        raise TypeError(f"profile_chunks must be bool, got {profile_chunks!r}")

    dispatch: dict[str, tuple[HetR2Table, _PreparedHetR2Step]] = {}
    qid_owner: dict[str, str] = {}
    for dataset_name, table in het_r2_tables.items():
        if not isinstance(table, HetR2Table):
            raise TypeError(f"het_r2_tables[{dataset_name!r}] must be HetR2Table, got {type(table).__name__}")
        if table.dataset_name != dataset_name:
            raise ValueError(
                f"het_r2_tables key {dataset_name!r} does not match its table's dataset_name {table.dataset_name!r}"
            )
        for qid in table.blocks_by_qid:
            if qid in qid_owner:
                raise ValueError(f"qid {qid!r} appears in both {qid_owner[qid]!r} and {dataset_name!r}")
            qid_owner[qid] = dataset_name
        dispatch[dataset_name] = (table, _prepare_het_r2_step(loss_config, table))

    if stream_b_blocks_by_step is not None:
        if loss_config.w_r2 == 0.0 and loss_config.w_marginal_ce == 0.0:
            raise ValueError("stream_b_blocks_by_step was given, but w_r2 == 0 and w_marginal_ce == 0 so Stream B is unused")
        stream_b_blocks_by_step = tuple(tuple(blocks) for blocks in stream_b_blocks_by_step)
        if not stream_b_blocks_by_step:
            raise ValueError("stream_b_blocks_by_step must cover at least one step")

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
        dataset_name, _ = validate_single_dataset_batch(sample_items)
        if dataset_name not in dispatch:
            raise KeyError(f"Dataset {dataset_name!r} has no HetR2Table (datasets: {sorted(het_r2_tables)})")
        table, prepared = dispatch[dataset_name]
        if stream_b_blocks_by_step is None:
            selected_blocks = None
        else:
            if isinstance(step, bool) or not isinstance(step, int) or not 1 <= step <= len(stream_b_blocks_by_step):
                raise ValueError(f"step must be an int in 1..{len(stream_b_blocks_by_step)}, got {step!r}")
            selected_blocks = stream_b_blocks_by_step[step - 1]
        return het_r2_loss_step(
            model,
            sample_items,
            micro_chunk,
            device,
            rng,
            loss_config=loss_config,
            het_r2_table=table,
            chunk_bar=chunk_bar,
            profile_chunks=profile_chunks,
            selected_blocks=selected_blocks,
            _prepared=prepared,
        )

    return _step_fn
