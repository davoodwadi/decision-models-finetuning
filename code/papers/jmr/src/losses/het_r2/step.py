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
    compute_ce_nats_and_kl_bits_tensors,
    encode_batch_views_soft,
    forward_encoded_chunk_logits,
    grad_l2_norm_tensor,
    validate_same_question_batch,
    validate_simplex_targets,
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


def _validate_q_batches(
    het_r2_table: HetR2Table,
    q_batches_by_qid: Mapping[str, int],
) -> tuple[dict[str, int], int]:
    """Validate required per-question batch counts `B_q` and return `(b_q_map, total_epoch_batches)`."""
    if not isinstance(q_batches_by_qid, Mapping):
        raise TypeError(
            "q_batches_by_qid must be a Mapping[str, int] (compute via question_batch_counts); "
            f"got {type(q_batches_by_qid).__name__}"
        )
    table_qids = set(het_r2_table.blocks_by_qid.keys())
    batch_qids = set(q_batches_by_qid.keys())
    if table_qids != batch_qids:
        missing_from_q_batches = sorted(table_qids - batch_qids)
        missing_from_het_r2_table = sorted(batch_qids - table_qids)
        raise KeyError(
            "Question set mismatch between HetR2Table and q_batches_by_qid: "
            f"missing_from_q_batches={missing_from_q_batches}, "
            f"missing_from_het_r2_table={missing_from_het_r2_table}"
        )
    validated: dict[str, int] = {}
    for qid in het_r2_table.blocks_by_qid:
        b_q = q_batches_by_qid[qid]
        if isinstance(b_q, bool) or not isinstance(b_q, int) or b_q < 1:
            raise ValueError(f"q_batches_by_qid[{qid!r}] must be an int >= 1, got {b_q!r}")
        validated[qid] = b_q
    return validated, int(sum(validated.values()))


@dataclass(frozen=True)
class _PreparedHetR2Step:
    """Prevalidated epoch constants hoisted out of the per-step hot path by `make_het_r2_step_fn`."""

    q_batches_map: dict[str, int]
    total_epoch_batches: int
    eff_dens: dict[str, float]
    rms_shift_scale: float


def _prepare_het_r2_step(
    loss_config: HetR2LossConfig,
    het_r2_table: HetR2Table,
    q_batches_by_qid: Mapping[str, int],
) -> _PreparedHetR2Step:
    """Validate `q_batches_by_qid` and precompute effective denominators and RMS shift scale once."""
    q_batches_map, total_epoch_batches = _validate_q_batches(het_r2_table, q_batches_by_qid)
    eff_dens = het_r2_table.effective_denominators(
        den_mode=loss_config.den_mode,
        min_attr_den_ratio=loss_config.min_attr_den_ratio,
    )
    rms_shift_scale = het_r2_table.rms_human_shift() if loss_config.normalize_r2_by_rms_shift else 1.0
    return _PreparedHetR2Step(
        q_batches_map=q_batches_map,
        total_epoch_batches=total_epoch_batches,
        eff_dens=eff_dens,
        rms_shift_scale=rms_shift_scale,
    )


def het_r2_loss_step(
    model,
    sample_items: list[dict],
    micro_chunk: int,
    device: str,
    rng: random.Random,
    *,
    loss_config: HetR2LossConfig,
    het_r2_table: HetR2Table,
    q_batches_by_qid: Mapping[str, int],
    chunk_bar: HtmlProgress | NullProgress | None = None,
    profile_chunks: bool = False,
    _prepared: _PreparedHetR2Step | None = None,
) -> tuple[float, dict[str, float]]:
    """Exact micro-chunked step for `w_ce * MarginalCE + w_r2 * r2_backward_scale * R2_het + w_marginal_ce * 1TraitCE`."""
    if not isinstance(micro_chunk, int) or isinstance(micro_chunk, bool) or micro_chunk < 1:
        raise ValueError(f"micro_chunk must be a positive int, got {micro_chunk!r}")
    if not isinstance(profile_chunks, bool):
        raise TypeError(f"profile_chunks must be bool, got {profile_chunks!r}")

    qid, num_options = validate_same_question_batch(sample_items, min_batch_size=1)
    if qid not in het_r2_table.blocks_by_qid:
        raise KeyError(f"Question {qid!r} not found in HetR2Table for {het_r2_table.dataset_name!r}")

    prepared = _prepared if _prepared is not None else _prepare_het_r2_step(loss_config, het_r2_table, q_batches_by_qid)
    q_batches = prepared.q_batches_map[qid]
    total_epoch_batches = prepared.total_epoch_batches
    eff_dens = prepared.eff_dens
    r2_backward_scale = prepared.rms_shift_scale

    all_blocks = het_r2_table.blocks_by_qid[qid]
    if loss_config.attrs_per_step is not None and loss_config.attrs_per_step < len(all_blocks):
        selected_blocks = tuple(rng.sample(list(all_blocks), k=loss_config.attrs_per_step))
    else:
        selected_blocks = all_blocks

    w_ce = float(loss_config.w_ce)
    w_r2 = float(loss_config.w_r2)
    w_marg_ce = float(loss_config.w_marginal_ce)
    run_r2_stream = (w_r2 > 0.0) or (w_marg_ce > 0.0)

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

    # 1. Stream A: exact 1-pass micro-chunked multi-trait Marginal CE on `sample_items`
    ce_loss_t: torch.Tensor | None = None
    train_kl_t: torch.Tensor | None = None
    grad_norm_stream_a_t: torch.Tensor | None = None
    if w_ce > 0.0:
        encoded_ce_items = encode_batch_views_soft(model, sample_items, rng)
        # Validate targets on CPU before host->device transfer to avoid a CUDA sync inside validate_simplex_targets
        ce_targets_cpu = torch.stack(
            [item["y_flat"].to(dtype=torch.float64) for item in sample_items],
            dim=0,
        )
        validate_simplex_targets(ce_targets_cpu)
        ce_targets_all = ce_targets_cpu.to(device=device, dtype=torch.float64, non_blocking=True)

        detached_ce_logits: list[torch.Tensor] = []
        for start, end in ce_chunk_slices:
            if profile_chunks:
                sync_device(device)
            t0 = time.perf_counter()
            chunk_logits = forward_encoded_chunk_logits(model, encoded_ce_items[start:end], num_options, device)
            chunk_log_probs = F.log_softmax(chunk_logits, dim=-1)
            chunk_obj = w_ce * (-(ce_targets_all[start:end] * chunk_log_probs).sum() / batch_size)
            if profile_chunks:
                sync_device(device)
            t1 = time.perf_counter()
            chunk_obj.backward()
            if profile_chunks:
                sync_device(device)
            t2 = time.perf_counter()

            fwd_sec += t1 - t0
            bwd_sec += t2 - t1
            detached_ce_logits.append(chunk_logits.detach())
            del chunk_logits, chunk_log_probs, chunk_obj
            active_bar.update(1)

        with torch.no_grad():
            ce_loss_t, train_kl_t = compute_ce_nats_and_kl_bits_tensors(torch.cat(detached_ce_logits, dim=0), ce_targets_all)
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
        for block in selected_blocks:
            if block.num_options != num_options:
                raise ValueError(
                    f"Block ({block.qid}, {block.attribute}) num_options={block.num_options} != batch {num_options}"
                )
        num_total_attrs = float(len(het_r2_table.attributes))
        # Exact unbiased factor over all T epoch steps (even with unequal B_q and partial attribute coverage A_q <= A)
        step_attr_factor = (float(total_epoch_batches) / (float(q_batches) * num_total_attrs)) * (
            float(len(all_blocks)) / float(len(selected_blocks))
        )
        option_scores_t = selected_blocks[0].option_scores_t.to(device=device, non_blocking=True)
        # Accumulate logging scalars as 0-D device tensors and read via .item() only after step-end sync
        r2_loss_accum = torch.zeros((), device=device, dtype=torch.float64)
        step_r2_num_accum = torch.zeros((), device=device, dtype=torch.float64)
        marg_ce_loss_accum = torch.zeros((), device=device, dtype=torch.float64)
        marg_kl_acc_logits: list[torch.Tensor] = []
        marg_kl_acc_targets: list[torch.Tensor] = []

        # 2a. Fast exact 1-pass chunks: every block sits whole inside one micro-chunk
        for chunk_blocks in one_pass_r2_chunks:
            chunk_items = [item for block in chunk_blocks for item in block.items]
            encoded_chunk = encode_batch_views_soft(model, chunk_items, rng)

            if profile_chunks:
                sync_device(device)
            t0 = time.perf_counter()
            chunk_logits = forward_encoded_chunk_logits(model, encoded_chunk, num_options, device)
            chunk_log_probs = F.log_softmax(chunk_logits, dim=-1)

            chunk_obj = torch.zeros((), device=device, dtype=torch.float64)
            offset = 0
            for block in chunk_blocks:
                b_len = len(block.items)
                b_logits = chunk_logits[offset : offset + b_len]
                b_log_probs = chunk_log_probs[offset : offset + b_len]
                offset += b_len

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

                # Population-weighted 1-trait CE scaled by T / (B_q * A * Q_d) * (A_q / s_q) matches R2_het_avg weighting
                b_pop_ce = -(b_weights.unsqueeze(-1) * b_targets * b_log_probs).sum()
                b_scaled_ce = ce_block_scale * b_pop_ce
                marg_ce_loss_accum = marg_ce_loss_accum + b_scaled_ce.detach()
                if w_marg_ce > 0.0:
                    chunk_obj = chunk_obj + w_marg_ce * b_scaled_ce
                if w_ce == 0.0:
                    marg_kl_acc_logits.append(b_logits.detach())
                    marg_kl_acc_targets.append(b_targets.detach())

            if profile_chunks:
                sync_device(device)
            t1 = time.perf_counter()
            chunk_obj.backward()
            if profile_chunks:
                sync_device(device)
            t2 = time.perf_counter()

            fwd_sec += t1 - t0
            bwd_sec += t2 - t1
            del chunk_logits, chunk_log_probs, chunk_obj, encoded_chunk
            active_bar.update(1)

        # 2b. Oversized blocks (`len(block) > micro_chunk`): 1-pass chunked CE when w_r2 == 0, exact 2-pass otherwise
        for block in oversized_r2_blocks:
            encoded_block = encode_batch_views_soft(model, list(block.items), rng)
            b_len = len(block.items)
            sub_slices = [(s, min(s + micro_chunk, b_len)) for s in range(0, b_len, micro_chunk)]
            b_weights = block.weights_t.to(device=device, non_blocking=True)
            b_deltas = block.human_deltas_t.to(device=device, non_blocking=True)
            b_targets = block.target_probs_t.to(device=device, non_blocking=True)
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
                        marg_kl_acc_logits.append(full_b_logits.detach())
                        marg_kl_acc_targets.append(b_targets.detach())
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
                    marg_kl_acc_logits.append(full_b_logits.detach())
                    marg_kl_acc_targets.append(b_targets.detach())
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
                ce_loss_t, train_kl_t = compute_ce_nats_and_kl_bits_tensors(
                    torch.cat(marg_kl_acc_logits, dim=0),
                    torch.cat(marg_kl_acc_targets, dim=0),
                )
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
    het_r2_table: HetR2Table,
    *,
    q_batches_by_qid: Mapping[str, int],
    profile_chunks: bool = False,
) -> Callable[
    [object, list[dict], int, str, random.Random, HtmlProgress | NullProgress | None],
    tuple[float, dict[str, float]],
]:
    """Bind `(loss_config, het_r2_table, q_batches_by_qid)` into a drop-in `step_fn` for `run_marginal_training`."""
    if not isinstance(loss_config, HetR2LossConfig):
        raise TypeError(f"Expected HetR2LossConfig, got {type(loss_config).__name__}")
    if not isinstance(het_r2_table, HetR2Table):
        raise TypeError(f"Expected HetR2Table, got {type(het_r2_table).__name__}")
    if not isinstance(profile_chunks, bool):
        raise TypeError(f"profile_chunks must be bool, got {profile_chunks!r}")
    prepared = _prepare_het_r2_step(loss_config, het_r2_table, q_batches_by_qid)

    def _step_fn(
        model,
        sample_items: list[dict],
        micro_chunk: int,
        device: str,
        rng: random.Random,
        chunk_bar: HtmlProgress | NullProgress | None = None,
    ) -> tuple[float, dict[str, float]]:
        return het_r2_loss_step(
            model,
            sample_items,
            micro_chunk,
            device,
            rng,
            loss_config=loss_config,
            het_r2_table=het_r2_table,
            q_batches_by_qid=prepared.q_batches_map,
            chunk_bar=chunk_bar,
            profile_chunks=profile_chunks,
            _prepared=prepared,
        )

    return _step_fn
