"""Direct heterogeneity R^2 (`R2_het_avg`) training loss as a standalone plugin for JMR trainers.

Implements an exact, unbiased differentiable loss matching the locked evaluation metric in
`src/het_metrics.py` (`manuscript/jmr/metrics.md`), designed as a drop-in `step_fn` for
`src.marginal_trainer.run_marginal_training` alongside `build_question_grouped_epoch_samples`
without modifying any existing loss or trainer module.

Mathematical formulation:
  For each question `q` (with K ordered options, scores `v = [0, 1/(K-1), ..., 1]`, human SD `sigma_q`)
  and demographic attribute `d` with realized levels `g` and population weights `w_{q,g} = n_{q,g} / sum n`:
    delta_hat_{q,g} = (v^T p_{q,g} - sum_{g'} w_{q,g'} v^T p_{q,g'}) / sigma_q
    delta_{q,g}     = (v^T y_{q,g} - sum_{g'} w_{q,g'} v^T y_{q,g'}) / sigma_q
    num(q, d)       = sum_g w_{q,g} (delta_hat_{q,g} - delta_{q,g})^2
    D_d             = sum_{q in Q_d} sum_g w_{q,g} delta_{q,g}^2   (constant over the training set)

  Because `D_d` depends only on human targets, the per-block scaled loss for question `q`
  (which appears in `B_q` batches of a `T = sum_q B_q`-step epoch, has `A_q` valid attributes out
  of `A` total, and evaluates `s_q` sampled attributes per step) is
    block_scale(q, d) = (T / (B_q * A * D_d_eff)) * (A_q / s_q)
    L_r2_step(q)      = sum_{d in S_q} block_scale(q, d) * num(q, d)
  which yields an exact, unbiased epoch-mean gradient of `1 - R2_het_avg` when `den_mode="exact"`
  (`D_d_eff = D_d`), even with unequal per-question batch counts `B_q` or partial attribute coverage:
    (1 / T) * sum_{t=1}^T E[L_r2_step(q_t)] == 1 - R2_het_avg
  (1.0 at the grand-mean baseline R2_het=0, 0.0 at perfect heterogeneity recovery R2_het=1).

Combined objective on each same-question training step for question `q`:
  L_total = w_ce * L_ce(multi-trait k-marginal batch)
          + w_r2 * L_r2_step(q)
          + w_marginal_ce * L_ce(1-trait blocks in S_q)

Block-grouped micro-chunking keeps complete `(q, d)` blocks together inside one micro-chunk whenever
`len(block) <= micro_chunk` (exact 1-pass autograd) and falls back to exact 2-pass linear-surrogate
backpropagation if any attribute has more realized levels than `micro_chunk`.
"""

from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
import math
import random
import time
from typing import Literal

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F

from data.base import _resolve_country_col, build_long_records, validate_persona_columns
from data.persona_spec import DEFAULT_SPEC_PATH, load_persona_spec
from src.config import TrainConfig
from src.contrast_loss import (
    TARGET_TOLERANCE,
    _balanced_chunk_sizes,
    _group_dataset_items_by_qid,
    encode_batch_views_soft,
    forward_encoded_chunk_logits,
    validate_simplex_targets,
)
from src.display import HtmlProgress, NullProgress
from src.het_metrics import PROB_SUM_TOLERANCE, compute_het_metrics, option_score_vector
from src.validation import sync_device

DenMode = Literal["exact", "floored", "pooled"]
VALID_DEN_MODES: tuple[str, ...] = ("exact", "floored", "pooled")


@dataclass(frozen=True)
class HetR2LossConfig:
    """Validated configuration for combined Marginal CE + direct `R2_het` optimization."""

    w_ce: float = 1.0
    w_r2: float = 1.0
    w_marginal_ce: float = 0.0
    den_mode: DenMode = "exact"
    min_attr_den_ratio: float = 0.25
    attrs_per_step: int | None = None

    def __post_init__(self) -> None:
        for name, val in (
            ("w_ce", self.w_ce),
            ("w_r2", self.w_r2),
            ("w_marginal_ce", self.w_marginal_ce),
        ):
            if not math.isfinite(val) or val < 0.0:
                raise ValueError(f"{name} must be finite and >= 0, got {val!r}")
        if self.w_ce == 0.0 and self.w_r2 == 0.0 and self.w_marginal_ce == 0.0:
            raise ValueError("At least one of w_ce, w_r2, or w_marginal_ce must be > 0")
        if self.den_mode not in VALID_DEN_MODES:
            raise ValueError(f"den_mode must be one of {VALID_DEN_MODES}, got {self.den_mode!r}")
        if not math.isfinite(self.min_attr_den_ratio) or self.min_attr_den_ratio <= 0.0 or self.min_attr_den_ratio > 1.0:
            raise ValueError(f"min_attr_den_ratio must be in (0, 1], got {self.min_attr_den_ratio!r}")
        if self.attrs_per_step is not None:
            if isinstance(self.attrs_per_step, bool) or not isinstance(self.attrs_per_step, int) or self.attrs_per_step < 1:
                raise ValueError(f"attrs_per_step must be None or an int >= 1, got {self.attrs_per_step!r}")

    def as_dict(self) -> dict[str, float | int | str | None]:
        """Serialize configuration to JSON-ready form for `run_metadata` resume identity."""
        return {
            "loss_type": "het_r2",
            "w_ce": float(self.w_ce),
            "w_r2": float(self.w_r2),
            "w_marginal_ce": float(self.w_marginal_ce),
            "den_mode": str(self.den_mode),
            "min_attr_den_ratio": float(self.min_attr_den_ratio),
            "attrs_per_step": self.attrs_per_step,
        }


@dataclass(frozen=True)
class HetR2Block:
    """One complete `(qid, attribute)` 1-trait marginal block ready for exact `R2_het` backprop."""

    qid: str
    attribute: str
    levels: tuple[str, ...]
    num_options: int
    sigma_q: float
    option_scores: np.ndarray
    weights: np.ndarray
    n_respondents: np.ndarray
    target_probs: np.ndarray
    human_deltas: np.ndarray
    human_den: float
    items: tuple[dict, ...]


@dataclass(frozen=True)
class HetR2Table:
    """Precomputed full-N 1-trait marginal blocks and constant attribute denominators `D_d`."""

    dataset_name: str
    attributes: tuple[str, ...]
    include_country: bool
    blocks_by_qid: Mapping[str, tuple[HetR2Block, ...]]
    attr_denominators: Mapping[str, float]
    attr_question_counts: Mapping[str, int]

    def effective_denominators(
        self,
        *,
        den_mode: DenMode,
        min_attr_den_ratio: float = 0.25,
    ) -> dict[str, float]:
        """Return effective denominator `D_d_eff` per attribute for the chosen weighting mode."""
        if den_mode not in VALID_DEN_MODES:
            raise ValueError(f"den_mode must be one of {VALID_DEN_MODES}, got {den_mode!r}")
        raw_dens = {attr: float(self.attr_denominators[attr]) for attr in self.attributes}
        if den_mode == "exact":
            return raw_dens
        if den_mode == "pooled":
            mean_den = float(np.mean(list(raw_dens.values())))
            return {attr: mean_den for attr in self.attributes}
        # den_mode == "floored": cap inverse-denominator amplification on low-signal attributes
        median_den = float(np.median(list(raw_dens.values())))
        floor_den = float(min_attr_den_ratio) * median_den
        return {attr: max(den, floor_den) for attr, den in raw_dens.items()}

    def summary_frame(self) -> pd.DataFrame:
        """Summarize question counts, block counts, and pooled human signal `D_d` per attribute."""
        rows = []
        for attr in self.attributes:
            blocks = [b for q_blocks in self.blocks_by_qid.values() for b in q_blocks if b.attribute == attr]
            rows.append(
                {
                    "attribute": attr,
                    "n_questions": int(self.attr_question_counts[attr]),
                    "n_cells": int(sum(len(b.levels) for b in blocks)),
                    "D_d": float(self.attr_denominators[attr]),
                    "mean_den_per_q": float(self.attr_denominators[attr]) / int(self.attr_question_counts[attr]),
                }
            )
        return pd.DataFrame(rows).set_index("attribute")


def build_het_r2_table(
    raw_df: pd.DataFrame,
    *,
    dataset_name: str,
    attributes: Sequence[str],
    include_country: bool,
    min_level_n: int = 1,
) -> HetR2Table:
    """Build exact full-N 1-trait `(qid, attribute)` marginal blocks and pooled denominators `D_d`.

    Parameters
    ----------
    raw_df:
        Respondent-level training DataFrame containing `qid`, `v`, `type`, `question`, `option_codes`,
        `option_texts`, `answer_code`, and every column in `attributes` (matching the schema used
        to build `MarginalLookup` and `train_items`).
    dataset_name:
        Canonical training dataset key (e.g. `"hints7_train80"`).
    attributes:
        Demographic attributes whose 1-trait heterogeneity `R2_het(d)` will be directly optimized.
    include_country:
        Whether prompts include the respondent's country attribute (must match `TrainConfig.include_country`).
    min_level_n:
        Minimum respondent count per `(qid, attribute, level)` cell (default `1` keeps every realized
        level; raising e.g. to `20` skips ultra-rare multi-select combinations such as `n=1` race pairs).
    """
    attr_tuple = tuple(str(a) for a in attributes)
    if not attr_tuple:
        raise ValueError("attributes must be non-empty")
    if isinstance(min_level_n, bool) or not isinstance(min_level_n, int) or min_level_n < 1:
        raise ValueError(f"min_level_n must be an int >= 1, got {min_level_n!r}")
    required_cols = ("qid", "v", "type", "question", "option_codes", "option_texts", "answer_code", *attr_tuple)
    missing_cols = [col for col in required_cols if col not in raw_df.columns]
    if missing_cols:
        raise KeyError(f"{dataset_name}: raw_df is missing required columns: {missing_cols}")
    if raw_df.empty:
        raise ValueError(f"{dataset_name}: raw_df must be non-empty")
    if raw_df["answer_code"].isna().any():
        raise ValueError(f"{dataset_name}: raw_df contains {int(raw_df['answer_code'].isna().sum())} NaN answer_code rows")
    has_option_descs = "option_descriptions" in raw_df.columns
    country_col = _resolve_country_col(raw_df.columns) if include_country else None
    if include_country and country_col is None:
        raise KeyError(f"{dataset_name}: include_country=True requires a country column ('country' or 'c_alphan')")

    persona_specs = load_persona_spec(DEFAULT_SPEC_PATH)
    validate_persona_columns(raw_df, attr_tuple, spec=persona_specs)

    # 1. Aggregate exact 1-trait subgroup marginals across all respondents per (qid, attribute)
    marginal_rows: list[dict[str, object]] = []
    block_specs: list[tuple[str, str, tuple[str, ...], int, float, np.ndarray, np.ndarray, np.ndarray, np.ndarray, float]] = []

    for qid, q_df in raw_df.groupby("qid", sort=False):
        qid_str = str(qid)
        first = q_df.iloc[0]
        v_value = str(first["v"])
        q_type = str(first["type"])
        question = str(first["question"])
        option_codes = [int(c) for c in first["option_codes"]]
        option_texts = [str(t) for t in first["option_texts"]]
        option_descs = first["option_descriptions"] if has_option_descs else None
        num_options = len(option_codes)
        if num_options != len(option_texts) or num_options < 2:
            raise ValueError(f"{qid_str}: invalid option arrays ({num_options} codes, {len(option_texts)} texts)")

        code_to_idx = {code: idx for idx, code in enumerate(option_codes)}
        ans_idx = q_df["answer_code"].astype(int).map(code_to_idx)
        if ans_idx.isna().any():
            bad_codes = sorted(set(q_df["answer_code"].astype(int).unique()) - set(option_codes))
            raise ValueError(f"{qid_str}: answer_code values {bad_codes} not in option_codes {option_codes}")
        ans_idx_arr = ans_idx.to_numpy(dtype=np.int64)

        scores = option_score_vector(num_options)
        sigma_q = float(np.std(scores[ans_idx_arr], ddof=0))
        if sigma_q <= 0.0:
            raise ValueError(f"{qid_str}: zero human response variance (sigma_q=0)")

        for attr in attr_tuple:
            col_vals = q_df[attr]
            valid_mask = col_vals.notna().to_numpy()
            if not np.any(valid_mask):
                continue
            attr_str = col_vals.to_numpy()[valid_mask].astype(str)
            attr_ans = ans_idx_arr[valid_mask]
            realized_set = set(pd.unique(attr_str).tolist())
            canonical_levels = [lvl for lvl in persona_specs[attr].levels if lvl in realized_set]
            # Multi-select attributes (e.g. HINTS 7 race) can hold "; "-joined canonical levels
            if persona_specs[attr].multi_select:
                extra_multi = sorted(realized_set - set(canonical_levels))
                candidate_levels = [*canonical_levels, *extra_multi]
            else:
                candidate_levels = canonical_levels

            ordered_levels = tuple(
                lvl for lvl in candidate_levels if int(np.count_nonzero(attr_str == lvl)) >= min_level_n
            )
            if len(ordered_levels) < 2:
                continue

            level_counts: list[int] = []
            level_probs: list[np.ndarray] = []
            for level in ordered_levels:
                lvl_ans = attr_ans[attr_str == level]
                n_resp = int(len(lvl_ans))
                counts = np.bincount(lvl_ans, minlength=num_options).astype(np.float64)
                probs = counts / float(n_resp)
                if abs(float(probs.sum()) - 1.0) > PROB_SUM_TOLERANCE:
                    raise ValueError(f"{qid_str} {attr}={level}: probs sum to {float(probs.sum()):.6f}")
                level_counts.append(n_resp)
                level_probs.append(probs)

                row: dict[str, object] = {
                    "CASEID": f"{dataset_name}/{qid_str}/{attr}/{level}",
                    "qid": qid_str,
                    "v": v_value,
                    "type": q_type,
                    "question": question,
                    "option_codes": option_codes,
                    "option_texts": option_texts,
                    "target_probs": probs,
                }
                if has_option_descs:
                    row["option_descriptions"] = option_descs
                if include_country:
                    assert country_col is not None
                    countries = q_df[country_col].dropna().astype(str).unique().tolist()
                    if len(countries) != 1:
                        raise ValueError(f"{qid_str}: expected single country with include_country=True, got {countries}")
                    row[country_col] = countries[0]
                for col_attr in attr_tuple:
                    row[col_attr] = level if col_attr == attr else None
                marginal_rows.append(row)

            n_arr = np.asarray(level_counts, dtype=np.int64)
            w_arr = n_arr.astype(np.float64) / float(n_arr.sum())
            p_mat = np.stack(level_probs, axis=0)
            mu_h = p_mat @ scores
            delta_h = (mu_h - float(np.dot(w_arr, mu_h))) / sigma_q
            human_den = float(np.dot(w_arr, delta_h ** 2))
            block_specs.append(
                (qid_str, attr, ordered_levels, num_options, sigma_q, scores, w_arr, n_arr, p_mat, human_den)
            )

    if not block_specs:
        raise ValueError(f"{dataset_name}: built zero valid (qid, attribute) blocks")

    # 2. Convert 1-trait rows into standard single-question items compatible with `encode_batch_views_soft`
    marg_df = pd.DataFrame(marginal_rows)
    records = build_long_records(
        marg_df,
        persona_cols=list(attr_tuple),
        include_country=include_country,
        year=dataset_name,
        human_dist_col="target_probs",
    )
    if len(records) != len(marg_df):
        raise AssertionError(f"{dataset_name}: record count {len(records)} != marginal row count {len(marg_df)}")

    items_all: list[dict] = []
    for rec in records:
        target = torch.tensor(np.asarray(rec["human_dist"], dtype=np.float64), dtype=torch.float64)
        items_all.append(
            {
                "dataset": dataset_name,
                "caseid": str(rec["CASEID"]),
                "qids": [str(rec["qid"])],
                "num_options": [int(len(rec["option_texts"]))],
                "record": rec,
                "y_flat": target,
            }
        )

    # 3. Slice items back into typed `HetR2Block` instances and accumulate exact pooled denominators D_d
    blocks_by_qid_mut: dict[str, list[HetR2Block]] = {}
    attr_dens: dict[str, float] = {attr: 0.0 for attr in attr_tuple}
    attr_q_counts: dict[str, int] = {attr: 0 for attr in attr_tuple}

    cursor = 0
    for qid_str, attr, ordered_levels, num_options, sigma_q, scores, w_arr, n_arr, p_mat, human_den in block_specs:
        n_levels = len(ordered_levels)
        block_items = tuple(items_all[cursor : cursor + n_levels])
        cursor += n_levels
        for item, expected_level in zip(block_items, ordered_levels, strict=True):
            if str(item["record"]["qid"]) != qid_str or item["record"]["personas"] != {attr: expected_level}:
                raise AssertionError(
                    f"{dataset_name}: misaligned 1-trait item for ({qid_str}, {attr}={expected_level})"
                )
        mu_h = p_mat @ scores
        delta_h = (mu_h - float(np.dot(w_arr, mu_h))) / sigma_q
        block = HetR2Block(
            qid=qid_str,
            attribute=attr,
            levels=ordered_levels,
            num_options=num_options,
            sigma_q=sigma_q,
            option_scores=scores,
            weights=w_arr,
            n_respondents=n_arr,
            target_probs=p_mat,
            human_deltas=delta_h,
            human_den=human_den,
            items=block_items,
        )
        blocks_by_qid_mut.setdefault(qid_str, []).append(block)
        attr_dens[attr] += human_den
        attr_q_counts[attr] += 1

    if cursor != len(items_all):
        raise AssertionError(f"{dataset_name}: consumed {cursor} items out of {len(items_all)}")

    for attr in attr_tuple:
        if attr_q_counts[attr] < 1:
            raise ValueError(f"{dataset_name}: attribute {attr!r} had zero valid blocks")
        if attr_dens[attr] <= 0.0:
            raise ValueError(f"{dataset_name}: attribute {attr!r} has zero pooled human signal (D_d=0)")

    blocks_by_qid = {qid: tuple(blocks) for qid, blocks in blocks_by_qid_mut.items()}
    return HetR2Table(
        dataset_name=dataset_name,
        attributes=attr_tuple,
        include_country=bool(include_country),
        blocks_by_qid=blocks_by_qid,
        attr_denominators=attr_dens,
        attr_question_counts=attr_q_counts,
    )


# ---------------------------------------------------------------- exact per-block R2_het loss & gradient


def compute_block_het_r2_loss(
    logits: torch.Tensor,
    *,
    option_scores: torch.Tensor,
    weights: torch.Tensor,
    human_deltas: torch.Tensor,
    sigma_q: float,
    block_scale: float,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Compute scaled block heterogeneity loss and exact analytical gradient `d L / d probs`.

    Parameters
    ----------
    logits:
        `(G, K)` float64 option logits for the `G >= 2` demographic levels of one `(qid, attribute)` block.
    option_scores:
        `(K,)` float64 ordinal option scores `[0, 1/(K-1), ..., 1]`.
    weights:
        `(G,)` float64 population weights summing to 1.
    human_deltas:
        `(G,)` float64 centered human shifts `(mu_h - bar(mu_h)) / sigma_q`.
    sigma_q:
        Positive question-level human response SD.
    block_scale:
        Scalar multiplier `(Q_d / D_d_eff) / |S_q|` scaling this block's numerator into the `1 - R2_het_avg` loss.

    Returns
    -------
    scaled_loss:
        Scalar float64 tensor `block_scale * sum_g w_g (delta_hat_g - delta_g)^2`.
    d_loss_d_probs:
        `(G, K)` detached float64 tensor giving the exact analytical derivative `d(scaled_loss)/d(probs)`.
    """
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

    # Analytical gradient w.r.t. probs (used only by the 2-pass fallback when len(block) > micro_chunk):
    #   dL/d(delta_hat_g) = 2 * block_scale * w_g * residual_g
    #   dL/d(mu_hat_g)    = (2 * block_scale / sigma_q) * w_g * (residual_g - sum_j w_j residual_j)
    #   dL/d(p_{g,k})     = dL/d(mu_hat_g) * v_k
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


def _validate_same_question_batch(sample_items: Sequence[dict]) -> tuple[str, int]:
    """Validate `sample_items` is a non-empty single-question batch and return `(qid, num_options)`."""
    if not sample_items:
        raise ValueError("sample_items must be non-empty")
    first_qids = sample_items[0]["qids"]
    first_num_options = sample_items[0]["num_options"]
    if len(first_qids) != 1 or len(first_num_options) != 1:
        raise ValueError(f"Expected single-question items, got qids={first_qids!r}")
    shared_qid = str(first_qids[0])
    num_options = int(first_num_options[0])
    for idx, item in enumerate(sample_items[1:], start=1):
        if len(item["qids"]) != 1 or str(item["qids"][0]) != shared_qid:
            raise ValueError(f"Same-question batch violated at index {idx}: {item['qids']!r} != [{shared_qid!r}]")
        if len(item["num_options"]) != 1 or int(item["num_options"][0]) != num_options:
            raise ValueError(f"Option count mismatch at index {idx}: {item['num_options']!r} != [{num_options}]")
    return shared_qid, num_options


def _compute_ce_kl_bits(logits: torch.Tensor, targets: torch.Tensor) -> tuple[float, float]:
    """Compute mean cross-entropy (nats) and KL(target || model) in bits on detached float64 tensors."""
    log_probs = F.log_softmax(logits, dim=-1)
    ce_nats = float((-(targets * log_probs).sum() / int(logits.shape[0])).item())
    pos = targets > 0.0
    entropy_nats = float((-(targets[pos] * torch.log(targets[pos])).sum() / int(logits.shape[0])).item())
    kl_bits = max(0.0, (ce_nats - entropy_nats) / math.log(2.0))
    return ce_nats, kl_bits


def question_batch_counts(
    items_by_dataset: Mapping[str, list[dict]],
    config: TrainConfig,
    *,
    dataset_name: str,
) -> dict[str, int]:
    """Return exact per-question batch count `B_q` under `build_question_grouped_epoch_samples`."""
    target_batch_size = config.sample_size_by_dataset[dataset_name]
    items_by_qid = _group_dataset_items_by_qid(dataset_name, items_by_dataset[dataset_name])
    return {qid: len(_balanced_chunk_sizes(len(q_items), target_batch_size)) for qid, q_items in items_by_qid.items()}


def _validate_q_batches(
    het_r2_table: HetR2Table,
    q_batches_by_qid: Mapping[str, int] | None,
) -> tuple[dict[str, int], int]:
    """Validate optional per-question batch counts `B_q` and return `(b_q_map, total_epoch_batches)`."""
    if q_batches_by_qid is None:
        uniform = {qid: 1 for qid in het_r2_table.blocks_by_qid}
        return uniform, len(uniform)
    validated: dict[str, int] = {}
    for qid in het_r2_table.blocks_by_qid:
        if qid not in q_batches_by_qid:
            raise KeyError(f"Question {qid!r} in HetR2Table missing from q_batches_by_qid")
        b_q = q_batches_by_qid[qid]
        if isinstance(b_q, bool) or not isinstance(b_q, int) or b_q < 1:
            raise ValueError(f"q_batches_by_qid[{qid!r}] must be an int >= 1, got {b_q!r}")
        validated[qid] = b_q
    return validated, int(sum(validated.values()))


def het_r2_loss_step(
    model,
    sample_items: list[dict],
    micro_chunk: int,
    device: str,
    rng: random.Random,
    *,
    loss_config: HetR2LossConfig,
    het_r2_table: HetR2Table,
    q_batches_by_qid: Mapping[str, int] | None = None,
    chunk_bar: HtmlProgress | NullProgress | None = None,
) -> tuple[float, dict[str, float]]:
    """Exact micro-chunked step for `w_ce * MarginalCE + w_r2 * R2_het_loss + w_marginal_ce * 1TraitCE`.

    Compatible with `src.marginal_trainer.run_marginal_training`'s `step_fn` contract when paired with
    `src.contrast_loss.build_question_grouped_epoch_samples`. Pass `q_batches_by_qid` (from
    `question_batch_counts`) so epoch-averaged gradients weight every question equally even when
    question sample sizes (and thus batches per question `B_q`) vary across the survey.
    """
    if not isinstance(micro_chunk, int) or isinstance(micro_chunk, bool) or micro_chunk < 1:
        raise ValueError(f"micro_chunk must be a positive int, got {micro_chunk!r}")

    qid, num_options = _validate_same_question_batch(sample_items)
    if qid not in het_r2_table.blocks_by_qid:
        raise KeyError(f"Question {qid!r} not found in HetR2Table for {het_r2_table.dataset_name!r}")

    q_batches_map, total_epoch_batches = _validate_q_batches(het_r2_table, q_batches_by_qid)
    q_batches = q_batches_map[qid]

    all_blocks = het_r2_table.blocks_by_qid[qid]
    if loss_config.attrs_per_step is not None and loss_config.attrs_per_step < len(all_blocks):
        selected_blocks = tuple(rng.sample(list(all_blocks), k=loss_config.attrs_per_step))
    else:
        selected_blocks = all_blocks

    eff_dens = het_r2_table.effective_denominators(
        den_mode=loss_config.den_mode,
        min_attr_den_ratio=loss_config.min_attr_den_ratio,
    )
    w_ce = float(loss_config.w_ce)
    w_r2 = float(loss_config.w_r2)
    w_marg_ce = float(loss_config.w_marginal_ce)
    run_r2_stream = (w_r2 > 0.0) or (w_marg_ce > 0.0)

    batch_size = len(sample_items)
    ce_chunk_slices = [(s, min(s + micro_chunk, batch_size)) for s in range(0, batch_size, micro_chunk)]
    one_pass_r2_chunks, oversized_r2_blocks = (
        _pack_blocks_into_chunks(selected_blocks, micro_chunk) if run_r2_stream else ([], [])
    )
    oversized_chunk_ops = sum(2 * math.ceil(len(b.items) / micro_chunk) for b in oversized_r2_blocks)
    total_bar_steps = (len(ce_chunk_slices) if w_ce > 0.0 else 0) + len(one_pass_r2_chunks) + oversized_chunk_ops

    active_bar = chunk_bar if chunk_bar is not None else NullProgress()
    active_bar.reset(total=max(1, total_bar_steps))
    active_bar.set_description("het-r2 (forward + backward)")

    sync_device(device)
    step_start = time.perf_counter()
    fwd_sec = 0.0
    bwd_sec = 0.0

    # 1. Stream A: exact 1-pass micro-chunked multi-trait Marginal CE on `sample_items`
    ce_loss = float("nan")
    train_kl = float("nan")
    if w_ce > 0.0:
        encoded_ce_items = encode_batch_views_soft(model, sample_items, rng)
        ce_targets_all = torch.stack(
            [item["y_flat"].to(dtype=torch.float64) for item in sample_items],
            dim=0,
        ).to(device=device, dtype=torch.float64)
        validate_simplex_targets(ce_targets_all)

        detached_ce_logits: list[torch.Tensor] = []
        for start, end in ce_chunk_slices:
            sync_device(device)
            t0 = time.perf_counter()
            chunk_logits = forward_encoded_chunk_logits(model, encoded_ce_items[start:end], num_options, device)
            chunk_log_probs = F.log_softmax(chunk_logits, dim=-1)
            chunk_obj = w_ce * (-(ce_targets_all[start:end] * chunk_log_probs).sum() / batch_size)
            sync_device(device)
            t1 = time.perf_counter()
            chunk_obj.backward()
            sync_device(device)
            t2 = time.perf_counter()

            fwd_sec += t1 - t0
            bwd_sec += t2 - t1
            detached_ce_logits.append(chunk_logits.detach())
            del chunk_logits, chunk_log_probs, chunk_obj
            active_bar.update(1)

        with torch.no_grad():
            ce_loss, train_kl = _compute_ce_kl_bits(torch.cat(detached_ce_logits, dim=0), ce_targets_all)
        del detached_ce_logits, ce_targets_all, encoded_ce_items

    # 2. Stream B: exact 1-trait `(qid, attribute)` R2_het loss (+ optional 1-trait soft CE)
    r2_loss = float("nan")
    marginal_ce_loss = float("nan")
    n_r2_cells = int(sum(len(b.items) for b in selected_blocks))
    if run_r2_stream:
        for block in selected_blocks:
            if block.num_options != num_options:
                raise ValueError(
                    f"Block ({block.qid}, {block.attribute}) num_options={block.num_options} != batch {num_options}"
                )
        num_total_attrs = float(len(het_r2_table.attributes))
        # Exact unbiased factor over all T epoch steps (even with unequal B_q and partial attribute coverage A_q <= A):
        #   E_epoch[sum_{d in S_q} block_scale(q, d) * num(q, d)] == (1 / A) * sum_d sum_{q in Q_d} num(q, d) / D_d_eff
        step_attr_factor = (float(total_epoch_batches) / (float(q_batches) * num_total_attrs)) * (
            float(len(all_blocks)) / float(len(selected_blocks))
        )
        option_scores_t = torch.tensor(selected_blocks[0].option_scores, device=device, dtype=torch.float64)
        r2_loss_accum = 0.0
        marg_ce_nll_sum = 0.0
        marg_kl_acc_logits: list[torch.Tensor] = []
        marg_kl_acc_targets: list[torch.Tensor] = []

        # 2a. Fast exact 1-pass chunks: every block sits whole inside one micro-chunk
        for chunk_blocks in one_pass_r2_chunks:
            chunk_items = [item for block in chunk_blocks for item in block.items]
            encoded_chunk = encode_batch_views_soft(model, chunk_items, rng)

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

                b_weights = torch.tensor(block.weights, device=device, dtype=torch.float64)
                b_deltas = torch.tensor(block.human_deltas, device=device, dtype=torch.float64)
                b_targets = torch.tensor(block.target_probs, device=device, dtype=torch.float64)

                block_scale = step_attr_factor / eff_dens[block.attribute]
                b_r2_loss, _ = compute_block_het_r2_loss(
                    b_logits,
                    option_scores=option_scores_t,
                    weights=b_weights,
                    human_deltas=b_deltas,
                    sigma_q=block.sigma_q,
                    block_scale=block_scale,
                )
                r2_loss_accum += float(b_r2_loss.detach().item())
                if w_r2 > 0.0:
                    chunk_obj = chunk_obj + w_r2 * b_r2_loss

                b_nll = -(b_targets * b_log_probs).sum()
                marg_ce_nll_sum += float(b_nll.detach().item())
                if w_marg_ce > 0.0:
                    chunk_obj = chunk_obj + w_marg_ce * (b_nll / float(n_r2_cells))
                if w_ce == 0.0:
                    marg_kl_acc_logits.append(b_logits.detach())
                    marg_kl_acc_targets.append(b_targets.detach())

            sync_device(device)
            t1 = time.perf_counter()
            chunk_obj.backward()
            sync_device(device)
            t2 = time.perf_counter()

            fwd_sec += t1 - t0
            bwd_sec += t2 - t1
            del chunk_logits, chunk_log_probs, chunk_obj, encoded_chunk
            active_bar.update(1)

        # 2b. Exact 2-pass micro-chunked fallback for any oversized block (`len(block) > micro_chunk`)
        for block in oversized_r2_blocks:
            encoded_block = encode_batch_views_soft(model, list(block.items), rng)
            b_len = len(block.items)
            sub_slices = [(s, min(s + micro_chunk, b_len)) for s in range(0, b_len, micro_chunk)]
            b_weights = torch.tensor(block.weights, device=device, dtype=torch.float64)
            b_deltas = torch.tensor(block.human_deltas, device=device, dtype=torch.float64)
            b_targets = torch.tensor(block.target_probs, device=device, dtype=torch.float64)

            cpu_rng_state = torch.get_rng_state()
            cuda_rng_state = torch.cuda.get_rng_state() if device == "cuda" else None

            pass1_parts: list[torch.Tensor] = []
            with torch.no_grad():
                for start, end in sub_slices:
                    sync_device(device)
                    t0 = time.perf_counter()
                    sub_logits = forward_encoded_chunk_logits(model, encoded_block[start:end], num_options, device)
                    sync_device(device)
                    fwd_sec += time.perf_counter() - t0
                    pass1_parts.append(sub_logits)
                    active_bar.update(1)

                full_b_logits = torch.cat(pass1_parts, dim=0)
                block_scale = step_attr_factor / eff_dens[block.attribute]
                b_r2_loss, d_r2_d_probs = compute_block_het_r2_loss(
                    full_b_logits,
                    option_scores=option_scores_t,
                    weights=b_weights,
                    human_deltas=b_deltas,
                    sigma_q=block.sigma_q,
                    block_scale=block_scale,
                )
                r2_loss_accum += float(b_r2_loss.item())
                full_b_log_probs = F.log_softmax(full_b_logits, dim=-1)
                marg_ce_nll_sum += float((-(b_targets * full_b_log_probs).sum()).item())
                if w_ce == 0.0:
                    marg_kl_acc_logits.append(full_b_logits.detach())
                    marg_kl_acc_targets.append(b_targets.detach())
                g_probs = w_r2 * d_r2_d_probs
                del pass1_parts, full_b_logits, full_b_log_probs, d_r2_d_probs

            torch.set_rng_state(cpu_rng_state)
            if cuda_rng_state is not None:
                torch.cuda.set_rng_state(cuda_rng_state)

            for start, end in sub_slices:
                sync_device(device)
                t0 = time.perf_counter()
                sub_logits = forward_encoded_chunk_logits(model, encoded_block[start:end], num_options, device)
                sub_log_probs = F.log_softmax(sub_logits, dim=-1)
                sub_probs = sub_log_probs.exp()
                sub_obj = (sub_probs * g_probs[start:end]).sum()
                if w_marg_ce > 0.0:
                    sub_obj = sub_obj + w_marg_ce * (-(b_targets[start:end] * sub_log_probs).sum() / float(n_r2_cells))
                sync_device(device)
                t1 = time.perf_counter()
                sub_obj.backward()
                sync_device(device)
                t2 = time.perf_counter()

                fwd_sec += t1 - t0
                bwd_sec += t2 - t1
                del sub_logits, sub_log_probs, sub_probs, sub_obj
                active_bar.update(1)

        r2_loss = float(r2_loss_accum)
        marginal_ce_loss = marg_ce_nll_sum / float(n_r2_cells)
        if w_ce == 0.0:
            with torch.no_grad():
                ce_loss, train_kl = _compute_ce_kl_bits(
                    torch.cat(marg_kl_acc_logits, dim=0),
                    torch.cat(marg_kl_acc_targets, dim=0),
                )

    total_loss = (
        (0.0 if w_ce == 0.0 else w_ce * ce_loss)
        + (0.0 if w_r2 == 0.0 else w_r2 * r2_loss)
        + (0.0 if w_marg_ce == 0.0 else w_marg_ce * marginal_ce_loss)
    )
    if not (math.isfinite(ce_loss) and math.isfinite(train_kl) and math.isfinite(total_loss)):
        raise ValueError(f"Non-finite loss: ce={ce_loss}, kl={train_kl}, total={total_loss}")
    if run_r2_stream and not (math.isfinite(r2_loss) and math.isfinite(marginal_ce_loss)):
        raise ValueError(f"Non-finite R2 stream loss: r2_loss={r2_loss}, marginal_ce_loss={marginal_ce_loss}")

    sync_device(device)
    total_ms = (time.perf_counter() - step_start) * 1000.0
    step_info = {
        "fwd_ms": fwd_sec * 1000.0,
        "bwd_ms": bwd_sec * 1000.0,
        "total_ms": total_ms,
        "train_kl": train_kl,
        "r2_loss": r2_loss,
        "train_r2_est": (1.0 - r2_loss) if math.isfinite(r2_loss) else float("nan"),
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
    q_batches_by_qid: Mapping[str, int] | None = None,
) -> Callable[
    [object, list[dict], int, str, random.Random, HtmlProgress | NullProgress | None],
    tuple[float, dict[str, float]],
]:
    """Bind `(loss_config, het_r2_table, q_batches_by_qid)` into a drop-in `step_fn` for `run_marginal_training`."""
    if not isinstance(loss_config, HetR2LossConfig):
        raise TypeError(f"Expected HetR2LossConfig, got {type(loss_config).__name__}")
    if not isinstance(het_r2_table, HetR2Table):
        raise TypeError(f"Expected HetR2Table, got {type(het_r2_table).__name__}")
    validated_q_batches, _ = _validate_q_batches(het_r2_table, q_batches_by_qid)
    bound_q_batches = validated_q_batches if q_batches_by_qid is not None else None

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
            q_batches_by_qid=bound_q_batches,
            chunk_bar=chunk_bar,
        )

    return _step_fn


# ---------------------------------------------------------------- CPU mathematical verification


def verify_het_r2_loss_exact(
    *,
    num_questions: int = 4,
    num_levels_per_attr: tuple[int, ...] = (2, 5, 6),
    num_options: int = 4,
    w_r2: float = 1.5,
    w_marg_ce: float = 0.5,
    micro_chunk: int = 3,
    tol: float = 1e-11,
    seed: int = 0,
) -> dict[str, float]:
    """Verify on CPU: (1) epoch-mean `L_r2 == 1 - R2_het_avg` under unequal `B_q` and partial attribute
    coverage (`|Q_d| < Q`), and (2) 1-pass and 2-pass micro-chunked gradients match autograd.

    Uses `micro_chunk=3` with attributes of sizes `(2, 5, 6)` so both the 1-pass block path (`len <= 3`)
    and the 2-pass oversized-block fallback (`len > 3`) are exercised in one check.
    """
    gen = torch.Generator(device="cpu").manual_seed(seed)
    scores_np = option_score_vector(num_options)
    scores_t = torch.tensor(scores_np, dtype=torch.float64)
    attr_names = [f"attr_{i}" for i in range(len(num_levels_per_attr))]

    # 1. Generate synthetic multi-question, multi-attribute dataset with unequal B_q and partial coverage
    hidden_dim = 6
    x_by_block: dict[tuple[int, str], torch.Tensor] = {}
    meta_by_block: dict[tuple[int, str], tuple[np.ndarray, np.ndarray, np.ndarray, float]] = {}
    attrs_by_q: dict[int, list[str]] = {q_idx: [] for q_idx in range(num_questions)}
    attr_dens = {a: 0.0 for a in attr_names}
    q_batches = {q_idx: 1 + (2 * q_idx) % 5 for q_idx in range(num_questions)}
    total_epoch_batches = sum(q_batches.values())

    for q_idx in range(num_questions):
        sigma_q = float(0.2 + 0.1 * (q_idx % 3))
        for attr_idx, (attr, g_size) in enumerate(zip(attr_names, num_levels_per_attr, strict=True)):
            # Drop one attribute on q_idx=0 (when >= 2 questions and >= 2 attrs) to verify partial coverage |Q_d| < Q
            if q_idx == 0 and attr_idx == 0 and num_questions >= 2 and len(attr_names) >= 2:
                continue
            x = torch.randn((g_size, hidden_dim), generator=gen, dtype=torch.float64)
            counts = torch.randint(40, 250, (g_size,), generator=gen).numpy().astype(np.int64)
            weights = counts.astype(np.float64) / float(counts.sum())
            raw_t = torch.randn((g_size, num_options), generator=gen, dtype=torch.float64)
            targets = F.softmax(raw_t, dim=-1).numpy()
            mu_h = targets @ scores_np
            deltas = (mu_h - float(np.dot(weights, mu_h))) / sigma_q
            attr_dens[attr] += float(np.dot(weights, deltas ** 2))
            x_by_block[(q_idx, attr)] = x
            meta_by_block[(q_idx, attr)] = (counts, weights, targets, sigma_q)
            attrs_by_q[q_idx].append(attr)

    # 2. Naive full-epoch autograd reference across all T = sum_q B_q steps
    weight_ref = torch.randn((hidden_dim, num_options), generator=gen, dtype=torch.float64, requires_grad=True)
    bias_ref = torch.randn((num_options,), generator=gen, dtype=torch.float64, requires_grad=True)

    pred_rows: list[dict[str, object]] = []
    ref_r2_sum = torch.zeros((), dtype=torch.float64)
    ref_ce_sum = torch.zeros((), dtype=torch.float64)
    total_cells = sum(len(meta_by_block[(q_idx, attr)][0]) for q_idx in range(num_questions) for attr in attrs_by_q[q_idx])
    num_total_attrs = float(len(attr_names))

    for q_idx in range(num_questions):
        b_q = q_batches[q_idx]
        step_attr_factor = float(total_epoch_batches) / (float(b_q) * num_total_attrs)
        for attr in attrs_by_q[q_idx]:
            counts, weights, targets, sigma_q = meta_by_block[(q_idx, attr)]
            logits = x_by_block[(q_idx, attr)] @ weight_ref + bias_ref
            probs = F.softmax(logits, dim=-1)
            log_probs = F.log_softmax(logits, dim=-1)

            w_t = torch.tensor(weights, dtype=torch.float64)
            t_t = torch.tensor(targets, dtype=torch.float64)
            mu_h = targets @ scores_np
            d_t = torch.tensor((mu_h - float(np.dot(weights, mu_h))) / sigma_q, dtype=torch.float64)

            scale = step_attr_factor / attr_dens[attr]
            b_loss, _ = compute_block_het_r2_loss(
                logits,
                option_scores=scores_t,
                weights=w_t,
                human_deltas=d_t,
                sigma_q=sigma_q,
                block_scale=scale,
            )
            # Question q appears b_q times in the T-step epoch; mean over epoch steps multiplies by b_q / T
            ref_r2_sum = ref_r2_sum + b_loss * (float(b_q) / float(total_epoch_batches))
            ref_ce_sum = ref_ce_sum + (-(t_t * log_probs).sum()) / float(total_cells)

            p_np = probs.detach().numpy()
            for lvl_idx in range(len(counts)):
                pred_rows.append(
                    {
                        "qid": f"q{q_idx}",
                        "attribute": attr,
                        "level": f"lvl_{lvl_idx}",
                        "n_respondents": int(counts[lvl_idx]),
                        "sigma_q": sigma_q,
                        "human_probs": targets[lvl_idx],
                        "model_probs": p_np[lvl_idx],
                    }
                )

    het_summary, _ = compute_het_metrics(pd.DataFrame(pred_rows), attributes=attr_names)
    expected_one_minus_r2 = 1.0 - float(het_summary["R2_het_avg"])
    loss_parity_diff = abs(float(ref_r2_sum.item()) - expected_one_minus_r2)
    if loss_parity_diff > tol:
        raise AssertionError(
            f"epoch_mean(L_r2)={float(ref_r2_sum.item()):.12f} != 1 - R2_het_avg={expected_one_minus_r2:.12f}"
        )

    ref_total = w_r2 * ref_r2_sum + w_marg_ce * ref_ce_sum
    ref_total.backward()

    # 3. Micro-chunked 1-pass (G <= micro_chunk) + 2-pass surrogate (G > micro_chunk) check
    weight_mc = weight_ref.detach().clone().requires_grad_(True)
    bias_mc = bias_ref.detach().clone().requires_grad_(True)

    for q_idx in range(num_questions):
        b_q = q_batches[q_idx]
        step_attr_factor = float(total_epoch_batches) / (float(b_q) * num_total_attrs)
        for attr in attrs_by_q[q_idx]:
            counts, weights, targets, sigma_q = meta_by_block[(q_idx, attr)]
            x = x_by_block[(q_idx, attr)]
            w_t = torch.tensor(weights, dtype=torch.float64)
            t_t = torch.tensor(targets, dtype=torch.float64)
            mu_h = targets @ scores_np
            d_t = torch.tensor((mu_h - float(np.dot(weights, mu_h))) / sigma_q, dtype=torch.float64)
            scale = (step_attr_factor / attr_dens[attr]) * (float(b_q) / float(total_epoch_batches))

            g_size = len(counts)
            if g_size <= micro_chunk:
                logits = x @ weight_mc + bias_mc
                log_probs = F.log_softmax(logits, dim=-1)
                b_loss, _ = compute_block_het_r2_loss(
                    logits,
                    option_scores=scores_t,
                    weights=w_t,
                    human_deltas=d_t,
                    sigma_q=sigma_q,
                    block_scale=scale,
                )
                obj = w_r2 * b_loss + w_marg_ce * (-(t_t * log_probs).sum() / float(total_cells))
                obj.backward()
            else:
                with torch.no_grad():
                    full_logits = x @ weight_mc + bias_mc
                    _, d_probs = compute_block_het_r2_loss(
                        full_logits,
                        option_scores=scores_t,
                        weights=w_t,
                        human_deltas=d_t,
                        sigma_q=sigma_q,
                        block_scale=scale,
                    )
                    g_probs = w_r2 * d_probs
                for start in range(0, g_size, micro_chunk):
                    end = min(start + micro_chunk, g_size)
                    sub_logits = x[start:end] @ weight_mc + bias_mc
                    sub_log_probs = F.log_softmax(sub_logits, dim=-1)
                    sub_probs = sub_log_probs.exp()
                    sub_obj = (sub_probs * g_probs[start:end]).sum() + w_marg_ce * (
                        -(t_t[start:end] * sub_log_probs).sum() / float(total_cells)
                    )
                    sub_obj.backward()

    max_w_diff = float((weight_ref.grad - weight_mc.grad).abs().max().item())
    max_b_diff = float((bias_ref.grad - bias_mc.grad).abs().max().item())
    if max_w_diff > tol or max_b_diff > tol:
        raise AssertionError(
            f"Micro-chunked het_r2 gradient mismatch: max_w_diff={max_w_diff:.3e}, max_b_diff={max_b_diff:.3e}"
        )
    return {
        "loss_parity_diff": loss_parity_diff,
        "max_weight_grad_diff": max_w_diff,
        "max_bias_grad_diff": max_b_diff,
    }
