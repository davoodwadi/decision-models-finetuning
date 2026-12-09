"""Precomputed full-N 1-trait `(qid, attribute)` marginal blocks and pooled denominators `D_d`."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
import math

import numpy as np
import pandas as pd
import torch

from data.base import build_long_records, option_descs_or_none, resolve_country_col, validate_persona_columns
from data.persona_spec import DEFAULT_SPEC_PATH, load_persona_spec
from src.evaluation.het_metrics import PROB_SUM_TOLERANCE, option_score_vector
from src.losses.het_r2.config import DenMode, VALID_DEN_MODES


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
    option_scores_t: torch.Tensor = field(init=False, repr=False)
    weights_t: torch.Tensor = field(init=False, repr=False)
    human_deltas_t: torch.Tensor = field(init=False, repr=False)
    target_probs_t: torch.Tensor = field(init=False, repr=False)

    def __post_init__(self) -> None:
        # Pre-store contiguous CPU float64 tensors once so inner training loops avoid repeated NumPy conversions
        object.__setattr__(
            self,
            "option_scores_t",
            torch.as_tensor(np.ascontiguousarray(self.option_scores, dtype=np.float64), dtype=torch.float64),
        )
        object.__setattr__(
            self,
            "weights_t",
            torch.as_tensor(np.ascontiguousarray(self.weights, dtype=np.float64), dtype=torch.float64),
        )
        object.__setattr__(
            self,
            "human_deltas_t",
            torch.as_tensor(np.ascontiguousarray(self.human_deltas, dtype=np.float64), dtype=torch.float64),
        )
        object.__setattr__(
            self,
            "target_probs_t",
            torch.as_tensor(np.ascontiguousarray(self.target_probs, dtype=np.float64), dtype=torch.float64),
        )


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
        min_attr_den_ratio: float = 1.0,
    ) -> dict[str, float]:
        """Return effective denominator `D_d_eff` per attribute for the chosen weighting mode."""
        if den_mode not in VALID_DEN_MODES:
            raise ValueError(f"den_mode must be one of {VALID_DEN_MODES}, got {den_mode!r}")
        if (
            isinstance(min_attr_den_ratio, bool)
            or not isinstance(min_attr_den_ratio, (int, float))
            or not math.isfinite(float(min_attr_den_ratio))
            or not (0.0 < float(min_attr_den_ratio) <= 1.0)
        ):
            raise ValueError(
                f"min_attr_den_ratio must be finite in (0, 1], got {min_attr_den_ratio!r}"
            )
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

    def rms_human_shift(self) -> float:
        """Return survey-level RMS human shift `sqrt(mean_d(D_d / |Q_d|))` for gradient-scale normalization."""
        mean_per_q_var = float(
            np.mean(
                [float(self.attr_denominators[attr]) / float(self.attr_question_counts[attr]) for attr in self.attributes]
            )
        )
        if not math.isfinite(mean_per_q_var) or mean_per_q_var <= 0.0:
            raise ValueError(f"{self.dataset_name}: invalid mean per-question human variance {mean_per_q_var!r}")
        return math.sqrt(mean_per_q_var)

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


def _normalize_option_descs(value: object) -> tuple[str | None, ...] | None:
    raw = option_descs_or_none(value)
    if raw is None:
        return None
    return tuple(None if entry is None else str(entry) for entry in raw)


def build_het_r2_table(
    raw_df: pd.DataFrame,
    *,
    dataset_name: str,
    attributes: Sequence[str],
    include_country: bool,
    min_level_n: int = 1,
) -> HetR2Table:
    """Build exact full-N 1-trait `(qid, attribute)` marginal blocks and pooled denominators `D_d`."""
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
    country_col = resolve_country_col(raw_df.columns) if include_country else None
    if include_country:
        if country_col is None:
            raise KeyError(f"{dataset_name}: include_country=True requires a country column ('country' or 'c_alphan')")
        if country_col in attr_tuple:
            raise ValueError(
                f"{dataset_name}: country column {country_col!r} cannot also appear in attributes {attr_tuple!r}"
            )

    persona_specs = load_persona_spec(DEFAULT_SPEC_PATH)
    validate_persona_columns(raw_df, attr_tuple, spec=persona_specs)

    # 1. Aggregate exact 1-trait subgroup marginals across all respondents per (qid, attribute)
    marginal_rows: list[dict[str, object]] = []
    block_specs: list[
        tuple[str, str, tuple[str, ...], int, float, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, float, str | None]
    ] = []

    for qid, q_df in raw_df.groupby("qid", sort=False):
        qid_str = str(qid)
        for col in ("v", "type", "question"):
            if int(q_df[col].nunique(dropna=False)) != 1:
                raise ValueError(f"{qid_str}: inconsistent {col!r} values across rows")
        first = q_df.iloc[0]
        v_value = str(first["v"])
        q_type = str(first["type"])
        question = str(first["question"])
        option_codes = [int(c) for c in first["option_codes"]]
        option_texts = [str(t) for t in first["option_texts"]]
        option_descs = first["option_descriptions"] if has_option_descs else None
        expected_codes = tuple(option_codes)
        if any(tuple(int(c) for c in val) != expected_codes for val in q_df["option_codes"].to_numpy()):
            raise ValueError(f"{qid_str}: inconsistent 'option_codes' across rows")
        expected_texts = tuple(option_texts)
        if any(tuple(str(t) for t in val) != expected_texts for val in q_df["option_texts"].to_numpy()):
            raise ValueError(f"{qid_str}: inconsistent 'option_texts' across rows")
        num_options = len(option_codes)
        if num_options != len(option_texts) or num_options < 2:
            raise ValueError(f"{qid_str}: invalid option arrays ({num_options} codes, {len(option_texts)} texts)")
        if q_type != "score" and num_options != 2:
            raise ValueError(
                f"{qid_str}: R2_het requires binary (num_options=2) or ordinal (type='score') questions, "
                f"got type={q_type!r}, num_options={num_options}"
            )
        if has_option_descs:
            expected_descs = _normalize_option_descs(option_descs)
            if expected_descs is not None and len(expected_descs) != num_options:
                raise ValueError(
                    f"{qid_str}: option_descriptions length {len(expected_descs)} != num_options {num_options}"
                )
            if any(_normalize_option_descs(val) != expected_descs for val in q_df["option_descriptions"].to_numpy()):
                raise ValueError(f"{qid_str}: inconsistent 'option_descriptions' across rows")
        country_val: str | None = None
        if include_country:
            assert country_col is not None
            if q_df[country_col].isna().any():
                n_missing = int(q_df[country_col].isna().sum())
                raise ValueError(
                    f"{qid_str}: found {n_missing} missing {country_col!r} values with include_country=True"
                )
            countries = q_df[country_col].astype(str).unique().tolist()
            # Multi-country surveys must encode country into `qid` upstream so each qid has one sigma_q and B_q
            if len(countries) != 1:
                raise ValueError(f"{qid_str}: expected single country with include_country=True, got {countries}")
            country_val = countries[0]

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

            # ASSUMPTION: training blocks may require min_level_n > 1 (e.g. 20) to drop noisy ultra-rare multi-select
            # cells while evaluation keeps n >= 1; single-select canonical levels on HINTS 7 are nearly unaffected.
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
                    assert country_col is not None and country_val is not None
                    row[country_col] = country_val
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
                (qid_str, attr, ordered_levels, num_options, sigma_q, scores, w_arr, n_arr, p_mat, delta_h, human_den, country_val)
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
    for (
        qid_str,
        attr,
        ordered_levels,
        num_options,
        sigma_q,
        scores,
        w_arr,
        n_arr,
        p_mat,
        delta_h,
        human_den,
        country_val,
    ) in block_specs:
        n_levels = len(ordered_levels)
        block_items = tuple(items_all[cursor : cursor + n_levels])
        cursor += n_levels
        for item, expected_level in zip(block_items, ordered_levels, strict=True):
            if include_country:
                assert country_col is not None and country_val is not None
                expected_personas = {country_col: country_val, attr: expected_level}
            else:
                expected_personas = {attr: expected_level}
            if str(item["record"]["qid"]) != qid_str or item["record"]["personas"] != expected_personas:
                raise AssertionError(
                    f"{dataset_name}: misaligned 1-trait item for ({qid_str}, {attr}={expected_level}): "
                    f"got {item['record']['personas']!r}, expected {expected_personas!r}"
                )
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
