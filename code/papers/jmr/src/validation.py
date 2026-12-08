"""Validation on subgroup answer distributions (e.g. ISSP 2022 v1 by gender), computing `ce` and `dist_kl` in bits.

Copied in shape from `sim-respondents-v2/exp1/src/validation.py`. `PopulationValidator.validate(model, progress_bar)`
returns `(metrics, segment_df)`:
  - `metrics`: mean `ce` and `dist_kl` over every (question, segment) record, plus timing
  - `segment_df`: one row per segment (one persona attribute at one level, e.g. `gender=Female`), indexed by
    `segment`, with that segment's mean `ce` and `dist_kl`, its mean answer position for humans and the model, and
    its between-segment contrast (mean answer position minus the reference level's; see `segment_table`)
Records are built once with the canonical persona order (validation views are never shuffled or augmented).
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
import math
from pathlib import Path
import sys
import time

import numpy as np
import pandas as pd
import torch

import data.base
import data.persona_spec
import kev.cuda_graphs
import kev.fused_qwen35
import kev.shared_prefix
from data.base import (
    EVAL_GRAPH_LIMITS,
    _validate_graph_limits,
    build_long_records,
    evaluate_records,
    fused_eval_context,
    group_eval_views,
    group_records_by_state,
    make_view,
    predict_probs_grouped,
)
from data.persona_spec import DEFAULT_SPEC_PATH, load_persona_spec

import src.het_metrics
import src.studies
from src.cache import dataframe_fingerprint, file_sha256, load_or_compute, source_fingerprint
from src.config import METRIC_NAMES
from src.display import HtmlProgress, NullProgress, PROGRESS_INTERVAL_SEC
from src.het_metrics import compute_het_metrics
from src.model_state import free_gpu, reset_trainable
from src.studies import Study

THIS_MODULE = sys.modules[__name__]
# Every module whose source affects prompt rendering, the forward pass, or scoring is hashed into step-0 cache keys
ENCODING_MODULES = (data.base, data.persona_spec)
FORWARD_MODULES = (kev.shared_prefix, kev.fused_qwen35, kev.cuda_graphs)


def sync_device(device: str) -> None:
    """Synchronize CUDA kernels for accurate wall-clock timing; no-op on CPU."""
    if device == "cuda":
        torch.cuda.synchronize()
    elif device != "cpu":
        raise ValueError(f"Unsupported device {device!r}; expected 'cuda' or 'cpu'")


def model_device_str(model) -> str:
    """Return the device type (`'cuda'` or `'cpu'`) hosting the model's trainable parameters."""
    trainable_params = list(model.trainable_parameters())
    if not trainable_params:
        raise ValueError("Model has zero trainable parameters")
    return trainable_params[0].device.type


def check_training_mode_restored(model, was_training: bool) -> None:
    """Assert that validation left `model.training` and trainable parameter flags untouched."""
    if model.training != was_training:
        raise AssertionError(f"Expected model.training={was_training} after validation, got {model.training}")
    if any((not param.requires_grad) or param.numel() == 0 for param in model.trainable_parameters()):
        raise AssertionError("Trainable parameters were not cleanly restored after validation")


def uniform_null_ce(records: Sequence[dict]) -> float:
    """Return the cross-entropy in bits of a uniform model, mean(log2(K_i)) over all records."""
    if not records:
        raise ValueError("records must be non-empty")
    log_option_counts: list[float] = []
    for record in records:
        option_count = len(record["option_texts"])
        if option_count < 2:
            raise ValueError(f"{record['qid']}: expected >= 2 options for uniform null CE, got {option_count}")
        log_option_counts.append(math.log2(option_count))
    null_ce = float(np.mean(log_option_counts))
    if not math.isfinite(null_ce) or null_ce <= 0.0:
        raise ValueError(f"Uniform null CE must be finite and positive, got {null_ce!r}")
    return null_ce


def answer_position(dist: np.ndarray) -> float:
    """Mean answer position of a distribution over K ordered options: 0 = first option, 1 = last option."""
    num_options = len(dist)
    if num_options < 2:
        raise ValueError(f"answer_position needs at least 2 options, got {num_options}")
    positions = np.arange(num_options, dtype=np.float64) / (num_options - 1)
    return float(np.dot(dist, positions))


SIGN_ACC_MIN_HUMAN_CONTRAST = 0.03
MULTI_QUESTION_CONTRAST_METRICS: tuple[str, ...] = (
    "contrast_r",
    "contrast_slope",
    "contrast_mae",
    "contrast_sign_acc",
    "prob_diff_l2",
)
HET_META_COLS: tuple[str, ...] = ("qid", "attribute", "level", "n_respondents", "sigma_q")
HET_VALIDATION_METRICS: tuple[str, ...] = (
    "R2_het_avg",
    "slope_s_avg",
    "corr_rho_avg",
    "disp_ratio_avg",
)


def compute_validator_het_metrics(
    records: Sequence[dict],
    predictions: Sequence[np.ndarray],
    het_meta: pd.DataFrame,
    *,
    attributes: Sequence[str],
) -> dict[str, float]:
    """Compute locked JMR population-weighted heterogeneity metrics directly on validator predictions."""
    rows: list[dict[str, object]] = []
    for record, pred in zip(records, predictions, strict=True):
        row_idx = int(record["row_idx"])
        meta_row = het_meta.iloc[row_idx]
        if str(record["qid"]) != str(meta_row["qid"]):
            raise AssertionError(f"Validator het row {row_idx}: qid mismatch {record['qid']!r} != {meta_row['qid']!r}")
        if len(record["personas"]) != 1:
            raise ValueError(f"Expected 1-attribute marginal record, got {record['personas']} for {record['qid']}")
        attr, level = next(iter(record["personas"].items()))
        if attr != str(meta_row["attribute"]) or level != str(meta_row["level"]):
            raise AssertionError(
                f"Validator het row {row_idx}: persona mismatch ({attr}={level}) vs "
                f"({meta_row['attribute']}={meta_row['level']})"
            )
        rows.append(
            {
                "qid": str(meta_row["qid"]),
                "attribute": attr,
                "level": level,
                "n_respondents": int(meta_row["n_respondents"]),
                "sigma_q": float(meta_row["sigma_q"]),
                "human_probs": np.asarray(record["human_dist"], dtype=np.float64),
                "model_probs": np.asarray(pred, dtype=np.float64),
            }
        )
    summary, _ = compute_het_metrics(pd.DataFrame(rows), attributes=attributes)
    return {metric_name: float(summary[metric_name]) for metric_name in HET_VALIDATION_METRICS}


def per_question_contrast_metrics(
    records: Sequence[dict],
    predictions: Sequence[np.ndarray],
    *,
    sign_threshold: float = SIGN_ACC_MIN_HUMAN_CONTRAST,
) -> dict[str, float]:
    """Compute per-(qid, attribute, level) contrast metrics against each question's reference level.

    Contrasts are computed within each `(qid, attribute)` pair before aggregating so opposite-signed shifts
    across questions never cancel out.
    """
    persona_specs = load_persona_spec(DEFAULT_SPEC_PATH)
    grouped: dict[tuple[str, str], list[tuple[int, float, float, np.ndarray, np.ndarray]]] = {}
    for record, pred in zip(records, predictions, strict=True):
        if len(record["personas"]) != 1:
            raise ValueError(f"Expected 1-attribute marginal record, got {record['personas']} for {record['qid']}")
        attr, level = next(iter(record["personas"].items()))
        human_dist = np.asarray(record["human_dist"], dtype=np.float64)
        model_dist = np.asarray(pred, dtype=np.float64)
        if human_dist.shape != model_dist.shape:
            raise ValueError(f"{record['qid']}: shape mismatch human={human_dist.shape}, model={model_dist.shape}")
        grouped.setdefault((str(record["qid"]), attr), []).append(
            (
                persona_specs[attr].levels.index(level),
                answer_position(human_dist),
                answer_position(model_dist),
                human_dist,
                model_dist,
            )
        )

    human_contrasts: list[float] = []
    model_contrasts: list[float] = []
    prob_diff_l2s: list[float] = []
    for entries in grouped.values():
        if len(entries) < 2:
            continue
        entries.sort(key=lambda item: item[0])
        _, ref_h_pos, ref_m_pos, ref_h_dist, ref_m_dist = entries[0]
        for _, h_pos, m_pos, h_dist, m_dist in entries[1:]:
            human_contrasts.append(h_pos - ref_h_pos)
            model_contrasts.append(m_pos - ref_m_pos)
            prob_diff_l2s.append(float(np.linalg.norm((m_dist - ref_m_dist) - (h_dist - ref_h_dist))))

    if not human_contrasts:
        raise ValueError("No valid (qid, attribute) contrast pairs found")

    hc = np.asarray(human_contrasts, dtype=np.float64)
    mc = np.asarray(model_contrasts, dtype=np.float64)
    h_std = float(np.std(hc))
    m_std = float(np.std(mc))
    contrast_r = float(np.corrcoef(hc, mc)[0, 1]) if (h_std > 0.0 and m_std > 0.0) else float("nan")
    h_var = float(np.var(hc))
    contrast_slope = (
        float(np.mean((hc - hc.mean()) * (mc - mc.mean())) / h_var) if h_var > 0.0 else float("nan")
    )
    nontrivial = np.abs(hc) >= sign_threshold
    sign_acc = float(np.mean(np.sign(mc[nontrivial]) == np.sign(hc[nontrivial]))) if bool(nontrivial.any()) else float("nan")
    return {
        "contrast_r": contrast_r,
        "contrast_slope": contrast_slope,
        "contrast_mae": float(np.mean(np.abs(mc - hc))),
        "contrast_sign_acc": sign_acc,
        "prob_diff_l2": float(np.mean(prob_diff_l2s)),
    }


def segment_table(records: Sequence[dict], predictions: Sequence[np.ndarray], record_df: pd.DataFrame) -> pd.DataFrame:
    """Per-segment means and between-segment contrasts for records whose persona is one attribute at one level.

    A segment is one persona attribute at one level (e.g. `gender=Female`). For each segment: `records`, mean `ce`
    and `dist_kl` (bits), and the mean answer position (`answer_position`) of the human and the model distributions.
    The contrast of a segment is its mean answer position minus that of its attribute's reference level, the first
    level in `persona_spec.yaml` order present in the records (e.g. `gender=Female` minus `gender=Male`). The
    reference segment's contrast is 0. Contrasts are differences of segment means, so they compare like with like
    only when every level of an attribute answers the same questions (true for one-question validators).

    When every record is the same question, the table also holds each segment's full answer distribution:
    `human_p1` ... `human_pK` and `model_p1` ... `model_pK` (option 1 = first option), for the KDE plots.
    """
    for record in records:
        if len(record["personas"]) != 1:
            raise ValueError(
                f"Segments need one persona attribute per record, got {record['personas']} for {record['qid']}"
            )

    # 1. Per-record segment labels and mean answer positions (human and model)
    segment_rows = []
    for record, model_dist in zip(records, predictions, strict=True):
        attribute, level = next(iter(record["personas"].items()))
        segment_rows.append(
            {
                "segment": f"{attribute}={level}",
                "attribute": attribute,
                "level": level,
                "human_position": answer_position(record["human_dist"]),
                "model_position": answer_position(np.asarray(model_dist, dtype=np.float64)),
            }
        )
    per_record_df = pd.DataFrame(segment_rows)
    per_record_df["ce"] = record_df["ce"].to_numpy()
    per_record_df["dist_kl"] = record_df["dist_kl"].to_numpy()

    # 2. Segment means, ordered by attribute and then by persona_spec.yaml level order
    persona_specs = load_persona_spec(DEFAULT_SPEC_PATH)
    grouped = per_record_df.groupby(["segment", "attribute", "level"], sort=False)
    segment_df = grouped[["ce", "dist_kl", "human_position", "model_position"]].mean().reset_index()
    segment_df.insert(3, "records", grouped.size().to_numpy())
    segment_df["level_order"] = [
        persona_specs[attribute].levels.index(level)
        for attribute, level in zip(segment_df["attribute"], segment_df["level"], strict=True)
    ]
    segment_df = segment_df.sort_values(["attribute", "level_order"], kind="stable")

    # 3. Contrast against the attribute's reference level (its first level in spec order)
    human_contrasts = []
    model_contrasts = []
    for attribute, attribute_df in segment_df.groupby("attribute", sort=False):
        reference_row = attribute_df.iloc[0]
        human_contrasts.extend(attribute_df["human_position"] - reference_row["human_position"])
        model_contrasts.extend(attribute_df["model_position"] - reference_row["model_position"])
    segment_df["human_contrast"] = human_contrasts
    segment_df["model_contrast"] = model_contrasts
    segment_df = segment_df.drop(columns="level_order").set_index("segment")

    # 4. One-question validators: each segment's full human and model answer distribution, one column per option
    question_ids = {record["qid"] for record in records}
    if len(question_ids) == 1:
        num_options = len(records[0]["option_texts"])
        for segment in segment_df.index:
            segment_positions = [index for index, row in enumerate(segment_rows) if row["segment"] == segment]
            if len(segment_positions) != 1:
                raise ValueError(f"{segment}: expected one record for a one-question validator, got {len(segment_positions)}")
            record_index = segment_positions[0]
            human_dist = np.asarray(records[record_index]["human_dist"], dtype=np.float64)
            model_dist = np.asarray(predictions[record_index], dtype=np.float64)
            for option_index in range(num_options):
                segment_df.loc[segment, f"human_p{option_index + 1}"] = float(human_dist[option_index])
                segment_df.loc[segment, f"model_p{option_index + 1}"] = float(model_dist[option_index])
    return segment_df


class PopulationValidator:
    """Fused GPU validation of one dataset of (question, persona) answer distributions."""

    KIND = "fused"

    def __init__(
        self,
        study: Study,
        df: pd.DataFrame,
        *,
        persona_cols: Sequence[str],
        include_country: bool,
        max_questions: int,
        max_chars: int,
        graph_limits: Mapping[str, int] = EVAL_GRAPH_LIMITS,
    ) -> None:
        for budget_name, budget in (("max_questions", max_questions), ("max_chars", max_chars)):
            if not isinstance(budget, int) or isinstance(budget, bool) or budget < 1:
                raise ValueError(f"{budget_name} must be a positive integer, got {budget!r}")
        _validate_graph_limits(graph_limits)

        prep_start_time = time.perf_counter()
        self.name = study.name
        self.study = study
        self.persona_cols = tuple(persona_cols)
        self.include_country = bool(include_country)
        self.rows_fingerprint = dataframe_fingerprint(df)
        self.max_questions = max_questions
        self.max_chars = max_chars
        self.graph_limits = dict(graph_limits)

        # 1. One record per row; records sharing a rendered persona state are packed for shared-prefix fused eval
        records = build_long_records(
            df,
            persona_cols=list(self.persona_cols),
            include_country=self.include_country,
            year=study.name,
            human_dist_col=study.human_dist_col,
        )
        self.bundle = group_records_by_state(records, view_fn=make_view, name=f"{self.name}_validation", valid=True)

        # 2. Uniform-model cross-entropy, so `ce / null_ce` reads 1.0 at chance
        self.null_ce = uniform_null_ce(records)

        # 3. One-question validators expose their option texts (KDE axis labels); otherwise None
        question_ids = {record["qid"] for record in records}
        self.single_question_option_texts = tuple(records[0]["option_texts"]) if len(question_ids) == 1 else None
        self.single_question_text = records[0]["question"] if len(question_ids) == 1 else None

        # 4. Multi-question 1-trait marginal validators with (n_respondents, sigma_q) compute locked R2_het live
        if self.single_question_option_texts is None and all(col in df.columns for col in HET_META_COLS):
            het_meta = df.loc[:, list(HET_META_COLS)].reset_index(drop=True)
            for record in self.bundle["records"]:
                row_idx = int(record["row_idx"])
                meta_row = het_meta.iloc[row_idx]
                if len(record["personas"]) != 1:
                    raise ValueError(f"{self.name}: het_metrics requires 1-trait records, got {record['personas']}")
                attr, level = next(iter(record["personas"].items()))
                if str(record["qid"]) != str(meta_row["qid"]) or attr != str(meta_row["attribute"]) or level != str(meta_row["level"]):
                    raise AssertionError(
                        f"{self.name}: row {row_idx} alignment mismatch between records and marginal metadata"
                    )
            self._het_meta: pd.DataFrame | None = het_meta
        else:
            self._het_meta = None
        self.prep_sec = time.perf_counter() - prep_start_time

    def describe(self) -> dict:
        """Return a flat summary dictionary describing this validator's size, batching, and prep time."""
        records = self.bundle["records"]
        return {
            "validator": self.name,
            "kind": self.KIND,
            "records": len(records),
            "questions": len({record["qid"] for record in records}),
            "persona_states": len(self.bundle["packed_views"]),
            "null_ce_bits": round(self.null_ce, 5),
            "persona_cols": len(self.persona_cols),
            "include_country": self.include_country,
            "max_questions": self.max_questions,
            "max_chars": self.max_chars,
            "graph_limits": ", ".join(f"{name}={value}" for name, value in self.graph_limits.items()),
            "prep_sec": round(self.prep_sec, 3),
        }

    @torch.no_grad()
    def validate(
        self,
        model,
        progress_bar: HtmlProgress | NullProgress | None = None,
    ) -> tuple[dict[str, float], pd.DataFrame]:
        """Run fused state-grouped inference and return `(metrics, segment_df)`."""
        active_bar = progress_bar if progress_bar is not None else NullProgress()
        num_batches = len(
            group_eval_views(self.bundle["packed_views"], max_questions=self.max_questions, max_chars=self.max_chars)
        )
        active_bar.set_description(f"validating {self.name} (fused)")
        active_bar.reset(total=num_batches)

        def on_batch_done(_done: int, total_batches: int) -> None:
            if total_batches != num_batches:
                raise ValueError(f"{self.name}: inference made {total_batches} batches, expected {num_batches}")
            active_bar.update(1)

        # Merge LoRA adapters inside fused_eval_context, evaluate all packed states, then restore training state
        torch.cuda.synchronize()
        eval_start_time = time.perf_counter()
        was_training = model.training
        model.eval()
        free_gpu()
        try:
            with torch.autocast("cuda", dtype=torch.bfloat16), fused_eval_context(
                model, eval_dtype=torch.bfloat16, graph_limits=self.graph_limits
            ):
                predictions, inference_stats = predict_probs_grouped(
                    model,
                    self.bundle,
                    max_questions=self.max_questions,
                    max_chars=self.max_chars,
                    show_progress=False,
                    return_stats=True,
                    progress_fn=on_batch_done,
                )
        finally:
            if was_training:
                model.train()
            free_gpu()
        check_training_mode_restored(model, was_training)

        # Per-record ce and dist_kl in bits, then means overall and per segment (with between-segment contrasts)
        record_df = evaluate_records(self.bundle["records"], predictions)
        segment_df = segment_table(self.bundle["records"], predictions, record_df)
        eval_wall_sec = time.perf_counter() - eval_start_time
        extra_metrics = (
            per_question_contrast_metrics(self.bundle["records"], predictions)
            if self.single_question_option_texts is None
            else {}
        )
        het_metrics = (
            compute_validator_het_metrics(
                self.bundle["records"],
                predictions,
                self._het_meta,
                attributes=self.persona_cols,
            )
            if self._het_meta is not None
            else {}
        )
        metrics = {
            **{metric_name: float(record_df[metric_name].mean()) for metric_name in METRIC_NAMES},
            **extra_metrics,
            **het_metrics,
            "eval_prep_sec": float(inference_stats["prep_sec"]),
            "eval_gpu_sec": float(inference_stats["gpu_sec"]),
            "eval_wall_sec": eval_wall_sec,
            "eval_ms_per_record": (eval_wall_sec * 1000.0) / len(predictions),
        }
        return metrics, segment_df


def validate_all(
    model,
    validators: Mapping[str, PopulationValidator],
    progress_bar: HtmlProgress | NullProgress | None = None,
) -> dict[str, tuple[dict[str, float], pd.DataFrame]]:
    """Run every validator in `validators` sequentially and return a dict of validation tuples."""
    return {name: validator.validate(model, progress_bar) for name, validator in validators.items()}


def validate_all_cached(
    model,
    validators: Mapping[str, PopulationValidator],
    init_snapshot: dict[str, torch.Tensor],
    model_key: dict,
    cache_dir: Path,
    *,
    show_progress: bool = True,
) -> tuple[dict[str, tuple[dict[str, float], pd.DataFrame]], pd.DataFrame]:
    """Step-0 validation (weights = `init_snapshot`) cached atomically per validator."""
    # Always reset to the exact initial snapshot so cache entries are never contaminated by trained weights
    reset_trainable(model, init_snapshot)
    results: dict[str, tuple[dict[str, float], pd.DataFrame]] = {}
    report_rows = []
    persona_spec_sha256 = file_sha256(DEFAULT_SPEC_PATH)
    progress_bar = (
        HtmlProgress(
            total=0,
            initial=0,
            description="step-0 validation (waiting)",
            unit="batch",
            min_interval_sec=PROGRESS_INTERVAL_SEC,
        )
        if show_progress
        else NullProgress()
    )

    for validator_name, validator in validators.items():
        code_modules = [src.studies, src.het_metrics, THIS_MODULE, *ENCODING_MODULES, *FORWARD_MODULES]
        cache_key = {
            "kind": "jmr_step0_validation",
            "validator": validator_name,
            "validator_kind": validator.KIND,
            "model": model_key,
            "tokenizer": str(model.tok.name_or_path),
            "option_isolation": bool(model.encoder.option_isolation),
            "persona_cols": list(validator.persona_cols),
            "include_country": bool(validator.include_country),
            "persona_spec_sha256": persona_spec_sha256,
            "rows": validator.rows_fingerprint,
            "code": source_fingerprint(*code_modules),
        }

        def _compute(target_validator=validator):
            return target_validator.validate(model, progress_bar)

        results[validator_name], loaded_from_cache = load_or_compute(
            cache_dir, f"step0_{validator_name}", cache_key, _compute
        )
        report_rows.append({"validator": validator_name, "source": "cache" if loaded_from_cache else "computed"})
    progress_bar.set_description("step-0 validation (done)")
    progress_bar.close()
    return results, pd.DataFrame(report_rows).set_index("validator")


def validation_metrics_frame(
    validation: Mapping[str, tuple[dict[str, float], pd.DataFrame]],
) -> pd.DataFrame:
    """Return a clean summary table (rows = metrics, columns = datasets)."""
    ordered_metric_keys = [*METRIC_NAMES, "eval_wall_sec", "eval_ms_per_record"]
    columns = {}
    for dataset_name, (metrics, _) in validation.items():
        columns[dataset_name] = pd.Series(
            {metric_key: metrics[metric_key] for metric_key in ordered_metric_keys if metric_key in metrics}
        )
    return pd.DataFrame(columns)
