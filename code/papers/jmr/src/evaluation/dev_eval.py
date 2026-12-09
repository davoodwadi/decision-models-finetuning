"""Curated fast validation set (`wvs7_val50`) and multi-question contrast metrics for the jmr paper.

Uses the processed World Values Survey Wave 7 US dataset stored inside `code/papers/jmr/data/WVS-Wave7/`
(`wvs7_US_long.parquet` + `question_audit.csv`, all N = 2,596 US respondents, 252 manually audited
`include == True` questions). Selects 50 hand-curated, unflagged, self-contained questions spanning all
13 official `audit_ui` categories and aggregates them into exact empirical subgroup marginals across 6
core attributes (25 high-N states with >= 100 respondents each; 1,250 records; 950 per-question contrasts;
~78k total prefill tokens).

All between-segment contrast metrics (`contrast_r`, `contrast_slope`, `contrast_std_ratio`, `contrast_mae`,
`contrast_sign_acc`, `prob_diff_l2`) are computed per `(qid, attribute, level)` against that question's
reference level so opposite-signed contrasts across questions never cancel out.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
import math
from pathlib import Path
import time

import numpy as np
import pandas as pd
import torch

from data.base import (
    evaluate_records,
    fused_eval_context,
    group_eval_views,
    predict_probs_grouped,
)
from data.persona_spec import DEFAULT_SPEC_PATH, load_persona_spec

from src.core.cache import dataframe_fingerprint
from src.core.model_state import check_training_mode_restored, free_gpu
from src.core.progress import HtmlProgress, NullProgress
from src.datasets.studies import Study
from src.datasets.wvs7_val50 import (
    TARGET_SUM_TOLERANCE,
    WVS7_AUDIT_PATH,
    WVS7_PARQUET_PATH,
    WVS7_SEEN_LABEL_ATTRS,
    WVS7_VAL50_ATTRIBUTES,
    WVS7_VAL50_BY_CATEGORY,
    WVS7_VAL50_CATEGORY_BY_V,
    WVS7_VAL50_MIN_QUESTION_RESPONDENTS,
    WVS7_VAL50_MIN_WAVE_RESPONDENTS,
    WVS7_VAL50_QUESTIONS,
    WVS7_ZEROSHOT_ATTRS,
    load_wvs7_val50_df,
)
from src.evaluation.validation import PopulationValidator, answer_position

SIGN_ACC_MIN_HUMAN_CONTRAST = 0.03


def make_wvs7_val50_study() -> Study:
    """Return the `Study` object for the single curated `wvs7_val50` validation benchmark."""
    return Study(
        name="wvs7_val50",
        role="val",
        load_df=load_wvs7_val50_df,
        human_dist_col="target_probs",
    )


def _total_variation_distance(human_dist: np.ndarray, model_dist: np.ndarray) -> float:
    return float(0.5 * np.abs(human_dist - model_dist).sum())


def _earth_movers_distance_1d(human_dist: np.ndarray, model_dist: np.ndarray) -> float:
    """1D Wasserstein distance on [0, 1]-normalized ordered option positions."""
    num_options = len(human_dist)
    if num_options < 2:
        raise ValueError(f"EMD requires >= 2 options, got {num_options}")
    cdf_diff = np.abs(np.cumsum(human_dist)[:-1] - np.cumsum(model_dist)[:-1])
    return float(cdf_diff.sum() / (num_options - 1))


def compute_record_and_contrast_tables(
    records: Sequence[dict],
    predictions: Sequence[np.ndarray],
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Compute per-record distributional metrics and per-(qid, attribute, level) contrast tables.

    Contrasts are always computed within each `(qid, attribute)` pair against that question's reference level
    before aggregation so opposite-signed demographic shifts across questions never cancel out.
    """
    if len(records) != len(predictions):
        raise ValueError(f"Length mismatch: {len(records)} records vs {len(predictions)} predictions")
    if not records:
        raise ValueError("records must be non-empty")

    base_record_df = evaluate_records(records, predictions)
    persona_specs = load_persona_spec(DEFAULT_SPEC_PATH)

    rec_rows: list[dict] = []
    for idx, (record, pred) in enumerate(zip(records, predictions, strict=True)):
        if len(record["personas"]) != 1:
            raise ValueError(f"Expected 1-attribute marginal record, got {record['personas']} for {record['qid']}")
        attr, level = next(iter(record["personas"].items()))
        human_dist = np.asarray(record["human_dist"], dtype=np.float64)
        model_dist = np.asarray(pred, dtype=np.float64)
        if human_dist.shape != model_dist.shape:
            raise ValueError(f"{record['qid']}: shape mismatch human={human_dist.shape}, model={model_dist.shape}")
        num_options = len(human_dist)
        qid_str = str(record["qid"])
        v_code = qid_str.removeprefix("wvs7:")
        category = WVS7_VAL50_CATEGORY_BY_V[v_code] if v_code in WVS7_VAL50_CATEGORY_BY_V else "anchor"
        rec_rows.append(
            {
                "qid": qid_str,
                "category": category,
                "attribute": attr,
                "level": level,
                "level_order": persona_specs[attr].levels.index(level),
                "num_options": num_options,
                "null_ce": math.log2(num_options),
                "ce": float(base_record_df.iloc[idx]["ce"]),
                "dist_kl": float(base_record_df.iloc[idx]["dist_kl"]),
                "tvd": _total_variation_distance(human_dist, model_dist),
                "emd": _earth_movers_distance_1d(human_dist, model_dist),
                "human_position": answer_position(human_dist),
                "model_position": answer_position(model_dist),
                "human_dist": human_dist,
                "model_dist": model_dist,
            }
        )

    record_df = pd.DataFrame(rec_rows)

    contrast_rows: list[dict] = []
    for (qid, attr), group_df in record_df.groupby(["qid", "attribute"], sort=False):
        ordered = group_df.sort_values("level_order", kind="stable")
        if len(ordered) < 2:
            continue
        ref = ordered.iloc[0]
        ref_human_pos = float(ref["human_position"])
        ref_model_pos = float(ref["model_position"])
        ref_human_dist = ref["human_dist"]
        ref_model_dist = ref["model_dist"]
        ref_level = str(ref["level"])
        category = str(ref["category"])

        for _, row in ordered.iloc[1:].iterrows():
            human_contrast = float(row["human_position"]) - ref_human_pos
            model_contrast = float(row["model_position"]) - ref_model_pos
            human_shift = row["human_dist"] - ref_human_dist
            model_shift = row["model_dist"] - ref_model_dist
            contrast_rows.append(
                {
                    "qid": str(qid),
                    "category": category,
                    "attribute": str(attr),
                    "ref_level": ref_level,
                    "level": str(row["level"]),
                    "num_options": int(row["num_options"]),
                    "human_contrast": human_contrast,
                    "model_contrast": model_contrast,
                    "contrast_abs_err": abs(model_contrast - human_contrast),
                    "prob_diff_l2": float(np.linalg.norm(model_shift - human_shift)),
                    "human_prob_diff_l2": float(np.linalg.norm(human_shift)),
                    "model_prob_diff_l2": float(np.linalg.norm(model_shift)),
                }
            )

    if not contrast_rows:
        raise ValueError("No valid (qid, attribute) contrast pairs found")

    contrast_df = pd.DataFrame(contrast_rows)
    return record_df.drop(columns=["human_dist", "model_dist"]), contrast_df


def summarize_eval_tables(
    record_df: pd.DataFrame,
    contrast_df: pd.DataFrame,
    *,
    sign_threshold: float = SIGN_ACC_MIN_HUMAN_CONTRAST,
) -> dict[str, float]:
    """Aggregate distributional and contrast metrics from `(record_df, contrast_df)` into a flat summary dict."""
    human_c = contrast_df["human_contrast"].to_numpy(dtype=np.float64)
    model_c = contrast_df["model_contrast"].to_numpy(dtype=np.float64)

    human_std = float(np.std(human_c))
    model_std = float(np.std(model_c))
    if human_std > 0.0 and model_std > 0.0:
        contrast_r = float(np.corrcoef(human_c, model_c)[0, 1])
    else:
        contrast_r = float("nan")

    human_var = float(np.var(human_c))
    if human_var > 0.0:
        cov_hm = float(np.mean((human_c - human_c.mean()) * (model_c - model_c.mean())))
        contrast_slope = cov_hm / human_var
    else:
        contrast_slope = float("nan")

    contrast_std_ratio = (model_std / human_std) if human_std > 0.0 else float("nan")

    nontrivial = np.abs(human_c) >= sign_threshold
    if bool(nontrivial.any()):
        sign_acc = float(np.mean(np.sign(model_c[nontrivial]) == np.sign(human_c[nontrivial])))
    else:
        sign_acc = float("nan")

    mean_ce = float(record_df["ce"].mean())
    mean_null_ce = float(record_df["null_ce"].mean())
    return {
        "n_records": int(len(record_df)),
        "n_questions": int(record_df["qid"].nunique()),
        "n_contrasts": int(len(contrast_df)),
        "dist_kl": float(record_df["dist_kl"].mean()),
        "ce_bits": mean_ce,
        "ce_over_null": mean_ce / mean_null_ce,
        "tvd": float(record_df["tvd"].mean()),
        "emd": float(record_df["emd"].mean()),
        "contrast_r": contrast_r,
        "contrast_slope": contrast_slope,
        "contrast_std_ratio": contrast_std_ratio,
        "contrast_mae": float(contrast_df["contrast_abs_err"].mean()),
        "contrast_sign_acc": sign_acc,
        "prob_diff_l2": float(contrast_df["prob_diff_l2"].mean()),
    }


def summarize_by_attribute(
    record_df: pd.DataFrame,
    contrast_df: pd.DataFrame,
) -> pd.DataFrame:
    """Return one summary row per persona attribute."""
    rows = []
    for attr in record_df["attribute"].drop_duplicates():
        r_sub = record_df[record_df["attribute"] == attr]
        c_sub = contrast_df[contrast_df["attribute"] == attr]
        rows.append({"attribute": str(attr), **summarize_eval_tables(r_sub, c_sub)})
    return pd.DataFrame(rows).set_index("attribute")


def summarize_by_category(
    record_df: pd.DataFrame,
    contrast_df: pd.DataFrame,
) -> pd.DataFrame:
    """Return one summary row per WVS thematic category."""
    rows = []
    for cat in record_df["category"].drop_duplicates():
        r_sub = record_df[record_df["category"] == cat]
        c_sub = contrast_df[contrast_df["category"] == cat]
        rows.append({"category": str(cat), **summarize_eval_tables(r_sub, c_sub)})
    return pd.DataFrame(rows).set_index("category")


@torch.no_grad()
def evaluate_validator_detailed(
    model,
    validator: PopulationValidator,
    progress_bar: HtmlProgress | NullProgress | None = None,
) -> tuple[dict[str, float], pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Run fused inference on `validator` and return `(summary, by_attr_df, record_df, contrast_df)`."""
    active_bar = progress_bar if progress_bar is not None else NullProgress()
    num_batches = len(
        group_eval_views(
            validator.bundle["packed_views"],
            max_questions=validator.max_questions,
            max_chars=validator.max_chars,
        )
    )
    active_bar.set_description(f"eval {validator.name}")
    active_bar.reset(total=num_batches)

    def on_batch_done(_done: int, total_batches: int) -> None:
        if total_batches != num_batches:
            raise ValueError(f"{validator.name}: inference made {total_batches} batches, expected {num_batches}")
        active_bar.update(1)

    torch.cuda.synchronize()
    eval_start = time.perf_counter()
    was_training = model.training
    model.eval()
    free_gpu()
    try:
        with torch.autocast("cuda", dtype=torch.bfloat16), fused_eval_context(
            model, eval_dtype=torch.bfloat16, graph_limits=validator.graph_limits
        ):
            predictions, _stats = predict_probs_grouped(
                model,
                validator.bundle,
                max_questions=validator.max_questions,
                max_chars=validator.max_chars,
                show_progress=False,
                return_stats=True,
                progress_fn=on_batch_done,
            )
    finally:
        if was_training:
            model.train()
        free_gpu()
    check_training_mode_restored(model, was_training)

    eval_wall_sec = time.perf_counter() - eval_start
    record_df, contrast_df = compute_record_and_contrast_tables(validator.bundle["records"], predictions)
    summary = summarize_eval_tables(record_df, contrast_df)
    summary["eval_wall_sec"] = float(eval_wall_sec)
    by_attr_df = summarize_by_attribute(record_df, contrast_df)
    return summary, by_attr_df, record_df, contrast_df


def build_eval_manifest(
    eval_dfs: Mapping[str, pd.DataFrame],
) -> dict:
    """Build a JSON-serializable manifest with exact fingerprints, curated categories, and segment inventories."""
    benchmarks = {}
    for name, df in eval_dfs.items():
        attrs = [str(attr) for attr in df["attribute"].drop_duplicates()]
        levels_by_attr = {
            attr: [str(lvl) for lvl in df.loc[df["attribute"] == attr, attr].drop_duplicates()]
            for attr in attrs
        }
        entry = {
            "rows": int(len(df)),
            "questions": int(df["qid"].nunique()),
            "attributes": attrs,
            "levels_by_attribute": levels_by_attr,
            "dataframe_fingerprint": dataframe_fingerprint(df),
            "qids": sorted(str(qid) for qid in df["qid"].unique()),
        }
        if "category" in df.columns:
            entry["questions_by_category"] = {
                str(cat): sorted(str(v) for v in g["v"].unique())
                for cat, g in df.groupby("category", sort=False)
            }
        benchmarks[name] = entry
    return {
        "schema_version": 3,
        "train_recommended": "issp2022",
        "primary_validation_set": "wvs7_val50",
        "wvs7_val50_config": {
            "source_parquet": str(WVS7_PARQUET_PATH.relative_to(WVS7_PARQUET_PATH.parents[2])),
            "audit_csv": str(WVS7_AUDIT_PATH.relative_to(WVS7_AUDIT_PATH.parents[2])),
            "all_respondents_retained": True,
            "attributes": list(WVS7_VAL50_ATTRIBUTES),
            "min_wave_respondents": WVS7_VAL50_MIN_WAVE_RESPONDENTS,
            "min_question_respondents": WVS7_VAL50_MIN_QUESTION_RESPONDENTS,
            "seen_label_attrs": sorted(WVS7_SEEN_LABEL_ATTRS),
            "zeroshot_attrs": sorted(WVS7_ZEROSHOT_ATTRS),
        },
        "benchmarks": benchmarks,
    }
