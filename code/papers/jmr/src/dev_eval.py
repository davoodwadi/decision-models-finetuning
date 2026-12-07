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
from data.wvs import (
    WVS_AUDIT_PATH,
    WVS_PARQUET_PATH,
    load_wvs_audit_df,
    load_wvs_df,
)

from src.cache import dataframe_fingerprint
from src.display import HtmlProgress, NullProgress
from src.model_state import free_gpu
from src.studies import Study
from src.validation import PopulationValidator, answer_position, check_training_mode_restored

# Local jmr paper paths to the audited, processed WVS Wave 7 US dataset
WVS7_PARQUET_PATH = WVS_PARQUET_PATH
WVS7_AUDIT_PATH = WVS_AUDIT_PATH

# 50 curated, unflagged, self-contained questions strictly from `question_audit.csv` (`include == True`)
# grouped by the official 13 `audit_ui` categories (`category` column in `question_audit.csv`).
WVS7_VAL50_BY_CATEGORY: dict[str, tuple[str, ...]] = {
    "Social Values, Attitudes & Stereotypes": ("Q4", "Q6", "Q29", "Q34", "Q36", "Q42", "Q45"),
    "Happiness & Well-Being": ("Q47", "Q50", "Q54", "Q56"),
    "Social Capital, Trust & Organizational Membership": ("Q57", "Q59", "Q66", "Q69", "Q71", "Q94", "Q100"),
    "Economic Values": ("Q106", "Q108", "Q111"),
    "Corruption": ("Q112", "Q117"),
    "Migration": ("Q121", "Q126", "Q130"),
    "Security": ("Q141", "Q142", "Q149", "Q151"),
    "Postmaterialist Index": ("Q152",),
    "Science & Technology": ("Q158", "Q160"),
    "Religious Values": ("Q164", "Q166", "Q169", "Q172"),
    "Ethical Values & Norms": ("Q178", "Q182", "Q184", "Q195"),
    "Political Interest & Political Participation": ("Q200", "Q202", "Q207", "Q210", "Q214", "Q224"),
    "Political Culture & Political Regimes": ("Q235", "Q241", "Q252"),
}
WVS7_VAL50_QUESTIONS: tuple[str, ...] = tuple(
    v for vs in WVS7_VAL50_BY_CATEGORY.values() for v in vs
)
WVS7_VAL50_CATEGORY_BY_V: dict[str, str] = {
    v: category for category, vs in WVS7_VAL50_BY_CATEGORY.items() for v in vs
}
if len(WVS7_VAL50_QUESTIONS) != 50 or len(set(WVS7_VAL50_QUESTIONS)) != 50:
    raise AssertionError(
        f"WVS7_VAL50_QUESTIONS must contain 50 unique question codes, got {len(WVS7_VAL50_QUESTIONS)}"
    )

# 6 high-signal core attributes covering both ISSP-seen axes and zero-shot/reworded transfer axes
WVS7_VAL50_ATTRIBUTES: tuple[str, ...] = (
    "gender",
    "age",
    "education",
    "race",
    "political_party",
    "religion",
)
WVS7_VAL50_MIN_WAVE_RESPONDENTS = 100
WVS7_VAL50_MIN_QUESTION_RESPONDENTS = 30

# Transfer split relative to `issp2022` training personas:
# - `gender`, `age`, `political_party`, `religion` share core labels with `issp2022`
# - `race` is 100% unseen in ISSP; `education` uses WVS tertiary wording (`Master's degree`, `Doctoral degree`, etc.)
WVS7_SEEN_LABEL_ATTRS: frozenset[str] = frozenset({"gender", "age", "political_party", "religion"})
WVS7_ZEROSHOT_ATTRS: frozenset[str] = frozenset({"race", "education"})

SIGN_ACC_MIN_HUMAN_CONTRAST = 0.03
TARGET_SUM_TOLERANCE = 1e-6


def load_wvs7_val50_df(
    questions: Sequence[str] = WVS7_VAL50_QUESTIONS,
    attributes: Sequence[str] = WVS7_VAL50_ATTRIBUTES,
    *,
    min_wave_respondents: int = WVS7_VAL50_MIN_WAVE_RESPONDENTS,
    min_question_respondents: int = WVS7_VAL50_MIN_QUESTION_RESPONDENTS,
    parquet_path: Path = WVS7_PARQUET_PATH,
    audit_path: Path = WVS7_AUDIT_PATH,
) -> pd.DataFrame:
    """Aggregate all N = 2,596 US WVS-Wave7 respondents into exact subgroup marginals for the 50 curated items.

    Verifies every selected question against `question_audit.csv` (`include == True`) and its official
    `audit_ui` category, and loads respondent rows via `data.wvs.load_wvs_df`.
    Returns a DataFrame compatible with `PopulationValidator` (`CASEID`, `attribute`, one column per attribute in
    `attributes` with only the row's own attribute non-null, `v`, `category`, `label`, `question`, `type`,
    `option_codes`, `option_texts`, `target_probs`, `n_respondents`, `qid`).
    """
    if min_wave_respondents < 1 or min_question_respondents < 1:
        raise ValueError(
            f"Respondent thresholds must be >= 1, got min_wave={min_wave_respondents}, "
            f"min_question={min_question_respondents}"
        )

    persona_specs = load_persona_spec(DEFAULT_SPEC_PATH)
    requested_questions = tuple(str(v) for v in questions)
    requested_attrs = tuple(str(attr) for attr in attributes)
    if not requested_questions or len(set(requested_questions)) != len(requested_questions):
        raise ValueError(f"questions must be non-empty and unique, got {len(requested_questions)} items")
    if not requested_attrs or len(set(requested_attrs)) != len(requested_attrs):
        raise ValueError(f"attributes must be non-empty and unique, got {requested_attrs!r}")
    for attr in requested_attrs:
        if attr not in persona_specs:
            raise KeyError(f"Attribute {attr!r} not found in persona_spec.yaml")

    # 1. Verify every selected question is marked `include == True` in `question_audit.csv` and read official categories
    audit_df = load_wvs_audit_df(audit_path)
    included_audit = audit_df[audit_df["include"] == True].set_index("QuestionID")
    unapproved = [v for v in requested_questions if v not in included_audit.index]
    if unapproved:
        raise ValueError(f"WVS-Wave7 questions not marked include=True in {audit_path}: {unapproved}")
    for v_value in requested_questions:
        if v_value in WVS7_VAL50_CATEGORY_BY_V:
            expected_cat = str(included_audit.loc[v_value, "category"])
            if WVS7_VAL50_CATEGORY_BY_V[v_value] != expected_cat:
                raise ValueError(
                    f"WVS-Wave7 {v_value}: category mismatch between WVS7_VAL50_BY_CATEGORY "
                    f"({WVS7_VAL50_CATEGORY_BY_V[v_value]!r}) and question_audit.csv ({expected_cat!r})"
                )

    full_df = load_wvs_df(parquet_path=parquet_path)
    missing_attrs = [attr for attr in requested_attrs if attr not in full_df.columns]
    if missing_attrs:
        raise KeyError(f"WVS-Wave7 missing requested attributes: {missing_attrs}")

    available_vs = set(full_df["v"].unique())
    missing_vs = [v for v in requested_questions if v not in available_vs]
    if missing_vs:
        raise KeyError(f"WVS-Wave7 missing curated question codes: {missing_vs}")

    # 2. Select well-powered levels per attribute across ALL N = 2,596 respondents (ordered by persona_spec.yaml)
    unique_resp_df = full_df.drop_duplicates("CASEID")
    kept_levels_by_attr: dict[str, tuple[str, ...]] = {}
    for attr in requested_attrs:
        level_counts = unique_resp_df[attr].value_counts()
        unknown_levels = set(level_counts.index.astype(str)) - set(persona_specs[attr].levels)
        if unknown_levels:
            raise ValueError(f"WVS-Wave7 attribute {attr!r} has levels not in persona_spec.yaml: {sorted(unknown_levels)}")
        kept_levels = tuple(
            level
            for level in persona_specs[attr].levels
            if level in level_counts.index and int(level_counts[level]) >= min_wave_respondents
        )
        if len(kept_levels) < 2:
            raise ValueError(
                f"WVS-Wave7 attribute {attr!r} has fewer than 2 levels with >= {min_wave_respondents} respondents"
            )
        kept_levels_by_attr[attr] = kept_levels

    # 3. Compute exact empirical answer distributions for every (curated question, attribute, level)
    curated_df = full_df[full_df["v"].isin(set(requested_questions))]
    by_v = {v_key: group for v_key, group in curated_df.groupby("v", sort=False)}

    marginal_rows: list[dict] = []
    for v_value in requested_questions:
        q_df = by_v[v_value]
        first_row = q_df.iloc[0]
        if q_df["question"].nunique() != 1 or q_df["type"].nunique() != 1:
            raise ValueError(f"WVS-Wave7 {v_value}: inconsistent question metadata across respondents")

        option_codes = [int(code) for code in first_row["option_codes"]]
        option_texts = [str(text) for text in first_row["option_texts"]]
        if len(option_codes) != len(option_texts) or len(option_codes) < 2:
            raise ValueError(f"WVS-Wave7 {v_value}: invalid option arrays ({len(option_codes)} codes, {len(option_texts)} texts)")

        code_to_idx = {code: idx for idx, code in enumerate(option_codes)}
        unknown_answers = set(int(c) for c in q_df["answer_code"].unique()) - set(option_codes)
        if unknown_answers:
            raise ValueError(f"WVS-Wave7 {v_value}: answer_code values {sorted(unknown_answers)} not in option_codes {option_codes}")
        official_category = str(included_audit.loc[v_value, "category"])

        for attr in requested_attrs:
            attr_rows: list[dict] = []
            for level in kept_levels_by_attr[attr]:
                level_df = q_df[q_df[attr] == level]
                if len(level_df) < min_question_respondents:
                    continue
                counts = np.zeros(len(option_codes), dtype=np.float64)
                vc = level_df["answer_code"].value_counts()
                for code, count in vc.items():
                    counts[code_to_idx[int(code)]] = float(count)
                total = float(counts.sum())
                if total < min_question_respondents:
                    continue
                target_probs = counts / total
                if abs(float(target_probs.sum()) - 1.0) > TARGET_SUM_TOLERANCE:
                    raise ValueError(
                        f"WVS-Wave7 {v_value} {attr}={level}: target_probs sum to {float(target_probs.sum())}"
                    )
                row = {
                    "CASEID": f"WVS7/{attr}/{level}",
                    "attribute": attr,
                    **{other_attr: (level if other_attr == attr else None) for other_attr in requested_attrs},
                    "v": v_value,
                    "category": official_category,
                    "label": str(first_row["label"]),
                    "question": str(first_row["question"]),
                    "type": str(first_row["type"]),
                    "option_codes": option_codes,
                    "option_texts": option_texts,
                    "target_probs": target_probs,
                    "n_respondents": int(total),
                    "qid": f"wvs7:{v_value}",
                }
                attr_rows.append(row)

            if len(attr_rows) < 2:
                raise ValueError(
                    f"WVS-Wave7 {v_value} {attr}: fewer than 2 levels met min_question_respondents={min_question_respondents}"
                )
            marginal_rows.extend(attr_rows)

    if not marginal_rows:
        raise ValueError("WVS-Wave7 produced zero marginal rows under configured thresholds")

    return pd.DataFrame(marginal_rows)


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
