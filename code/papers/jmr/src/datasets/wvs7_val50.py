"""Curated WVS Wave 7 US (`wvs7_val50`) dataset constants and marginal loader."""

from __future__ import annotations

from collections.abc import Sequence
from pathlib import Path

import numpy as np
import pandas as pd

from data.persona_spec import DEFAULT_SPEC_PATH, load_persona_spec
from data.wvs import (
    WVS_AUDIT_PATH,
    WVS_PARQUET_PATH,
    load_wvs_audit_df,
    load_wvs_df,
)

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
