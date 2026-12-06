"""ISSP US loaders: respondent-level rows (training) and per-subgroup answer distributions of one question (validation)."""

import numpy as np
import pandas as pd

from data.base import DATA_DIR, add_one_hot, validate_persona_columns
from data.persona_spec import DEFAULT_SPEC_PATH, load_persona_spec

ISSP_YEARS: tuple[str, ...] = ("2015", "2016", "2017", "2018", "2019", "2020", "2021", "2022", "2023", "2024")
REQUIRED_TASK_COLS = ("CASEID", "v", "question", "type", "option_codes", "option_texts", "answer_code", "answer_text")


def load_issp_df(year: str) -> pd.DataFrame:
    """Load `data/issp<year>/issp<year>_US_long.parquet`, validate its persona levels, and attach `qid` and `one_hot`.

    Persona columns are the columns between `CASEID` and `v`. `qid` is `issp<year>:<v>`.
    """
    if year not in ISSP_YEARS:
        raise KeyError(f"Unknown ISSP year {year!r}; expected one of {ISSP_YEARS}")
    dataset_name = f"issp{year}"
    parquet_path = DATA_DIR / dataset_name / f"{dataset_name}_US_long.parquet"
    if not parquet_path.is_file():
        raise FileNotFoundError(f"ISSP parquet not found: {parquet_path}")

    df = pd.read_parquet(parquet_path)
    missing_cols = [col for col in REQUIRED_TASK_COLS if col not in df.columns]
    if missing_cols:
        raise KeyError(f"{parquet_path}: missing required columns {missing_cols}")
    if df.columns[0] != "CASEID":
        raise ValueError(f"{parquet_path}: expected first column 'CASEID', got {df.columns[0]!r}")

    # 1. Every column between CASEID and v is a persona attribute holding only canonical levels
    persona_cols = list(df.columns[1 : df.columns.get_loc("v")])
    validate_persona_columns(df, persona_cols)

    # 2. Plain lists for option columns, a global question id, and the respondent's one-hot answer
    for col in ("option_codes", "option_texts"):
        df[col] = df[col].map(list)
    df["qid"] = f"{dataset_name}:" + df["v"].astype(str)
    add_one_hot(df)
    return df


def load_issp_marginals_df(year: str, v: str, attribute: str) -> pd.DataFrame:
    """Answer distribution of ISSP question `v` within each level of persona `attribute` (e.g. v1 by gender).

    One row per level of `attribute` (in `persona_spec.yaml` order) among respondents who answered `v` and reported
    `attribute`. `target_probs` is the share of those respondents choosing each option. Rows have the same columns
    as SubPOP marginal rows (`CASEID`, `attribute`, the persona column, `v`, question fields, `target_probs`, `qid`),
    plus `n_respondents`.
    """
    respondent_df = load_issp_df(year)
    question_df = respondent_df[(respondent_df["v"] == v) & respondent_df[attribute].notna()]
    if question_df.empty:
        raise ValueError(f"issp{year}: no rows for v={v!r} with non-missing {attribute!r}")

    # Every row of one question carries the same wording and options
    first_row = question_df.iloc[0]
    for col in ("question", "type"):
        if question_df[col].nunique() != 1:
            raise ValueError(f"issp{year} {v}: {col!r} differs across respondents")

    attribute_spec = load_persona_spec(DEFAULT_SPEC_PATH)[attribute]
    observed_levels = set(question_df[attribute])
    marginal_rows = []
    for level in attribute_spec.levels:
        if level not in observed_levels:
            continue
        level_df = question_df[question_df[attribute] == level]
        # Mean of one-hot answers = share of the level's respondents choosing each option
        target_probs = np.stack(level_df["one_hot"].to_numpy()).mean(axis=0)
        marginal_rows.append(
            {
                "CASEID": f"ISSP{year}/{attribute}/{level}",
                "attribute": attribute,
                attribute: level,
                "v": v,
                "label": first_row["label"],
                "question": first_row["question"],
                "type": first_row["type"],
                "option_codes": list(first_row["option_codes"]),
                "option_texts": list(first_row["option_texts"]),
                "target_probs": target_probs,
                "n_respondents": len(level_df),
                "qid": first_row["qid"],
            }
        )
    return pd.DataFrame(marginal_rows)
