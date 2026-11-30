"""Model-agnostic adapters converting standardized Parquet rows into training and evaluation records."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
import random

import pandas as pd

from choice_data.persona_spec import load_persona_spec
from choice_data.schema import add_one_hot, option_descriptions_or_none

COUNTRY_COLUMN = "country"


def build_persona_prompt_names() -> dict[str, str]:
    """Return the mapping from canonical covariate column name to human-readable prompt label."""
    specs = load_persona_spec()
    return {name: spec.prompt for name, spec in specs.items()}


def to_choice_records(
    choice_dataframe: pd.DataFrame,
    persona_columns: Sequence[str],
    *,
    include_country: bool = False,
    persona_names: Mapping[str, str] | None = None,
) -> list[dict[str, object]]:
    """Convert standardized Parquet rows into framework-agnostic choice-task record dictionaries."""
    prompt_names = persona_names if persona_names is not None else build_persona_prompt_names()
    working_df = choice_dataframe if "one_hot" in choice_dataframe.columns else add_one_hot(choice_dataframe)

    if include_country and COUNTRY_COLUMN not in working_df.columns:
        raise KeyError("Expected 'country' column in choice_dataframe when include_country=True")

    non_country_cols = [col for col in persona_columns if col != COUNTRY_COLUMN]
    missing_persona_cols = [col for col in non_country_cols if col not in working_df.columns]
    if missing_persona_cols:
        raise KeyError(f"Requested persona_columns not found in choice_dataframe: {missing_persona_cols}")

    ordered_cols = [COUNTRY_COLUMN, *non_country_cols] if include_country else non_country_cols
    has_arm = "arm" in working_df.columns

    records: list[dict[str, object]] = []
    for row in working_df.to_dict("records"):
        personas = {col: row[col] for col in ordered_cols if pd.notna(row[col])}
        opt_descs = option_descriptions_or_none(row["option_descriptions"])
        record: dict[str, object] = {
            "CASEID": row["CASEID"],
            "qid": row["qid"],
            "year": row["year"],
            "v": row["v"],
            "type": row["type"],
            "question": row["question"],
            "option_texts": list(row["option_texts"]),
            "option_descriptions": opt_descs,
            "personas": personas,
            "attribute": "+".join(personas.keys()) if personas else "none",
            "persona": ", ".join(f"{prompt_names[col]}={val}" for col, val in personas.items()) if personas else "All",
            "n": 1,
            "human_dist": row["one_hot"],
        }
        if has_arm:
            record["arm"] = row["arm"]
        records.append(record)
    return records


def to_kev_prompt_view(
    choice_record: Mapping[str, object],
    *,
    rng: random.Random | None = None,
    persona_names: Mapping[str, str] | None = None,
) -> dict[str, object]:
    """Convert one choice-task record into a single-question decision-model prompt view."""
    prompt_names = persona_names if persona_names is not None else build_persona_prompt_names()
    qid = str(choice_record["qid"])
    question_type = str(choice_record["type"])
    option_texts = list(choice_record["option_texts"])  # type: ignore[arg-type]
    option_descs = choice_record["option_descriptions"]
    human_dist = choice_record["human_dist"]
    personas_dict = dict(choice_record["personas"])  # type: ignore[arg-type]

    persona_items = list(personas_dict.items())
    if rng is not None and len(persona_items) > 1:
        rng.shuffle(persona_items)
    state_lines = [f"{prompt_names[col]}: {val}" for col, val in persona_items]

    if question_type == "score":
        if len(option_texts) != len(human_dist):  # type: ignore[arg-type]
            raise ValueError(f"{qid}: option_texts ({len(option_texts)}) != human_dist ({len(human_dist)})")  # type: ignore[arg-type]
        criteria: list[str] | dict[str, object] = option_texts
        target = {str(index): float(prob) for index, prob in enumerate(human_dist)}  # type: ignore[arg-type]
    elif question_type == "choice":
        if option_descs is not None:
            criteria = dict(zip(option_texts, option_descs, strict=True))  # type: ignore[arg-type]
        else:
            criteria = {text: None for text in option_texts}
        if len(criteria) != len(option_texts):
            raise ValueError(f"{qid}: duplicate option_texts in choice question: {option_texts!r}")
        target = {text: float(prob) for text, prob in zip(option_texts, human_dist, strict=True)}  # type: ignore[arg-type]
    else:
        raise ValueError(f"{qid}: unexpected question type {question_type!r}")

    return {
        "state": "\n".join(state_lines),
        "questions": {
            qid: {
                "type": question_type,
                "instructions": choice_record["question"],
                "criteria": criteria,
                "target": target,
            }
        },
    }


def to_kev_prompt_views(
    choice_records: Sequence[Mapping[str, object]],
    *,
    rng: random.Random | None = None,
    persona_names: Mapping[str, str] | None = None,
) -> list[dict[str, object]]:
    """Convert a sequence of choice-task records into decision-model prompt views."""
    prompt_names = persona_names if persona_names is not None else build_persona_prompt_names()
    return [to_kev_prompt_view(record, rng=rng, persona_names=prompt_names) for record in choice_records]


def to_json_records(choice_records: Sequence[Mapping[str, object]]) -> list[dict[str, object]]:
    """Convert choice-task records into plain JSON-serializable dicts for Hugging Face or PyTorch loaders."""
    serializable: list[dict[str, object]] = []
    for record in choice_records:
        item = dict(record)
        item["human_dist"] = [float(prob) for prob in record["human_dist"]]  # type: ignore[union-attr]
        serializable.append(item)
    return serializable
