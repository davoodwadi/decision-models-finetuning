"""Unit tests for output Parquet schema validation, adapters, manifest loading, and PII guardrails."""

from __future__ import annotations

import random

import numpy as np
import pandas as pd
import pytest

from choice_data.adapters import to_choice_records, to_json_records, to_kev_prompt_view
from choice_data.persona_spec import load_persona_spec
from choice_data.schema import (
    add_one_hot,
    compute_file_sha256,
    load_sources_manifest,
    validate_choice_table,
    verify_raw_archive,
)


def _synthetic_choice_df() -> pd.DataFrame:
    return pd.DataFrame(
        [
            {
                "CASEID": "demo_1",
                "qid": "demo:choice_1",
                "year": 2026,
                "v": "choice_1",
                "type": "choice",
                "question": "Which plan do you prefer?",
                "option_texts": ["Plan A", "Plan B"],
                "option_descriptions": ["$10/mo", "$20/mo"],
                "option_codes": [1, 2],
                "answer_code": 2,
                "country": "United States",
                "gender": "Female",
                "age": "25-34",
            },
            {
                "CASEID": "demo_2",
                "qid": "demo:rating_1",
                "year": 2026,
                "v": "rating_1",
                "type": "score",
                "question": "How strongly do you support this policy?",
                "option_texts": ["1. Strongly oppose", "2.", "3. Strongly support"],
                "option_descriptions": None,
                "option_codes": [1, 2, 3],
                "answer_code": 1,
                "country": "Canada",
                "gender": "Male",
                "age": "35-44",
            },
        ]
    )


def test_validate_choice_table_accepts_valid_synthetic_table() -> None:
    """A schema-compliant choice and score table passes validation including canonical persona checks."""
    df = _synthetic_choice_df()
    validate_choice_table(
        df,
        dataset_key="demo",
        expected_respondents=2,
        expected_tasks=2,
        persona_specs=load_persona_spec(),
    )


def test_validate_choice_table_rejects_pii_columns() -> None:
    """Direct-identifier or geolocation columns fail schema validation immediately."""
    df = _synthetic_choice_df()
    df["IPAddress"] = "127.0.0.1"
    with pytest.raises(ValueError, match="forbidden PII"):
        validate_choice_table(df, dataset_key="demo")


def test_validate_choice_table_rejects_bad_answer_code_and_non_canonical_persona() -> None:
    """Out-of-range answer codes and non-canonical persona levels raise ValueError."""
    bad_ans = _synthetic_choice_df()
    bad_ans.loc[0, "answer_code"] = 99
    with pytest.raises(ValueError, match="answer_code"):
        validate_choice_table(bad_ans, dataset_key="demo")

    bad_persona = _synthetic_choice_df()
    bad_persona.loc[0, "gender"] = "NotCanonical"
    with pytest.raises(ValueError, match="non-canonical level"):
        validate_choice_table(bad_persona, dataset_key="demo", persona_specs=load_persona_spec())


def test_adapters_build_records_kev_views_and_json_records() -> None:
    """Model-agnostic adapters convert Parquet rows into records, KEV views, and JSON dicts cleanly."""
    df = add_one_hot(_synthetic_choice_df())
    assert np.allclose(df.loc[0, "one_hot"], [0.0, 1.0])
    assert np.allclose(df.loc[1, "one_hot"], [1.0, 0.0, 0.0])

    records = to_choice_records(df, persona_columns=["gender", "age"], include_country=True)
    assert len(records) == 2
    assert records[0]["personas"] == {"country": "United States", "gender": "Female", "age": "25-34"}

    choice_view = to_kev_prompt_view(records[0], rng=random.Random(0))
    choice_q = choice_view["questions"]["demo:choice_1"]
    assert choice_q["criteria"] == {"Plan A": "$10/mo", "Plan B": "$20/mo"}
    assert choice_q["target"] == {"Plan A": 0.0, "Plan B": 1.0}

    score_view = to_kev_prompt_view(records[1])
    score_q = score_view["questions"]["demo:rating_1"]
    assert score_q["criteria"] == ["1. Strongly oppose", "2.", "3. Strongly support"]
    assert score_q["target"] == {"0": 1.0, "1": 0.0, "2": 0.0}

    json_rows = to_json_records(records)
    assert isinstance(json_rows[0]["human_dist"], list)


def test_sources_manifest_and_verify_raw_archive(tmp_path) -> None:
    """`sources.yaml` loads all nine datasets and `verify_raw_archive` enforces byte size and SHA-256."""
    manifest = load_sources_manifest()
    assert len(manifest) == 9
    for key, entry in manifest.items():
        assert len(str(entry["sha256"])) == 64, f"{key}: invalid sha256"
        assert int(entry["raw_size_bytes"]) > 0

    mock_file = tmp_path / "demo" / "archive.bin"
    mock_file.parent.mkdir(parents=True)
    mock_file.write_bytes(b"synthetic-archive-payload")
    mock_manifest = {
        "demo": {
            "raw_filename": "archive.bin",
            "archive_url": "https://example.org/demo",
            "raw_size_bytes": len(b"synthetic-archive-payload"),
            "sha256": compute_file_sha256(mock_file),
        }
    }
    assert verify_raw_archive("demo", tmp_path, manifest=mock_manifest) == mock_file

    mock_file.write_bytes(b"corrupted-archive-payload")
    with pytest.raises(ValueError, match="SHA-256 mismatch"):
        verify_raw_archive("demo", tmp_path, manifest=mock_manifest)
