"""Unit tests for `choice_data.persona_spec` validation and fail-fast mapping."""

from __future__ import annotations

import pandas as pd
import pytest

from choice_data.persona_spec import NumericBin, PersonaAttribute, load_persona_spec, standardize_column, standardize_dataframe


def test_default_persona_spec_loads_cleanly() -> None:
    """The pruned `persona_spec.yaml` loads with all core attributes and valid overrides."""
    specs = load_persona_spec()
    assert len(specs) == 61
    for required_attr in ("country", "gender", "age", "education", "race", "political_party"):
        assert required_attr in specs


def test_standardize_column_handles_bins_aliases_missing_overrides_and_multiselect() -> None:
    """Canonical standardization covers numeric bins, aliases, missing tokens, overrides, and multi-select."""
    specs = load_persona_spec()

    ages = pd.Series([18, 34, 65, float("nan")], dtype=object)
    assert standardize_column(ages, attr="age", dataset_key="covid", specs=specs).tolist()[:3] == [
        "18-24",
        "25-34",
        "65+",
    ]

    races = pd.Series(["White; Black or African American", "Asian", float("nan")], dtype=object)
    mapped_races = standardize_column(races, attr="race", dataset_key="wu2025", specs=specs)
    assert mapped_races.iloc[0] == "Black or African American; White"
    assert mapped_races.iloc[1] == "Asian"
    assert pd.isna(mapped_races.iloc[2])


def test_standardize_column_fails_fast_on_unmapped_value() -> None:
    """Unexpected raw values raise ValueError immediately instead of returning silent fallbacks."""
    specs = load_persona_spec()
    with pytest.raises(ValueError, match="unmapped raw value"):
        standardize_column(pd.Series(["UnexpectedCategory"]), attr="gender", dataset_key="wu2025", specs=specs)


def test_persona_attribute_rejects_overlapping_numeric_bins() -> None:
    """Overlapping numeric bins fail validation during PersonaAttribute construction."""
    with pytest.raises(ValueError, match="overlapping numeric_bins"):
        PersonaAttribute(
            name="age",
            prompt="Age",
            levels=("18-24", "25-34"),
            numeric_bins=(NumericBin(18, 25, "18-24"), NumericBin(25, 34, "25-34")),
        )


def test_standardize_dataframe_preserves_non_persona_columns() -> None:
    """Non-persona identifier columns pass through unchanged while persona columns standardize."""
    df = pd.DataFrame({"CASEID": ["r1", "r2"], "country": ["US", "Canada"], "gender": ["Man", "Woman"]})
    out = standardize_dataframe(df, dataset_key="magistro2025")
    assert out["CASEID"].tolist() == ["r1", "r2"]
    assert out["country"].tolist() == ["United States", "Canada"]
    assert out["gender"].tolist() == ["Male", "Female"]
