"""Fail-fast unit tests for the simplified Experiment 2 pipeline (`exp2/data/` + `exp2/src/ols.py`)."""

from __future__ import annotations

import math
from pathlib import Path
import sys

import numpy as np
import pandas as pd
import pytest
import statsmodels.api as sm

# Keep `exp2/` ahead of `code/` on sys.path so `import data.*` always resolves to `exp2/data/`
EXP2_DIR = Path(__file__).resolve().parents[1]
V2_SRC_DIR = EXP2_DIR.parent / "src"
if str(EXP2_DIR) not in sys.path:
    sys.path.insert(0, str(EXP2_DIR))
if str(V2_SRC_DIR) not in sys.path:
    sys.path.append(str(V2_SRC_DIR))

from data.base import CODE_DIR, build_long_records, group_records_by_state, make_view  # noqa: E402
from data.covid import COVID_PARQUET_PATH, load_covid_df  # noqa: E402
from data.kreps2021 import KREPS2021_PARQUET_PATH, load_kreps2021_df  # noqa: E402
from data.persona_spec import DEFAULT_SPEC_PATH, load_persona_spec  # noqa: E402
from src.ols import (  # noqa: E402
    VACCINES_2020_ATTRIBUTES,
    VACCINES_2021_ATTRIBUTES,
    attach_predictions_df,
    build_vaccines_2020_design,
    build_vaccines_2021_design,
    evaluate_replacement,
    fit_ols_slopes,
    interpolate_effective_human_n,
    normalize_partworths,
    partworth_table,
    task_probs_to_ols_outcomes,
)


@pytest.fixture(scope="module")
def vaccines_2021_df() -> pd.DataFrame:
    raw_df = load_kreps2021_df()
    return raw_df.loc[raw_df["v"] == "vax_bin"].reset_index(drop=True)


@pytest.fixture(scope="module")
def vaccines_2020_df() -> pd.DataFrame:
    raw_df = load_covid_df()
    return raw_df.loc[raw_df["v"] == "vax_choice"].reset_index(drop=True)


def test_data_snapshot_isolated_inside_exp2() -> None:
    """Verify every data module and file path resolves strictly inside `exp2/data/`, never live `code/data/`."""
    import data
    import data.base
    import data.covid
    import data.kreps2021
    import data.persona_spec

    expected_data_root = (EXP2_DIR / "data").resolve()
    for path in (DEFAULT_SPEC_PATH, KREPS2021_PARQUET_PATH, COVID_PARQUET_PATH):
        assert path.resolve().is_relative_to(expected_data_root), f"{path} is outside {expected_data_root}"
        assert path.exists(), f"Missing frozen data file: {path}"
    for module in (data, data.base, data.persona_spec, data.kreps2021, data.covid):
        module_path = Path(module.__file__).resolve()
        assert module_path.is_relative_to(expected_data_root), f"{module.__name__} loaded from {module_path}"


def test_datasets_and_canonical_personas(
    vaccines_2021_df: pd.DataFrame,
    vaccines_2020_df: pd.DataFrame,
) -> None:
    """Verify exact panel dimensions and canonical `persona_spec.yaml` columns on both datasets."""
    assert len(vaccines_2021_df) == 1_096 * 7
    assert vaccines_2021_df["CASEID"].nunique() == 1_096
    assert (vaccines_2021_df.groupby("CASEID").size() == 7).all()

    assert len(vaccines_2020_df) == 1_971 * 5
    assert vaccines_2020_df["CASEID"].nunique() == 1_971
    assert (vaccines_2020_df.groupby("CASEID").size() == 5).all()

    persona_specs = load_persona_spec()
    persona_cols_2021 = [col for col in persona_specs if col in vaccines_2021_df.columns and col != "country"]
    persona_cols_2020 = [col for col in persona_specs if col in vaccines_2020_df.columns and col != "country"]
    assert len(persona_cols_2021) == 23
    assert len(persona_cols_2020) == 16
    assert "country" in vaccines_2021_df.columns and "country" in vaccines_2020_df.columns


def test_ols_matches_statsmodels_and_option_a_invariants(
    vaccines_2021_df: pd.DataFrame,
    vaccines_2020_df: pd.DataFrame,
) -> None:
    """Verify exact numpy vs. statsmodels OLS parity and Option A zero-sum / unit-mean-range invariants."""
    dataset_configs = (
        (vaccines_2021_df, build_vaccines_2021_design, VACCINES_2021_ATTRIBUTES, 11, 16),
        (vaccines_2020_df, build_vaccines_2020_design, VACCINES_2020_ATTRIBUTES, 11, 18),
    )
    for choice_df, build_design, attributes, expected_slopes, expected_levels in dataset_configs:
        design = build_design(choice_df)
        assert design.design_matrix.shape[1] == 1 + expected_slopes

        # Numpy lstsq solver must match statsmodels OLS to machine precision
        numpy_slopes = fit_ols_slopes(design.design_matrix, design.human_outcomes)
        statsmodels_slopes = sm.OLS(design.human_outcomes, design.design_matrix).fit().params[1:]
        np.testing.assert_allclose(numpy_slopes, statsmodels_slopes, rtol=1e-10, atol=1e-12)

        # Option A invariants: every attribute sums to 0, and mean attribute range equals 1
        normalized = normalize_partworths(numpy_slopes, attributes)
        assert normalized.shape == (expected_levels,)
        cursor = 0
        attribute_ranges = []
        for attr in attributes:
            attribute_block = normalized[cursor : cursor + attr.num_levels]
            cursor += attr.num_levels
            assert abs(float(attribute_block.sum())) < 1e-12
            attribute_ranges.append(float(attribute_block.max() - attribute_block.min()))
        assert abs(float(np.mean(attribute_ranges)) - 1.0) < 1e-12

        # Converting ground-truth one_hot vectors through task_probs_to_ols_outcomes must recover human_outcomes
        human_one_hot_matrix = np.stack(choice_df["one_hot"].to_numpy())
        np.testing.assert_allclose(
            task_probs_to_ols_outcomes(human_one_hot_matrix, design),
            design.human_outcomes,
            atol=1e-15,
        )


def test_vaccines_2020_human_partworths_match_v2_normalized_partworths(
    vaccines_2020_df: pd.DataFrame,
) -> None:
    """Verify exact numerical consistency between exp2's Vaccines 2020 OLS and v2's `normalized_partworths.py`."""
    import normalized_partworths as v2_partworths

    design = build_vaccines_2020_design(vaccines_2020_df)
    exp2_table = partworth_table(design, design.human_outcomes)

    raw_slopes = fit_ols_slopes(design.design_matrix, design.human_outcomes)
    v2_covid_spec = v2_partworths.DATASET_SPECS["covid"]["covid"]
    raw_terms = [
        raw_term
        for attr_spec in v2_covid_spec.values()
        for raw_term, _ in attr_spec.non_ref_levels
    ]
    v2_input_df = pd.DataFrame(
        {
            "model": "covid",
            "human_pop_beta": raw_slopes,
            "model_pop_beta": raw_slopes,
        },
        index=raw_terms,
    )
    v2_reference_df = v2_partworths.normalized_partworths_df(v2_input_df, "covid")
    np.testing.assert_allclose(
        exp2_table["human_partworth"].to_numpy(),
        v2_reference_df["human_pop_beta"].to_numpy(),
        rtol=1e-12,
        atol=1e-12,
    )


def test_evaluate_replacement_and_attach_predictions(vaccines_2021_df: pd.DataFrame) -> None:
    """Verify replacement identities, fail-fast checks, prediction attachment, and effective-n interpolation."""
    design = build_vaccines_2021_design(vaccines_2021_df)
    sorted_ids = sorted(vaccines_2021_df["CASEID"].unique().tolist())
    recruited_n50 = set(np.random.default_rng(0).permutation(sorted_ids)[:50].tolist())

    # A perfect oracle model must yield 0.0 replacement and pure-synthetic MSE for any n
    oracle_metrics = evaluate_replacement(design, recruited_n50, design.human_outcomes.copy())
    assert oracle_metrics["num_recruited"] == 50.0
    assert oracle_metrics["num_unrecruited"] == float(len(sorted_ids) - 50)
    assert oracle_metrics["mse_replacement"] == pytest.approx(0.0, abs=1e-15)
    assert oracle_metrics["mse_pure_synthetic_unrecruited"] == pytest.approx(0.0, abs=1e-15)
    assert oracle_metrics["mse_pure_synthetic_full"] == pytest.approx(0.0, abs=1e-15)
    assert oracle_metrics["mse_human_only"] > 0.0

    # At n=0, replacement equals pure synthetic full, and human_only is undefined (NaN)
    rng = np.random.default_rng(7)
    noisy_outcomes = np.clip(
        design.human_outcomes + rng.normal(0.0, 0.25, size=len(design.human_outcomes)), 0.01, 0.99
    )
    metrics_n0 = evaluate_replacement(design, set(), noisy_outcomes)
    assert math.isnan(metrics_n0["mse_human_only"])
    assert metrics_n0["mse_replacement"] == pytest.approx(metrics_n0["mse_pure_synthetic_full"], abs=1e-15)
    assert metrics_n0["mse_replacement"] == pytest.approx(metrics_n0["mse_pure_synthetic_unrecruited"], abs=1e-15)

    # Unknown respondent IDs must fail fast instead of silently treating them as absent
    with pytest.raises(ValueError, match="do not exist"):
        evaluate_replacement(design, {"NON_EXISTENT_CASEID"}, noisy_outcomes)

    # attach_predictions_df must align probabilities and compute exact nats CE
    uniform_probs = np.full((len(vaccines_2021_df), 2), 0.5, dtype=np.float64)
    preds_df = attach_predictions_df(vaccines_2021_df, uniform_probs)
    assert len(preds_df) == len(vaccines_2021_df)
    np.testing.assert_allclose(preds_df["task_ce_nats"].to_numpy(), np.log(2.0), rtol=1e-12)

    # Effective-n interpolation checks (exact interior match + NaN outside bounds)
    mock_human_curve = pd.DataFrame({"num_recruited": [5, 25, 100, 300], "mean_mse": [0.40, 0.20, 0.10, 0.02]})
    effective_n, saving_pct = interpolate_effective_human_n(
        target_mse=0.10, num_recruited=25, human_baseline_curve=mock_human_curve
    )
    assert effective_n == pytest.approx(100.0)
    assert saving_pct == pytest.approx(75.0)
    oob_n, oob_pct = interpolate_effective_human_n(
        target_mse=0.005, num_recruited=25, human_baseline_curve=mock_human_curve
    )
    assert math.isnan(oob_n) and math.isnan(oob_pct)


def test_data_base_records_grouping_and_strict_kev_encoding(
    vaccines_2021_df: pd.DataFrame,
    vaccines_2020_df: pd.DataFrame,
) -> None:
    """Verify `exp2/data/base.py` records, state grouping, and strict KEV encoding across all persona attributes."""
    if str(CODE_DIR) not in sys.path:
        sys.path.append(str(CODE_DIR))
    from models.kev_pointer import KevEncoder

    encoder = KevEncoder.for_base("jaredpalmer/kev-0.8b")
    persona_specs = load_persona_spec()

    for dataset_label, choice_df, tasks_per_respondent in (
        ("vaccines_2021", vaccines_2021_df, 7),
        ("vaccines_2020", vaccines_2020_df, 5),
    ):
        # Take the first 3 respondents and use all canonical persona columns present in the dataset
        first_three_ids = choice_df["CASEID"].drop_duplicates().iloc[:3]
        sample_df = choice_df.loc[choice_df["CASEID"].isin(first_three_ids)].reset_index(drop=True)
        persona_cols = [col for col in persona_specs if col in sample_df.columns and col != "country"]

        records = build_long_records(sample_df, persona_cols=persona_cols, include_country=False)
        assert len(records) == 3 * tasks_per_respondent

        grouped_bundle = group_records_by_state(records, name=f"test_{dataset_label}")
        assert len(grouped_bundle["records"]) == len(sample_df)
        assert len(grouped_bundle["packed_views"]) <= 3

        # Every packed view must tokenize cleanly under strict=True (zero truncation)
        for packed_view in grouped_bundle["packed_views"]:
            encoded_inputs, prepared_questions = encoder.prepare(packed_view)
            assert len(encoded_inputs["ids"]) > 0
            assert len(prepared_questions) == len(packed_view["questions"])

        preview_header, preview_text = encoder.preview(make_view(records[0]))
        assert "strict=True" in preview_header
        assert "<|fim_prefix|>" in preview_text and "<|fim_middle|>" in preview_text and "<|box_start|>" in preview_text


def test_effective_weight_survives_parameter_offload() -> None:
    """Verify `_effective_weight` on a merged `nn.Linear` is not wiped when `mod.weight.data` is offloaded."""
    import torch
    from data.base import _effective_weight

    linear_layer = torch.nn.Linear(8, 4, bias=False, dtype=torch.bfloat16)
    expected_weight = linear_layer.weight.detach().clone()
    effective_weight = _effective_weight(linear_layer, torch.bfloat16)

    # Simulate `_offload_proj` emptying `linear_layer.weight.data`
    linear_layer.weight.data = torch.empty(0, dtype=torch.bfloat16)
    assert effective_weight.shape == (4, 8)
    assert torch.equal(effective_weight, expected_weight)

