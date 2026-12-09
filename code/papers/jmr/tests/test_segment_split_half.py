"""Tests for `compute_human_segment_split_half` (human ceiling of the live segment metrics)."""

import numpy as np
import pandas as pd
import pytest

from src.evaluation.het_metrics import compute_human_segment_split_half


def _raw_df(level_means: dict[str, float], n_per_level: int, n_questions: int, seed: int) -> pd.DataFrame:
    """Binary questions where each `group` level answers 1 with probability `level_means[level]`."""
    rng = np.random.default_rng(seed)
    rows = []
    for q in range(n_questions):
        for level, p_yes in level_means.items():
            answers = rng.random(n_per_level) < p_yes
            rows.extend(
                {"qid": f"q{q}", "option_codes": [1, 2], "answer_code": 2 if a else 1, "group": level, "pair": level[:1]}
                for a in answers
            )
    return pd.DataFrame(rows)


def test_large_clear_differences_reach_the_ceiling():
    """Big cells with well-separated levels: halves agree almost perfectly on both metrics."""
    raw = _raw_df({"a": 0.2, "b": 0.5, "c": 0.8}, n_per_level=4000, n_questions=3, seed=0)
    by_attr = compute_human_segment_split_half(
        raw, attributes=["group"], level_order={"group": ["a", "b", "c"]}, n_splits=5, seed=1
    )
    assert by_attr.loc["group", "segment_r2_split_half"] > 0.99
    assert by_attr.loc["group", "contrast_r_split_half"] > 0.999
    assert by_attr.loc["group", "n_levels"] == 3
    assert by_attr.loc["group", "n_questions"] == 3


def test_no_true_difference_gives_low_reliability_and_two_levels_have_no_r():
    """Identical levels: the halves only share noise, so the R² ceiling is far below 1."""
    raw = _raw_df({"a": 0.5, "b": 0.5}, n_per_level=50, n_questions=5, seed=2)
    raw["pair"] = raw["group"]
    by_attr = compute_human_segment_split_half(
        raw, attributes=["pair"], level_order={"pair": ["a", "b"]}, n_splits=20, seed=3
    )
    assert by_attr.loc["pair", "segment_r2_split_half"] < 0.5
    assert np.isnan(by_attr.loc["pair", "contrast_r_split_half"])


def test_unknown_level_fails_fast():
    raw = _raw_df({"a": 0.2, "b": 0.8}, n_per_level=10, n_questions=1, seed=4)
    with pytest.raises(ValueError, match="not in persona_spec"):
        compute_human_segment_split_half(raw, attributes=["group"], level_order={"group": ["a"]}, n_splits=2)
