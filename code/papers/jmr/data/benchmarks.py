"""Unified 1-trait marginal and respondent-level loaders for JMR candidate evaluation benchmarks.

Provides five canonical benchmarks standardized against `data/persona_spec.yaml`, filtered strictly to
eligible binary and ordered categorical (Likert) items with zero respondent or demographic-level
exclusions (matching `manuscript/jmr/metrics.md`):

- `shed2025`: Federal Reserve SHED 2025 (114 eligible binary + ordinal items)
- `hints7`: NCI HINTS 7 (122 eligible binary + ordinal items)
- `twin2k_pricing`: Twin-2K-500 40-product pricing study (`QID9_*`, 440 binary items)
- `twin2k_survey`: Twin-2K-500 non-pricing survey & behavioral items (498 binary + ordinal items)
- `wvs7_val50`: WVS Wave 7 US curated development set (40 eligible binary + ordinal items)
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

from data.persona_spec import DEFAULT_SPEC_PATH, load_persona_spec
from src.het_metrics import PROB_SUM_TOLERANCE, option_score_vector

PAPER_DIR = Path(__file__).resolve().parents[1]
REPO_ROOT = PAPER_DIR.parents[2]
SHARED_DATA_DIR = REPO_ROOT / "code" / "data"

REQUIRED_RAW_COLS = (
    "CASEID",
    "v",
    "label",
    "question",
    "type",
    "option_codes",
    "option_texts",
    "answer_code",
    "answer_text",
)

CORE_MARKETING_ATTRS: tuple[str, ...] = ("gender", "age", "education", "family_income")


@dataclass(frozen=True)
class BenchmarkSpec:
    """Declarative specification for one held-out or development evaluation benchmark."""

    name: str
    display_name: str
    parquet_path: Path
    attributes: tuple[str, ...]
    core_attributes: tuple[str, ...]
    question_filter: Callable[[pd.Series], pd.Series] | None = None


def _wvs7_val50_filter(v_series: pd.Series) -> pd.Series:
    from src.dev_eval import WVS7_VAL50_QUESTIONS

    allowed = set(WVS7_VAL50_QUESTIONS)
    return v_series.astype(str).isin(allowed)


def _twin2k_pricing_filter(v_series: pd.Series) -> pd.Series:
    return v_series.astype(str).str.startswith("QID9_")


def _twin2k_survey_filter(v_series: pd.Series) -> pd.Series:
    return ~v_series.astype(str).str.startswith("QID9_")


BENCHMARK_SPECS: dict[str, BenchmarkSpec] = {
    "shed2025": BenchmarkSpec(
        name="shed2025",
        display_name="SHED 2025",
        parquet_path=SHARED_DATA_DIR / "SHED" / "shed2025_long.parquet",
        attributes=("gender", "age", "education", "family_income", "race", "region"),
        core_attributes=("gender", "age", "education", "family_income"),
    ),
    "hints7": BenchmarkSpec(
        name="hints7",
        display_name="HINTS 7",
        parquet_path=SHARED_DATA_DIR / "HINTS" / "hints7_long.parquet",
        attributes=("gender", "age", "education", "family_income", "political_ideology"),
        core_attributes=("gender", "age", "education", "family_income"),
    ),
    "twin2k_pricing": BenchmarkSpec(
        name="twin2k_pricing",
        display_name="Twin-2K-500 Pricing",
        parquet_path=SHARED_DATA_DIR / "Twin-2K-500" / "twin2k_US_long.parquet",
        attributes=("gender", "age", "education", "family_income", "political_party", "religion", "race"),
        core_attributes=("gender", "age", "education", "family_income"),
        question_filter=_twin2k_pricing_filter,
    ),
    "twin2k_survey": BenchmarkSpec(
        name="twin2k_survey",
        display_name="Twin-2K-500 Survey",
        parquet_path=SHARED_DATA_DIR / "Twin-2K-500" / "twin2k_US_long.parquet",
        attributes=("gender", "age", "education", "family_income", "political_party", "religion", "race"),
        core_attributes=("gender", "age", "education", "family_income"),
        question_filter=_twin2k_survey_filter,
    ),
    "wvs7_val50": BenchmarkSpec(
        name="wvs7_val50",
        display_name="WVS7 val50",
        parquet_path=PAPER_DIR / "data" / "WVS-Wave7" / "wvs7_US_long.parquet",
        attributes=("gender", "age", "education", "race", "political_party", "religion"),
        core_attributes=("gender", "age", "education"),
        question_filter=_wvs7_val50_filter,
    ),
}

BENCHMARK_ORDER: tuple[str, ...] = (
    "shed2025",
    "hints7",
    "twin2k_pricing",
    "twin2k_survey",
    "wvs7_val50",
)


def get_benchmark_spec(name: str) -> BenchmarkSpec:
    """Look up a `BenchmarkSpec` by canonical name, raising `KeyError` if unknown."""
    if name not in BENCHMARK_SPECS:
        raise KeyError(f"Unknown benchmark {name!r}; expected one of {sorted(BENCHMARK_SPECS)}")
    return BENCHMARK_SPECS[name]


def load_benchmark_raw_df(name: str) -> pd.DataFrame:
    """Load respondent-level rows for `name`, filtered to eligible binary and ordinal items.

    Validates required columns, persona levels against `persona_spec.yaml`, non-null `answer_code`
    membership in `option_codes`, unique question text/type per `v`, and positive human variance
    `sigma_q > 0`. Attaches `qid = f"{name}:{v}"` and `num_options`.
    """
    spec = get_benchmark_spec(name)
    if not spec.parquet_path.is_file():
        raise FileNotFoundError(f"Benchmark {name!r} parquet not found: {spec.parquet_path}")

    # Load only the columns needed for evaluation and persona validation
    load_cols = list(dict.fromkeys((*REQUIRED_RAW_COLS, *spec.attributes)))
    df = pd.read_parquet(spec.parquet_path, columns=load_cols)

    missing_cols = [col for col in load_cols if col not in df.columns]
    if missing_cols:
        raise KeyError(f"Benchmark {name!r} parquet missing required columns: {missing_cols}")

    if spec.question_filter is not None:
        df = df[spec.question_filter(df["v"])].copy()
        if df.empty:
            raise ValueError(f"Benchmark {name!r}: question_filter matched zero rows")

    # Validate every requested demographic attribute and every non-null level against persona_spec.yaml
    persona_specs = load_persona_spec(DEFAULT_SPEC_PATH)
    for attr in spec.attributes:
        if attr not in persona_specs:
            raise KeyError(f"Benchmark {name!r}: attribute {attr!r} not in persona_spec.yaml")
        allowed_levels = set(persona_specs[attr].levels)
        observed_levels = set(df[attr].dropna().astype(str).unique())
        unknown_levels = observed_levels - allowed_levels
        if unknown_levels:
            raise ValueError(
                f"Benchmark {name!r} attribute {attr!r} has non-canonical levels: {sorted(unknown_levels)}"
            )

    if df["answer_code"].isna().any():
        n_na = int(df["answer_code"].isna().sum())
        raise ValueError(f"Benchmark {name!r} contains {n_na} NaN answer_code rows")

    # Compute question-level option counts once and keep all eligible binary (K=2) + ordinal (type=='score') items
    q_first = df.groupby("v", sort=False).agg(
        q_type=("type", "first"),
        option_codes=("option_codes", "first"),
        n_q_texts=("question", "nunique"),
        n_q_types=("type", "nunique"),
    )
    bad_text = q_first[q_first["n_q_texts"] > 1].index.tolist()
    if bad_text:
        raise ValueError(f"Benchmark {name!r}: multiple question texts for v={bad_text[:5]}")
    bad_type = q_first[q_first["n_q_types"] > 1].index.tolist()
    if bad_type:
        raise ValueError(f"Benchmark {name!r}: multiple question types for v={bad_type[:5]}")

    q_num_options = q_first["option_codes"].map(len)
    eligible_mask = (q_first["q_type"] == "score") | (q_num_options == 2)
    eligible_vs = set(q_first.index[eligible_mask].tolist())
    if not eligible_vs:
        raise ValueError(f"Benchmark {name!r}: zero eligible binary or ordinal items found")

    df = df[df["v"].isin(eligible_vs)].copy()
    df["qid"] = f"{name}:" + df["v"].astype(str)
    df["num_options"] = df["v"].map(q_num_options).astype(int)
    return df


def build_benchmark_marginals_df(name: str, *, raw_df: pd.DataFrame | None = None) -> pd.DataFrame:
    """Aggregate respondent-level microdata into exact 1-trait subgroup marginals with zero dropped levels.

    Returns a DataFrame compatible with `data.base.build_long_records` (each row populates only its
    own `attribute` column with `level` and sets all other persona columns to `None`), plus `sigma_q`,
    `n_respondents`, `target_probs`, `attribute`, `level`, and `num_options`.
    """
    spec = get_benchmark_spec(name)
    persona_specs = load_persona_spec(DEFAULT_SPEC_PATH)
    df = load_benchmark_raw_df(name) if raw_df is None else raw_df

    marginal_rows: list[dict] = []
    for qid, q_df in df.groupby("qid", sort=False):
        first_row = q_df.iloc[0]
        v_value = str(first_row["v"])
        label = str(first_row["label"])
        question = str(first_row["question"])
        q_type = str(first_row["type"])
        option_codes = [int(c) for c in first_row["option_codes"]]
        option_texts = [str(t) for t in first_row["option_texts"]]
        num_options = len(option_codes)

        if num_options != len(option_texts) or num_options < 2:
            raise ValueError(
                f"{qid}: invalid option arrays ({num_options} codes, {len(option_texts)} texts)"
            )

        code_to_idx = {code: idx for idx, code in enumerate(option_codes)}
        ans_idx = q_df["answer_code"].astype(int).map(code_to_idx)
        if ans_idx.isna().any():
            bad_codes = sorted(set(q_df["answer_code"].astype(int).unique()) - set(option_codes))
            raise ValueError(f"{qid}: answer_code values {bad_codes} not in option_codes {option_codes}")
        ans_idx_arr = ans_idx.to_numpy(dtype=np.int64)

        scores = option_score_vector(num_options)
        y_all = scores[ans_idx_arr]
        sigma_q = float(np.std(y_all, ddof=0))
        if sigma_q <= 0.0:
            raise ValueError(f"{qid}: zero human response variance (sigma_q=0)")

        for attr in spec.attributes:
            col_vals = q_df[attr]
            valid_mask = col_vals.notna().to_numpy()
            if not np.any(valid_mask):
                raise ValueError(f"{qid}: attribute {attr!r} is completely null")
            attr_str = col_vals.to_numpy()[valid_mask].astype(str)
            attr_ans = ans_idx_arr[valid_mask]

            # Iterate levels in canonical persona_spec.yaml order; keep EVERY realized level (n >= 1)
            realized_set = set(pd.unique(attr_str).tolist())
            ordered_levels = [lvl for lvl in persona_specs[attr].levels if lvl in realized_set]
            if len(ordered_levels) < 2:
                raise ValueError(
                    f"{qid} ({attr}): expected >= 2 realized demographic levels, got {ordered_levels}"
                )

            for level in ordered_levels:
                lvl_ans = attr_ans[attr_str == level]
                n_resp = int(len(lvl_ans))
                counts = np.bincount(lvl_ans, minlength=num_options).astype(np.float64)
                target_probs = counts / float(n_resp)
                if abs(float(target_probs.sum()) - 1.0) > PROB_SUM_TOLERANCE:
                    raise ValueError(
                        f"{qid} {attr}={level}: target_probs sum to {float(target_probs.sum()):.6f}"
                    )

                row: dict[str, object] = {"CASEID": f"{name}/{attr}/{level}"}
                for col_attr in spec.attributes:
                    row[col_attr] = level if col_attr == attr else None
                row["attribute"] = attr
                row["level"] = level
                row["v"] = v_value
                row["label"] = label
                row["question"] = question
                row["type"] = q_type
                row["option_codes"] = option_codes
                row["option_texts"] = option_texts
                row["num_options"] = num_options
                row["target_probs"] = target_probs
                row["n_respondents"] = n_resp
                row["sigma_q"] = sigma_q
                row["qid"] = str(qid)
                marginal_rows.append(row)

    if not marginal_rows:
        raise ValueError(f"Benchmark {name!r}: produced zero marginal rows")
    return pd.DataFrame(marginal_rows)
