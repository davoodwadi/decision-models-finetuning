"""Kreps et al. (2020) Vaccines 2020 (`covid_US_long.parquet`) loader, profile decoder, and persona regimes.

Self-contained inside `exp2/data/` so Experiment 2 never imports `code/papers/sim-respondents/src/data/`.
Matches Kreps et al. (2020, JAMA Network Open) Table 3 Model 1 and Study 1's `beta_ols/covid.py`
(`max |diff| < 1e-12` on full-sample human OLS AMCEs).
"""

from __future__ import annotations

from collections.abc import Sequence
import itertools
from pathlib import Path
from typing import Literal

import pandas as pd

from data.base import CODE_DIR, add_one_hot
from data.persona_spec import load_persona_spec

VACCINES_2020_PARQUET_PATH: Path = CODE_DIR / "data" / "covid" / "covid_US_long.parquet"

PersonaRegime = Literal["none", "shared", "all"]
VALID_PERSONA_REGIMES: tuple[PersonaRegime, ...] = ("none", "shared", "all")

# Exact 7 persona attributes shared between Vaccines 2020 (`covid_US_long.parquet`) and Study 1
# choice-training datasets (`berke2023` + `wu2025`), matching `03c-n0-baseline-seen-personas-only`:
#   SEX -> gender, AGE -> age, EDULEVEL -> education, US_INC -> income,
#   RACE -> race, US_PRTY -> political_party, PARTY_LR -> political_ideology.
# Excluded from "shared": `state` (Study 1 used 4-level `US_REG` regions, not 51 US states),
# `religion` (held-out test/validation only), and the 7 study-specific COVID/health/employment items.
VACCINES_2020_SHARED_PERSONA_COLS: tuple[str, ...] = (
    "gender",
    "age",
    "education",
    "income",
    "race",
    "political_party",
    "political_ideology",
)

# All 16 standardized persona columns present in `covid_US_long.parquet` (ordered per `persona_spec.yaml`).
VACCINES_2020_ALL_PERSONA_COLS: tuple[str, ...] = (
    "gender",
    "age",
    "state",
    "education",
    "income",
    "race",
    "religion",
    "political_party",
    "political_ideology",
    "health_insurance",
    "evangelical_christian",
    "recent_employment_change",
    "able_to_work_from_home",
    "flu_vaccination_frequency",
    "knows_someone_tested_positive_covid",
    "knows_someone_hospitalized_or_died_covid",
)

# Fixed 7 core demographic columns (0 missing values across all 1,971 respondents) used for
# stratified respondent sampling across all three persona regimes so 04a/04b/04c recruit the
# exact same S_n respondents and identical K-fold partitions.
VACCINES_2020_STRATIFY_COLS: tuple[str, ...] = VACCINES_2020_SHARED_PERSONA_COLS

# Conjoint attribute code catalog matching Kreps et al. (2020) Table 1 & Study 1 `covid/stimulus.py`
_ATTR_CODE_SPEC: tuple[tuple[str, tuple[int, ...]], ...] = (
    ("efficacy_n", (1, 2, 3)),
    ("duration_n", (1, 2)),
    ("majorside_n", (1, 2)),
    ("minorside_n", (1, 2)),
    ("fda_n", (1, 2)),
    ("origin_n", (1, 2, 3)),
    ("endorsed_n", (1, 2, 3, 4)),
)

# Ordered non-reference AMCE terms matching Kreps et al. (2020) Table 3 Model 1 and Study 1 `AMCE_TERMS`
VACCINES_2020_AMCE_TERMS: tuple[tuple[str, int, str], ...] = (
    ("efficacy_n", 2, "Efficacy: 70% vs 50%"),
    ("efficacy_n", 3, "Efficacy: 90% vs 50%"),
    ("duration_n", 2, "Duration: 5y vs 1y"),
    ("majorside_n", 2, "Severe side effects: 1/1M vs 1/10k"),
    ("minorside_n", 2, "Mild side effects: 1/30 vs 1/10"),
    ("fda_n", 2, "FDA: EUA vs Full approval"),
    ("origin_n", 2, "Origin: UK vs US"),
    ("origin_n", 3, "Origin: China vs US"),
    ("endorsed_n", 2, "Endorsed: Biden vs Trump"),
    ("endorsed_n", 3, "Endorsed: CDC vs Trump"),
    ("endorsed_n", 4, "Endorsed: WHO vs Trump"),
)


def _build_profile_id_catalog() -> dict[str, dict[str, int]]:
    code_ranges = [levels for _, levels in _ATTR_CODE_SPEC]
    attr_names = [name for name, _ in _ATTR_CODE_SPEC]
    catalog: dict[str, dict[str, int]] = {}
    for idx, combo in enumerate(itertools.product(*code_ranges), start=1):
        catalog[f"p{idx:03d}"] = dict(zip(attr_names, combo, strict=True))
    return catalog


VACCINES_2020_PROFILE_CATALOG: dict[str, dict[str, int]] = _build_profile_id_catalog()


def decode_vaccines2020_profile(profile_id: str) -> dict[str, int]:
    """Decode a Kreps et al. (2020) vaccine profile ID (`p001`..`p576`) into integer attribute codes."""
    if profile_id not in VACCINES_2020_PROFILE_CATALOG:
        raise KeyError(
            f"Unknown Vaccines 2020 profile ID {profile_id!r}; expected 'p001'..'p{len(VACCINES_2020_PROFILE_CATALOG):03d}'"
        )
    return VACCINES_2020_PROFILE_CATALOG[profile_id]


def vaccines2020_design_row(profile_id: str) -> list[float]:
    """Return `[1.0, *11_amce_dummies]` for one displayed Vaccines 2020 profile (`p001`..`p576`)."""
    codes = decode_vaccines2020_profile(profile_id)
    return [1.0, *(float(codes[col] == level) for col, level, _ in VACCINES_2020_AMCE_TERMS)]


def resolve_vaccines2020_persona_cols(
    regime: PersonaRegime,
    *,
    available_columns: Sequence[str] | None = None,
    include_country: bool = False,
) -> list[str]:
    """Resolve a canonical Vaccines 2020 persona regime (`'none'`, `'shared'`, `'all'`) to column names."""
    if regime not in VALID_PERSONA_REGIMES:
        raise ValueError(
            f"Unsupported persona_regime={regime!r}; expected one of {VALID_PERSONA_REGIMES}"
        )
    if regime == "none":
        cols: list[str] = []
    elif regime == "shared":
        cols = list(VACCINES_2020_SHARED_PERSONA_COLS)
    else:
        persona_specs = load_persona_spec()
        cols = list(VACCINES_2020_ALL_PERSONA_COLS)
        unknown_spec = [c for c in cols if c not in persona_specs]
        if unknown_spec:
            raise KeyError(f"Vaccines 2020 persona columns missing from persona_spec.yaml: {unknown_spec}")

    if include_country:
        cols = ["country", *cols]

    if available_columns is not None:
        avail_set = set(available_columns)
        missing = [c for c in cols if c not in avail_set]
        if missing:
            raise KeyError(f"Vaccines 2020 persona columns missing from DataFrame: {missing}")
    return cols


def load_vaccines2020_df(parquet_path: Path = VACCINES_2020_PARQUET_PATH) -> pd.DataFrame:
    """Load `covid_US_long.parquet`, attach `year='covid'` and `one_hot` vectors, and validate schema."""
    path = Path(parquet_path)
    if not path.is_file():
        raise FileNotFoundError(
            f"Vaccines 2020 parquet not found at {path}. Expected code/data/covid/covid_US_long.parquet."
        )
    df = pd.read_parquet(path)
    required_cols = ("CASEID", "v", "qid", "question", "type", "option_codes", "option_texts", "answer_code")
    missing = [col for col in required_cols if col not in df.columns]
    if missing:
        raise KeyError(f"Vaccines 2020 parquet missing required columns: {missing}")
    if "year" not in df.columns:
        df["year"] = "covid"
    add_one_hot(df)
    return df
