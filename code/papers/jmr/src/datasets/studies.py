"""Dataset registry for the jmr paper: ISSP US waves (training) and held-out/dev validation studies."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
import functools
from typing import Literal

import pandas as pd

from data.base import CORE_PERSONA_ATTRS
from data.issp import ISSP_YEARS, load_issp_df, load_issp_marginals_df
from data.persona_spec import load_persona_spec

from src.core.config import PersonaColsSpec
from src.datasets.wvs7_val50 import load_wvs7_val50_df

PersonaRegime = Literal["none", "core", "all"]
PERSONA_REGIME_LABELS: dict[PersonaRegime, str] = {
    "none": "No persona",
    "core": "Core persona",
    "all": "Full persona",
}

StudyRole = Literal["train", "val", "test"]


def resolve_persona_cols(
    df: pd.DataFrame,
    persona_cols: PersonaColsSpec,
    *,
    include_country: bool,
) -> tuple[str, ...]:
    """Resolve and validate persona columns for `df` against `data/persona_spec.yaml`."""
    canonical_specs = load_persona_spec()
    if isinstance(persona_cols, str):
        if persona_cols == "all":
            resolved = tuple(col for col in canonical_specs if col in df.columns and col != "country")
        elif persona_cols == "core":
            core_set = set(CORE_PERSONA_ATTRS)
            resolved = tuple(
                col for col in canonical_specs if col in core_set and col in df.columns and col != "country"
            )
        elif persona_cols == "none":
            resolved = ()
        else:
            raise ValueError(
                f"Unknown persona_cols preset {persona_cols!r}; expected 'all', 'core', 'none', or a sequence of column names"
            )
        if persona_cols != "none" and not resolved:
            raise ValueError(f"Preset {persona_cols!r} matched zero persona columns in df")
        return resolved

    requested_cols = tuple(str(col) for col in persona_cols)
    if len(set(requested_cols)) != len(requested_cols):
        raise ValueError(f"persona_cols contains duplicate entries: {requested_cols}")
    if "country" in requested_cols or "c_alphan" in requested_cols:
        raise ValueError(
            "Do not put 'country' or 'c_alphan' inside persona_cols; control country inclusion via include_country="
            f"{include_country!r}"
        )
    unknown_cols = [col for col in requested_cols if col not in canonical_specs]
    if unknown_cols:
        raise KeyError(f"persona_cols contains attributes not in persona_spec.yaml: {unknown_cols}")
    missing_cols = [col for col in requested_cols if col not in df.columns]
    if missing_cols:
        raise KeyError(f"persona_cols missing from df columns: {missing_cols}")
    return requested_cols


@dataclass(frozen=True)
class Study:
    """One dataset with its role, loader, and the column holding its human answer distributions."""

    name: str
    role: StudyRole
    load_df: Callable[[], pd.DataFrame]
    human_dist_col: Literal["one_hot", "target_probs"]

    def resolve_persona_cols(
        self,
        df: pd.DataFrame,
        persona_cols: PersonaColsSpec,
        *,
        include_country: bool,
    ) -> tuple[str, ...]:
        return resolve_persona_cols(df, persona_cols, include_country=include_country)


# ==============================================================================
# Study Registry
# ==============================================================================

ISSP_STUDIES: tuple[Study, ...] = tuple(
    Study(
        name=f"issp{year}",
        role="train",
        load_df=functools.partial(load_issp_df, year),
        human_dist_col="one_hot",
    )
    for year in ISSP_YEARS
)


# Validation: answer distribution of ISSP 2022 question v1 within each gender
ISSP2022_V1_GENDER = Study(
    name="issp2022_v1_gender",
    role="val",
    load_df=functools.partial(load_issp_marginals_df, "2022", "v1", "gender"),
    human_dist_col="target_probs",
)
# Cross-survey held-out validation: 50 curated audited WVS Wave 7 US questions across 6 core attributes (all N = 2,596)
WVS7_VAL50 = Study(
    name="wvs7_val50",
    role="val",
    load_df=load_wvs7_val50_df,
    human_dist_col="target_probs",
)

STUDIES: dict[str, Study] = {
    study.name: study for study in (*ISSP_STUDIES, ISSP2022_V1_GENDER, WVS7_VAL50)
}
TRAIN_STUDY_NAMES: tuple[str, ...] = tuple(study.name for study in ISSP_STUDIES)
VAL_STUDY_NAMES: tuple[str, ...] = ("issp2022_v1_gender", "wvs7_val50")
TEST_STUDY_NAMES: tuple[str, ...] = ()


def get_study(name: str) -> Study:
    if name not in STUDIES:
        raise KeyError(f"Unknown jmr study {name!r}; expected one of {sorted(STUDIES)}")
    return STUDIES[name]
