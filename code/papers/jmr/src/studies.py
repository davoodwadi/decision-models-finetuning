"""Dataset registry for the jmr paper: ISSP US waves (training), ISSP 2022 v1 by gender (validation), SubPOP (test).

Copied in shape from `sim-respondents-v2/exp1/src/studies.py`. Every study loads strictly from this paper's `data/`
and exposes one interface:
  - `name`: canonical dataset key (`issp2015` ... `issp2024`, `issp2022_v1_gender`, `subpop_train`, `subpop_eval`)
  - `role`: `"train"`, `"val"`, or `"test"`
  - `load_df()` -> validated long DataFrame (one row per respondent-question, or per subgroup-question for SubPOP)
  - `human_dist_col`: the column holding each row's human answer distribution (`one_hot` or `target_probs`)
"""

from __future__ import annotations

from collections.abc import Callable, Sequence
from dataclasses import dataclass
import functools
from typing import Literal

import pandas as pd

from data.base import CORE_PERSONA_ATTRS
from data.issp import ISSP_YEARS, load_issp_df, load_issp_marginals_df
from data.persona_spec import load_persona_spec
from data.subpop import load_subpop_df

PersonaRegime = Literal["none", "core", "all"]
PERSONA_REGIME_LABELS: dict[PersonaRegime, str] = {
    "none": "No persona",
    "core": "Core persona",
    "all": "Full persona",
}

PersonaColsSpec = Literal["all", "core", "none"] | Sequence[str]
StudyRole = Literal["train", "val", "test"]


def resolve_persona_cols(
    df: pd.DataFrame,
    persona_cols: PersonaColsSpec,
    *,
    include_country: bool,
) -> tuple[str, ...]:
    """Resolve and validate persona columns for `df` against `data/persona_spec.yaml`.

    `persona_cols` may be:
      - `"all"` (Full persona): every canonical `persona_spec.yaml` attribute in `df` (except `country`)
      - `"core"`: every `CORE_PERSONA_ATTRS` attribute present in `df` (except `country`)
      - `"none"` (No persona): empty tuple `()`
      - explicit sequence of attribute names: validated strictly against `persona_spec.yaml` and `df.columns`
        (never includes `"country"`; control country inclusion via `include_country`).
    """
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
# Validation: answer distribution of ISSP 2022 question v1 within each gender (a training-set question, as in the
# earlier jmr notebook 00)
ISSP2022_V1_GENDER = Study(
    name="issp2022_v1_gender",
    role="val",
    load_df=functools.partial(load_issp_marginals_df, "2022", "v1", "gender"),
    human_dist_col="target_probs",
)
SUBPOP_TRAIN = Study(
    name="subpop_train",
    role="test",
    load_df=functools.partial(load_subpop_df, "subpop_train"),
    human_dist_col="target_probs",
)
SUBPOP_EVAL = Study(
    name="subpop_eval",
    role="test",
    load_df=functools.partial(load_subpop_df, "subpop_eval"),
    human_dist_col="target_probs",
)

STUDIES: dict[str, Study] = {study.name: study for study in (*ISSP_STUDIES, ISSP2022_V1_GENDER, SUBPOP_TRAIN, SUBPOP_EVAL)}
TRAIN_STUDY_NAMES: tuple[str, ...] = tuple(study.name for study in ISSP_STUDIES)
VAL_STUDY_NAMES: tuple[str, ...] = ("issp2022_v1_gender",)
TEST_STUDY_NAMES: tuple[str, ...] = ("subpop_train", "subpop_eval")


def get_study(name: str) -> Study:
    if name not in STUDIES:
        raise KeyError(f"Unknown jmr study {name!r}; expected one of {sorted(STUDIES)}")
    return STUDIES[name]
