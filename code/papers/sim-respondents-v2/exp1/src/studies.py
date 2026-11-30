"""Self-contained study definitions for Experiment 1 datasets (2 train, 2 validation, 4 core + 3 additional held-out test).

Every study loads strictly from the frozen `exp1/data/` snapshot and exposes one unified interface:
  - `name`: canonical study key (`wu2025`, `berke2023`, `kriner2026`, `forsythe2023`, `grummon2025`, `covid`,
            `kantorowicz2026`, `magistro2025`, `kreps2021`, `grummon2023`, `grummon2023_labels`)
  - `role`: `"train"`, `"val"`, or `"test"`
  - `load_choice_df()` -> filtered choice-task DataFrame
  - `default_persona_cols()` -> tuple of all `persona_spec.yaml` columns in the study (excluding `country`)
  - `respondent_beta_part(r_df)` -> `RespondentBetaPart`
  - `regression_rows(choice_df)` -> tidy observation DataFrame
  - `regression_specs(rows)` -> `{group: RegressionSpec}`
  - `attribute_specs` -> `{group: {attribute_name: AttributeSpec}}` for Option A normalized part-worth MSE
"""

from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
import re
from typing import Literal

import pandas as pd
import torch

from data.base import CORE_PERSONA_ATTRS
from data.berke2023 import load_berke2023_df
from data.berke2023.stimulus import CHOICE_OPTIONS as BERKE_CHOICE_OPTIONS, VENDOR_TYPES as BERKE_VENDOR_TYPES
from data.covid import AMCE_TERMS as COVID_AMCE_TERMS, _profile_attr_dict as covid_profile_attr_dict, load_covid_df
from data.Forsythe2023 import load_forsythe2023_df
from data.Forsythe2023.stimulus import (
    BRAND_LABELS as FORSYTHE_BRAND_LABELS,
    CAR_ACCEL_LEVELS as FORSYTHE_CAR_ACCEL_LEVELS,
    CAR_OPCOST_LEVELS as FORSYTHE_CAR_OPCOST_LEVELS,
    CAR_PRICE_LEVELS as FORSYTHE_CAR_PRICE_LEVELS,
    CHOICE_OPTIONS as FORSYTHE_CHOICE_OPTIONS,
    SUV_ACCEL_LEVELS as FORSYTHE_SUV_ACCEL_LEVELS,
    SUV_OPCOST_LEVELS as FORSYTHE_SUV_OPCOST_LEVELS,
    SUV_PRICE_LEVELS as FORSYTHE_SUV_PRICE_LEVELS,
    VEHICLE_TYPE_LABELS as FORSYTHE_VEHICLE_TYPE_LABELS,
)
from data.grummon2023 import load_grummon2023_df
from data.grummon2025 import (
    PRIMARY_CHOICE_STEMS as GRUMMON_PRIMARY_STEMS,
    TREAT_ARMS as GRUMMON_TREAT_ARMS,
    load_grummon2025_df,
)
from data.kantorowicz2026 import load_kantorowicz2026_df
from data.kantorowicz2026.stimulus import (
    COMPUTER_ATTRIBUTE_SPECS,
    COMPUTER_CHOICE_OPTIONS,
    LAUNDRY_ATTRIBUTE_SPECS,
    LAUNDRY_CHOICE_OPTIONS,
)
from data.kreps2021 import load_kreps2021_df
from data.kreps2021.stimulus import (
    ATTR_KEYS as KREPS2021_ATTR_KEYS,
    ATTR_LEVEL_LISTS as KREPS2021_ATTR_LEVEL_LISTS,
    PROFILE_ID_TO_TUPLE as KREPS2021_PROFILE_ID_TO_TUPLE,
    VAX_BIN_OPTIONS as KREPS2021_VAX_BIN_OPTIONS,
)
from data.Kriner2026 import (
    AMCE_TERMS as KRINER_AMCE_TERMS,
    load_kriner2026_df,
    parse_flight_description,
)
from data.Kriner2026.stimulus import CHOICE_OPTIONS as KRINER_CHOICE_OPTIONS
from data.magistro2025 import load_magistro2025_df
from data.magistro2025.stimulus import SUPPORT_OPTIONS as MAGISTRO_SUPPORT_OPTIONS
from data.nutrition.grummon2023.stimulus import ARM_NAMES as GRUMMON2023_ARM_NAMES
from data.persona_spec import load_persona_spec
from data.wu2025 import load_wu2025_df
from data.wu2025.stimulus import (
    ATTR_LOCAL as WU_ATTR_LOCAL,
    ATTR_MONEY as WU_ATTR_MONEY,
    ATTR_PERCENT as WU_ATTR_PERCENT,
    CONJOINT_OPTIONS as WU_CONJOINT_OPTIONS,
)

from src.ols import (
    AttributeSpec,
    OutcomeRow,
    RegressionSpec,
    RespondentBetaPart,
    check_one_hot,
    outcome_sigma,
    parse_treatment_term,
    regression_rows_from_parts,
)

PersonaRegime = Literal["none", "shared", "all"]
VALID_PERSONA_REGIMES: tuple[PersonaRegime, ...] = ("none", "shared", "all")
PERSONA_REGIME_LABELS: dict[PersonaRegime, str] = {
    "none": "No persona",
    "shared": "Shared persona",
    "all": "Full persona",
}

# Exact persona_spec.yaml intersection present across all 7 Experiment 1 datasets
# (train: wu2025, berke2023; validation: kriner2026; test: grummon2025, covid, kantorowicz2026, magistro2025).
# Verified dynamically against all 7 frozen datasets via `compute_shared_persona_cols`.
SHARED_PERSONA_ATTRS: tuple[str, ...] = ("gender", "age")

PersonaColsSpec = Literal["all", "shared", "core", "none"] | Sequence[str]
StudyRole = Literal["train", "val", "test"]


def compute_shared_persona_cols(
    choice_dfs_by_dataset: Mapping[str, pd.DataFrame],
) -> tuple[str, ...]:
    """Compute the exact persona_spec.yaml column intersection across all given datasets (excluding `country`)."""
    if not choice_dfs_by_dataset:
        raise ValueError("choice_dfs_by_dataset must be non-empty")
    canonical_specs = load_persona_spec()

    # 1. Start from the global union of persona columns appearing in at least one dataset
    column_sets_by_dataset = {
        dataset_name: {col for col in canonical_specs if col in choice_df.columns and col != "country"}
        for dataset_name, choice_df in choice_dfs_by_dataset.items()
    }
    global_union = [
        col
        for col in canonical_specs
        if col != "country" and any(col in col_set for col_set in column_sets_by_dataset.values())
    ]

    # 2. Keep only attributes present in every single dataset, preserving persona_spec.yaml order
    return tuple(
        col for col in global_union if all(col in col_set for col_set in column_sets_by_dataset.values())
    )


def resolve_persona_cols(
    choice_df: pd.DataFrame,
    persona_cols: PersonaColsSpec = "all",
    *,
    include_country: bool = False,
) -> tuple[str, ...]:
    """Resolve and validate persona columns for `choice_df` against `exp1/data/persona_spec.yaml`.

    `persona_cols` may be:
      - `"all"` (Full persona, default): every canonical `persona_spec.yaml` attribute in `choice_df` (except `country`)
      - `"shared"` (Shared persona): exact intersection across all 7 train/validation/test datasets (`SHARED_PERSONA_ATTRS`)
      - `"none"` (No persona): empty tuple `()`
      - `"core"`: every `CORE_PERSONA_ATTRS` attribute present in `choice_df` (except `country`)
      - explicit sequence of attribute names: validated strictly against `persona_spec.yaml` and `choice_df.columns`
        (never includes `"country"`; control country inclusion via `include_country`).
    """
    canonical_specs = load_persona_spec()
    if isinstance(persona_cols, str):
        if persona_cols == "all":
            resolved = tuple(col for col in canonical_specs if col in choice_df.columns and col != "country")
        elif persona_cols == "shared":
            missing_shared = [col for col in SHARED_PERSONA_ATTRS if col not in choice_df.columns]
            if missing_shared:
                raise KeyError(f"Dataset is missing shared persona columns {missing_shared}")
            unknown_shared = [col for col in SHARED_PERSONA_ATTRS if col not in canonical_specs]
            if unknown_shared:
                raise KeyError(f"SHARED_PERSONA_ATTRS contains columns not in persona_spec.yaml: {unknown_shared}")
            resolved = SHARED_PERSONA_ATTRS
        elif persona_cols == "core":
            core_set = set(CORE_PERSONA_ATTRS)
            resolved = tuple(
                col for col in canonical_specs if col in core_set and col in choice_df.columns and col != "country"
            )
        elif persona_cols == "none":
            resolved = ()
        else:
            raise ValueError(
                f"Unknown persona_cols preset {persona_cols!r}; "
                "expected 'all', 'shared', 'core', 'none', or a sequence of column names"
            )
        if persona_cols != "none" and not resolved:
            raise ValueError(f"Preset {persona_cols!r} matched zero persona columns in choice_df")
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
    missing_cols = [col for col in requested_cols if col not in choice_df.columns]
    if missing_cols:
        raise KeyError(f"persona_cols missing from choice_df columns: {missing_cols}")
    return requested_cols


@dataclass(frozen=True)
class Study:
    """One Experiment 1 study with its data loader, OLS coding, and normalized part-worth attribute map."""

    name: str
    role: StudyRole
    load_choice_df: Callable[[], pd.DataFrame]
    respondent_beta_part: Callable[[pd.DataFrame], RespondentBetaPart]
    regression_rows: Callable[[pd.DataFrame], pd.DataFrame]
    regression_specs: Callable[[pd.DataFrame], dict[str, RegressionSpec]]
    attribute_specs: Mapping[str, Mapping[str, AttributeSpec]]

    def resolve_persona_cols(
        self,
        choice_df: pd.DataFrame,
        persona_cols: PersonaColsSpec = "all",
        *,
        include_country: bool = False,
    ) -> tuple[str, ...]:
        return resolve_persona_cols(choice_df, persona_cols, include_country=include_country)


# ==============================================================================
# 1. Wu et al. (2025) — Electricity plans (train)
# ==============================================================================

_WU_NAME = "wu2025"
_WU_LEVELS = {
    WU_ATTR_MONEY: ["$105", "$110", "$115", "$120", "$125"],
    WU_ATTR_PERCENT: ["10%", "30%", "50%", "100%"],
    WU_ATTR_LOCAL: ["No", "Yes"],
}
_WU_TARGET_COLUMNS = [
    f"{attr}: {lvl} vs {lvls[0]}" for attr, lvls in _WU_LEVELS.items() for lvl in lvls[1:]
]
_WU_DESIGN_COLUMNS = ["Intercept", *_WU_TARGET_COLUMNS]
_WU_ATTR_SPECS: dict[str, dict[str, AttributeSpec]] = {
    _WU_NAME: {
        attr: AttributeSpec(
            ref_label=f"{attr}: {lvls[0]}",
            non_ref_levels=tuple((f"{attr}: {lvl} vs {lvls[0]}", f"{attr}: {lvl}") for lvl in lvls[1:]),
        )
        for attr, lvls in _WU_LEVELS.items()
    }
}


def _wu_design_row(description: str) -> list[float]:
    levels: dict[str, str] = {}
    for clause in description.split("; "):
        attr, value = clause.split(": ", 1)
        levels[attr] = value
    row = [1.0]
    for attr, attr_levels in _WU_LEVELS.items():
        if levels[attr] not in attr_levels:
            raise ValueError(f"Invalid Wu 2025 level {attr}={levels[attr]!r}")
        for level in attr_levels[1:]:
            row.append(float(levels[attr] == level))
    return row


def _wu_load_choice_df() -> pd.DataFrame:
    df = load_wu2025_df()
    choice_df = df[df["v"] == "plan_choice"].reset_index(drop=True)
    if choice_df.empty:
        raise ValueError("No `plan_choice` rows found in wu2025")
    return choice_df


def _wu_beta_part(r_df: pd.DataFrame) -> RespondentBetaPart:
    num_options: list[int] = []
    y_values: list[float] = []
    outcome_rows: list[OutcomeRow] = []
    for t_idx, row in enumerate(r_df.itertuples(index=False)):
        if list(row.option_texts) != WU_CONJOINT_OPTIONS:
            raise ValueError(f"{row.CASEID} task {t_idx}: expected {WU_CONJOINT_OPTIONS}, got {row.option_texts}")
        one_hot = check_one_hot(row.one_hot, 2, f"{row.CASEID} task {t_idx}")
        if len(row.option_descriptions) != 2:
            raise ValueError(f"{row.CASEID} task {t_idx}: expected 2 plans, got {len(row.option_descriptions)}")
        first_option = len(y_values)
        for opt_idx, desc in enumerate(row.option_descriptions):
            outcome_rows.append(
                OutcomeRow(group=_WU_NAME, x=_wu_design_row(desc), option_idx=[first_option + opt_idx], weights=[1.0])
            )
        num_options.append(2)
        y_values.extend(one_hot)
    return RespondentBetaPart(
        num_options=num_options, y_flat=torch.tensor(y_values, dtype=torch.float64), outcome_rows=outcome_rows
    )


def _wu_regression_rows(choice_df: pd.DataFrame) -> pd.DataFrame:
    return regression_rows_from_parts(choice_df, _wu_beta_part, {_WU_NAME: _WU_DESIGN_COLUMNS})


def _wu_regression_specs(rows: pd.DataFrame) -> dict[str, RegressionSpec]:
    return {
        _WU_NAME: RegressionSpec(
            name=_WU_NAME,
            design_columns=_WU_DESIGN_COLUMNS,
            target_columns=_WU_TARGET_COLUMNS,
            target_labels=list(_WU_TARGET_COLUMNS),
            sigma=outcome_sigma(rows.loc[rows["group"] == _WU_NAME, "y"].to_numpy()),
            cov_type="cluster",
        )
    }


WU2025 = Study(
    name=_WU_NAME,
    role="train",
    load_choice_df=_wu_load_choice_df,
    respondent_beta_part=_wu_beta_part,
    regression_rows=_wu_regression_rows,
    regression_specs=_wu_regression_specs,
    attribute_specs=_WU_ATTR_SPECS,
)


# ==============================================================================
# 2. Berke et al. (2023) — Drone delivery (train)
# ==============================================================================

_BERKE_NAME = "berke2023"
_BERKE_EXPECTED_OPTIONS = [text for _, text in BERKE_CHOICE_OPTIONS]
_BERKE_ATTRIBUTES = ["privacy", "fee_L1", "fee_L2", "fee_L3", "wait_L1", "wait_L2", "wait_L3"]
_BERKE_TARGET_LABELS = {
    "privacy_diff": "Drone privacy: YES vs NO",
    "fee_L1_diff": "Fee L1 vs $0 ($1)",
    "fee_L2_diff": "Fee L2 vs $0 ($3 fast / $5 meds)",
    "fee_L3_diff": "Fee L3 vs $0 ($5 fast / $10 meds)",
    "wait_L1_diff": "Wait L1 vs L0 (20m fast / 2h meds)",
    "wait_L2_diff": "Wait L2 vs L0 (30m fast / 6h meds)",
    "wait_L3_diff": "Wait L3 vs L0 (45m fast / 1d meds)",
}
_BERKE_TARGET_COLUMNS = [f"{attr}_diff" for attr in _BERKE_ATTRIBUTES]
_BERKE_DESIGN_COLUMNS = ["Intercept", "is_drone", *_BERKE_TARGET_COLUMNS]
_BERKE_GROUPS = [f"{_BERKE_NAME}/v{v_idx}" for v_idx in range(len(BERKE_VENDOR_TYPES))]


def _berke_attr_specs() -> dict[str, dict[str, AttributeSpec]]:
    specs: dict[str, dict[str, AttributeSpec]] = {}
    for v_idx, group in enumerate(_BERKE_GROUPS):
        prefix = f"v{v_idx}: {BERKE_VENDOR_TYPES[v_idx][0]}"
        specs[group] = {
            "Drone privacy": AttributeSpec(
                ref_label=f"{prefix} | Drone privacy: NO",
                non_ref_levels=((f"{prefix} | {_BERKE_TARGET_LABELS['privacy_diff']}", f"{prefix} | Drone privacy: YES"),),
            ),
            "Fee": AttributeSpec(
                ref_label=f"{prefix} | Fee: $0",
                non_ref_levels=(
                    (f"{prefix} | {_BERKE_TARGET_LABELS['fee_L1_diff']}", f"{prefix} | Fee: L1"),
                    (f"{prefix} | {_BERKE_TARGET_LABELS['fee_L2_diff']}", f"{prefix} | Fee: L2"),
                    (f"{prefix} | {_BERKE_TARGET_LABELS['fee_L3_diff']}", f"{prefix} | Fee: L3"),
                ),
            ),
            "Wait": AttributeSpec(
                ref_label=f"{prefix} | Wait: L0",
                non_ref_levels=(
                    (f"{prefix} | {_BERKE_TARGET_LABELS['wait_L1_diff']}", f"{prefix} | Wait: L1"),
                    (f"{prefix} | {_BERKE_TARGET_LABELS['wait_L2_diff']}", f"{prefix} | Wait: L2"),
                    (f"{prefix} | {_BERKE_TARGET_LABELS['wait_L3_diff']}", f"{prefix} | Wait: L3"),
                ),
            ),
        }
    return specs


_BERKE_ATTR_SPECS = _berke_attr_specs()


def _berke_parse_design(qid: str) -> dict[str, int]:
    design: dict[str, int] = {}
    for token in qid.split(":")[-1].split("_"):
        design[token[:2]] = int(token[2:])
    return design


def _berke_attr_codes(cost_idx: int, time_idx: int, privacy: int) -> dict[str, float]:
    return {
        "privacy": float(privacy),
        "fee_L1": float(cost_idx == 1),
        "fee_L2": float(cost_idx == 2),
        "fee_L3": float(cost_idx == 3),
        "wait_L1": float(time_idx == 1),
        "wait_L2": float(time_idx == 2),
        "wait_L3": float(time_idx == 3),
    }


def _berke_design_row(own_codes: dict[str, float], other_codes: dict[str, float], is_drone: bool) -> list[float]:
    row = [1.0, float(is_drone)]
    for attr in _BERKE_ATTRIBUTES:
        row.append(own_codes[attr] - other_codes[attr])
    return row


def _berke_load_choice_df() -> pd.DataFrame:
    df = load_berke2023_df()
    choice_df = df[df["v"].str.startswith("delivery_choice_v")].reset_index(drop=True)
    if choice_df.empty:
        raise ValueError("No `delivery_choice_v*` rows found in berke2023")
    return choice_df


def _berke_beta_part(r_df: pd.DataFrame) -> RespondentBetaPart:
    num_options: list[int] = []
    y_values: list[float] = []
    outcome_rows: list[OutcomeRow] = []
    for t_idx, row in enumerate(r_df.itertuples(index=False)):
        if list(row.option_texts) != _BERKE_EXPECTED_OPTIONS:
            raise ValueError(f"{row.CASEID} task {t_idx}: expected {_BERKE_EXPECTED_OPTIONS}, got {row.option_texts}")
        one_hot = check_one_hot(row.one_hot, 2, f"{row.CASEID} task {t_idx}")
        v_idx = int(str(row.v).rsplit("v", 1)[-1])
        design = _berke_parse_design(str(row.qid))
        ground_codes = _berke_attr_codes(design["gc"], design["gt"], privacy=0)
        drone_codes = _berke_attr_codes(design["dc"], design["dt"], privacy=design["dp"])
        first_option = len(y_values)
        outcome_rows.append(
            OutcomeRow(
                group=_BERKE_GROUPS[v_idx],
                x=_berke_design_row(ground_codes, drone_codes, is_drone=False),
                option_idx=[first_option],
                weights=[1.0],
            )
        )
        outcome_rows.append(
            OutcomeRow(
                group=_BERKE_GROUPS[v_idx],
                x=_berke_design_row(drone_codes, ground_codes, is_drone=True),
                option_idx=[first_option + 1],
                weights=[1.0],
            )
        )
        num_options.append(2)
        y_values.extend(one_hot)
    return RespondentBetaPart(
        num_options=num_options, y_flat=torch.tensor(y_values, dtype=torch.float64), outcome_rows=outcome_rows
    )


def _berke_regression_rows(choice_df: pd.DataFrame) -> pd.DataFrame:
    return regression_rows_from_parts(choice_df, _berke_beta_part, {g: _BERKE_DESIGN_COLUMNS for g in _BERKE_GROUPS})


def _berke_regression_specs(rows: pd.DataFrame) -> dict[str, RegressionSpec]:
    present = set(rows["group"])
    specs: dict[str, RegressionSpec] = {}
    for v_idx, group in enumerate(_BERKE_GROUPS):
        if group not in present:
            continue
        vendor_label = BERKE_VENDOR_TYPES[v_idx][0]
        specs[group] = RegressionSpec(
            name=group,
            design_columns=_BERKE_DESIGN_COLUMNS,
            target_columns=_BERKE_TARGET_COLUMNS,
            target_labels=[f"v{v_idx}: {vendor_label} | {_BERKE_TARGET_LABELS[col]}" for col in _BERKE_TARGET_COLUMNS],
            sigma=outcome_sigma(rows.loc[rows["group"] == group, "y"].to_numpy()),
            cov_type="cluster",
        )
    return specs


BERKE2023 = Study(
    name=_BERKE_NAME,
    role="train",
    load_choice_df=_berke_load_choice_df,
    respondent_beta_part=_berke_beta_part,
    regression_rows=_berke_regression_rows,
    regression_specs=_berke_regression_specs,
    attribute_specs=_BERKE_ATTR_SPECS,
)


# ==============================================================================
# 3. Goldfarb, Kriner et al. (2026) — Airline flights (validation)
# ==============================================================================

_KRINER_NAME = "kriner2026"
_KRINER_EXPECTED_OPTIONS = [text for _, text in KRINER_CHOICE_OPTIONS]
_KRINER_TERM_DUMMIES = [parse_treatment_term(term) for term, _ in KRINER_AMCE_TERMS]
_KRINER_TARGET_COLUMNS = [term for term, _ in KRINER_AMCE_TERMS]
_KRINER_TARGET_LABELS = [label for _, label in KRINER_AMCE_TERMS]
_KRINER_DESIGN_COLUMNS = ["Intercept", *_KRINER_TARGET_COLUMNS]
_KRINER_ATTR_SPECS: dict[str, dict[str, AttributeSpec]] = {
    _KRINER_NAME: {
        "Airline": AttributeSpec(
            ref_label="Airline: Delta",
            non_ref_levels=(
                ("Airline: Frontier", "Airline: Frontier"),
                ("Airline: Southwest", "Airline: Southwest"),
                ("Airline: United", "Airline: United"),
            ),
        ),
        "Fuel": AttributeSpec(
            ref_label="Fuel: Conventional jet fuel",
            non_ref_levels=(("Fuel: Sustainable aviation fuel", "Fuel: Sustainable aviation fuel"),),
        ),
        "Baggage": AttributeSpec(
            ref_label="Baggage: Carry-on+personal item",
            non_ref_levels=(
                ("Baggage: Checked bag+carry-on", "Baggage: Checked bag+carry-on"),
                ("Baggage: Personal item only", "Baggage: Personal item only"),
            ),
        ),
        "Space": AttributeSpec(
            ref_label="Space: Standard legroom",
            non_ref_levels=(("Space: Extra legroom", "Space: Extra legroom"),),
        ),
        "Seat": AttributeSpec(
            ref_label="Seat: Aisle",
            non_ref_levels=(
                ("Seat: Middle", "Seat: Middle"),
                ("Seat: Window", "Seat: Window"),
            ),
        ),
        "Price": AttributeSpec(
            ref_label="Price: $250",
            non_ref_levels=(
                ("Price: $275", "Price: $275"),
                ("Price: $300", "Price: $300"),
                ("Price: $325", "Price: $325"),
            ),
        ),
    }
}


def _kriner_design_row(description: str) -> list[float]:
    codes = parse_flight_description(description)
    row = [1.0]
    for column, level in _KRINER_TERM_DUMMIES:
        row.append(float(codes[column] == level))
    return row


def _kriner_load_choice_df() -> pd.DataFrame:
    df = load_kriner2026_df()
    choice_df = df[df["v"] == "flight_choice"].reset_index(drop=True)
    if choice_df.empty:
        raise ValueError("No `flight_choice` rows found in kriner2026")
    return choice_df


def _kriner_beta_part(r_df: pd.DataFrame) -> RespondentBetaPart:
    num_options: list[int] = []
    y_values: list[float] = []
    outcome_rows: list[OutcomeRow] = []
    for t_idx, row in enumerate(r_df.itertuples(index=False)):
        if list(row.option_texts) != _KRINER_EXPECTED_OPTIONS:
            raise ValueError(f"{row.CASEID} task {t_idx}: expected {_KRINER_EXPECTED_OPTIONS}, got {row.option_texts}")
        one_hot = check_one_hot(row.one_hot, 2, f"{row.CASEID} task {t_idx}")
        if len(row.option_descriptions) != 2:
            raise ValueError(f"{row.CASEID} task {t_idx}: expected 2 flights, got {len(row.option_descriptions)}")
        first_option = len(y_values)
        for opt_idx, desc in enumerate(row.option_descriptions):
            outcome_rows.append(
                OutcomeRow(
                    group=_KRINER_NAME, x=_kriner_design_row(desc), option_idx=[first_option + opt_idx], weights=[1.0]
                )
            )
        num_options.append(2)
        y_values.extend(one_hot)
    return RespondentBetaPart(
        num_options=num_options, y_flat=torch.tensor(y_values, dtype=torch.float64), outcome_rows=outcome_rows
    )


def _kriner_regression_rows(choice_df: pd.DataFrame) -> pd.DataFrame:
    return regression_rows_from_parts(choice_df, _kriner_beta_part, {_KRINER_NAME: _KRINER_DESIGN_COLUMNS})


def _kriner_regression_specs(rows: pd.DataFrame) -> dict[str, RegressionSpec]:
    return {
        _KRINER_NAME: RegressionSpec(
            name=_KRINER_NAME,
            design_columns=_KRINER_DESIGN_COLUMNS,
            target_columns=_KRINER_TARGET_COLUMNS,
            target_labels=_KRINER_TARGET_LABELS,
            sigma=outcome_sigma(rows.loc[rows["group"] == _KRINER_NAME, "y"].to_numpy()),
            cov_type="cluster",
        )
    }


KRINER2026 = Study(
    name=_KRINER_NAME,
    role="val",
    load_choice_df=_kriner_load_choice_df,
    respondent_beta_part=_kriner_beta_part,
    regression_rows=_kriner_regression_rows,
    regression_specs=_kriner_regression_specs,
    attribute_specs=_KRINER_ATTR_SPECS,
)


# ==============================================================================
# 4. Grummon et al. (2025) — Food nutrition labels RCT (held-out test)
# ==============================================================================

_GRUMMON_NAME = "grummon2025"
_GRUMMON_ITEMS_PER_RESP = len(GRUMMON_PRIMARY_STEMS)
_GRUMMON_CONTROL_ARM = "Positive"
_GRUMMON_TARGET_COLUMNS = [f"{arm} vs {_GRUMMON_CONTROL_ARM}" for arm in GRUMMON_TREAT_ARMS]
_GRUMMON_DESIGN_COLUMNS = ["Intercept", *_GRUMMON_TARGET_COLUMNS]
_GRUMMON_ATTR_SPECS: dict[str, dict[str, AttributeSpec]] = {
    _GRUMMON_NAME: {
        "Label": AttributeSpec(
            ref_label="Positive",
            non_ref_levels=(
                ("NutritionInfo vs Positive", "NutritionInfo"),
                ("HighIn vs Positive", "HighIn"),
                ("Positive+NutritionInfo vs Positive", "Positive+NutritionInfo"),
                ("Positive+HighIn vs Positive", "Positive+HighIn"),
                ("Spectrum vs Positive", "Spectrum"),
            ),
        )
    }
}


def _grummon_design_row(arm: str) -> list[float]:
    if arm not in [_GRUMMON_CONTROL_ARM, *GRUMMON_TREAT_ARMS]:
        raise ValueError(f"Unexpected Grummon 2025 arm {arm!r}")
    return [1.0, *(float(arm == treat_arm) for treat_arm in GRUMMON_TREAT_ARMS)]


def _grummon_load_choice_df() -> pd.DataFrame:
    df = load_grummon2025_df()
    choice_df = df[df["v"].isin(GRUMMON_PRIMARY_STEMS)].reset_index(drop=True)
    items_per_case = choice_df.groupby("CASEID").size()
    if int(items_per_case.min()) != _GRUMMON_ITEMS_PER_RESP or int(items_per_case.max()) != _GRUMMON_ITEMS_PER_RESP:
        raise ValueError(f"Expected every Grummon 2025 respondent to have all {_GRUMMON_ITEMS_PER_RESP} items")
    return choice_df


def _grummon_beta_part(r_df: pd.DataFrame) -> RespondentBetaPart:
    if len(r_df) == 0 or len(r_df) > _GRUMMON_ITEMS_PER_RESP or r_df["v"].nunique() != len(r_df):
        raise ValueError(
            f"{r_df['CASEID'].iloc[0]}: expected 1 to {_GRUMMON_ITEMS_PER_RESP} distinct items, got {list(r_df['v'])}"
        )
    if r_df["arm"].nunique() != 1:
        raise ValueError(f"{r_df['CASEID'].iloc[0]}: arm differs between items")
    x_row = _grummon_design_row(str(r_df["arm"].iloc[0]))
    num_options: list[int] = []
    y_values: list[float] = []
    outcome_rows: list[OutcomeRow] = []
    for row in r_df.itertuples(index=False):
        one_hot = check_one_hot(row.one_hot, 3, f"{row.CASEID} {row.v}")
        healthier_option = len(y_values)
        outcome_rows.append(OutcomeRow(group=_GRUMMON_NAME, x=x_row, option_idx=[healthier_option], weights=[1.0]))
        num_options.append(3)
        y_values.extend(one_hot)
    return RespondentBetaPart(
        num_options=num_options, y_flat=torch.tensor(y_values, dtype=torch.float64), outcome_rows=outcome_rows
    )


def _grummon_regression_rows(choice_df: pd.DataFrame) -> pd.DataFrame:
    return regression_rows_from_parts(choice_df, _grummon_beta_part, {_GRUMMON_NAME: _GRUMMON_DESIGN_COLUMNS})


def _grummon_regression_specs(rows: pd.DataFrame) -> dict[str, RegressionSpec]:
    return {
        _GRUMMON_NAME: RegressionSpec(
            name=_GRUMMON_NAME,
            design_columns=_GRUMMON_DESIGN_COLUMNS,
            target_columns=_GRUMMON_TARGET_COLUMNS,
            target_labels=list(_GRUMMON_TARGET_COLUMNS),
            sigma=outcome_sigma(rows.loc[rows["group"] == _GRUMMON_NAME, "y"].to_numpy()),
            cov_type="cluster",
        )
    }


GRUMMON2025 = Study(
    name=_GRUMMON_NAME,
    role="test",
    load_choice_df=_grummon_load_choice_df,
    respondent_beta_part=_grummon_beta_part,
    regression_rows=_grummon_regression_rows,
    regression_specs=_grummon_regression_specs,
    attribute_specs=_GRUMMON_ATTR_SPECS,
)


# ==============================================================================
# 5. Kreps et al. (2020) — COVID-19 vaccines conjoint (held-out test)
# ==============================================================================

_COVID_NAME = "covid"
_COVID_TERM_DUMMIES = [parse_treatment_term(term) for term, _ in COVID_AMCE_TERMS]
_COVID_TARGET_COLUMNS = [term for term, _ in COVID_AMCE_TERMS]
_COVID_TARGET_LABELS = [label for _, label in COVID_AMCE_TERMS]
_COVID_DESIGN_COLUMNS = ["Intercept", *_COVID_TARGET_COLUMNS]
_COVID_ATTR_SPECS: dict[str, dict[str, AttributeSpec]] = {
    _COVID_NAME: {
        "Efficacy": AttributeSpec(
            ref_label="Efficacy: 50%",
            non_ref_levels=(
                ("Efficacy: 70% vs 50%", "Efficacy: 70%"),
                ("Efficacy: 90% vs 50%", "Efficacy: 90%"),
            ),
        ),
        "Duration": AttributeSpec(
            ref_label="Duration: 1y",
            non_ref_levels=(("Duration: 5y vs 1y", "Duration: 5y"),),
        ),
        "Severe side effects": AttributeSpec(
            ref_label="Severe side effects: 1/10k",
            non_ref_levels=(("Severe side effects: 1/1M vs 1/10k", "Severe side effects: 1/1M"),),
        ),
        "Mild side effects": AttributeSpec(
            ref_label="Mild side effects: 1/10",
            non_ref_levels=(("Mild side effects: 1/30 vs 1/10", "Mild side effects: 1/30"),),
        ),
        "FDA": AttributeSpec(
            ref_label="FDA: Full approval",
            non_ref_levels=(("FDA: EUA vs Full approval", "FDA: EUA"),),
        ),
        "Origin": AttributeSpec(
            ref_label="Origin: US",
            non_ref_levels=(
                ("Origin: UK vs US", "Origin: UK"),
                ("Origin: China vs US", "Origin: China"),
            ),
        ),
        "Endorsed": AttributeSpec(
            ref_label="Endorsed: Trump",
            non_ref_levels=(
                ("Endorsed: Biden vs Trump", "Endorsed: Biden"),
                ("Endorsed: CDC vs Trump", "Endorsed: CDC"),
                ("Endorsed: WHO vs Trump", "Endorsed: WHO"),
            ),
        ),
    }
}


def _covid_design_row(profile_id: str) -> list[float]:
    codes = covid_profile_attr_dict(profile_id)
    row = [1.0]
    for column, level in _COVID_TERM_DUMMIES:
        row.append(float(codes[column] == level))
    return row


def _covid_load_choice_df() -> pd.DataFrame:
    df = load_covid_df()
    choice_df = df[df["v"] == "vax_choice"].reset_index(drop=True)
    if choice_df.empty:
        raise ValueError("No `vax_choice` rows found in covid")
    return choice_df


def _covid_beta_part(r_df: pd.DataFrame) -> RespondentBetaPart:
    num_options: list[int] = []
    y_values: list[float] = []
    outcome_rows: list[OutcomeRow] = []
    for t_idx, row in enumerate(r_df.itertuples(index=False)):
        one_hot = check_one_hot(row.one_hot, 3, f"{row.CASEID} task {t_idx}")
        profile_a, profile_b = str(row.qid).split(":")[-1].split("_")
        first_option = len(y_values)
        outcome_rows.append(
            OutcomeRow(group=_COVID_NAME, x=_covid_design_row(profile_a), option_idx=[first_option], weights=[1.0])
        )
        outcome_rows.append(
            OutcomeRow(group=_COVID_NAME, x=_covid_design_row(profile_b), option_idx=[first_option + 1], weights=[1.0])
        )
        num_options.append(3)
        y_values.extend(one_hot)
    return RespondentBetaPart(
        num_options=num_options, y_flat=torch.tensor(y_values, dtype=torch.float64), outcome_rows=outcome_rows
    )


def _covid_regression_rows(choice_df: pd.DataFrame) -> pd.DataFrame:
    return regression_rows_from_parts(choice_df, _covid_beta_part, {_COVID_NAME: _COVID_DESIGN_COLUMNS})


def _covid_regression_specs(rows: pd.DataFrame) -> dict[str, RegressionSpec]:
    return {
        _COVID_NAME: RegressionSpec(
            name=_COVID_NAME,
            design_columns=_COVID_DESIGN_COLUMNS,
            target_columns=_COVID_TARGET_COLUMNS,
            target_labels=_COVID_TARGET_LABELS,
            sigma=outcome_sigma(rows.loc[rows["group"] == _COVID_NAME, "y"].to_numpy()),
            cov_type="cluster",
        )
    }


COVID = Study(
    name=_COVID_NAME,
    role="test",
    load_choice_df=_covid_load_choice_df,
    respondent_beta_part=_covid_beta_part,
    regression_rows=_covid_regression_rows,
    regression_specs=_covid_regression_specs,
    attribute_specs=_COVID_ATTR_SPECS,
)


# ==============================================================================
# 6. Kantorowicz-Reznichenko et al. (2026) — Consumer rights conjoint (held-out test)
# ==============================================================================

_KANT_NAME = "kantorowicz2026"
_KANT_TASKS = {
    "computer_choice": f"{_KANT_NAME}/computers",
    "laundry_choice": f"{_KANT_NAME}/laundry",
}
_KANT_TASK_LABELS = {
    f"{_KANT_NAME}/computers": "Computers",
    f"{_KANT_NAME}/laundry": "Laundry",
}
_KANT_EXPECTED_OPTIONS = {
    "computer_choice": [text for _, text in COMPUTER_CHOICE_OPTIONS],
    "laundry_choice": [text for _, text in LAUNDRY_CHOICE_OPTIONS],
}
_KANT_SPECS_BY_TASK = {
    "computer_choice": COMPUTER_ATTRIBUTE_SPECS,
    "laundry_choice": LAUNDRY_ATTRIBUTE_SPECS,
}
_KANT_CODE_PREFIX = {
    "computer_choice": "c",
    "laundry_choice": "l",
}
_KANT_SHORT_ATTR = {
    "Price": "Price",
    "Brand": "Brand",
    "RAM": "RAM",
    "Storage.Capacity": "Storage",
    "Processor": "Processor",
    "Depth": "Depth",
    "Noise": "Noise",
    "Load.Capacity": "Load capacity",
    "Warranty": "Warranty",
    "Privacy": "Privacy",
    "Liability": "Liability",
    "Conflict.Resolution": "Conflict resolution",
}
_KANT_SHORT_LEVEL = {
    "Collected, processed and stored": "No privacy",
    "Collected and processed for marketing purposes": "No privacy (marketing)",
    "Collected and processed for the development of more sustainable products": "No privacy (sustainability)",
    "Not collected nor processed": "Full privacy",
}


def _kant_short_level(display_val: str) -> str:
    return _KANT_SHORT_LEVEL.get(display_val, display_val)


_KANT_TARGET_COLUMNS_BY_GROUP: dict[str, list[str]] = {}
_KANT_DESIGN_COLUMNS_BY_GROUP: dict[str, list[str]] = {}
_KANT_ATTR_SPECS: dict[str, dict[str, AttributeSpec]] = {}

for _task_v, _group in _KANT_TASKS.items():
    _targets: list[str] = []
    _attr_map: dict[str, AttributeSpec] = {}
    _prefix = _KANT_TASK_LABELS[_group]
    for _rds_col, _prompt_label, _level_map in _KANT_SPECS_BY_TASK[_task_v]:
        _short_attr = _KANT_SHORT_ATTR[_rds_col]
        _display_levels = list(_level_map.values())
        _ref = _kant_short_level(_display_levels[0])
        _non_refs: list[tuple[str, str]] = []
        for _display_val in _display_levels[1:]:
            _lvl = _kant_short_level(_display_val)
            _col_name = f"{_short_attr}: {_lvl} vs {_ref}"
            _targets.append(_col_name)
            _non_refs.append((f"{_prefix} | {_col_name}", f"{_prefix} | {_short_attr}: {_lvl}"))
        _attr_map[_short_attr] = AttributeSpec(
            ref_label=f"{_prefix} | {_short_attr}: {_ref}",
            non_ref_levels=tuple(_non_refs),
        )
    _KANT_TARGET_COLUMNS_BY_GROUP[_group] = _targets
    _KANT_DESIGN_COLUMNS_BY_GROUP[_group] = ["Intercept", *_targets]
    _KANT_ATTR_SPECS[_group] = _attr_map


def _kant_parse_qid_codes(qid: str, task_v: str) -> tuple[str, str]:
    parts = qid.split(":")
    if len(parts) != 3 or parts[0] != _KANT_NAME or parts[1] != task_v:
        raise ValueError(f"Unexpected kantorowicz2026 qid {qid!r} for task {task_v!r}")
    codes = parts[2].split("_")
    if len(codes) != 2:
        raise ValueError(f"Expected two profile codes in qid {qid!r}, got {codes}")
    return codes[0], codes[1]


def _kant_design_row(task_v: str, description: str, expected_code: str, context: str) -> list[float]:
    specs = _KANT_SPECS_BY_TASK[task_v]
    prefix = _KANT_CODE_PREFIX[task_v]
    if not expected_code.startswith(prefix) or len(expected_code) != 1 + len(specs):
        raise ValueError(f"{context}: invalid profile code {expected_code!r} for {task_v!r}")

    clauses = description.split("; ")
    if len(clauses) != len(specs):
        raise ValueError(f"{context}: expected {len(specs)} attributes in description, got {len(clauses)}")
    parsed: dict[str, str] = {}
    for clause in clauses:
        if ": " not in clause:
            raise ValueError(f"{context}: malformed attribute clause {clause!r}")
        label, value = clause.split(": ", 1)
        if label in parsed:
            raise ValueError(f"{context}: duplicate attribute label {label!r}")
        parsed[label] = value

    row = [1.0]
    for attr_idx, (rds_col, prompt_label, level_map) in enumerate(specs):
        if prompt_label not in parsed:
            raise KeyError(f"{context}: missing attribute {prompt_label!r} ({rds_col}) in option description")
        display_val = parsed[prompt_label]
        display_levels = list(level_map.values())
        if display_val not in display_levels:
            raise ValueError(f"{context}: invalid {rds_col} level {display_val!r} (expected one of {display_levels})")
        level_idx = display_levels.index(display_val)
        code_digit = int(expected_code[1 + attr_idx])
        if level_idx != code_digit:
            raise ValueError(
                f"{context}: description {rds_col}={display_val!r} (idx {level_idx}) != qid code digit {code_digit}"
            )
        for non_ref_idx in range(1, len(display_levels)):
            row.append(float(level_idx == non_ref_idx))
    return row


def _kant_load_choice_df() -> pd.DataFrame:
    df = load_kantorowicz2026_df()
    choice_df = df[df["v"].isin(_KANT_TASKS)].reset_index(drop=True)
    if choice_df.empty:
        raise ValueError(f"No {sorted(_KANT_TASKS)} rows found in kantorowicz2026")
    return choice_df


def _kant_beta_part(r_df: pd.DataFrame) -> RespondentBetaPart:
    num_options: list[int] = []
    y_values: list[float] = []
    outcome_rows: list[OutcomeRow] = []
    for t_idx, row in enumerate(r_df.itertuples(index=False)):
        task_v = str(row.v)
        if task_v not in _KANT_TASKS:
            raise ValueError(f"{row.CASEID} task {t_idx}: unexpected task variable {task_v!r}")
        context = f"{row.CASEID} {task_v} task {t_idx}"
        expected_opts = _KANT_EXPECTED_OPTIONS[task_v]
        if list(row.option_texts) != expected_opts:
            raise ValueError(f"{context}: expected {expected_opts}, got {row.option_texts}")
        one_hot = check_one_hot(row.one_hot, 2, context)
        if len(row.option_descriptions) != 2:
            raise ValueError(f"{context}: expected 2 product profiles, got {len(row.option_descriptions)}")
        code_a, code_b = _kant_parse_qid_codes(str(row.qid), task_v)
        group = _KANT_TASKS[task_v]
        first_option = len(y_values)
        for opt_idx, (desc, code) in enumerate(zip(row.option_descriptions, (code_a, code_b), strict=True)):
            outcome_rows.append(
                OutcomeRow(
                    group=group,
                    x=_kant_design_row(task_v, desc, code, f"{context} opt {opt_idx}"),
                    option_idx=[first_option + opt_idx],
                    weights=[1.0],
                )
            )
        num_options.append(2)
        y_values.extend(one_hot)
    return RespondentBetaPart(
        num_options=num_options, y_flat=torch.tensor(y_values, dtype=torch.float64), outcome_rows=outcome_rows
    )


def _kant_regression_rows(choice_df: pd.DataFrame) -> pd.DataFrame:
    return regression_rows_from_parts(choice_df, _kant_beta_part, _KANT_DESIGN_COLUMNS_BY_GROUP)


def _kant_regression_specs(rows: pd.DataFrame) -> dict[str, RegressionSpec]:
    present = set(rows["group"])
    specs: dict[str, RegressionSpec] = {}
    for group in _KANT_TASKS.values():
        if group not in present:
            continue
        target_cols = _KANT_TARGET_COLUMNS_BY_GROUP[group]
        specs[group] = RegressionSpec(
            name=group,
            design_columns=_KANT_DESIGN_COLUMNS_BY_GROUP[group],
            target_columns=target_cols,
            target_labels=[f"{_KANT_TASK_LABELS[group]} | {col}" for col in target_cols],
            sigma=outcome_sigma(rows.loc[rows["group"] == group, "y"].to_numpy()),
            cov_type="cluster",
        )
    return specs


KANTOROWICZ2026 = Study(
    name=_KANT_NAME,
    role="test",
    load_choice_df=_kant_load_choice_df,
    respondent_beta_part=_kant_beta_part,
    regression_rows=_kant_regression_rows,
    regression_specs=_kant_regression_specs,
    attribute_specs=_KANT_ATTR_SPECS,
)


# ==============================================================================
# 7. Magistro et al. (2025) — Generative AI & offshoring conjoint (held-out test)
# ==============================================================================

_MAGISTRO_NAME = "magistro2025"
_MAGISTRO_TASKS = ("conjoint_ai", "conjoint_offshoring")
_MAGISTRO_GROUP_BY_COUNTRY_TASK = {
    ("US", "conjoint_ai"): f"{_MAGISTRO_NAME}/us_ai",
    ("US", "conjoint_offshoring"): f"{_MAGISTRO_NAME}/us_offshoring",
    ("CA", "conjoint_ai"): f"{_MAGISTRO_NAME}/ca_ai",
    ("CA", "conjoint_offshoring"): f"{_MAGISTRO_NAME}/ca_offshoring",
}
_MAGISTRO_GROUPS = tuple(_MAGISTRO_GROUP_BY_COUNTRY_TASK.values())
_MAGISTRO_GROUP_LABELS = {
    f"{_MAGISTRO_NAME}/us_ai": "US AI",
    f"{_MAGISTRO_NAME}/us_offshoring": "US Offshoring",
    f"{_MAGISTRO_NAME}/ca_ai": "Canada AI",
    f"{_MAGISTRO_NAME}/ca_offshoring": "Canada Offshoring",
}
_MAGISTRO_OPTION_CODES = [code for code, _ in MAGISTRO_SUPPORT_OPTIONS]
_MAGISTRO_OPTION_TEXTS = [text for _, text in MAGISTRO_SUPPORT_OPTIONS]
_MAGISTRO_SCORE_WEIGHTS = [float(code) for code, _ in MAGISTRO_SUPPORT_OPTIONS]
_MAGISTRO_RAW_ATTR_SPECS: list[tuple[str, str, str, list[tuple[int, str, str]]]] = [
    ("p", "Price", "$600", [(1, "$450", "$600 -> $450"), (2, "$300", "$600 -> $300")]),
    ("c", "Customer service jobs", "100", [(1, "75", "100 -> 75"), (2, "125", "100 -> 125")]),
    ("f", "Factory jobs", "400", [(1, "300", "400 -> 300"), (2, "500", "400 -> 500")]),
    ("d", "Data science jobs", "200", [(1, "150", "200 -> 150"), (2, "250", "200 -> 250")]),
]
_MAGISTRO_TARGET_COLUMNS = [
    f"{attr_name}: {lvl_label} vs {ref_label}"
    for _, attr_name, ref_label, non_refs in _MAGISTRO_RAW_ATTR_SPECS
    for _, lvl_label, _ in non_refs
]
_MAGISTRO_DESIGN_COLUMNS = ["Intercept", *_MAGISTRO_TARGET_COLUMNS]
_MAGISTRO_PROFILE_RE = re.compile(r"^(US|CA)_p([012])c([012])f([012])d([012])$")

_MAGISTRO_ATTR_SPECS: dict[str, dict[str, AttributeSpec]] = {
    group: {
        attr_name: AttributeSpec(
            ref_label=f"{prefix} | {attr_name}: {ref_label}",
            non_ref_levels=tuple(
                (f"{prefix} | {attr_name}: {lvl_label} vs {ref_label}", f"{prefix} | {attr_name}: {lvl_label}")
                for _, lvl_label, _ in non_refs
            ),
        )
        for _, attr_name, ref_label, non_refs in _MAGISTRO_RAW_ATTR_SPECS
    }
    for group, prefix in _MAGISTRO_GROUP_LABELS.items()
}


def _magistro_parse_profile_codes(qid: str, task_v: str, question: str, context: str) -> tuple[str, dict[str, int]]:
    parts = qid.split(":")
    if len(parts) != 3 or parts[0] != _MAGISTRO_NAME or parts[1] != task_v:
        raise ValueError(f"{context}: unexpected magistro2025 qid {qid!r} for task {task_v!r}")
    match = _MAGISTRO_PROFILE_RE.match(parts[2])
    if match is None:
        raise ValueError(f"{context}: invalid profile code {parts[2]!r} in qid {qid!r}")
    country_code = match.group(1)
    codes = {
        "p": int(match.group(2)),
        "c": int(match.group(3)),
        "f": int(match.group(4)),
        "d": int(match.group(5)),
    }
    for key, attr_name, _, non_refs in _MAGISTRO_RAW_ATTR_SPECS:
        lvl = codes[key]
        if lvl != 0:
            expected_snip = {code: snip for code, _, snip in non_refs}[lvl]
            if expected_snip not in question:
                raise ValueError(
                    f"{context}: qid code {key}={lvl} expects {expected_snip!r} ({attr_name}) in question text"
                )
    return country_code, codes


def _magistro_design_row(codes: dict[str, int]) -> list[float]:
    row = [1.0]
    for key, _, _, non_refs in _MAGISTRO_RAW_ATTR_SPECS:
        lvl = codes[key]
        for code, _, _ in non_refs:
            row.append(float(lvl == code))
    return row


def _magistro_load_choice_df() -> pd.DataFrame:
    df = load_magistro2025_df()
    choice_df = df[df["v"].isin(_MAGISTRO_TASKS)].reset_index(drop=True)
    if choice_df.empty:
        raise ValueError(f"No {list(_MAGISTRO_TASKS)} rows found in magistro2025")
    return choice_df


def _magistro_beta_part(r_df: pd.DataFrame) -> RespondentBetaPart:
    num_options: list[int] = []
    y_values: list[float] = []
    outcome_rows: list[OutcomeRow] = []
    for t_idx, row in enumerate(r_df.itertuples(index=False)):
        task_v = str(row.v)
        if task_v not in _MAGISTRO_TASKS:
            raise ValueError(f"{row.CASEID} task {t_idx}: unexpected task variable {task_v!r}")
        context = f"{row.CASEID} {task_v} task {t_idx}"
        if list(row.option_codes) != _MAGISTRO_OPTION_CODES:
            raise ValueError(f"{context}: expected option_codes {_MAGISTRO_OPTION_CODES}, got {row.option_codes}")
        if list(row.option_texts) != _MAGISTRO_OPTION_TEXTS:
            raise ValueError(f"{context}: expected option_texts {_MAGISTRO_OPTION_TEXTS}, got {row.option_texts}")
        one_hot = check_one_hot(row.one_hot, len(_MAGISTRO_OPTION_CODES), context)
        country_code, codes = _magistro_parse_profile_codes(str(row.qid), task_v, str(row.question), context)
        first_option = len(y_values)
        outcome_rows.append(
            OutcomeRow(
                group=_MAGISTRO_GROUP_BY_COUNTRY_TASK[(country_code, task_v)],
                x=_magistro_design_row(codes),
                option_idx=[first_option + k for k in range(len(_MAGISTRO_SCORE_WEIGHTS))],
                weights=list(_MAGISTRO_SCORE_WEIGHTS),
            )
        )
        num_options.append(len(_MAGISTRO_OPTION_CODES))
        y_values.extend(one_hot)
    return RespondentBetaPart(
        num_options=num_options, y_flat=torch.tensor(y_values, dtype=torch.float64), outcome_rows=outcome_rows
    )


def _magistro_regression_rows(choice_df: pd.DataFrame) -> pd.DataFrame:
    return regression_rows_from_parts(choice_df, _magistro_beta_part, {g: _MAGISTRO_DESIGN_COLUMNS for g in _MAGISTRO_GROUPS})


def _magistro_regression_specs(rows: pd.DataFrame) -> dict[str, RegressionSpec]:
    present = set(rows["group"])
    specs: dict[str, RegressionSpec] = {}
    for group in _MAGISTRO_GROUPS:
        if group not in present:
            continue
        specs[group] = RegressionSpec(
            name=group,
            design_columns=_MAGISTRO_DESIGN_COLUMNS,
            target_columns=_MAGISTRO_TARGET_COLUMNS,
            target_labels=[f"{_MAGISTRO_GROUP_LABELS[group]} | {col}" for col in _MAGISTRO_TARGET_COLUMNS],
            sigma=outcome_sigma(rows.loc[rows["group"] == group, "y"].to_numpy()),
            cov_type="cluster",
        )
    return specs


MAGISTRO2025 = Study(
    name=_MAGISTRO_NAME,
    role="test",
    load_choice_df=_magistro_load_choice_df,
    respondent_beta_part=_magistro_beta_part,
    regression_rows=_magistro_regression_rows,
    regression_specs=_magistro_regression_specs,
    attribute_specs=_MAGISTRO_ATTR_SPECS,
)


# ==============================================================================
# 8. Forsythe et al. (2023, PNAS) — Electric vehicle adoption conjoint (candidate validation)
# ==============================================================================

_FORSYTHE_NAME = "forsythe2023"
_FORSYTHE_TASKS = {
    "car_choice": f"{_FORSYTHE_NAME}/car",
    "suv_choice": f"{_FORSYTHE_NAME}/suv",
}
_FORSYTHE_TASK_LABELS = {
    f"{_FORSYTHE_NAME}/car": "Car",
    f"{_FORSYTHE_NAME}/suv": "SUV",
}
_FORSYTHE_CODE_PREFIX = {
    "car_choice": "c",
    "suv_choice": "s",
}
_FORSYTHE_EXPECTED_OPTIONS = [text for _, text in FORSYTHE_CHOICE_OPTIONS]

_FORSYTHE_VEHICLE_TYPE_LEVELS = list(FORSYTHE_VEHICLE_TYPE_LABELS.values())
_FORSYTHE_VEHICLE_TYPE_SHORT = {
    "Conventional, 300 mile range on 1 tank": "Conventional (300 mi)",
    "Hybrid, 300 mile range on 1 tank": "Hybrid (300 mi)",
    "Plug-In Hybrid, 300 mile range on 1 tank (first 20 miles electric)": "PHEV 20 mi",
    "Plug-In Hybrid, 300 mile range on 1 tank (first 40 miles electric)": "PHEV 40 mi",
    "Electric, 100 mile range on full charge": "Electric 100 mi",
    "Electric, 150 mile range on full charge": "Electric 150 mi",
    "Electric, 300 mile range on full charge": "Electric 300 mi",
    "Electric, 400 mile range on full charge": "Electric 400 mi",
}
_FORSYTHE_BEV_INDICES = frozenset(
    idx for idx, key in enumerate(FORSYTHE_VEHICLE_TYPE_LABELS) if key.startswith("bev")
)
_FORSYTHE_BRAND_LEVELS = list(FORSYTHE_BRAND_LABELS.values())
_FORSYTHE_FAST_CHARGING_BY_DIGIT = {0: "--", 1: "Not Available", 2: "Available"}

_FORSYTHE_SEGMENT_LEVELS = {
    "car_choice": {
        "Purchase Price": list(FORSYTHE_CAR_PRICE_LEVELS.values()),
        "Operating Cost (Equivalent Gas Fuel Efficiency)": list(FORSYTHE_CAR_OPCOST_LEVELS.values()),
        "0 to 60 mph Acceleration Time": list(FORSYTHE_CAR_ACCEL_LEVELS.values()),
    },
    "suv_choice": {
        "Purchase Price": list(FORSYTHE_SUV_PRICE_LEVELS.values()),
        "Operating Cost (Equivalent Gas Fuel Efficiency)": list(FORSYTHE_SUV_OPCOST_LEVELS.values()),
        "0 to 60 mph Acceleration Time": list(FORSYTHE_SUV_ACCEL_LEVELS.values()),
    },
}

_FORSYTHE_TARGET_COLUMNS_BY_GROUP: dict[str, list[str]] = {}
_FORSYTHE_DESIGN_COLUMNS_BY_GROUP: dict[str, list[str]] = {}
_FORSYTHE_ATTR_SPECS: dict[str, dict[str, AttributeSpec]] = {}


def _forsythe_short_opcost(label: str) -> str:
    return label.split(" (", 1)[0]


def _forsythe_short_accel(label: str) -> str:
    return label.split(" (", 1)[0]


for _task_v, _group in _FORSYTHE_TASKS.items():
    _seg_levels = _FORSYTHE_SEGMENT_LEVELS[_task_v]
    _prefix = _FORSYTHE_TASK_LABELS[_group]
    _targets: list[str] = []
    _attr_map: dict[str, AttributeSpec] = {}

    # 1. Vehicle type (8 levels; ref = Conventional 300 mi)
    _veh_ref = _FORSYTHE_VEHICLE_TYPE_SHORT[_FORSYTHE_VEHICLE_TYPE_LEVELS[0]]
    _veh_non_refs: list[tuple[str, str]] = []
    for _display in _FORSYTHE_VEHICLE_TYPE_LEVELS[1:]:
        _short = _FORSYTHE_VEHICLE_TYPE_SHORT[_display]
        _col = f"Vehicle type: {_short} vs {_veh_ref}"
        _targets.append(_col)
        _veh_non_refs.append((f"{_prefix} | {_col}", f"{_prefix} | Vehicle type: {_short}"))
    _attr_map["Vehicle type"] = AttributeSpec(
        ref_label=f"{_prefix} | Vehicle type: {_veh_ref}",
        non_ref_levels=tuple(_veh_non_refs),
    )

    # 2. Brand (5 levels; ref = American)
    _brand_ref = _FORSYTHE_BRAND_LEVELS[0]
    _brand_non_refs: list[tuple[str, str]] = []
    for _brand in _FORSYTHE_BRAND_LEVELS[1:]:
        _col = f"Brand: {_brand} vs {_brand_ref}"
        _targets.append(_col)
        _brand_non_refs.append((f"{_prefix} | {_col}", f"{_prefix} | Brand: {_brand}"))
    _attr_map["Brand"] = AttributeSpec(
        ref_label=f"{_prefix} | Brand: {_brand_ref}",
        non_ref_levels=tuple(_brand_non_refs),
    )

    # 3. Purchase price (5 segment-specific levels; ref = lowest price)
    _price_levels = _seg_levels["Purchase Price"]
    _price_ref = _price_levels[0]
    _price_non_refs: list[tuple[str, str]] = []
    for _price in _price_levels[1:]:
        _col = f"Price: {_price} vs {_price_ref}"
        _targets.append(_col)
        _price_non_refs.append((f"{_prefix} | {_col}", f"{_prefix} | Price: {_price}"))
    _attr_map["Price"] = AttributeSpec(
        ref_label=f"{_prefix} | Price: {_price_ref}",
        non_ref_levels=tuple(_price_non_refs),
    )

    # 4. Fast charging (BEV-only binary indicator: Available vs Not Available; non-BEVs have "--" -> 0)
    # Using a single indicator avoids exact collinearity between "--" and the 4 non-BEV vehicle types.
    _fc_col = "Fast charging: Available vs Not available"
    _targets.append(_fc_col)
    _attr_map["Fast charging"] = AttributeSpec(
        ref_label=f"{_prefix} | Fast charging: Not available",
        non_ref_levels=((f"{_prefix} | {_fc_col}", f"{_prefix} | Fast charging: Available"),),
    )

    # 5. Operating cost (5 segment-specific levels; ref = lowest operating cost)
    _op_levels = _seg_levels["Operating Cost (Equivalent Gas Fuel Efficiency)"]
    _op_ref = _forsythe_short_opcost(_op_levels[0])
    _op_non_refs: list[tuple[str, str]] = []
    for _op in _op_levels[1:]:
        _short = _forsythe_short_opcost(_op)
        _col = f"Operating cost: {_short} vs {_op_ref}"
        _targets.append(_col)
        _op_non_refs.append((f"{_prefix} | {_col}", f"{_prefix} | Operating cost: {_short}"))
    _attr_map["Operating cost"] = AttributeSpec(
        ref_label=f"{_prefix} | Operating cost: {_op_ref}",
        non_ref_levels=tuple(_op_non_refs),
    )

    # 6. Acceleration 0-60 mph (4 segment-specific levels; ref = fastest acceleration)
    _acc_levels = _seg_levels["0 to 60 mph Acceleration Time"]
    _acc_ref = _forsythe_short_accel(_acc_levels[0])
    _acc_non_refs: list[tuple[str, str]] = []
    for _acc in _acc_levels[1:]:
        _short = _forsythe_short_accel(_acc)
        _col = f"Acceleration: {_short} vs {_acc_ref}"
        _targets.append(_col)
        _acc_non_refs.append((f"{_prefix} | {_col}", f"{_prefix} | Acceleration: {_short}"))
    _attr_map["Acceleration"] = AttributeSpec(
        ref_label=f"{_prefix} | Acceleration: {_acc_ref}",
        non_ref_levels=tuple(_acc_non_refs),
    )

    _FORSYTHE_TARGET_COLUMNS_BY_GROUP[_group] = _targets
    _FORSYTHE_DESIGN_COLUMNS_BY_GROUP[_group] = ["Intercept", *_targets]
    _FORSYTHE_ATTR_SPECS[_group] = _attr_map


def _forsythe_parse_qid_codes(qid: str, task_v: str) -> tuple[str, str, str]:
    parts = qid.split(":")
    if len(parts) != 3 or parts[0] != _FORSYTHE_NAME or parts[1] != task_v:
        raise ValueError(f"Unexpected forsythe2023 qid {qid!r} for task {task_v!r}")
    codes = parts[2].split("_")
    if len(codes) != 3:
        raise ValueError(f"Expected three vehicle profile codes in qid {qid!r}, got {codes}")
    return codes[0], codes[1], codes[2]


def _forsythe_design_row(task_v: str, description: str, expected_code: str, context: str) -> list[float]:
    prefix = _FORSYTHE_CODE_PREFIX[task_v]
    if not expected_code.startswith(prefix) or len(expected_code) != 7:
        raise ValueError(f"{context}: invalid profile code {expected_code!r} for {task_v!r}")

    clauses = description.split("; ")
    if len(clauses) != 6:
        raise ValueError(f"{context}: expected 6 attributes in description, got {len(clauses)}")
    parsed: dict[str, str] = {}
    for clause in clauses:
        if ": " not in clause:
            raise ValueError(f"{context}: malformed attribute clause {clause!r}")
        label, value = clause.split(": ", 1)
        if label in parsed:
            raise ValueError(f"{context}: duplicate attribute label {label!r}")
        parsed[label] = value

    seg_levels = _FORSYTHE_SEGMENT_LEVELS[task_v]
    expected_digits = [int(ch) for ch in expected_code[1:]]

    veh_val = parsed["Vehicle Type"]
    veh_idx = _FORSYTHE_VEHICLE_TYPE_LEVELS.index(veh_val)
    if veh_idx != expected_digits[0]:
        raise ValueError(f"{context}: Vehicle Type idx {veh_idx} != qid digit {expected_digits[0]}")

    brand_val = parsed["Brand"]
    brand_idx = _FORSYTHE_BRAND_LEVELS.index(brand_val)
    if brand_idx != expected_digits[1]:
        raise ValueError(f"{context}: Brand idx {brand_idx} != qid digit {expected_digits[1]}")

    price_levels = seg_levels["Purchase Price"]
    price_idx = price_levels.index(parsed["Purchase Price"])
    if price_idx != expected_digits[2]:
        raise ValueError(f"{context}: Purchase Price idx {price_idx} != qid digit {expected_digits[2]}")

    fc_digit = expected_digits[3]
    if fc_digit not in _FORSYTHE_FAST_CHARGING_BY_DIGIT:
        raise ValueError(f"{context}: invalid fast-charging digit {fc_digit}")
    fc_val = parsed["Fast Charging Capability"]
    if fc_val != _FORSYTHE_FAST_CHARGING_BY_DIGIT[fc_digit]:
        raise ValueError(f"{context}: Fast Charging {fc_val!r} != qid digit {fc_digit}")
    is_bev = veh_idx in _FORSYTHE_BEV_INDICES
    if is_bev and fc_digit == 0:
        raise ValueError(f"{context}: BEV option unexpectedly has Fast Charging '--'")
    if (not is_bev) and fc_digit != 0:
        raise ValueError(f"{context}: non-BEV option unexpectedly has Fast Charging {fc_val!r}")

    op_levels = seg_levels["Operating Cost (Equivalent Gas Fuel Efficiency)"]
    op_idx = op_levels.index(parsed["Operating Cost (Equivalent Gas Fuel Efficiency)"])
    if op_idx != expected_digits[4]:
        raise ValueError(f"{context}: Operating Cost idx {op_idx} != qid digit {expected_digits[4]}")

    acc_levels = seg_levels["0 to 60 mph Acceleration Time"]
    acc_idx = acc_levels.index(parsed["0 to 60 mph Acceleration Time"])
    if acc_idx != expected_digits[5]:
        raise ValueError(f"{context}: Acceleration idx {acc_idx} != qid digit {expected_digits[5]}")

    row = [1.0]
    row.extend(float(veh_idx == k) for k in range(1, len(_FORSYTHE_VEHICLE_TYPE_LEVELS)))
    row.extend(float(brand_idx == k) for k in range(1, len(_FORSYTHE_BRAND_LEVELS)))
    row.extend(float(price_idx == k) for k in range(1, len(price_levels)))
    row.append(float(fc_digit == 2))
    row.extend(float(op_idx == k) for k in range(1, len(op_levels)))
    row.extend(float(acc_idx == k) for k in range(1, len(acc_levels)))
    return row


def _forsythe_load_choice_df() -> pd.DataFrame:
    df = load_forsythe2023_df()
    choice_df = df[df["v"].isin(_FORSYTHE_TASKS)].reset_index(drop=True)
    if choice_df.empty:
        raise ValueError(f"No {sorted(_FORSYTHE_TASKS)} rows found in forsythe2023")
    return choice_df


def _forsythe_beta_part(r_df: pd.DataFrame) -> RespondentBetaPart:
    num_options: list[int] = []
    y_values: list[float] = []
    outcome_rows: list[OutcomeRow] = []
    for t_idx, row in enumerate(r_df.itertuples(index=False)):
        task_v = str(row.v)
        if task_v not in _FORSYTHE_TASKS:
            raise ValueError(f"{row.CASEID} task {t_idx}: unexpected task variable {task_v!r}")
        context = f"{row.CASEID} {task_v} task {t_idx}"
        if list(row.option_texts) != _FORSYTHE_EXPECTED_OPTIONS:
            raise ValueError(f"{context}: expected {_FORSYTHE_EXPECTED_OPTIONS}, got {row.option_texts}")
        one_hot = check_one_hot(row.one_hot, 3, context)
        if len(row.option_descriptions) != 3:
            raise ValueError(f"{context}: expected 3 vehicle profiles, got {len(row.option_descriptions)}")
        codes = _forsythe_parse_qid_codes(str(row.qid), task_v)
        group = _FORSYTHE_TASKS[task_v]
        first_option = len(y_values)
        for opt_idx, (desc, code) in enumerate(zip(row.option_descriptions, codes, strict=True)):
            outcome_rows.append(
                OutcomeRow(
                    group=group,
                    x=_forsythe_design_row(task_v, desc, code, f"{context} opt {opt_idx}"),
                    option_idx=[first_option + opt_idx],
                    weights=[1.0],
                )
            )
        num_options.append(3)
        y_values.extend(one_hot)
    return RespondentBetaPart(
        num_options=num_options, y_flat=torch.tensor(y_values, dtype=torch.float64), outcome_rows=outcome_rows
    )


def _forsythe_regression_rows(choice_df: pd.DataFrame) -> pd.DataFrame:
    return regression_rows_from_parts(choice_df, _forsythe_beta_part, _FORSYTHE_DESIGN_COLUMNS_BY_GROUP)


def _forsythe_regression_specs(rows: pd.DataFrame) -> dict[str, RegressionSpec]:
    present = set(rows["group"])
    specs: dict[str, RegressionSpec] = {}
    for group in _FORSYTHE_TASKS.values():
        if group not in present:
            continue
        target_cols = _FORSYTHE_TARGET_COLUMNS_BY_GROUP[group]
        specs[group] = RegressionSpec(
            name=group,
            design_columns=_FORSYTHE_DESIGN_COLUMNS_BY_GROUP[group],
            target_columns=target_cols,
            target_labels=[f"{_FORSYTHE_TASK_LABELS[group]} | {col}" for col in target_cols],
            sigma=outcome_sigma(rows.loc[rows["group"] == group, "y"].to_numpy()),
            cov_type="cluster",
        )
    return specs


FORSYTHE2023 = Study(
    name=_FORSYTHE_NAME,
    role="val",
    load_choice_df=_forsythe_load_choice_df,
    respondent_beta_part=_forsythe_beta_part,
    regression_rows=_forsythe_regression_rows,
    regression_specs=_forsythe_regression_specs,
    attribute_specs=_FORSYTHE_ATTR_SPECS,
)


# ==============================================================================
# 9. Kreps et al. (2021, npj Vaccines) — COVID-19 vaccine single-profile conjoint (held-out test)
# ==============================================================================

_KREPS2021_NAME = "kreps2021"
_KREPS2021_TASK_VAR = "vax_bin"
_KREPS2021_EXPECTED_CODES = [code for code, _ in KREPS2021_VAX_BIN_OPTIONS]
_KREPS2021_EXPECTED_OPTIONS = [text for _, text in KREPS2021_VAX_BIN_OPTIONS]
_KREPS2021_QID_PREFIX = f"{_KREPS2021_NAME}:{_KREPS2021_TASK_VAR}:"

# Canonical 5-attribute AMCE coding matching Kreps et al. (2021) Table 2 (11 slopes)
_KREPS2021_RAW_ATTR_SPECS: list[tuple[str, str, str, list[tuple[int, str]]]] = [
    ("efficacy", "Efficacy", "50%", [(1, "70%"), (2, "90%")]),
    ("side_effects", "Mild side effects", "1 in 10", [(1, "1 in 4"), (2, "1 in 2")]),
    ("fda", "FDA", "Full approval", [(1, "EUA")]),
    ("manufacturer", "Manufacturer", "Pfizer", [(1, "Moderna"), (2, "AstraZeneca"), (3, "Johnson & Johnson")]),
    ("cost", "Cost/Incentive", "Free", [(1, "$20 co-pay"), (2, "$10 incentive"), (3, "$100 incentive")]),
]
if [key for key, _, _, _ in _KREPS2021_RAW_ATTR_SPECS] != list(KREPS2021_ATTR_KEYS):
    raise AssertionError(f"Kreps 2021 attribute order mismatch vs stimulus.py: {KREPS2021_ATTR_KEYS}")

_KREPS2021_TARGET_COLUMNS = [
    f"{attr_name}: {lvl_label} vs {ref_label}"
    for _, attr_name, ref_label, non_refs in _KREPS2021_RAW_ATTR_SPECS
    for _, lvl_label in non_refs
]
_KREPS2021_DESIGN_COLUMNS = ["Intercept", *_KREPS2021_TARGET_COLUMNS]
_KREPS2021_ATTR_SPECS: dict[str, dict[str, AttributeSpec]] = {
    _KREPS2021_NAME: {
        attr_name: AttributeSpec(
            ref_label=f"{attr_name}: {ref_label}",
            non_ref_levels=tuple(
                (f"{attr_name}: {lvl_label} vs {ref_label}", f"{attr_name}: {lvl_label}")
                for _, lvl_label in non_refs
            ),
        )
        for _, attr_name, ref_label, non_refs in _KREPS2021_RAW_ATTR_SPECS
    }
}


def _kreps2021_parse_profile_tuple(qid: str, question: str, context: str) -> tuple[int, ...]:
    if not qid.startswith(_KREPS2021_QID_PREFIX):
        raise ValueError(f"{context}: unexpected kreps2021 qid {qid!r}")
    profile_id = qid[len(_KREPS2021_QID_PREFIX) :]
    if profile_id not in KREPS2021_PROFILE_ID_TO_TUPLE:
        raise ValueError(f"{context}: unknown kreps2021 profile_id {profile_id!r}")
    level_tuple = KREPS2021_PROFILE_ID_TO_TUPLE[profile_id]
    # Verify every coded attribute level appears verbatim in the rendered vignette text
    for attr_key, level_idx in zip(KREPS2021_ATTR_KEYS, level_tuple, strict=True):
        expected_text = KREPS2021_ATTR_LEVEL_LISTS[attr_key][level_idx]
        if expected_text not in question:
            raise ValueError(
                f"{context}: profile {profile_id} expects {attr_key}={expected_text!r} in question text"
            )
    return level_tuple


def _kreps2021_design_row(level_tuple: tuple[int, ...]) -> list[float]:
    row = [1.0]
    for level_idx, (_, _, _, non_refs) in zip(level_tuple, _KREPS2021_RAW_ATTR_SPECS, strict=True):
        for target_idx, _ in non_refs:
            row.append(float(level_idx == target_idx))
    return row


def _kreps2021_load_choice_df() -> pd.DataFrame:
    df = load_kreps2021_df()
    choice_df = df[df["v"] == _KREPS2021_TASK_VAR].reset_index(drop=True)
    if choice_df.empty:
        raise ValueError(f"No {_KREPS2021_TASK_VAR!r} rows found in kreps2021")
    return choice_df


def _kreps2021_beta_part(r_df: pd.DataFrame) -> RespondentBetaPart:
    num_options: list[int] = []
    y_values: list[float] = []
    outcome_rows: list[OutcomeRow] = []
    for task_idx, row in enumerate(r_df.itertuples(index=False)):
        context = f"{row.CASEID} {_KREPS2021_TASK_VAR} task {task_idx}"
        if list(row.option_codes) != _KREPS2021_EXPECTED_CODES:
            raise ValueError(f"{context}: expected option_codes {_KREPS2021_EXPECTED_CODES}, got {row.option_codes}")
        if list(row.option_texts) != _KREPS2021_EXPECTED_OPTIONS:
            raise ValueError(f"{context}: expected option_texts {_KREPS2021_EXPECTED_OPTIONS}, got {row.option_texts}")
        one_hot = check_one_hot(row.one_hot, 2, context)
        level_tuple = _kreps2021_parse_profile_tuple(str(row.qid), str(row.question), context)
        first_option = len(y_values)
        # Option 0 is "I would choose to get this vaccine" (y = 1 if accepted, 0 if rejected)
        outcome_rows.append(
            OutcomeRow(
                group=_KREPS2021_NAME,
                x=_kreps2021_design_row(level_tuple),
                option_idx=[first_option],
                weights=[1.0],
            )
        )
        num_options.append(2)
        y_values.extend(one_hot)
    return RespondentBetaPart(
        num_options=num_options, y_flat=torch.tensor(y_values, dtype=torch.float64), outcome_rows=outcome_rows
    )


def _kreps2021_regression_rows(choice_df: pd.DataFrame) -> pd.DataFrame:
    return regression_rows_from_parts(choice_df, _kreps2021_beta_part, {_KREPS2021_NAME: _KREPS2021_DESIGN_COLUMNS})


def _kreps2021_regression_specs(rows: pd.DataFrame) -> dict[str, RegressionSpec]:
    return {
        _KREPS2021_NAME: RegressionSpec(
            name=_KREPS2021_NAME,
            design_columns=_KREPS2021_DESIGN_COLUMNS,
            target_columns=_KREPS2021_TARGET_COLUMNS,
            target_labels=list(_KREPS2021_TARGET_COLUMNS),
            sigma=outcome_sigma(rows.loc[rows["group"] == _KREPS2021_NAME, "y"].to_numpy()),
            cov_type="cluster",
        )
    }


KREPS2021 = Study(
    name=_KREPS2021_NAME,
    role="test",
    load_choice_df=_kreps2021_load_choice_df,
    respondent_beta_part=_kreps2021_beta_part,
    regression_rows=_kreps2021_regression_rows,
    regression_specs=_kreps2021_regression_specs,
    attribute_specs=_KREPS2021_ATTR_SPECS,
)


# ==============================================================================
# 10. Grummon et al. (2023) — Vending-machine nutrition labels RCT (held-out test)
# ==============================================================================

_GRUMMON2023_NAME = "grummon2023"
_GRUMMON2023_CONTROL_ARM = "Calorie"
_GRUMMON2023_TREAT_ARMS = ("Green", "TrafficLight", "PhysicalActivity", "Warning")
if list(GRUMMON2023_ARM_NAMES.values()) != [_GRUMMON2023_CONTROL_ARM, *_GRUMMON2023_TREAT_ARMS]:
    raise AssertionError(f"Unexpected Grummon 2023 arm order: {list(GRUMMON2023_ARM_NAMES.values())}")

_GRUMMON2023_TASKS = {
    "bev_choice": f"{_GRUMMON2023_NAME}/bev",
    "snack_choice": f"{_GRUMMON2023_NAME}/snack",
}
_GRUMMON2023_TASK_LABELS = {
    f"{_GRUMMON2023_NAME}/bev": "Beverage",
    f"{_GRUMMON2023_NAME}/snack": "Snack",
}
_GRUMMON2023_EXPECTED_OPTION_CODES = list(range(1, 17))
_GRUMMON2023_PRINTED_KCAL_RE = re.compile(r"\[(\d+) CALORIES PER SERVING \(white calorie label\)\]")
_GRUMMON2023_TARGET_COLUMNS = [f"{arm} vs {_GRUMMON2023_CONTROL_ARM}" for arm in _GRUMMON2023_TREAT_ARMS]
_GRUMMON2023_DESIGN_COLUMNS = ["Intercept", *_GRUMMON2023_TARGET_COLUMNS]
_GRUMMON2023_ATTR_SPECS: dict[str, dict[str, AttributeSpec]] = {
    group: {
        "Label": AttributeSpec(
            ref_label=f"{prefix} kcal | {_GRUMMON2023_CONTROL_ARM}",
            non_ref_levels=tuple(
                (f"{prefix} kcal | {arm} vs {_GRUMMON2023_CONTROL_ARM}", f"{prefix} kcal | {arm}")
                for arm in _GRUMMON2023_TREAT_ARMS
            ),
        )
    }
    for group, prefix in _GRUMMON2023_TASK_LABELS.items()
}


def _grummon2023_design_row(arm: str) -> list[float]:
    if arm not in (_GRUMMON2023_CONTROL_ARM, *_GRUMMON2023_TREAT_ARMS):
        raise ValueError(f"Unexpected Grummon 2023 arm {arm!r}")
    return [1.0, *(float(arm == treat_arm) for treat_arm in _GRUMMON2023_TREAT_ARMS)]


def _grummon2023_printed_kcal(option_descriptions: Sequence[str], context: str) -> list[float]:
    """Parse the printed calorie value from each of the 16 vending products' white calorie labels."""
    if len(option_descriptions) != 16:
        raise ValueError(f"{context}: expected 16 option descriptions, got {len(option_descriptions)}")
    kcal_values: list[float] = []
    for description in option_descriptions:
        matches = _GRUMMON2023_PRINTED_KCAL_RE.findall(str(description))
        if len(matches) != 1:
            raise ValueError(f"{context}: expected one calorie label, found {len(matches)} in {description!r}")
        kcal_values.append(float(matches[0]))
    return kcal_values


def _grummon2023_load_choice_df() -> pd.DataFrame:
    df = load_grummon2023_df()
    task_rows = df[df["v"].isin(list(_GRUMMON2023_TASKS))].copy()
    if task_rows.empty:
        raise ValueError(f"No {list(_GRUMMON2023_TASKS)} rows found in grummon2023")

    # Keep respondents who answered both vending tasks (7,943 of 7,945; 2 have no beverage choice)
    tasks_per_case = task_rows.groupby("CASEID")["v"].nunique()
    complete_caseids = tasks_per_case[tasks_per_case == len(_GRUMMON2023_TASKS)].index
    task_rows = task_rows[task_rows["CASEID"].isin(complete_caseids)].copy()

    option_kcal: list[list[float]] = []
    for row in task_rows.itertuples(index=False):
        context = f"{row.CASEID} {row.v}"
        if list(row.option_codes) != _GRUMMON2023_EXPECTED_OPTION_CODES:
            raise ValueError(
                f"{context}: option_codes {list(row.option_codes)} != {_GRUMMON2023_EXPECTED_OPTION_CODES}"
            )
        option_kcal.append(_grummon2023_printed_kcal(list(row.option_descriptions), context))
    task_rows["option_kcal"] = option_kcal

    # Deterministic respondent order (numeric CASEID) and task order (bev_choice then snack_choice)
    task_order_list = list(_GRUMMON2023_TASKS)
    task_rows["case_number"] = [int(str(case_id).rsplit("_", 1)[-1]) for case_id in task_rows["CASEID"]]
    task_rows["task_order"] = [task_order_list.index(str(task_v)) for task_v in task_rows["v"]]
    task_rows = task_rows.sort_values(["case_number", "task_order"]).drop(columns=["case_number", "task_order"])
    return task_rows.reset_index(drop=True)


def _grummon2023_beta_part(r_df: pd.DataFrame) -> RespondentBetaPart:
    expected_task_order = [task for task in _GRUMMON2023_TASKS if task in set(r_df["v"])]
    if list(r_df["v"]) != expected_task_order or not expected_task_order:
        raise ValueError(
            f"{r_df['CASEID'].iloc[0]}: expected tasks in order {list(_GRUMMON2023_TASKS)}, got {list(r_df['v'])}"
        )
    if r_df["arm"].nunique() != 1:
        raise ValueError(f"{r_df['CASEID'].iloc[0]}: arm differs between tasks")
    x_row = _grummon2023_design_row(str(r_df["arm"].iloc[0]))
    num_options: list[int] = []
    y_values: list[float] = []
    outcome_rows: list[OutcomeRow] = []
    for row in r_df.itertuples(index=False):
        one_hot = check_one_hot([float(v) for v in row.one_hot], 16, f"{row.CASEID} {row.v}")
        first_option = len(y_values)
        # Expected calories of the chosen product = sum_k p_k * printed_kcal_k
        outcome_rows.append(
            OutcomeRow(
                group=_GRUMMON2023_TASKS[str(row.v)],
                x=x_row,
                option_idx=list(range(first_option, first_option + 16)),
                weights=list(row.option_kcal),
            )
        )
        num_options.append(16)
        y_values.extend(one_hot)
    return RespondentBetaPart(
        num_options=num_options, y_flat=torch.tensor(y_values, dtype=torch.float64), outcome_rows=outcome_rows
    )


def _grummon2023_regression_rows(choice_df: pd.DataFrame) -> pd.DataFrame:
    design_columns_by_group = {group: _GRUMMON2023_DESIGN_COLUMNS for group in _GRUMMON2023_TASKS.values()}
    return regression_rows_from_parts(choice_df, _grummon2023_beta_part, design_columns_by_group)


def _grummon2023_regression_specs(rows: pd.DataFrame) -> dict[str, RegressionSpec]:
    present = set(rows["group"])
    specs: dict[str, RegressionSpec] = {}
    for group in _GRUMMON2023_TASKS.values():
        if group not in present:
            continue
        specs[group] = RegressionSpec(
            name=group,
            design_columns=_GRUMMON2023_DESIGN_COLUMNS,
            target_columns=_GRUMMON2023_TARGET_COLUMNS,
            target_labels=[f"{_GRUMMON2023_TASK_LABELS[group]} kcal | {col}" for col in _GRUMMON2023_TARGET_COLUMNS],
            sigma=outcome_sigma(rows.loc[rows["group"] == group, "y"].to_numpy()),
            cov_type="HC1",
        )
    return specs


GRUMMON2023 = Study(
    name=_GRUMMON2023_NAME,
    role="test",
    load_choice_df=_grummon2023_load_choice_df,
    respondent_beta_part=_grummon2023_beta_part,
    regression_rows=_grummon2023_regression_rows,
    regression_specs=_grummon2023_regression_specs,
    attribute_specs=_GRUMMON2023_ATTR_SPECS,
)


# ==============================================================================
# 11. Grummon et al. (2023) — Vending-machine nutrition labels RCT, label-choice DV (held-out test)
# ==============================================================================

_GRUMMON2023_LABELS_NAME = "grummon2023_labels"
_GRUMMON2023_LABELS_NUM_PRODUCTS = 16
_GRUMMON2023_LABELS_TASKS = {
    "bev_choice": f"{_GRUMMON2023_LABELS_NAME}/bev",
    "snack_choice": f"{_GRUMMON2023_LABELS_NAME}/snack",
}
_GRUMMON2023_LABELS_TASK_LABELS = {
    f"{_GRUMMON2023_LABELS_NAME}/bev": "Beverage",
    f"{_GRUMMON2023_LABELS_NAME}/snack": "Snack",
}
_GRUMMON2023_CALORIE_LABEL_RE = re.compile(r"^\d+ CALORIES PER SERVING \(white calorie label\)$")
_GRUMMON2023_GREEN_OFTEN = "CHOOSE OFTEN (green label, smiling face)"
_GRUMMON2023_TRAFFIC_LIGHT_LABELS = (
    "CHOOSE RARELY (red label, frowning face)",
    "CHOOSE SOMETIMES (yellow label, neutral face)",
    "CHOOSE OFTEN (green label, smiling face)",
)
_GRUMMON2023_MINUTES_LABEL_RE = re.compile(r"^(\d+) MINUTES \(orange label, walking person icon\)$")
_GRUMMON2023_OCTAGON_LABEL_RE = re.compile(r"^HIGH IN [A-Z ]+ \(black octagon\)$")

_GRUMMON2023_LABELS_PRODUCT_COLUMNS = [f"product {k}" for k in range(2, _GRUMMON2023_LABELS_NUM_PRODUCTS + 1)]
_GRUMMON2023_LABELS_ARM_COLUMNS = [f"arm: {arm}" for arm in _GRUMMON2023_TREAT_ARMS]
_GRUMMON2023_LABELS_TARGET_COLUMNS = [
    "Green: CHOOSE OFTEN",
    "TrafficLight: CHOOSE OFTEN",
    "TrafficLight: CHOOSE SOMETIMES",
    "PhysicalActivity: minutes / 100",
    "Warning: octagons",
]
_GRUMMON2023_LABELS_DESIGN_COLUMNS = [
    "Intercept",
    *_GRUMMON2023_LABELS_PRODUCT_COLUMNS,
    *_GRUMMON2023_LABELS_ARM_COLUMNS,
    *_GRUMMON2023_LABELS_TARGET_COLUMNS,
]
_GRUMMON2023_LABELS_ATTR_SPECS: dict[str, dict[str, AttributeSpec]] = {
    group: {
        "Green": AttributeSpec(
            ref_label=f"{prefix} choice | Green: None",
            non_ref_levels=((f"{prefix} choice | Green: CHOOSE OFTEN", f"{prefix} choice | Green: CHOOSE OFTEN"),),
        ),
        "TrafficLight": AttributeSpec(
            ref_label=f"{prefix} choice | TrafficLight: CHOOSE RARELY",
            non_ref_levels=(
                (f"{prefix} choice | TrafficLight: CHOOSE OFTEN", f"{prefix} choice | TrafficLight: CHOOSE OFTEN"),
                (
                    f"{prefix} choice | TrafficLight: CHOOSE SOMETIMES",
                    f"{prefix} choice | TrafficLight: CHOOSE SOMETIMES",
                ),
            ),
        ),
        "PhysicalActivity": AttributeSpec(
            ref_label=f"{prefix} choice | PhysicalActivity: 0 min",
            non_ref_levels=(
                (f"{prefix} choice | PhysicalActivity: minutes / 100", f"{prefix} choice | PhysicalActivity: +100 min"),
            ),
        ),
        "Warning": AttributeSpec(
            ref_label=f"{prefix} choice | Warning: 0 octagons",
            non_ref_levels=((f"{prefix} choice | Warning: octagons", f"{prefix} choice | Warning: +1 octagon"),),
        ),
    }
    for group, prefix in _GRUMMON2023_LABELS_TASK_LABELS.items()
}


def _grummon2023_printed_non_calorie_labels(description: str, context: str) -> list[str]:
    """Extract all bracketed front-of-package labels other than the mandatory white calorie label."""
    labels = re.findall(r"\[([^\]]+)\]", str(description))
    calorie_labels = [label for label in labels if _GRUMMON2023_CALORIE_LABEL_RE.match(label)]
    if len(calorie_labels) != 1:
        raise ValueError(f"{context}: expected one calorie label, found {len(calorie_labels)} in {description!r}")
    return [label for label in labels if not _GRUMMON2023_CALORIE_LABEL_RE.match(label)]


def _grummon2023_label_values(arm: str, description: str, context: str) -> list[float]:
    """Map one product's printed labels in `arm` to the 5 target label regressors."""
    labels = _grummon2023_printed_non_calorie_labels(description, context)
    green_often = 0.0
    traffic_often = 0.0
    traffic_sometimes = 0.0
    minutes_per_100 = 0.0
    octagons = 0.0
    if arm == _GRUMMON2023_CONTROL_ARM:
        if labels:
            raise ValueError(f"{context}: control arm shows only the calorie label, got {labels}")
    elif arm == "Green":
        if labels not in ([], [_GRUMMON2023_GREEN_OFTEN]):
            raise ValueError(f"{context}: Green arm label must be none or {_GRUMMON2023_GREEN_OFTEN!r}, got {labels}")
        green_often = float(labels == [_GRUMMON2023_GREEN_OFTEN])
    elif arm == "TrafficLight":
        if len(labels) != 1 or labels[0] not in _GRUMMON2023_TRAFFIC_LIGHT_LABELS:
            raise ValueError(
                f"{context}: TrafficLight arm needs one of {_GRUMMON2023_TRAFFIC_LIGHT_LABELS}, got {labels}"
            )
        traffic_sometimes = float(labels[0] == _GRUMMON2023_TRAFFIC_LIGHT_LABELS[1])
        traffic_often = float(labels[0] == _GRUMMON2023_TRAFFIC_LIGHT_LABELS[2])
    elif arm == "PhysicalActivity":
        match = _GRUMMON2023_MINUTES_LABEL_RE.match(labels[0]) if len(labels) == 1 else None
        if match is None:
            raise ValueError(f"{context}: PhysicalActivity arm needs one walking-minutes label, got {labels}")
        minutes_per_100 = float(match.group(1)) / 100.0
    elif arm == "Warning":
        for label in labels:
            if not _GRUMMON2023_OCTAGON_LABEL_RE.match(label):
                raise ValueError(f"{context}: Warning arm shows only octagons, got {label!r}")
        octagons = float(len(labels))
    else:
        raise ValueError(f"{context}: unexpected Grummon 2023 arm {arm!r}")
    return [green_often, traffic_often, traffic_sometimes, minutes_per_100, octagons]


def _grummon2023_labels_design_row(product_index: int, arm: str, description: str, context: str) -> list[float]:
    row = [1.0]
    for k in range(2, _GRUMMON2023_LABELS_NUM_PRODUCTS + 1):
        row.append(float(product_index + 1 == k))
    for treat_arm in _GRUMMON2023_TREAT_ARMS:
        row.append(float(arm == treat_arm))
    row.extend(_grummon2023_label_values(arm, description, context))
    return row


def _grummon2023_labels_beta_part(r_df: pd.DataFrame) -> RespondentBetaPart:
    expected_task_order = [task for task in _GRUMMON2023_LABELS_TASKS if task in set(r_df["v"])]
    if list(r_df["v"]) != expected_task_order or not expected_task_order:
        raise ValueError(
            f"{r_df['CASEID'].iloc[0]}: expected tasks in order {list(_GRUMMON2023_LABELS_TASKS)}, got {list(r_df['v'])}"
        )
    if r_df["arm"].nunique() != 1:
        raise ValueError(f"{r_df['CASEID'].iloc[0]}: arm differs between tasks")
    arm = str(r_df["arm"].iloc[0])
    num_options: list[int] = []
    y_values: list[float] = []
    outcome_rows: list[OutcomeRow] = []
    for row in r_df.itertuples(index=False):
        context = f"{row.CASEID} {row.v}"
        one_hot = check_one_hot([float(v) for v in row.one_hot], _GRUMMON2023_LABELS_NUM_PRODUCTS, context)
        if len(row.option_descriptions) != _GRUMMON2023_LABELS_NUM_PRODUCTS:
            raise ValueError(
                f"{context}: expected {_GRUMMON2023_LABELS_NUM_PRODUCTS} products, got {len(row.option_descriptions)}"
            )
        first_option = len(y_values)
        # Each of the 16 displayed products is one 0/1 choice observation (model: its choice probability)
        for product_index, description in enumerate(row.option_descriptions):
            outcome_rows.append(
                OutcomeRow(
                    group=_GRUMMON2023_LABELS_TASKS[str(row.v)],
                    x=_grummon2023_labels_design_row(
                        product_index, arm, str(description), f"{context} product {product_index + 1}"
                    ),
                    option_idx=[first_option + product_index],
                    weights=[1.0],
                )
            )
        num_options.append(_GRUMMON2023_LABELS_NUM_PRODUCTS)
        y_values.extend(one_hot)
    return RespondentBetaPart(
        num_options=num_options, y_flat=torch.tensor(y_values, dtype=torch.float64), outcome_rows=outcome_rows
    )


def _grummon2023_labels_regression_rows(choice_df: pd.DataFrame) -> pd.DataFrame:
    design_columns_by_group = {
        group: _GRUMMON2023_LABELS_DESIGN_COLUMNS for group in _GRUMMON2023_LABELS_TASKS.values()
    }
    return regression_rows_from_parts(choice_df, _grummon2023_labels_beta_part, design_columns_by_group)


def _grummon2023_labels_regression_specs(rows: pd.DataFrame) -> dict[str, RegressionSpec]:
    present = set(rows["group"])
    specs: dict[str, RegressionSpec] = {}
    for group in _GRUMMON2023_LABELS_TASKS.values():
        if group not in present:
            continue
        specs[group] = RegressionSpec(
            name=group,
            design_columns=_GRUMMON2023_LABELS_DESIGN_COLUMNS,
            target_columns=_GRUMMON2023_LABELS_TARGET_COLUMNS,
            target_labels=[
                f"{_GRUMMON2023_LABELS_TASK_LABELS[group]} choice | {col}"
                for col in _GRUMMON2023_LABELS_TARGET_COLUMNS
            ],
            sigma=outcome_sigma(rows.loc[rows["group"] == group, "y"].to_numpy()),
            cov_type="cluster",
        )
    return specs


GRUMMON2023_LABELS = Study(
    name=_GRUMMON2023_LABELS_NAME,
    role="test",
    load_choice_df=_grummon2023_load_choice_df,
    respondent_beta_part=_grummon2023_labels_beta_part,
    regression_rows=_grummon2023_labels_regression_rows,
    regression_specs=_grummon2023_labels_regression_specs,
    attribute_specs=_GRUMMON2023_LABELS_ATTR_SPECS,
)


# ==============================================================================
# Study Registry
# ==============================================================================

STUDIES: dict[str, Study] = {
    s.name: s
    for s in (
        WU2025,
        BERKE2023,
        KRINER2026,
        GRUMMON2025,
        COVID,
        KANTOROWICZ2026,
        MAGISTRO2025,
        FORSYTHE2023,
        KREPS2021,
        GRUMMON2023,
        GRUMMON2023_LABELS,
    )
}
TRAIN_STUDY_NAMES: tuple[str, ...] = ("wu2025", "berke2023")
VAL_STUDY_NAMES: tuple[str, ...] = ("kriner2026", "forsythe2023")
TEST_STUDY_NAMES: tuple[str, ...] = ("grummon2025", "kantorowicz2026", "magistro2025", "covid")
EXTRA_TEST_STUDY_NAMES: tuple[str, ...] = (
    "kreps2021", 
    # "grummon2023", 
    "grummon2023_labels",
    )
ALL_TEST_STUDY_NAMES: tuple[str, ...] = (*TEST_STUDY_NAMES, *EXTRA_TEST_STUDY_NAMES)
ALL_EVAL_STUDY_NAMES: tuple[str, ...] = (*VAL_STUDY_NAMES, *ALL_TEST_STUDY_NAMES)


def get_study(name: str) -> Study:
    if name not in STUDIES:
        raise KeyError(f"Unknown Experiment 1 study {name!r}; expected one of {sorted(STUDIES)}")
    return STUDIES[name]
