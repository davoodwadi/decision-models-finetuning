"""Exact OLS design matrices, Option A normalized part-worths, and Experiment 2 evaluation metrics.

Profile attributes are decoded directly from `PROFILE_ID_TO_TUPLE` in `exp2/data/kreps2021/stimulus.py`
and `exp2/data/covid/stimulus.py` rather than parsing free text.
"""

from __future__ import annotations

from collections.abc import Collection
from dataclasses import dataclass
from pathlib import Path
import sys

import numpy as np
import pandas as pd

# Ensure `import data.*` resolves to the frozen local snapshot under `exp2/data/`
EXP2_DIR = Path(__file__).resolve().parents[1]
if str(EXP2_DIR) not in sys.path:
    sys.path.insert(0, str(EXP2_DIR))

from data.covid.stimulus import PROFILE_ID_TO_TUPLE as VACCINES_2020_PROFILE_TO_TUPLE
from data.kreps2021.stimulus import PROFILE_ID_TO_TUPLE as VACCINES_2021_PROFILE_TO_TUPLE


@dataclass(frozen=True)
class AttributeSpec:
    """One discrete conjoint attribute with its omitted reference level and non-reference level labels."""

    attribute_name: str
    reference_label: str
    non_reference_labels: tuple[str, ...]

    @property
    def num_levels(self) -> int:
        return 1 + len(self.non_reference_labels)

    @property
    def all_labels(self) -> tuple[str, ...]:
        return (self.reference_label, *self.non_reference_labels)


# Vaccines 2021 (binary conjoint): 5 attributes -> 11 OLS slopes -> 16 normalized part-worth levels.
# Tuple order in VACCINES_2021_PROFILE_TO_TUPLE: (efficacy, side_effects, fda, manufacturer, cost), 0-based.
VACCINES_2021_ATTRIBUTES: tuple[AttributeSpec, ...] = (
    AttributeSpec("Efficacy", "Efficacy: 50%", ("Efficacy: 70%", "Efficacy: 90%")),
    AttributeSpec(
        "Mild side effects",
        "Mild side effects: 1 in 10",
        ("Mild side effects: 1 in 4", "Mild side effects: 1 in 2"),
    ),
    AttributeSpec("FDA", "FDA: Full approval", ("FDA: EUA",)),
    AttributeSpec(
        "Manufacturer",
        "Manufacturer: Pfizer",
        ("Manufacturer: Moderna", "Manufacturer: AstraZeneca", "Manufacturer: Johnson & Johnson"),
    ),
    AttributeSpec(
        "Cost / incentive",
        "Cost: Free",
        ("Cost: $20 co-pay", "Cost: $10 incentive", "Cost: $100 incentive"),
    ),
)

# Vaccines 2020 (paired conjoint): 7 attributes -> 11 OLS slopes -> 18 normalized part-worth levels.
# Tuple order in VACCINES_2020_PROFILE_TO_TUPLE: (efficacy, duration, severe_se, mild_se, fda, origin, endorsed), 1-based.
VACCINES_2020_ATTRIBUTES: tuple[AttributeSpec, ...] = (
    AttributeSpec("Efficacy", "Efficacy: 50%", ("Efficacy: 70%", "Efficacy: 90%")),
    AttributeSpec("Duration", "Duration: 1y", ("Duration: 5y",)),
    AttributeSpec("Severe side effects", "Severe side effects: 1/10k", ("Severe side effects: 1/1M",)),
    AttributeSpec("Mild side effects", "Mild side effects: 1/10", ("Mild side effects: 1/30",)),
    AttributeSpec("FDA", "FDA: Full approval", ("FDA: EUA",)),
    AttributeSpec("Origin", "Origin: US", ("Origin: UK", "Origin: China")),
    AttributeSpec("Endorsed", "Endorsed: Trump", ("Endorsed: Biden", "Endorsed: CDC", "Endorsed: WHO")),
)


@dataclass(frozen=True)
class DesignBundle:
    """Precomputed OLS design matrix and aligned human outcome vector for one conjoint dataset."""

    dataset_name: str
    attributes: tuple[AttributeSpec, ...]
    design_matrix: np.ndarray        # shape (num_ols_rows, 1 + num_slopes); column 0 is intercept
    slope_names: tuple[str, ...]
    level_names: tuple[str, ...]
    row_respondent_ids: np.ndarray   # shape (num_ols_rows,); respondent ID for every OLS row
    row_question_ids: np.ndarray     # shape (num_ols_rows,); question ID (qid) for every OLS row
    human_outcomes: np.ndarray       # shape (num_ols_rows,); binary human choice outcome per OLS row
    rows_per_task: int               # 1 for Vaccines 2021 (binary), 2 for Vaccines 2020 (paired choice)

    def to_dataframe(self) -> pd.DataFrame:
        """Return the design matrix as a readable pandas DataFrame for direct row-by-row inspection."""
        df = pd.DataFrame(self.design_matrix, columns=["intercept", *self.slope_names])
        df.insert(0, "human_outcome", self.human_outcomes)
        df.insert(0, "qid", self.row_question_ids)
        df.insert(0, "CASEID", self.row_respondent_ids)
        return df


def _encode_profile_as_dummy_row(
    profile_codes: tuple[int, ...],
    attributes: tuple[AttributeSpec, ...],
    *,
    codes_are_one_based: bool,
) -> list[float]:
    """Convert one attribute-code tuple into `[1.0 (intercept), dummy_1, ..., dummy_d]`."""
    if len(profile_codes) != len(attributes):
        raise ValueError(f"Profile tuple length {len(profile_codes)} != {len(attributes)} attributes")

    # Column 0 is always the OLS intercept
    dummy_row = [1.0]
    code_offset = 1 if codes_are_one_based else 0
    for raw_code, attr in zip(profile_codes, attributes, strict=True):
        zero_based_level = raw_code - code_offset
        if zero_based_level < 0 or zero_based_level >= attr.num_levels:
            raise ValueError(
                f"Attribute {attr.attribute_name!r}: out-of-range code {raw_code} "
                f"(expected {code_offset}..{code_offset + attr.num_levels - 1})"
            )
        # Level 0 is the omitted reference category; create indicators for levels 1..(L_a - 1)
        for non_ref_level in range(1, attr.num_levels):
            dummy_row.append(1.0 if zero_based_level == non_ref_level else 0.0)
    return dummy_row


def build_vaccines_2021_design(vaccines_2021_df: pd.DataFrame) -> DesignBundle:
    """Build the OLS design bundle for Vaccines 2021 (1 OLS row per task; outcome = chose vaccine)."""
    design_rows: list[list[float]] = []
    human_outcomes: list[float] = []
    row_respondent_ids: list[str] = []
    row_question_ids: list[str] = []

    for question_id, respondent_id, one_hot_vec in zip(
        vaccines_2021_df["qid"], vaccines_2021_df["CASEID"], vaccines_2021_df["one_hot"], strict=True
    ):
        qid_parts = str(question_id).split(":")
        if len(qid_parts) != 3 or qid_parts[0] != "kreps2021" or qid_parts[1] != "vax_bin":
            raise ValueError(f"Unexpected Vaccines 2021 qid format: {question_id!r}")
        profile_id = qid_parts[2]
        if profile_id not in VACCINES_2021_PROFILE_TO_TUPLE:
            raise KeyError(f"Unknown Vaccines 2021 profile id {profile_id!r} in qid {question_id!r}")

        one_hot = np.asarray(one_hot_vec, dtype=np.float64)
        if one_hot.shape != (2,):
            raise ValueError(f"{question_id}: expected length-2 one_hot, got shape {one_hot.shape}")

        design_rows.append(
            _encode_profile_as_dummy_row(
                VACCINES_2021_PROFILE_TO_TUPLE[profile_id],
                VACCINES_2021_ATTRIBUTES,
                codes_are_one_based=False,
            )
        )
        # Option 0 is "I would choose to get this vaccine"
        human_outcomes.append(float(one_hot[0]))
        row_respondent_ids.append(str(respondent_id))
        row_question_ids.append(str(question_id))

    design_matrix = np.asarray(design_rows, dtype=np.float64)
    slope_names = tuple(label for attr in VACCINES_2021_ATTRIBUTES for label in attr.non_reference_labels)
    level_names = tuple(label for attr in VACCINES_2021_ATTRIBUTES for label in attr.all_labels)
    if design_matrix.shape != (len(vaccines_2021_df), 1 + len(slope_names)):
        raise AssertionError(f"Unexpected Vaccines 2021 design_matrix shape {design_matrix.shape}")

    return DesignBundle(
        dataset_name="vaccines_2021",
        attributes=VACCINES_2021_ATTRIBUTES,
        design_matrix=design_matrix,
        slope_names=slope_names,
        level_names=level_names,
        row_respondent_ids=np.asarray(row_respondent_ids, dtype=object),
        row_question_ids=np.asarray(row_question_ids, dtype=object),
        human_outcomes=np.asarray(human_outcomes, dtype=np.float64),
        rows_per_task=1,
    )


def build_vaccines_2020_design(vaccines_2020_df: pd.DataFrame) -> DesignBundle:
    """Build the OLS design bundle for Vaccines 2020 (2 profile rows per task; opt-out sets both outcomes to 0)."""
    design_rows: list[list[float]] = []
    human_outcomes: list[float] = []
    row_respondent_ids: list[str] = []
    row_question_ids: list[str] = []

    for question_id, respondent_id, one_hot_vec in zip(
        vaccines_2020_df["qid"], vaccines_2020_df["CASEID"], vaccines_2020_df["one_hot"], strict=True
    ):
        qid_parts = str(question_id).split(":")
        if len(qid_parts) != 3 or qid_parts[0] != "covid" or qid_parts[1] != "vax_choice":
            raise ValueError(f"Unexpected Vaccines 2020 qid format: {question_id!r}")
        profile_pair = qid_parts[2].split("_")
        if len(profile_pair) != 2:
            raise ValueError(f"Expected two profile IDs in {question_id!r}, got {profile_pair!r}")

        one_hot = np.asarray(one_hot_vec, dtype=np.float64)
        if one_hot.shape != (3,):
            raise ValueError(f"{question_id}: expected length-3 one_hot, got shape {one_hot.shape}")

        # Expand each paired task into 2 profile rows: Vaccine A (option 0) and Vaccine B (option 1).
        # If the respondent picked "Neither" (option 2), both profile rows get outcome 0.0.
        for option_index, profile_id in enumerate(profile_pair):
            if profile_id not in VACCINES_2020_PROFILE_TO_TUPLE:
                raise KeyError(f"Unknown Vaccines 2020 profile id {profile_id!r} in qid {question_id!r}")
            design_rows.append(
                _encode_profile_as_dummy_row(
                    VACCINES_2020_PROFILE_TO_TUPLE[profile_id],
                    VACCINES_2020_ATTRIBUTES,
                    codes_are_one_based=True,
                )
            )
            human_outcomes.append(float(one_hot[option_index]))
            row_respondent_ids.append(str(respondent_id))
            row_question_ids.append(f"{question_id}:opt{option_index}")

    design_matrix = np.asarray(design_rows, dtype=np.float64)
    slope_names = tuple(label for attr in VACCINES_2020_ATTRIBUTES for label in attr.non_reference_labels)
    level_names = tuple(label for attr in VACCINES_2020_ATTRIBUTES for label in attr.all_labels)
    if design_matrix.shape != (2 * len(vaccines_2020_df), 1 + len(slope_names)):
        raise AssertionError(f"Unexpected Vaccines 2020 design_matrix shape {design_matrix.shape}")

    return DesignBundle(
        dataset_name="vaccines_2020",
        attributes=VACCINES_2020_ATTRIBUTES,
        design_matrix=design_matrix,
        slope_names=slope_names,
        level_names=level_names,
        row_respondent_ids=np.asarray(row_respondent_ids, dtype=object),
        row_question_ids=np.asarray(row_question_ids, dtype=object),
        human_outcomes=np.asarray(human_outcomes, dtype=np.float64),
        rows_per_task=2,
    )


def task_probs_to_ols_outcomes(task_probabilities: np.ndarray, design: DesignBundle) -> np.ndarray:
    """Convert per-task predicted probabilities `(num_tasks, num_options)` into an OLS outcome vector."""
    probs = np.asarray(task_probabilities, dtype=np.float64)
    expected_num_options = 2 if design.rows_per_task == 1 else 3
    expected_num_tasks = design.design_matrix.shape[0] // design.rows_per_task
    if probs.shape != (expected_num_tasks, expected_num_options):
        raise ValueError(
            f"{design.dataset_name}: expected task_probabilities shape "
            f"{(expected_num_tasks, expected_num_options)}, got {probs.shape}"
        )
    if not np.all(np.isfinite(probs)):
        raise ValueError(f"{design.dataset_name}: non-finite values in task_probabilities")

    if design.rows_per_task == 1:
        # Binary conjoint: expected outcome is P(choose vaccine) = column 0
        return probs[:, 0].copy()
    # Paired conjoint with opt-out: interleave [P(Vaccine A), P(Vaccine B)] for each task
    return probs[:, :2].reshape(-1).copy()


def fit_ols_slopes(design_matrix: np.ndarray, outcomes: np.ndarray) -> np.ndarray:
    """Fit full-rank OLS via `np.linalg.lstsq` and return the non-intercept slope vector."""
    if design_matrix.ndim != 2 or outcomes.ndim != 1 or design_matrix.shape[0] != outcomes.shape[0]:
        raise ValueError(f"Incompatible shapes design_matrix={design_matrix.shape}, outcomes={outcomes.shape}")
    coefficients, _, matrix_rank, _ = np.linalg.lstsq(design_matrix, outcomes, rcond=None)
    if matrix_rank < design_matrix.shape[1]:
        raise np.linalg.LinAlgError(
            f"Rank-deficient design matrix: rank={matrix_rank} < num_columns={design_matrix.shape[1]}"
        )
    # Drop column 0 (the intercept) and return only attribute-level slopes
    return coefficients[1:]


def normalize_partworths(raw_slopes: np.ndarray, attributes: tuple[AttributeSpec, ...]) -> np.ndarray:
    """Option A normalization: restore reference level at 0, zero-center per attribute, scale to unit mean range."""
    slopes = np.asarray(raw_slopes, dtype=np.float64)
    expected_num_slopes = sum(attr.num_levels - 1 for attr in attributes)
    if slopes.shape != (expected_num_slopes,):
        raise ValueError(f"Expected {expected_num_slopes} raw slopes, got shape {slopes.shape}")

    centered_attribute_blocks: list[np.ndarray] = []
    attribute_ranges: list[float] = []
    slope_cursor = 0
    for attr in attributes:
        num_non_ref = attr.num_levels - 1
        # Prepend 0.0 for the omitted reference level, then subtract the attribute mean
        level_utilities = np.concatenate(([0.0], slopes[slope_cursor : slope_cursor + num_non_ref]))
        slope_cursor += num_non_ref
        centered_utilities = level_utilities - level_utilities.mean()
        centered_attribute_blocks.append(centered_utilities)
        attribute_ranges.append(float(centered_utilities.max() - centered_utilities.min()))

    # Divide all centered levels by the mean within-attribute range so average range equals 1
    mean_attribute_range = float(np.mean(attribute_ranges))
    if not np.isfinite(mean_attribute_range) or mean_attribute_range <= 0.0:
        raise ValueError(f"Degenerate part-worths with non-positive mean range: {mean_attribute_range}")

    return np.concatenate([block / mean_attribute_range for block in centered_attribute_blocks])


def normalized_mse(predicted_partworths: np.ndarray, reference_partworths: np.ndarray) -> float:
    """Mean squared error across all `P` Option A normalized part-worth levels."""
    pred = np.asarray(predicted_partworths, dtype=np.float64)
    ref = np.asarray(reference_partworths, dtype=np.float64)
    if pred.shape != ref.shape or pred.ndim != 1:
        raise ValueError(f"Shape mismatch in normalized_mse: {pred.shape} vs {ref.shape}")
    return float(np.mean((pred - ref) ** 2))


def mean_attribute_range(raw_slopes: np.ndarray, attributes: tuple[AttributeSpec, ...]) -> float:
    """Compute the average within-attribute utility range (the Option A scaling denominator)."""
    slopes = np.asarray(raw_slopes, dtype=np.float64)
    expected_num_slopes = sum(attr.num_levels - 1 for attr in attributes)
    if slopes.shape != (expected_num_slopes,):
        raise ValueError(f"Expected {expected_num_slopes} raw slopes, got shape {slopes.shape}")

    attribute_ranges: list[float] = []
    slope_cursor = 0
    for attr in attributes:
        num_non_ref = attr.num_levels - 1
        level_utilities = np.concatenate(([0.0], slopes[slope_cursor : slope_cursor + num_non_ref]))
        slope_cursor += num_non_ref
        attribute_ranges.append(float(level_utilities.max() - level_utilities.min()))
    return float(np.mean(attribute_ranges))


def raw_slope_table(
    design: DesignBundle,
    human_outcomes: np.ndarray,
    model_outcomes: np.ndarray | None = None,
) -> pd.DataFrame:
    """Return unnormalized raw OLS slopes (probability-point effects, reference level = 0.0) per attribute level."""
    def _expand_with_reference_zeros(raw_slopes: np.ndarray) -> np.ndarray:
        blocks = []
        cursor = 0
        for attr in design.attributes:
            num_non_ref = attr.num_levels - 1
            blocks.append(np.concatenate(([0.0], raw_slopes[cursor : cursor + num_non_ref])))
            cursor += num_non_ref
        return np.concatenate(blocks)

    human_raw = _expand_with_reference_zeros(fit_ols_slopes(design.design_matrix, human_outcomes))
    attribute_labels = [attr.attribute_name for attr in design.attributes for _ in attr.all_labels]

    columns: dict[str, object] = {
        "attribute": attribute_labels,
        "level": list(design.level_names),
        "human_raw_slope": human_raw,
    }
    if model_outcomes is not None:
        model_raw = _expand_with_reference_zeros(fit_ols_slopes(design.design_matrix, model_outcomes))
        columns["model_raw_slope"] = model_raw
        columns["model_minus_human"] = model_raw - human_raw
    return pd.DataFrame(columns)


def partworth_table(
    design: DesignBundle,
    human_outcomes: np.ndarray,
    model_outcomes: np.ndarray | None = None,
) -> pd.DataFrame:
    """Return a readable per-level DataFrame comparing human (and optionally model) normalized part-worths."""
    human_slopes = fit_ols_slopes(design.design_matrix, human_outcomes)
    human_partworths = normalize_partworths(human_slopes, design.attributes)

    attribute_labels = [attr.attribute_name for attr in design.attributes for _ in attr.all_labels]

    columns: dict[str, object] = {
        "attribute": attribute_labels,
        "level": list(design.level_names),
        "human_partworth": human_partworths,
    }
    if model_outcomes is not None:
        model_slopes = fit_ols_slopes(design.design_matrix, model_outcomes)
        model_partworths = normalize_partworths(model_slopes, design.attributes)
        columns["model_partworth"] = model_partworths
        columns["model_minus_human"] = model_partworths - human_partworths
    return pd.DataFrame(columns)


def attach_predictions_df(
    choice_df: pd.DataFrame,
    task_probabilities: np.ndarray,
) -> pd.DataFrame:
    """Attach predicted option probabilities and per-task cross-entropy (nats) to `choice_df` for inspection.

    Args:
        choice_df: Task-level DataFrame containing `CASEID`, `qid`, `answer_code`, `option_texts`, and `one_hot`.
        task_probabilities: Array of shape `(len(choice_df), num_options)` with predicted choice probabilities.

    Returns:
        A readable DataFrame aligning ground-truth choices with `prob_opt_*`, `true_choice_idx`,
        `pred_choice_idx`, and `task_ce_nats` (`-ln p_chosen`).
    """
    required_columns = ("CASEID", "qid", "answer_code", "option_texts", "one_hot")
    missing_columns = [col for col in required_columns if col not in choice_df.columns]
    if missing_columns:
        raise KeyError(f"choice_df is missing required columns: {missing_columns}")

    probabilities = np.asarray(task_probabilities, dtype=np.float64)
    if probabilities.ndim != 2 or probabilities.shape[0] != len(choice_df):
        raise ValueError(
            f"Expected task_probabilities shape ({len(choice_df)}, num_options), got {probabilities.shape}"
        )
    if not np.all(np.isfinite(probabilities)):
        raise ValueError("task_probabilities contains non-finite values")

    one_hot_matrix = np.stack(choice_df["one_hot"].to_numpy())
    if one_hot_matrix.shape != probabilities.shape:
        raise ValueError(
            f"one_hot shape {one_hot_matrix.shape} does not match task_probabilities shape {probabilities.shape}"
        )

    # Exact per-task cross-entropy in nats (-ln p of the option chosen by the human respondent)
    chosen_option_probs = (one_hot_matrix * probabilities).sum(axis=1)
    task_ce_nats = -np.log(np.clip(chosen_option_probs, 1e-12, 1.0))

    result_df = choice_df[list(required_columns)].copy().reset_index(drop=True)
    for option_idx in range(probabilities.shape[1]):
        result_df[f"prob_opt_{option_idx}"] = probabilities[:, option_idx]
    result_df["true_choice_idx"] = np.argmax(one_hot_matrix, axis=1)
    result_df["pred_choice_idx"] = np.argmax(probabilities, axis=1)
    result_df["task_ce_nats"] = task_ce_nats
    return result_df


def evaluate_replacement(
    design: DesignBundle,
    recruited_ids: Collection[str],
    model_outcomes_full: np.ndarray,
) -> dict[str, float]:
    """Evaluate all four Experiment 2 OLS metrics for one set of recruited human respondents `S_n`.

    Args:
        design: Precomputed `DesignBundle` for the full study (`N` respondents).
        recruited_ids: Collection of recruited respondent `CASEID`s (`S_n`, size `0 <= n < N`).
        model_outcomes_full: Model expected OLS outcomes aligned 1-to-1 with `design.human_outcomes`.

    Returns:
        Dictionary with `num_recruited`, `num_unrecruited`, and all four normalized part-worth MSEs:
        1. `hybrid_mse`: real humans on `S_n` + synthetic model outcomes on `U_n` vs. full human benchmark.
        2. `human_only_mse`: OLS on the `n` recruited humans alone (`NaN` at `n = 0`) vs. full human benchmark.
        3. `heldout_model_mse`: model-only OLS on unseen `U_n` vs. human-only OLS on unseen `U_n`.
        4. `full_model_mse`: model-only OLS on all `N` respondents vs. full human benchmark.
    """
    model_outcomes = np.asarray(model_outcomes_full, dtype=np.float64)
    if model_outcomes.shape != design.human_outcomes.shape:
        raise ValueError(
            f"model_outcomes_full shape {model_outcomes.shape} != "
            f"design.human_outcomes shape {design.human_outcomes.shape}"
        )
    if not np.all(np.isfinite(model_outcomes)):
        raise ValueError("model_outcomes_full contains non-finite values")

    all_respondent_ids = set(pd.unique(design.row_respondent_ids).tolist())
    recruited_id_set = {str(respondent_id) for respondent_id in recruited_ids}
    unknown_ids = recruited_id_set - all_respondent_ids
    if unknown_ids:
        raise ValueError(
            f"{len(unknown_ids)} recruited_ids do not exist in design.row_respondent_ids "
            f"(e.g. {sorted(unknown_ids)[:3]})"
        )
    if len(recruited_id_set) >= len(all_respondent_ids):
        raise ValueError(
            f"num_recruited ({len(recruited_id_set)}) must be strictly less than total respondents "
            f"({len(all_respondent_ids)}) so the unrecruited replacement pool U_n is non-empty"
        )

    num_recruited = len(recruited_id_set)
    num_unrecruited = len(all_respondent_ids) - num_recruited

    # Ground-truth benchmark: full-sample human normalized part-worths across all N respondents
    human_full_partworths = normalize_partworths(
        fit_ols_slopes(design.design_matrix, design.human_outcomes), design.attributes
    )

    recruited_row_mask = np.isin(design.row_respondent_ids, list(recruited_id_set))
    unrecruited_row_mask = ~recruited_row_mask
    if not unrecruited_row_mask.any():
        raise AssertionError("Unrecruited replacement pool mask is empty")

    # 1. Hybrid estimator: real humans on S_n + synthetic model expected outcomes on U_n
    hybrid_outcomes = np.where(recruited_row_mask, design.human_outcomes, model_outcomes)
    hybrid_partworths = normalize_partworths(
        fit_ols_slopes(design.design_matrix, hybrid_outcomes), design.attributes
    )
    hybrid_mse = normalized_mse(hybrid_partworths, human_full_partworths)

    # 2. Human-only baseline using only the n recruited humans (undefined when n == 0)
    if num_recruited == 0:
        human_only_mse = float("nan")
    else:
        human_recruited_partworths = normalize_partworths(
            fit_ols_slopes(design.design_matrix[recruited_row_mask], design.human_outcomes[recruited_row_mask]),
            design.attributes,
        )
        human_only_mse = normalized_mse(human_recruited_partworths, human_full_partworths)

    # 3. Held-out model accuracy on the unseen unrecruited pool U_n
    model_unrecruited_partworths = normalize_partworths(
        fit_ols_slopes(design.design_matrix[unrecruited_row_mask], model_outcomes[unrecruited_row_mask]),
        design.attributes,
    )
    human_unrecruited_partworths = normalize_partworths(
        fit_ols_slopes(design.design_matrix[unrecruited_row_mask], design.human_outcomes[unrecruited_row_mask]),
        design.attributes,
    )
    heldout_model_mse = normalized_mse(model_unrecruited_partworths, human_unrecruited_partworths)

    # 4. Full-sample model accuracy across all N respondents
    model_full_partworths = normalize_partworths(
        fit_ols_slopes(design.design_matrix, model_outcomes), design.attributes
    )
    full_model_mse = normalized_mse(model_full_partworths, human_full_partworths)

    return {
        "num_recruited": float(num_recruited),
        "num_unrecruited": float(num_unrecruited),
        "hybrid_mse": hybrid_mse,
        "human_only_mse": human_only_mse,
        "heldout_model_mse": heldout_model_mse,
        "full_model_mse": full_model_mse,
    }


def evaluate_split_metrics(
    design: DesignBundle,
    choice_df: pd.DataFrame,
    recruited_ids: Collection[str],
    task_probabilities: np.ndarray,
) -> dict[str, float]:
    """Compute strictly paired part-worth MSE, cross-entropy, and calibration diagnostics for one fixed split.

    Every metric is evaluated on the exact same recruited (`S_n`) and unseen (`U_n`) respondent partition,
    with zero Monte Carlo resampling mixed in.

    Args:
        design: Precomputed `DesignBundle` for the full study (`N` respondents).
        choice_df: Task-level DataFrame aligned 1-to-1 with `task_probabilities`.
        recruited_ids: Fixed set of recruited respondent `CASEID`s (`S_n`, `0 <= n < N`).
        task_probabilities: Array of shape `(len(choice_df), num_options)` with predicted choice probabilities.

    Returns:
        Dictionary of paired metrics: `num_recruited`, `num_unrecruited`, `human_only_mse`, `hybrid_mse`,
        `heldout_model_mse`, `recruited_model_mse`, `full_model_mse`, `heldout_model_ce_nats`,
        `recruited_model_ce_nats`, `mean_predicted_prob`, `std_predicted_prob`, `human_positive_rate`,
        and `mean_raw_attribute_range`.
    """
    model_outcomes = task_probs_to_ols_outcomes(task_probabilities, design)
    paired_ols = evaluate_replacement(design, recruited_ids, model_outcomes)

    recruited_id_set = {str(rid) for rid in recruited_ids}
    recruited_ols_mask = np.isin(design.row_respondent_ids, list(recruited_id_set))
    recruited_task_mask = choice_df["CASEID"].astype(str).isin(recruited_id_set).to_numpy()
    unrecruited_task_mask = ~recruited_task_mask
    if not unrecruited_task_mask.any():
        raise ValueError("Unrecruited task mask is empty; expected 0 <= num_recruited < total_respondents")

    preds_df = attach_predictions_df(choice_df, task_probabilities)
    heldout_model_ce_nats = float(preds_df.loc[unrecruited_task_mask, "task_ce_nats"].mean())

    if len(recruited_id_set) == 0:
        recruited_model_mse = float("nan")
        recruited_model_ce_nats = float("nan")
    else:
        human_recruited_pw = normalize_partworths(
            fit_ols_slopes(design.design_matrix[recruited_ols_mask], design.human_outcomes[recruited_ols_mask]),
            design.attributes,
        )
        model_recruited_pw = normalize_partworths(
            fit_ols_slopes(design.design_matrix[recruited_ols_mask], model_outcomes[recruited_ols_mask]),
            design.attributes,
        )
        recruited_model_mse = normalized_mse(model_recruited_pw, human_recruited_pw)
        recruited_model_ce_nats = float(preds_df.loc[recruited_task_mask, "task_ce_nats"].mean())

    full_model_raw_slopes = fit_ols_slopes(design.design_matrix, model_outcomes)
    unrecruited_ols_mask = ~recruited_ols_mask

    return {
        "num_recruited": paired_ols["num_recruited"],
        "num_unrecruited": paired_ols["num_unrecruited"],
        "human_only_mse": paired_ols["human_only_mse"],
        "hybrid_mse": paired_ols["hybrid_mse"],
        "heldout_model_mse": paired_ols["heldout_model_mse"],
        "recruited_model_mse": recruited_model_mse,
        "full_model_mse": paired_ols["full_model_mse"],
        "heldout_model_ce_nats": heldout_model_ce_nats,
        "recruited_model_ce_nats": recruited_model_ce_nats,
        "mean_predicted_prob": float(model_outcomes[unrecruited_ols_mask].mean()),
        "std_predicted_prob": float(model_outcomes[unrecruited_ols_mask].std()),
        "human_positive_rate": float(design.human_outcomes[unrecruited_ols_mask].mean()),
        "mean_raw_attribute_range": mean_attribute_range(full_model_raw_slopes, design.attributes),
    }


def compute_human_only_baseline_curve(
    design: DesignBundle,
    sample_size_grid: tuple[int, ...],
    *,
    num_draws: int = 500,
    master_seed: int = 20260401,
) -> pd.DataFrame:
    """Estimate the Monte Carlo human-only OLS error curve as a function of recruited sample size `n`."""
    human_full_partworths = normalize_partworths(
        fit_ols_slopes(design.design_matrix, design.human_outcomes), design.attributes
    )
    unique_respondent_ids = sorted(pd.unique(design.row_respondent_ids).tolist())
    total_respondents = len(unique_respondent_ids)

    # Precompute each respondent's OLS row indices once so 500 random draws run in < 1 second
    respondent_row_indices: dict[str, np.ndarray] = {
        respondent_id: np.flatnonzero(design.row_respondent_ids == respondent_id)
        for respondent_id in unique_respondent_ids
    }

    rng = np.random.default_rng(master_seed)
    summary_rows: list[dict[str, float | int]] = []
    for num_recruited in sample_size_grid:
        if num_recruited <= 0:
            continue
        if num_recruited >= total_respondents:
            raise ValueError(f"num_recruited={num_recruited} must be < total_respondents={total_respondents}")

        draw_mses: list[float] = []
        rank_failure_count = 0
        for _ in range(num_draws):
            sampled_indices = rng.choice(total_respondents, size=num_recruited, replace=False)
            selected_rows = np.concatenate(
                [respondent_row_indices[unique_respondent_ids[int(idx)]] for idx in sampled_indices]
            )
            try:
                subsample_partworths = normalize_partworths(
                    fit_ols_slopes(design.design_matrix[selected_rows], design.human_outcomes[selected_rows]),
                    design.attributes,
                )
                draw_mses.append(normalized_mse(subsample_partworths, human_full_partworths))
            except np.linalg.LinAlgError:
                rank_failure_count += 1

        mse_array = np.asarray(draw_mses, dtype=np.float64)
        summary_rows.append(
            {
                "num_recruited": int(num_recruited),
                "num_replaced": int(total_respondents - num_recruited),
                "pct_replaced": 100.0 * (total_respondents - num_recruited) / total_respondents,
                "draws": int(num_draws),
                "rank_failures": int(rank_failure_count),
                "mean_mse": float(mse_array.mean()),
                "median_mse": float(np.median(mse_array)),
                "q25_mse": float(np.percentile(mse_array, 25)),
                "q75_mse": float(np.percentile(mse_array, 75)),
            }
        )
    return pd.DataFrame(summary_rows)


def interpolate_effective_human_n(
    target_mse: float,
    num_recruited: int,
    human_baseline_curve: pd.DataFrame,
) -> tuple[float, float]:
    """Map a replacement MSE to its equivalent human-only sample size `n_eff` and percentage saving.

    Returns `(effective_human_n, sample_size_saving_pct)` when `target_mse` lies inside the
    monotone human-only curve; returns `(nan, nan)` if outside the curve (never extrapolates silently).
    """
    sorted_curve = human_baseline_curve.sort_values("num_recruited").reset_index(drop=True)
    sample_sizes = sorted_curve["num_recruited"].to_numpy(dtype=np.float64)
    mean_mses = sorted_curve["mean_mse"].to_numpy(dtype=np.float64)

    if not np.all(np.diff(mean_mses) < 0):
        raise ValueError("human_baseline_curve mean_mse must strictly decrease with num_recruited")
    if target_mse > mean_mses[0] or target_mse < mean_mses[-1]:
        return float("nan"), float("nan")

    # Reverse both arrays so the x-axis (mean_mse) is strictly increasing for np.interp
    effective_human_n = float(np.interp(target_mse, mean_mses[::-1], sample_sizes[::-1]))
    sample_size_saving_pct = ((effective_human_n - float(num_recruited)) / effective_human_n) * 100.0
    return effective_human_n, sample_size_saving_pct

