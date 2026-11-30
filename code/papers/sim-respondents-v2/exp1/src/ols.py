"""Population OLS operators, Option A normalized part-worths, and the 3 evaluation metrics (`ce`, `beta_mse`, `norm_beta_mse`).

Every study defines its coding once via `respondent_beta_part(r_df)` and its discrete attribute grouping via
`attribute_specs`. From that single specification:
  1. `ce`            — mean respondent-level cross-entropy in nats: `-mean(log p(chosen))`.
  2. `beta_mse`      — MSE between synthetic and human raw dummy-coded OLS slopes (`B @ p` vs `B @ y`).
  3. `norm_beta_mse` — Option A normalized part-worth MSE (restore reference at 0, zero-center per attribute,
                       scale jointly per regression to unit mean attribute range, MSE across all levels).
"""

from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass

import numpy as np
import pandas as pd
from scipy.stats import spearmanr
import statsmodels.api as sm
import torch

OLS_SVD_RCOND = 1e-8
CE_PROB_FLOOR = 1e-12

PRIMARY_METRIC_NAMES: tuple[str, ...] = ("ce", "beta_mse", "norm_beta_mse")
METRIC_NAMES: tuple[str, ...] = (
    "ce",
    "beta_mse",
    "norm_beta_mse",
    "beta_mae",
    "beta_mape_pct",
    "spearman_rho",
    "partworth_cosine",
)


@dataclass(frozen=True)
class AttributeSpec:
    """One discrete attribute inside a regression: reference display label and `(raw_term, display_label)` pairs."""

    ref_label: str
    non_ref_levels: tuple[tuple[str, str], ...]


@dataclass(frozen=True)
class RegressionSpec:
    """One OLS regression estimated on a study."""

    name: str
    design_columns: list[str]
    target_columns: list[str]
    target_labels: list[str]
    sigma: float
    cov_type: str

    def target_indices(self) -> list[int]:
        return [self.design_columns.index(col) for col in self.target_columns]


@dataclass(frozen=True)
class OutcomeRow:
    """One regression observation whose outcome is `sum(weights[k] * p[option_idx[k]])`."""

    group: str
    x: list[float]
    option_idx: list[int]
    weights: list[float]


@dataclass(frozen=True)
class RespondentBetaPart:
    """All choice tasks and linear regression rows contributed by one respondent."""

    num_options: list[int]
    y_flat: torch.Tensor
    outcome_rows: list[OutcomeRow]


def check_one_hot(values: Sequence[float], expected_options: int, where: str) -> list[float]:
    """Validate that `values` is a strictly one-hot vector of length `expected_options`."""
    float_values = [float(value) for value in values]
    if len(float_values) != expected_options or sorted(float_values) != [0.0] * (expected_options - 1) + [1.0]:
        raise ValueError(f"{where}: expected a {expected_options}-option one-hot choice, got {float_values}")
    return float_values


def parse_treatment_term(term: str) -> tuple[str, int]:
    """Parse a Patsy-style treatment term `C(<col>)[T.<level>]` into `(column_name, integer_level)`."""
    if not (term.startswith("C(") and ")[T." in term and term.endswith("]")):
        raise ValueError(f"Unexpected treatment term {term!r}")
    column_name = term[2 : term.index(")[T.")]
    level_code = int(term[term.index(")[T.") + 4 : -1])
    return column_name, level_code


def iter_respondents(choice_df: pd.DataFrame):
    """Yield `(caseid, respondent_df)` in first-appearance order while failing fast on missing `CASEID`."""
    if bool(choice_df["CASEID"].isna().any()):
        raise ValueError("choice_df has rows without a CASEID")
    for caseid, respondent_group in choice_df.groupby("CASEID", sort=False):
        yield str(caseid), respondent_group.reset_index(drop=True)


def outcome_sigma(outcomes: np.ndarray) -> float:
    """Compute the population standard deviation of human regression outcomes (`ddof=0`)."""
    if len(outcomes) == 0:
        raise ValueError("No outcomes to compute an SD from")
    sigma = float(np.std(outcomes, ddof=0))
    if not np.isfinite(sigma) or sigma <= 0.0:
        raise ValueError(f"Outcome SD must be finite and positive, got {sigma}")
    return sigma


def split_by_task(choice_df: pd.DataFrame, dataset_name: str) -> dict[str, pd.DataFrame]:
    """Split a multi-task choice DataFrame into one piece per `v` (`<dataset>/<v>`), or keep single-task whole."""
    task_names = list(dict.fromkeys(choice_df["v"]))
    if len(task_names) == 1:
        return {dataset_name: choice_df}
    return {
        f"{dataset_name}/{task_name}": choice_df[choice_df["v"] == task_name].reset_index(drop=True)
        for task_name in task_names
    }


def regression_rows_from_parts(
    choice_df: pd.DataFrame,
    beta_part_fn: Callable[[pd.DataFrame], RespondentBetaPart],
    design_columns_by_group: Mapping[str, list[str]],
) -> pd.DataFrame:
    """Build the full regression observation table from every respondent's `RespondentBetaPart`."""
    table_rows = []
    for caseid, respondent_df in iter_respondents(choice_df):
        beta_part = beta_part_fn(respondent_df)

        # Map each flat option index back to its within-respondent task index so we verify rows never cross tasks
        task_index_per_option: list[int] = []
        for task_idx, option_count in enumerate(beta_part.num_options):
            task_index_per_option.extend([task_idx] * option_count)

        for outcome_row in beta_part.outcome_rows:
            spanned_tasks = {task_index_per_option[option_idx] for option_idx in outcome_row.option_idx}
            if len(spanned_tasks) != 1:
                raise ValueError(
                    f"{caseid}: an outcome row of {outcome_row.group} spans tasks {sorted(spanned_tasks)}"
                )
            design_columns = design_columns_by_group[outcome_row.group]
            table_row: dict[str, object] = {
                "CASEID": caseid,
                "task": f"{caseid}#{spanned_tasks.pop()}",
                "group": outcome_row.group,
            }
            for column_name, design_value in zip(design_columns, outcome_row.x, strict=True):
                table_row[column_name] = design_value

            # Compute human regression outcome y = sum_k weights[k] * one_hot[option_idx[k]]
            human_outcome = 0.0
            for option_idx, weight in zip(outcome_row.option_idx, outcome_row.weights, strict=True):
                human_outcome += weight * float(beta_part.y_flat[option_idx])
            table_row["y"] = human_outcome
            table_rows.append(table_row)
    return pd.DataFrame(table_rows)


def fit_human_ols(rows: pd.DataFrame, specs: Mapping[str, RegressionSpec]) -> pd.DataFrame:
    """Fit every regression on human outcomes via statsmodels and return one tidy row per target slope."""
    tidy_rows = []
    for regression_group, regression_spec in specs.items():
        group_rows = rows[rows["group"] == regression_group]
        if len(group_rows) == 0:
            raise ValueError(f"No regression rows for group {regression_group!r}")

        design_matrix = group_rows[regression_spec.design_columns].astype(float)
        human_outcomes = group_rows["y"].astype(float)
        if regression_spec.cov_type == "cluster":
            ols_fit = sm.OLS(human_outcomes, design_matrix).fit(
                cov_type="cluster", cov_kwds={"groups": group_rows["CASEID"]}
            )
        elif regression_spec.cov_type == "HC1":
            ols_fit = sm.OLS(human_outcomes, design_matrix).fit(cov_type="HC1")
        else:
            raise ValueError(f"{regression_group}: unknown cov_type {regression_spec.cov_type!r}")

        for column_name, display_label in zip(
            regression_spec.target_columns, regression_spec.target_labels, strict=True
        ):
            slope_estimate = float(ols_fit.params[column_name])
            tidy_rows.append(
                {
                    "model": regression_group,
                    "term": display_label,
                    "human_beta": slope_estimate,
                    "se": float(ols_fit.bse[column_name]),
                    "p_value": float(ols_fit.pvalues[column_name]),
                    "sigma_y": regression_spec.sigma,
                    "std_beta": slope_estimate / regression_spec.sigma,
                    "n_rows": len(group_rows),
                }
            )
    return pd.DataFrame(tidy_rows)


def ols_projector(design_matrix: torch.Tensor, target_indices: list[int]) -> torch.Tensor | None:
    """Return `pinv(X)[target_indices]` in float64 (shape `[num_targets, num_rows]`), or `None` if rank-deficient."""
    if design_matrix.ndim != 2:
        raise ValueError(f"Expected a 2D design matrix, got shape {tuple(design_matrix.shape)}")
    if design_matrix.shape[0] < design_matrix.shape[1]:
        return None
    design_float64 = design_matrix.to(dtype=torch.float64)
    # Fail closed on near-singular designs rather than silently returning an unstable pseudoinverse
    singular_values = torch.linalg.svdvals(design_float64)
    if float(singular_values[-1]) <= OLS_SVD_RCOND * float(singular_values[0]):
        return None
    return torch.linalg.pinv(design_float64)[target_indices]


def raw_beta_operator(
    group_rows: list[tuple[list[float], list[int], list[float]]],
    spec: RegressionSpec,
    total_options: int,
) -> torch.Tensor | None:
    """Build linear operator `B = pinv(X)[targets] @ W` (shape `[num_targets, total_options]`).

    Multiplying `B @ flat_option_probs` recovers the exact OLS target slopes for any choice probability vector
    without refitting statsmodels on every evaluation pass.
    """
    design_matrix = torch.tensor([row_x for row_x, _, _ in group_rows], dtype=torch.float64)
    projector = ols_projector(design_matrix, spec.target_indices())
    if projector is None:
        return None

    # Accumulate sparse outcome-weight matrix W into dense operator B = projector @ W
    entry_rows: list[int] = []
    entry_options: list[int] = []
    entry_weights: list[float] = []
    for row_idx, (_, option_indices, option_weights) in enumerate(group_rows):
        for option_index, weight in zip(option_indices, option_weights, strict=True):
            entry_rows.append(row_idx)
            entry_options.append(option_index)
            entry_weights.append(weight)

    entry_rows_tensor = torch.tensor(entry_rows, dtype=torch.long)
    entry_options_tensor = torch.tensor(entry_options, dtype=torch.long)
    entry_weights_tensor = torch.tensor(entry_weights, dtype=torch.float64)
    beta_operator = torch.zeros(projector.shape[0], total_options, dtype=torch.float64)
    beta_operator.index_add_(1, entry_options_tensor, projector[:, entry_rows_tensor] * entry_weights_tensor)
    return beta_operator


# ---------------------------------------------------------------- Option A normalized part-worths


def _normalize_regression_partworths(
    betas_df: pd.DataFrame,
    column: str,
    attr_map: Mapping[str, AttributeSpec],
    context_label: str,
) -> np.ndarray:
    """Restore omitted reference at 0.0, zero-center each attribute, and scale jointly to unit average range."""
    centered_attribute_arrays: list[np.ndarray] = []
    attribute_ranges: list[float] = []

    # 1. Restore omitted reference level at 0.0 and zero-center every attribute independently
    for attribute_name, attribute_spec in attr_map.items():
        raw_level_values = np.array(
            [0.0] + [float(betas_df.loc[raw_term, column]) for raw_term, _ in attribute_spec.non_ref_levels],
            dtype=np.float64,
        )
        if not np.all(np.isfinite(raw_level_values)):
            raise ValueError(
                f"{context_label}/{attribute_name} ({column}): non-finite beta values {raw_level_values}"
            )
        centered_levels = raw_level_values - raw_level_values.mean()
        centered_attribute_arrays.append(centered_levels)
        attribute_ranges.append(float(centered_levels.max() - centered_levels.min()))

    # 2. Scale all attributes in this regression by a single factor so mean(attribute range) == 1.0
    total_attribute_range = sum(attribute_ranges)
    if not np.isfinite(total_attribute_range) or total_attribute_range <= 0.0:
        raise ValueError(
            f"{context_label} ({column}): non-positive total attribute range {total_attribute_range}"
        )
    joint_scale_factor = float(len(attr_map)) / total_attribute_range
    return np.concatenate([centered * joint_scale_factor for centered in centered_attribute_arrays])


def normalized_partworths_df(
    betas_df: pd.DataFrame,
    reg_specs: Mapping[str, Mapping[str, AttributeSpec]],
    *,
    dataset_label: str = "dataset",
) -> pd.DataFrame:
    """Compute Option A normalized part-worths (average attribute range = 1.0) for human and model betas.

    Returns a DataFrame indexed by clean level label (`term`) with columns:
      `model`, `attribute`, `is_reference`, `human_pop_beta`, `model_pop_beta`, `diff`, `abs_diff`.
    """
    for required_col in ("human_pop_beta", "model_pop_beta"):
        if required_col not in betas_df.columns:
            raise KeyError(f"{dataset_label}: required column {required_col!r} missing from betas_df")

    # Verify that betas_df contains the exact set of non-reference raw terms declared in reg_specs
    expected_terms = [
        raw_term
        for attributes_in_reg in reg_specs.values()
        for attribute_spec in attributes_in_reg.values()
        for raw_term, _ in attribute_spec.non_ref_levels
    ]
    actual_terms = list(betas_df.index)
    if len(actual_terms) != len(expected_terms) or set(actual_terms) != set(expected_terms):
        missing_terms = sorted(set(expected_terms) - set(actual_terms))
        extra_terms = sorted(set(actual_terms) - set(expected_terms))
        raise ValueError(
            f"{dataset_label}: betas_df term mismatch (missing={missing_terms}, extra={extra_terms})"
        )

    partworth_records = []
    for regression_name, attribute_map in reg_specs.items():
        if "model" in betas_df.columns:
            regression_terms = [
                raw_term
                for attribute_spec in attribute_map.values()
                for raw_term, _ in attribute_spec.non_ref_levels
            ]
            observed_models = set(betas_df.loc[regression_terms, "model"].astype(str))
            if observed_models != {regression_name}:
                raise ValueError(
                    f"{dataset_label}/{regression_name}: expected model label {regression_name!r}, got {observed_models}"
                )

        # Normalize human and synthetic part-worths separately within each regression
        human_normalized = _normalize_regression_partworths(
            betas_df, "human_pop_beta", attribute_map, f"{dataset_label}/{regression_name}"
        )
        model_normalized = _normalize_regression_partworths(
            betas_df, "model_pop_beta", attribute_map, f"{dataset_label}/{regression_name}"
        )

        # Reassemble one tidy row per attribute level (including the restored reference level at index 0)
        level_offset = 0
        for attribute_name, attribute_spec in attribute_map.items():
            level_labels = [
                attribute_spec.ref_label,
                *(display_label for _, display_label in attribute_spec.non_ref_levels),
            ]
            for level_idx, display_label in enumerate(level_labels):
                human_value = float(human_normalized[level_offset + level_idx])
                model_value = float(model_normalized[level_offset + level_idx])
                partworth_records.append(
                    {
                        "term": display_label,
                        "model": regression_name,
                        "attribute": attribute_name,
                        "is_reference": level_idx == 0,
                        "human_pop_beta": human_value,
                        "model_pop_beta": model_value,
                        "diff": model_value - human_value,
                        "abs_diff": abs(model_value - human_value),
                    }
                )
            level_offset += len(level_labels)

    normalized_df = pd.DataFrame.from_records(partworth_records).set_index("term")
    if not normalized_df.index.is_unique:
        raise ValueError(f"{dataset_label}: duplicate normalized level labels in {list(normalized_df.index)}")
    return normalized_df


def centered_partworths_df(
    betas_df: pd.DataFrame,
    reg_specs: Mapping[str, Mapping[str, AttributeSpec]],
    *,
    sigmas: Mapping[str, float] | None = None,
    dataset_label: str = "dataset",
) -> pd.DataFrame:
    """Compute zero-centered raw part-worths (and optional Cohen's-d standardized part-worths) per level.

    Restores each attribute's omitted reference level at `0.0` and subtracts the attribute mean without dividing out
    the model's overall scale. When `sigmas` (mapping `regression_name -> human outcome SD`) is provided, also computes
    Cohen's-d-scaled part-worths `u_zc / sigma_y` so datasets with heterogeneous DV units (e.g., calories, Likert
    ratings, binary choices) share a common dimensionless scale while preserving effect-size magnitude.
    """
    for required_col in ("human_pop_beta", "model_pop_beta"):
        if required_col not in betas_df.columns:
            raise KeyError(f"{dataset_label}: required column {required_col!r} missing from betas_df")

    expected_terms = [
        raw_term
        for attributes_in_reg in reg_specs.values()
        for attribute_spec in attributes_in_reg.values()
        for raw_term, _ in attribute_spec.non_ref_levels
    ]
    actual_terms = list(betas_df.index)
    if len(actual_terms) != len(expected_terms) or set(actual_terms) != set(expected_terms):
        missing_terms = sorted(set(expected_terms) - set(actual_terms))
        extra_terms = sorted(set(actual_terms) - set(expected_terms))
        raise ValueError(
            f"{dataset_label}: betas_df term mismatch (missing={missing_terms}, extra={extra_terms})"
        )

    records: list[dict[str, object]] = []
    for regression_name, attribute_map in reg_specs.items():
        if "model" in betas_df.columns:
            regression_terms = [
                raw_term
                for attribute_spec in attribute_map.values()
                for raw_term, _ in attribute_spec.non_ref_levels
            ]
            observed_models = set(betas_df.loc[regression_terms, "model"].astype(str))
            if observed_models != {regression_name}:
                raise ValueError(
                    f"{dataset_label}/{regression_name}: expected model label {regression_name!r}, got {observed_models}"
                )

        sigma_value: float | None = None
        if sigmas is not None:
            if regression_name not in sigmas:
                raise KeyError(
                    f"{dataset_label}: regression {regression_name!r} missing from sigmas {sorted(sigmas)}"
                )
            sigma_value = float(sigmas[regression_name])
            if not np.isfinite(sigma_value) or sigma_value <= 0.0:
                raise ValueError(
                    f"{dataset_label}/{regression_name}: outcome sigma must be finite and positive, got {sigma_value}"
                )

        for attribute_name, attribute_spec in attribute_map.items():
            human_raw = np.array(
                [0.0] + [float(betas_df.loc[raw_term, "human_pop_beta"]) for raw_term, _ in attribute_spec.non_ref_levels],
                dtype=np.float64,
            )
            model_raw = np.array(
                [0.0] + [float(betas_df.loc[raw_term, "model_pop_beta"]) for raw_term, _ in attribute_spec.non_ref_levels],
                dtype=np.float64,
            )
            if not np.all(np.isfinite(human_raw)) or not np.all(np.isfinite(model_raw)):
                raise ValueError(
                    f"{dataset_label}/{regression_name}/{attribute_name}: non-finite raw betas encountered"
                )

            # Subtract attribute mean so values are strictly invariant to which category was omitted in OLS
            human_centered = human_raw - human_raw.mean()
            model_centered = model_raw - model_raw.mean()
            level_labels = [
                attribute_spec.ref_label,
                *(display_label for _, display_label in attribute_spec.non_ref_levels),
            ]
            for level_idx, display_label in enumerate(level_labels):
                human_zc = float(human_centered[level_idx])
                model_zc = float(model_centered[level_idx])
                row: dict[str, object] = {
                    "term": display_label,
                    "model": regression_name,
                    "attribute": attribute_name,
                    "is_reference": level_idx == 0,
                    "human_zc": human_zc,
                    "model_zc": model_zc,
                    "diff_zc": model_zc - human_zc,
                    "abs_diff_zc": abs(model_zc - human_zc),
                }
                if sigma_value is not None:
                    human_d = human_zc / sigma_value
                    model_d = model_zc / sigma_value
                    row["sigma"] = sigma_value
                    row["human_cohen_d"] = human_d
                    row["model_cohen_d"] = model_d
                    row["diff_cohen_d"] = model_d - human_d
                    row["abs_diff_cohen_d"] = abs(model_d - human_d)
                records.append(row)

    centered_df = pd.DataFrame.from_records(records).set_index("term")
    if not centered_df.index.is_unique:
        raise ValueError(f"{dataset_label}: duplicate centered level labels in {list(centered_df.index)}")
    return centered_df


def compute_centered_ols_metrics(
    betas_df: pd.DataFrame,
    reg_specs: Mapping[str, Mapping[str, AttributeSpec]],
    *,
    sigmas: Mapping[str, float],
    dataset_label: str = "dataset",
) -> dict[str, float]:
    """Compute magnitude-preserving centered OLS MSEs (`zc_raw_mse`, `zc_cohen_d_mse`) and `range_ratio`.

    - `zc_raw_mse`: MSE across zero-centered part-worths in original outcome units.
    - `zc_cohen_d_mse`: MSE across zero-centered part-worths divided per regression by human outcome SD `sigma_y`.
    - `range_ratio`: mean over regressions of `(model mean attribute range) / (human mean attribute range)`.
    """
    centered_df = centered_partworths_df(betas_df, reg_specs, sigmas=sigmas, dataset_label=dataset_label)
    zc_raw_mse = float(np.mean(np.square(centered_df["diff_zc"].to_numpy(dtype=np.float64))))
    zc_cohen_d_mse = float(np.mean(np.square(centered_df["diff_cohen_d"].to_numpy(dtype=np.float64))))

    # Measure model-to-human average attribute range ratio per regression to diagnose overconfidence vs. attenuation
    reg_ratios: list[float] = []
    for regression_name, reg_frame in centered_df.groupby("model", sort=False):
        human_ranges: list[float] = []
        model_ranges: list[float] = []
        for _, attr_frame in reg_frame.groupby("attribute", sort=False):
            h_vals = attr_frame["human_zc"].to_numpy(dtype=np.float64)
            m_vals = attr_frame["model_zc"].to_numpy(dtype=np.float64)
            human_ranges.append(float(h_vals.max() - h_vals.min()))
            model_ranges.append(float(m_vals.max() - m_vals.min()))
        human_mean_range = float(np.mean(human_ranges))
        if not np.isfinite(human_mean_range) or human_mean_range <= 0.0:
            raise ValueError(
                f"{dataset_label}/{regression_name}: non-positive human average attribute range {human_mean_range}"
            )
        reg_ratios.append(float(np.mean(model_ranges)) / human_mean_range)

    return {
        "zc_raw_mse": zc_raw_mse,
        "zc_cohen_d_mse": zc_cohen_d_mse,
        "range_ratio": float(np.mean(reg_ratios)),
    }


def partworth_cosine_similarity(pred: np.ndarray, ref: np.ndarray) -> float:
    """Return cosine similarity between synthetic and human normalized part-worth vectors."""
    predicted_vector = np.asarray(pred, dtype=np.float64)
    reference_vector = np.asarray(ref, dtype=np.float64)
    if predicted_vector.shape != reference_vector.shape or predicted_vector.ndim != 1:
        raise ValueError(
            f"Shape mismatch in partworth_cosine_similarity: {predicted_vector.shape} vs {reference_vector.shape}"
        )
    predicted_norm = float(np.linalg.norm(predicted_vector))
    reference_norm = float(np.linalg.norm(reference_vector))
    if not np.isfinite(predicted_norm) or predicted_norm <= 0.0:
        raise ValueError(f"Degenerate predicted part-worths with non-positive norm: {predicted_norm}")
    if not np.isfinite(reference_norm) or reference_norm <= 0.0:
        raise ValueError(f"Degenerate reference part-worths with non-positive norm: {reference_norm}")
    cosine = float(np.dot(predicted_vector, reference_vector) / (predicted_norm * reference_norm))
    if not np.isfinite(cosine) or abs(cosine) > 1.0 + 1e-9:
        raise ValueError(f"Cosine similarity out of bounds: {cosine}")
    return float(np.clip(cosine, -1.0, 1.0))


# ---------------------------------------------------------------- population evaluation


def build_population_eval(
    study,
    choice_df: pd.DataFrame,
    specs: Mapping[str, RegressionSpec],
    eval_records: Sequence[Mapping[str, object]],
) -> dict:
    """Precompute exact population OLS operators and record-to-option positions for a study."""
    human_y_parts: list[torch.Tensor] = []
    rows_by_group: dict[str, list[tuple[list[float], list[int], list[float]]]] = {}
    task_offset_by_key: dict[tuple[str, str, int], tuple[int, int]] = {}
    flat_option_offset = 0

    # 1. Walk respondents in canonical order to lay out the flat option vector and collect regression rows
    for caseid, respondent_df in iter_respondents(choice_df):
        beta_part = study.respondent_beta_part(respondent_df)
        human_y_parts.append(beta_part.y_flat)
        for outcome_row in beta_part.outcome_rows:
            rows_by_group.setdefault(outcome_row.group, []).append(
                (
                    outcome_row.x,
                    [flat_option_offset + local_idx for local_idx in outcome_row.option_idx],
                    outcome_row.weights,
                )
            )
        task_start = flat_option_offset
        occurrences_by_qid: dict[str, int] = {}
        for qid, option_count in zip(respondent_df["qid"], beta_part.num_options, strict=True):
            qid_str = str(qid)
            occurrence_index = occurrences_by_qid[qid_str] if qid_str in occurrences_by_qid else 0
            occurrences_by_qid[qid_str] = occurrence_index + 1
            task_offset_by_key[(caseid, qid_str, occurrence_index)] = (task_start, option_count)
            task_start += option_count
        flat_option_offset += beta_part.y_flat.shape[0]
    total_options = flat_option_offset
    human_y_flat = torch.cat(human_y_parts)

    # 2. Precompute each regression's linear OLS operator B (shape [num_targets, total_options])
    operators = []
    for regression_group in specs:
        beta_operator = raw_beta_operator(rows_by_group[regression_group], specs[regression_group], total_options)
        if beta_operator is None:
            raise ValueError(f"{regression_group}: full-data design is rank-deficient")
        operators.append({"group": regression_group, "B": beta_operator})

    # 3. Map every evaluation record back to its exact (start, option_count) slice in the flat option vector
    if len(eval_records) != len(task_offset_by_key):
        raise ValueError(
            f"Expected {len(task_offset_by_key)} evaluation records (one per task), got {len(eval_records)}"
        )
    record_positions: list[tuple[int, int]] = []
    record_occurrences: dict[tuple[str, str], int] = {}
    for record in eval_records:
        caseid_qid = (str(record["CASEID"]), str(record["qid"]))
        occurrence_index = record_occurrences[caseid_qid] if caseid_qid in record_occurrences else 0
        record_occurrences[caseid_qid] = occurrence_index + 1
        lookup_key = (*caseid_qid, occurrence_index)
        if lookup_key not in task_offset_by_key:
            raise KeyError(f"Evaluation record {lookup_key} has no matching task in {study.name}")
        record_positions.append(task_offset_by_key[lookup_key])
    if len(set(record_positions)) != len(task_offset_by_key):
        raise ValueError("Evaluation records must cover every task exactly once")

    # Retain only attribute specs for regressions present in `specs`
    present_attribute_specs = {group: study.attribute_specs[group] for group in specs}
    human_betas = {operator["group"]: operator["B"] @ human_y_flat for operator in operators}
    return {
        "study_name": study.name,
        "specs": dict(specs),
        "attribute_specs": present_attribute_specs,
        "operators": operators,
        "total_options": total_options,
        "record_positions": record_positions,
        "human_betas": human_betas,
    }


def flat_probs_from_predictions(eval_ops: dict, preds: Sequence) -> torch.Tensor:
    """Place per-record option probabilities into the flat study option vector (float64)."""
    if len(preds) != len(eval_ops["record_positions"]):
        raise ValueError(f"Expected {len(eval_ops['record_positions'])} predictions, got {len(preds)}")
    flat_probs = torch.full((eval_ops["total_options"],), float("nan"), dtype=torch.float64)
    for (task_start, option_count), task_prediction in zip(eval_ops["record_positions"], preds, strict=True):
        prediction_tensor = torch.as_tensor(np.asarray(task_prediction, dtype=np.float64))
        if prediction_tensor.shape != (option_count,):
            raise ValueError(
                f"Expected {option_count} option probabilities, got shape {tuple(prediction_tensor.shape)}"
            )
        if not bool(torch.isfinite(prediction_tensor).all()):
            raise ValueError("Non-finite predicted probability encountered")
        flat_probs[task_start : task_start + option_count] = prediction_tensor
    if bool(torch.isnan(flat_probs).any()):
        raise ValueError("Some tasks received no prediction")
    return flat_probs


def compute_cross_entropy(preds: Sequence, human_choices: Sequence[int]) -> float:
    """Mean respondent-level cross-entropy in nats: `-mean(log max(p[chosen], 1e-12))`."""
    if len(preds) != len(human_choices):
        raise ValueError(f"Expected {len(human_choices)} predictions for CE, got {len(preds)}")
    if len(preds) == 0:
        raise ValueError("Cannot compute cross-entropy on zero tasks")
    chosen_log_probs = []
    for task_prediction, chosen_option_idx in zip(preds, human_choices, strict=True):
        chosen_prob = float(task_prediction[chosen_option_idx])
        if not np.isfinite(chosen_prob):
            raise ValueError(f"Non-finite predicted probability {chosen_prob!r} at chosen index {chosen_option_idx}")
        chosen_log_probs.append(float(np.log(max(chosen_prob, CE_PROB_FLOOR))))
    return -float(np.mean(chosen_log_probs))


def compare_population_betas(
    eval_ops: dict,
    probs_flat: torch.Tensor,
) -> tuple[dict[str, float], pd.DataFrame, pd.DataFrame]:
    """Compare synthetic vs human raw OLS slopes and Option A normalized part-worths."""
    # 1. Project synthetic option probabilities through each regression's exact OLS operator B
    beta_rows = []
    for operator in eval_ops["operators"]:
        regression_group = operator["group"]
        regression_spec = eval_ops["specs"][regression_group]
        model_betas = operator["B"] @ probs_flat
        human_betas = eval_ops["human_betas"][regression_group]
        for label, human_beta, model_beta in zip(
            regression_spec.target_labels, human_betas.tolist(), model_betas.tolist(), strict=True
        ):
            beta_rows.append(
                {
                    "model": regression_group,
                    "term": label,
                    "human_pop_beta": human_beta,
                    "model_pop_beta": model_beta,
                }
            )
    beta_df = pd.DataFrame(beta_rows).set_index("term")
    beta_df["diff"] = beta_df["model_pop_beta"] - beta_df["human_pop_beta"]
    beta_df["abs_diff"] = beta_df["diff"].abs()

    if bool((beta_df["human_pop_beta"] == 0).any()):
        raise ValueError("Zero human beta encountered; MAPE denominator would be undefined")

    # 2. Compute Option A normalized part-worths (unit mean attribute range per regression)
    normalized_partworths_table = normalized_partworths_df(
        beta_df,
        eval_ops["attribute_specs"],
        dataset_label=eval_ops["study_name"],
    )

    # 3. Aggregate primary OLS error metrics and rank/directional diagnostics
    metrics = {
        "beta_mse": float((beta_df["diff"] ** 2).mean()),
        "norm_beta_mse": float((normalized_partworths_table["diff"] ** 2).mean()),
        "beta_mae": float(beta_df["abs_diff"].mean()),
        "beta_mape_pct": float((beta_df["abs_diff"] / beta_df["human_pop_beta"].abs()).mean() * 100.0),
        "spearman_rho": float(spearmanr(beta_df["model_pop_beta"], beta_df["human_pop_beta"]).statistic),
        "partworth_cosine": partworth_cosine_similarity(
            normalized_partworths_table["model_pop_beta"].to_numpy(dtype=np.float64),
            normalized_partworths_table["human_pop_beta"].to_numpy(dtype=np.float64),
        ),
    }
    return metrics, beta_df, normalized_partworths_table


def evaluate_predictions(
    eval_ops: dict,
    preds: Sequence,
    human_choices: Sequence[int],
) -> tuple[dict[str, float], pd.DataFrame, pd.DataFrame]:
    """Compute all three metrics (`ce`, `beta_mse`, `norm_beta_mse`) plus diagnostics from task predictions."""
    cross_entropy = compute_cross_entropy(preds, human_choices)
    probs_flat = flat_probs_from_predictions(eval_ops, preds)
    beta_metrics, beta_df, normalized_partworths_table = compare_population_betas(eval_ops, probs_flat)
    metrics = {"ce": cross_entropy, **beta_metrics}
    return metrics, beta_df, normalized_partworths_table
