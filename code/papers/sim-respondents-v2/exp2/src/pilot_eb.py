"""Experiment 2 computations: Empirical Bayes combination of a fixed decision model with a human pilot sample.

This module only computes. Every design choice is passed in by the notebook: dataset, Exp1 runs, pilot sizes,
number of draws, seed, strata. It never imports Experiment 1 itself. The notebook loads the human regression rows
and the cached synthetic slopes from `exp1/src` and passes them in as plain DataFrames.

Notation follows the paper's Methodology section (`@sec-methodology`):
  - regression g with design matrix X^(g) and human outcome vector o^(g) (data columns `group` and `y`).
  - attribute a with levels l = 1..L_{g,a}; u_{a,1}^(g) = 0 is the omitted reference level and u_{a,l}^(g) for
    l >= 2 are the OLS slopes.
  - Raw zero-centered part-worths (used strictly inside estimation): u_{a,l}^(g) - ubar_a^(g), with ubar_a^(g)
    the mean over the attribute's L_{g,a} levels. No full-sample outcome standard deviation sigma_{y,g} enters
    the pilot estimator or Empirical Bayes weight.
  - P = sum_g sum_a L_{g,a} stacked part-worth levels, with aligned full-sample human outcome standard deviations
    sigma_{y,g} = SD(o^(g)) (`ddof=0`, matching Exp1).
  - Human benchmark: zero-centered part-worths from OLS on all N human respondents.
  - Synthetic part-worths: zero-centered part-worths from OLS on a fixed model's expected outcomes (theta fixed,
    no target-study training), either off-the-shelf or choice-trained.
  - Evaluation metric MSE_beta (`@eq-eval-mse`, Exp1 `zc_cohen_d_mse`): (1/P) * ||(part-worths - human benchmark)
    / sigma_y||^2 over the P levels. sigma_{y,g} enters only at post-hoc evaluation alongside the human benchmark.

Experiment 2 notation (defined here):
  - S_n            : human pilot sample of n respondents; pilot part-worths from OLS on S_n (raw zero-centered).
  - V_hat_n        : stratified delete-1 respondent jackknife (JKn) estimate of the pilot's raw MSE, with
                     finite-population correction, computed strictly inside S_n.
  - D^2            : (1/P) * ||pilot part-worths - synthetic part-worths||^2 in raw zero-centered units.
  - lambda_hat     : positive-part Empirical Bayes pilot weight max(D^2 - V_hat_n, 0) / (max(D^2 - V_hat_n, 0) + V_hat_n).
                     Named lambda, not alpha, because alpha^(g) is the OLS intercept in the Methods.
  - EB combination : (1 - lambda_hat) * synthetic part-worths + lambda_hat * pilot part-worths (raw units; scored
                     afterward with `@eq-eval-mse`).
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


# ---------------------------------------------------------------- zero-centered part-worths


@dataclass(frozen=True)
class RegressionLayout:
    """Column layout of one OLS regression g needed to turn slopes into zero-centered part-worths.

    Attributes:
        regression: Regression name (the `group` value in the Exp1 regression rows).
        design_columns: Ordered columns of X^(g), intercept included.
        attribute_slope_columns: For each attribute a, the X^(g) column indices of its L_{g,a} - 1 slopes.
        attribute_slope_terms: For each attribute a, the beta-table term labels of the same slopes (same order).
    """

    regression: str
    design_columns: tuple[str, ...]
    attribute_slope_columns: tuple[tuple[int, ...], ...]
    attribute_slope_terms: tuple[tuple[str, ...], ...]


def build_regression_layouts(
    regression_specs: Mapping[str, Any],
    attribute_specs: Mapping[str, Mapping[str, Any]],
) -> tuple[RegressionLayout, ...]:
    """Build one `RegressionLayout` per regression from Exp1 `RegressionSpec`s and `AttributeSpec`s.

    Args:
        regression_specs: `{regression: RegressionSpec}` from `Study.regression_specs(rows)`.
        attribute_specs: `{regression: {attribute_name: AttributeSpec}}` from `Study.attribute_specs`.

    Returns:
        Layouts in `attribute_specs` order (the order the P part-worth levels are stacked in).
    """
    if set(regression_specs) != set(attribute_specs):
        raise ValueError(
            f"Regressions {sorted(regression_specs)} != attribute-spec regressions {sorted(attribute_specs)}"
        )
    layouts: list[RegressionLayout] = []
    for regression, attribute_map in attribute_specs.items():
        spec = regression_specs[regression]
        # Map each slope's beta-table term label to its column index in X^(g)
        column_index_by_term = {
            label: spec.design_columns.index(column)
            for column, label in zip(spec.target_columns, spec.target_labels, strict=True)
        }
        slope_columns: list[tuple[int, ...]] = []
        slope_terms: list[tuple[str, ...]] = []
        for attribute_spec in attribute_map.values():
            terms = tuple(raw_term for raw_term, _ in attribute_spec.non_ref_levels)
            slope_terms.append(terms)
            slope_columns.append(tuple(column_index_by_term[term] for term in terms))
        layouts.append(
            RegressionLayout(
                regression=regression,
                design_columns=tuple(spec.design_columns),
                attribute_slope_columns=tuple(slope_columns),
                attribute_slope_terms=tuple(slope_terms),
            )
        )
    return tuple(layouts)


def zero_center_attribute_slopes(attribute_slopes: Sequence[np.ndarray], context: str) -> np.ndarray:
    """Zero-centered part-worths of one regression, given each attribute's L_{g,a} - 1 OLS slopes.

    For each attribute a: restore the reference level u_{a,1} = 0, then subtract the attribute mean ubar_a.
    No rescaling. Returns the stacked P_g levels (reference level first within each attribute).
    """
    zero_centered_blocks: list[np.ndarray] = []
    for slopes in attribute_slopes:
        levels = np.concatenate(([0.0], np.asarray(slopes, dtype=np.float64)))
        if not np.all(np.isfinite(levels)):
            raise ValueError(f"{context}: non-finite slopes {levels}")
        zero_centered_blocks.append(levels - levels.mean())
    return np.concatenate(zero_centered_blocks)


def partworths_from_beta_table(
    beta_df: pd.DataFrame,
    column: str,
    layouts: Sequence[RegressionLayout],
) -> np.ndarray:
    """Zero-centered part-worths from an Exp1 beta table (index = term label) for one slope column.

    Args:
        beta_df: Exp1 cached beta table indexed by `term`, with `human_pop_beta` (human benchmark slopes) and
            `model_pop_beta` (synthetic slopes) columns.
        column: Which slope column to use (`"human_pop_beta"` or `"model_pop_beta"`).
        layouts: Regression layouts from `build_regression_layouts`.
    """
    parts: list[np.ndarray] = []
    for layout in layouts:
        attribute_slopes = [
            np.array([float(beta_df.loc[term, column]) for term in terms], dtype=np.float64)
            for terms in layout.attribute_slope_terms
        ]
        parts.append(zero_center_attribute_slopes(attribute_slopes, f"{layout.regression}/{column}"))
    return np.concatenate(parts)


def raw_partworth_mse(partworths: np.ndarray, reference_partworths: np.ndarray) -> float:
    """Mean squared difference (1/P) * ||partworths - reference_partworths||^2 in raw zero-centered units.

    Used inside Empirical Bayes estimation (for D^2) and raw jackknife calibration checks so full-sample
    sigma_{y,g} never enters estimation.
    """
    if partworths.shape != reference_partworths.shape or partworths.ndim != 1:
        raise ValueError(
            f"Shape mismatch in raw_partworth_mse: {partworths.shape} vs {reference_partworths.shape}"
        )
    return float(np.mean((partworths - reference_partworths) ** 2))


def mse_beta(
    partworths: np.ndarray,
    reference_partworths: np.ndarray,
    sigma_y: np.ndarray,
) -> float:
    """Paper's `@eq-eval-mse` (Exp1 `zc_cohen_d_mse`): (1/P) * ||(partworths - reference) / sigma_y||^2.

    Used strictly for post-hoc evaluation against the full-sample human benchmark. `sigma_y` is the length-P
    vector of per-regression full-sample human outcome standard deviations (`ddof=0`).
    """
    if partworths.shape != reference_partworths.shape or partworths.ndim != 1:
        raise ValueError(f"Shape mismatch in mse_beta: {partworths.shape} vs {reference_partworths.shape}")
    if sigma_y.shape != partworths.shape:
        raise ValueError(f"Shape mismatch for sigma_y in mse_beta: {sigma_y.shape} vs {partworths.shape}")
    if not np.all(np.isfinite(sigma_y)) or np.any(sigma_y <= 0.0):
        raise ValueError("sigma_y must be strictly positive and finite in mse_beta")
    standardized_diff = (partworths - reference_partworths) / sigma_y
    return float(np.mean(standardized_diff**2))


# ---------------------------------------------------------------- respondent-level OLS


class PilotOLS:
    """Fast OLS on any respondent subset via precomputed per-respondent sufficient statistics.

    For every regression g and respondent i, stores X_i^T X_i and X_i^T o_i so that OLS on a subset S is
    solve(sum_{i in S} X_i^T X_i, sum_{i in S} X_i^T o_i). Stratified leave-one-out (JKn) replicates drop
    one respondent from stratum h and upweight the remaining n_h - 1 respondents in that stratum by
    n_h / (n_h - 1).
    """

    def __init__(self, regression_rows: pd.DataFrame, layouts: Sequence[RegressionLayout]) -> None:
        """
        Args:
            regression_rows: Exp1 regression rows (`Study.regression_rows(choice_df)`) with columns `CASEID`,
                `group` (regression g), every design column, and `y` (human outcome o^(g)).
            layouts: Regression layouts from `build_regression_layouts`.
        """
        for required in ("CASEID", "group", "y"):
            if required not in regression_rows.columns:
                raise KeyError(f"regression_rows is missing required column {required!r}")
        self.layouts = tuple(layouts)
        self.respondent_ids: tuple[str, ...] = tuple(sorted(regression_rows["CASEID"].astype(str).unique()))
        self.num_respondents = len(self.respondent_ids)
        index_by_id = {cid: idx for idx, cid in enumerate(self.respondent_ids)}

        # Per regression: arrays of shape (N, dim, dim) and (N, dim); respondents absent from a regression stay 0
        self.xtx_by_regression: dict[str, np.ndarray] = {}
        self.xto_by_regression: dict[str, np.ndarray] = {}
        self.sigma_y_by_regression: dict[str, float] = {}
        sigma_y_parts: list[np.ndarray] = []
        for layout in self.layouts:
            regression_rows_g = regression_rows.loc[regression_rows["group"] == layout.regression]
            if regression_rows_g.empty:
                raise ValueError(f"No regression rows for regression {layout.regression!r}")
            design = regression_rows_g[list(layout.design_columns)].to_numpy(dtype=np.float64)
            outcomes = regression_rows_g["y"].to_numpy(dtype=np.float64)
            sigma_y_g = float(np.std(outcomes, ddof=0))
            if not np.isfinite(sigma_y_g) or sigma_y_g <= 0.0:
                raise ValueError(f"Non-positive human outcome SD sigma_y={sigma_y_g} in {layout.regression!r}")
            self.sigma_y_by_regression[layout.regression] = sigma_y_g
            num_levels_g = sum(len(cols) + 1 for cols in layout.attribute_slope_columns)
            sigma_y_parts.append(np.full(num_levels_g, sigma_y_g, dtype=np.float64))

            respondent_idx = np.array(
                [index_by_id[cid] for cid in regression_rows_g["CASEID"].astype(str)], dtype=np.int64
            )
            dim = design.shape[1]
            xtx = np.zeros((self.num_respondents, dim, dim), dtype=np.float64)
            xto = np.zeros((self.num_respondents, dim), dtype=np.float64)
            # Accumulate each row's outer product into its respondent's slot
            np.add.at(xtx, respondent_idx, design[:, :, None] * design[:, None, :])
            np.add.at(xto, respondent_idx, design * outcomes[:, None])
            self.xtx_by_regression[layout.regression] = xtx
            self.xto_by_regression[layout.regression] = xto

        # Human benchmark: OLS on all N respondents (raw zero-centered); partworth_sigma_y is for evaluation only
        self.human_benchmark_partworths = self.partworths_from_sums(
            {g: xtx.sum(axis=0) for g, xtx in self.xtx_by_regression.items()},
            {g: xto.sum(axis=0) for g, xto in self.xto_by_regression.items()},
        )
        self.num_partworths = len(self.human_benchmark_partworths)
        self.partworth_sigma_y = np.concatenate(sigma_y_parts)
        if self.partworth_sigma_y.shape != (self.num_partworths,):
            raise AssertionError(
                f"partworth_sigma_y shape {self.partworth_sigma_y.shape} != ({self.num_partworths},)"
            )

    def respondent_index(self, respondent_ids: Sequence[str]) -> np.ndarray:
        """Map CASEIDs to row indices of the sufficient-statistic arrays (fails on unknown ids)."""
        index_by_id = {cid: idx for idx, cid in enumerate(self.respondent_ids)}
        return np.array([index_by_id[str(cid)] for cid in respondent_ids], dtype=np.int64)

    def partworths_from_sums(
        self,
        xtx_sum_by_regression: Mapping[str, np.ndarray],
        xto_sum_by_regression: Mapping[str, np.ndarray],
    ) -> np.ndarray:
        """Solve OLS per regression from summed sufficient statistics and return zero-centered part-worths."""
        parts: list[np.ndarray] = []
        for layout in self.layouts:
            xtx_sum = xtx_sum_by_regression[layout.regression]
            if np.linalg.matrix_rank(xtx_sum) < xtx_sum.shape[0]:
                raise np.linalg.LinAlgError(f"Rank-deficient OLS design in {layout.regression}")
            coefficients = np.linalg.solve(xtx_sum, xto_sum_by_regression[layout.regression])
            attribute_slopes = [coefficients[list(columns)] for columns in layout.attribute_slope_columns]
            parts.append(zero_center_attribute_slopes(attribute_slopes, layout.regression))
        return np.concatenate(parts)

    def pilot_partworths_and_jackknife(
        self,
        pilot_by_stratum: Mapping[Any, np.ndarray],
        stratum_sizes: Mapping[Any, int],
    ) -> tuple[np.ndarray, float]:
        """Pilot part-worths on S_n and the stratified delete-1 jackknife (JKn) estimate V_hat_n of their MSE_beta.

        For each stratum h and deleted respondent i in S_h, the replicate keeps all other strata at weight 1
        and upweights the remaining n_h - 1 respondents in stratum h by n_h / (n_h - 1), preserving stratum
        weights in regressions that pool covariates across strata.

        Args:
            pilot_by_stratum: `{stratum: respondent indices drawn in that stratum}` (at least 2 per stratum).
            stratum_sizes: `{stratum: population size N_h}`.

        Returns:
            `(pilot part-worths, V_hat_n)` with
            V_hat_n = sum_h (1 - n_h/N_h) * (n_h - 1)/n_h * sum_{i in S_h} mean((pw_(-i) - mean_h pw_(-i))^2).
        """
        all_idx = np.concatenate(list(pilot_by_stratum.values()))
        xtx_sum = {g: xtx[all_idx].sum(axis=0) for g, xtx in self.xtx_by_regression.items()}
        xto_sum = {g: xto[all_idx].sum(axis=0) for g, xto in self.xto_by_regression.items()}
        pilot_partworths = self.partworths_from_sums(xtx_sum, xto_sum)

        v_hat = 0.0
        for stratum, stratum_idx in pilot_by_stratum.items():
            n_h = len(stratum_idx)
            if n_h < 2:
                raise ValueError(f"Stratum {stratum!r} needs >= 2 pilot respondents for the jackknife, got {n_h}")
            # Split sufficient statistics into stratum h vs. all other strata so JKn upweights remaining n_h - 1 units
            stratum_xtx = {g: self.xtx_by_regression[g][stratum_idx].sum(axis=0) for g in xtx_sum}
            stratum_xto = {g: self.xto_by_regression[g][stratum_idx].sum(axis=0) for g in xto_sum}
            other_strata_xtx = {g: xtx_sum[g] - stratum_xtx[g] for g in xtx_sum}
            other_strata_xto = {g: xto_sum[g] - stratum_xto[g] for g in xto_sum}
            stratum_reweight = n_h / (n_h - 1.0)

            leave_one_out = np.empty((n_h, self.num_partworths), dtype=np.float64)
            for j, respondent in enumerate(stratum_idx):
                loo_xtx = {
                    g: other_strata_xtx[g] + stratum_reweight * (stratum_xtx[g] - self.xtx_by_regression[g][respondent])
                    for g in xtx_sum
                }
                loo_xto = {
                    g: other_strata_xto[g] + stratum_reweight * (stratum_xto[g] - self.xto_by_regression[g][respondent])
                    for g in xto_sum
                }
                leave_one_out[j] = self.partworths_from_sums(loo_xtx, loo_xto)
            centered = leave_one_out - leave_one_out.mean(axis=0)
            finite_population_correction = 1.0 - n_h / stratum_sizes[stratum]
            v_hat += (
                finite_population_correction
                * ((n_h - 1.0) / n_h)
                * float(np.sum(np.mean(centered**2, axis=1)))
            )
        return pilot_partworths, float(v_hat)


def synthetic_partworths_from_cached_betas(
    beta_df: pd.DataFrame,
    layouts: Sequence[RegressionLayout],
    human_benchmark_partworths: np.ndarray,
    *,
    context: str,
    tolerance: float = 1e-9,
) -> np.ndarray:
    """Zero-centered synthetic part-worths from an Exp1 cached beta table, after checking its human slopes.

    The cached `human_pop_beta` column must reproduce `human_benchmark_partworths` (our own full-sample OLS)
    within `tolerance`; otherwise the cache was built on different human data and the comparison is invalid.
    """
    human_check = partworths_from_beta_table(beta_df, "human_pop_beta", layouts)
    max_difference = float(np.max(np.abs(human_check - human_benchmark_partworths)))
    if max_difference >= tolerance:
        raise AssertionError(
            f"{context}: cached human slopes differ from the full-sample OLS benchmark (max |diff| = {max_difference:.3e})"
        )
    return partworths_from_beta_table(beta_df, "model_pop_beta", layouts)


# ---------------------------------------------------------------- pilot draws and EB combination


def eb_combination(
    synthetic_partworths: np.ndarray,
    pilot_partworths: np.ndarray,
    v_hat: float,
) -> tuple[np.ndarray, float]:
    """Positive-part Empirical Bayes combination of fixed synthetic part-worths with the pilot part-worths.

    Operates strictly in raw zero-centered units (never uses full-sample sigma_{y,g}). Returns
    `(EB part-worths, lambda_hat)`, where `lambda_hat` is the weight on the human pilot.
    """
    if not np.isfinite(v_hat) or v_hat < 0.0:
        raise ValueError(f"v_hat must be finite and non-negative, got {v_hat}")
    d_squared = raw_partworth_mse(pilot_partworths, synthetic_partworths)
    bias_squared_hat = max(d_squared - v_hat, 0.0)
    denominator = bias_squared_hat + v_hat
    pilot_weight = 0.0 if denominator <= 0.0 else bias_squared_hat / denominator
    return (1.0 - pilot_weight) * synthetic_partworths + pilot_weight * pilot_partworths, float(pilot_weight)


def draw_pilots(
    pilot_ols: PilotOLS,
    respondent_stratum: pd.Series,
    *,
    n_grid: Sequence[int],
    n_draws: int,
    seed: int,
) -> dict[int, dict[str, Any]]:
    """Draw `n_draws` stratified human pilot samples S_n per n (equal n/H per stratum, without replacement).

    The same draws are reused for every model so that comparisons are paired.

    Args:
        pilot_ols: Precomputed `PilotOLS`.
        respondent_stratum: Series indexed by CASEID giving each respondent's stratum (one constant value for
            simple random sampling).
        n_grid: Pilot sizes; each must be divisible by the number of strata.
        n_draws: Number of random pilots per n.
        seed: Seed of the single NumPy generator used for all draws.

    Returns:
        `{n: {"pilot_partworths": [P-vectors], "v_hats": [floats], "human_only_mse_beta": array(n_draws)}}`.
    """
    stratum_by_id = respondent_stratum.copy()
    stratum_by_id.index = stratum_by_id.index.astype(str)
    missing = set(pilot_ols.respondent_ids) - set(stratum_by_id.index)
    if missing:
        raise KeyError(f"{len(missing)} respondents have no stratum (e.g. {sorted(missing)[:3]})")
    stratum_keys = sorted(stratum_by_id.unique().tolist())
    members_by_stratum = {
        key: pilot_ols.respondent_index(stratum_by_id.index[stratum_by_id == key].tolist())
        for key in stratum_keys
    }
    stratum_sizes = {key: len(members) for key, members in members_by_stratum.items()}

    rng = np.random.default_rng(seed)
    draws_by_n: dict[int, dict[str, Any]] = {}
    for n in n_grid:
        if n % len(stratum_keys) != 0:
            raise ValueError(f"Pilot size n={n} must be divisible by {len(stratum_keys)} strata")
        per_stratum = n // len(stratum_keys)
        pilot_partworths_list: list[np.ndarray] = []
        v_hats: list[float] = []
        human_only_mse: list[float] = []
        for _ in range(n_draws):
            pilot_by_stratum = {
                key: rng.choice(members_by_stratum[key], size=per_stratum, replace=False) for key in stratum_keys
            }
            pilot_partworths, v_hat = pilot_ols.pilot_partworths_and_jackknife(pilot_by_stratum, stratum_sizes)
            pilot_partworths_list.append(pilot_partworths)
            v_hats.append(v_hat)
            human_only_mse.append(
                mse_beta(pilot_partworths, pilot_ols.human_benchmark_partworths, pilot_ols.partworth_sigma_y)
            )
        draws_by_n[int(n)] = {
            "pilot_partworths": pilot_partworths_list,
            "v_hats": v_hats,
            "human_only_mse_beta": np.asarray(human_only_mse, dtype=np.float64),
        }
    return draws_by_n


def compare_synthetic_priors(
    pilot_draws: Mapping[int, Mapping[str, Any]],
    human_benchmark_partworths: np.ndarray,
    off_the_shelf_partworths: np.ndarray,
    choice_trained_partworths: np.ndarray,
    sigma_y: np.ndarray,
) -> pd.DataFrame:
    """Mean `@eq-eval-mse` of human-only, off-the-shelf + pilot (EB), and choice-trained + pilot (EB) per n.

    EB weights and combinations are computed strictly in raw zero-centered units without `sigma_y`; `sigma_y`
    enters only when scoring each arm against `human_benchmark_partworths` via `mse_beta`. Returns one row per
    n with mean MSE_beta, % reductions, the draw-level win rate of choice-trained over off-the-shelf, and the
    mean pilot weight lambda_hat for each synthetic prior.
    """
    rows: list[dict[str, float]] = []
    for n, draw in pilot_draws.items():
        off_the_shelf_mse: list[float] = []
        choice_trained_mse: list[float] = []
        off_the_shelf_weights: list[float] = []
        choice_trained_weights: list[float] = []
        for pilot_partworths, v_hat in zip(draw["pilot_partworths"], draw["v_hats"], strict=True):
            off_the_shelf_eb, off_the_shelf_weight = eb_combination(off_the_shelf_partworths, pilot_partworths, v_hat)
            choice_trained_eb, choice_trained_weight = eb_combination(
                choice_trained_partworths, pilot_partworths, v_hat
            )
            off_the_shelf_mse.append(mse_beta(off_the_shelf_eb, human_benchmark_partworths, sigma_y))
            choice_trained_mse.append(mse_beta(choice_trained_eb, human_benchmark_partworths, sigma_y))
            off_the_shelf_weights.append(off_the_shelf_weight)
            choice_trained_weights.append(choice_trained_weight)

        off_the_shelf_array = np.asarray(off_the_shelf_mse, dtype=np.float64)
        choice_trained_array = np.asarray(choice_trained_mse, dtype=np.float64)
        human_only_mean = float(draw["human_only_mse_beta"].mean())
        off_the_shelf_mean = float(off_the_shelf_array.mean())
        choice_trained_mean = float(choice_trained_array.mean())
        rows.append(
            {
                "n": int(n),
                "Human-only": human_only_mean,
                "Off-the-shelf + pilot (EB)": off_the_shelf_mean,
                "Off-the-shelf vs. human-only (%)": (1.0 - off_the_shelf_mean / human_only_mean) * 100.0,
                "Choice-trained + pilot (EB)": choice_trained_mean,
                "Choice-trained vs. human-only (%)": (1.0 - choice_trained_mean / human_only_mean) * 100.0,
                "Choice-trained vs. off-the-shelf (%)": (1.0 - choice_trained_mean / off_the_shelf_mean) * 100.0,
                "Choice-trained wins vs. off-the-shelf (%)": float(
                    np.mean(choice_trained_array < off_the_shelf_array)
                )
                * 100.0,
                "Mean pilot weight, off-the-shelf": float(np.mean(off_the_shelf_weights)),
                "Mean pilot weight, choice-trained": float(np.mean(choice_trained_weights)),
            }
        )
    return pd.DataFrame(rows)


def style_comparison_table(comparison_df: pd.DataFrame, caption: str):
    """Format the `compare_synthetic_priors` table for notebook display."""
    formats = {col: "{:+.1f}%" for col in comparison_df.columns if col.endswith("(%)")}
    formats["Choice-trained wins vs. off-the-shelf (%)"] = "{:.1f}%"
    for col in ("Human-only", "Off-the-shelf + pilot (EB)", "Choice-trained + pilot (EB)"):
        formats[col] = "{:.4g}"
    for col in comparison_df.columns:
        if col.startswith("Mean pilot weight"):
            formats[col] = "{:.2f}"
        if col.endswith("alone (n = 0)"):
            formats[col] = "{:.4g}"
    formats["n"] = "{:d}"
    return comparison_df.style.hide(axis="index").format(formats).set_caption(caption)


def plot_comparison(
    comparison_df: pd.DataFrame,
    *,
    off_the_shelf_alone_mse: float,
    choice_trained_alone_mse: float,
    title: str,
):
    """Two panels: mean MSE_beta vs. pilot size (with n = 0 reference lines) and % reduction vs. human-only."""
    color_human = "#4A4A4A"
    color_off_the_shelf = "#C47A3C"
    color_choice_trained = "#1B365D"
    x_positions = np.arange(len(comparison_df), dtype=np.float64)
    n_labels = [str(n) for n in comparison_df["n"]]

    fig, (ax_mse, ax_reduction) = plt.subplots(1, 2, figsize=(12.2, 4.3))

    # Left: mean MSE_beta per arm, dotted lines for each synthetic prior alone (n = 0)
    ax_mse.plot(
        x_positions, comparison_df["Human-only"], marker="o", linewidth=2.2, color=color_human,
        label="Human-only pilot",
    )
    ax_mse.plot(
        x_positions, comparison_df["Off-the-shelf + pilot (EB)"], marker="s", linewidth=2.2,
        color=color_off_the_shelf, label=f"Off-the-shelf + pilot (EB)  [n=0: {off_the_shelf_alone_mse:.3g}]",
    )
    ax_mse.plot(
        x_positions, comparison_df["Choice-trained + pilot (EB)"], marker="^", linewidth=2.4,
        color=color_choice_trained, label=f"Choice-trained + pilot (EB)  [n=0: {choice_trained_alone_mse:.3g}]",
    )
    ax_mse.axhline(off_the_shelf_alone_mse, color=color_off_the_shelf, linestyle=":", linewidth=1.3)
    ax_mse.axhline(choice_trained_alone_mse, color=color_choice_trained, linestyle=":", linewidth=1.3)
    ax_mse.set_xticks(x_positions, n_labels)
    ax_mse.set_ylim(bottom=0.0)
    ax_mse.set_xlabel("Human pilot sample size (n respondents)")
    ax_mse.set_ylabel(r"Standardized part-worth MSE ($\mathrm{MSE}_\beta$)")
    ax_mse.set_title(f"{title}: MSE vs. pilot size")
    ax_mse.grid(axis="y", linestyle="--", alpha=0.35)
    ax_mse.legend(frameon=True, fontsize=8.8, loc="upper right")

    # Right: % MSE_beta reduction relative to the human-only pilot
    bar_width = 0.36
    ax_reduction.bar(
        x_positions - bar_width / 2, comparison_df["Off-the-shelf vs. human-only (%)"], width=bar_width,
        color=color_off_the_shelf, label="Off-the-shelf + pilot (EB)",
    )
    ax_reduction.bar(
        x_positions + bar_width / 2, comparison_df["Choice-trained vs. human-only (%)"], width=bar_width,
        color=color_choice_trained, label="Choice-trained + pilot (EB)",
    )
    ax_reduction.axhline(0.0, color="#666666", linewidth=0.9)
    ax_reduction.set_xticks(x_positions, n_labels)
    ax_reduction.set_xlabel("Human pilot sample size (n respondents)")
    ax_reduction.set_ylabel("MSE reduction vs. human-only pilot (%)")
    ax_reduction.set_title(f"{title}: reduction vs. human-only")
    ax_reduction.grid(axis="y", linestyle="--", alpha=0.35)
    ax_reduction.legend(frameon=True, fontsize=8.8, loc="upper right")

    fig.tight_layout()
    return fig
