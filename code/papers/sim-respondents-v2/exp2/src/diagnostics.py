"""Read-only, strictly paired diagnostic tables and plots for inspecting fitted Experiment 2 models.

Every comparison is strictly paired on the exact same fixed `recruited_ids` (`S_n`) and
`unrecruited_ids` (`U_n`) respondent partition—zero Monte Carlo resampling is mixed into comparisons.
"""

from __future__ import annotations

from collections.abc import Collection

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from .ols import (
    DesignBundle,
    attach_predictions_df,
    evaluate_split_metrics,
    fit_ols_slopes,
    normalize_partworths,
    normalized_mse,
    raw_slope_table,
    task_probs_to_ols_outcomes,
)


def style_best_per_row(
    dataframe: pd.DataFrame,
    compare_columns: list[str],
    caption: str,
    *,
    lower_is_better: bool = True,
    fmt: str = "{:.4f}",
):
    """Highlight the best cell per row across `compare_columns` in light green."""
    missing = [col for col in compare_columns if col not in dataframe.columns]
    if missing:
        raise KeyError(f"compare_columns missing from dataframe: {missing}")

    def _highlight_row(row: pd.Series) -> list[str]:
        values = row[compare_columns].astype(float)
        if not values.notna().any():
            return [""] * len(row)
        best_col = values.idxmin() if lower_is_better else values.idxmax()
        return [
            "background-color: #d4edda; color: #155724; font-weight: bold" if col == best_col else ""
            for col in row.index
        ]

    format_map = {col: fmt for col in compare_columns}
    return dataframe.style.apply(_highlight_row, axis=1).format(format_map, na_rep="-").set_caption(caption)


def compare_regimes_table(
    design: DesignBundle,
    choice_df: pd.DataFrame,
    recruited_ids: Collection[str],
    probs_by_regime: dict[str, np.ndarray],
) -> pd.DataFrame:
    """Build a strictly paired summary DataFrame comparing multiple regimes on one fixed `(S_n, U_n)` split."""
    if not probs_by_regime:
        raise ValueError("probs_by_regime must be non-empty")

    rows: list[dict] = []
    for regime_name, task_probs in probs_by_regime.items():
        metrics = evaluate_split_metrics(design, choice_df, recruited_ids, task_probs)
        rows.append({"regime": regime_name, **metrics})
    return pd.DataFrame(rows)


def compare_partworths_table(
    design: DesignBundle,
    probs_by_regime: dict[str, np.ndarray],
    *,
    normalize: bool = True,
    recruited_ids: Collection[str] | None = None,
) -> pd.DataFrame:
    """Compare human benchmark, optional recruited-human OLS, and model regimes level-by-level.

    Args:
        design: Precomputed `DesignBundle` for the study.
        probs_by_regime: Mapping `{regime_label: task_probabilities}` aligned with `design`.
        normalize: If `True`, report Option A normalized part-worths; if `False`, report unnormalized
            raw OLS probability-point slopes (with reference levels at `0.0`).
        recruited_ids: Optional fixed set of recruited respondent IDs; when provided, adds a
            `recruited_humans` column showing the OLS estimates on `S_n` alone.
    """
    if not probs_by_regime:
        raise ValueError("probs_by_regime must be non-empty")

    def _estimate_vector(design_matrix: np.ndarray, outcomes: np.ndarray) -> np.ndarray:
        raw_slopes = fit_ols_slopes(design_matrix, outcomes)
        if normalize:
            return normalize_partworths(raw_slopes, design.attributes)
        # Expand raw slopes by prepending 0.0 for each attribute's omitted reference level
        blocks = []
        cursor = 0
        for attr in design.attributes:
            num_non_ref = attr.num_levels - 1
            blocks.append(np.concatenate(([0.0], raw_slopes[cursor : cursor + num_non_ref])))
            cursor += num_non_ref
        return np.concatenate(blocks)

    human_full = _estimate_vector(design.design_matrix, design.human_outcomes)
    columns: dict[str, object] = {
        "attribute": [attr.attribute_name for attr in design.attributes for _ in attr.all_labels],
        "level": list(design.level_names),
        "human_full_benchmark": human_full,
    }

    if recruited_ids is not None and len(recruited_ids) > 0:
        recruited_mask = np.isin(design.row_respondent_ids, [str(rid) for rid in recruited_ids])
        columns["recruited_humans"] = _estimate_vector(
            design.design_matrix[recruited_mask], design.human_outcomes[recruited_mask]
        )

    for regime_name, task_probs in probs_by_regime.items():
        outcomes = task_probs_to_ols_outcomes(task_probs, design)
        regime_vec = _estimate_vector(design.design_matrix, outcomes)
        columns[regime_name] = regime_vec
        columns[f"abs_err_{regime_name}"] = np.abs(regime_vec - human_full)

    return pd.DataFrame(columns)


def compare_calibration_table(
    choice_df: pd.DataFrame,
    unrecruited_ids: Collection[str],
    probs_by_regime: dict[str, np.ndarray],
) -> pd.DataFrame:
    """Inspect out-of-sample (`U_n`) predicted probability calibration, spread, sharpness, and accuracy."""
    unrecruited_set = {str(rid) for rid in unrecruited_ids}
    unrecruited_mask = choice_df["CASEID"].astype(str).isin(unrecruited_set).to_numpy()
    if not unrecruited_mask.any():
        raise ValueError("unrecruited_ids matched zero rows in choice_df")

    human_one_hot = np.stack(choice_df.loc[unrecruited_mask, "one_hot"].to_numpy())
    human_positive_rate = float(human_one_hot[:, 0].mean())

    rows: list[dict] = []
    for regime_name, task_probs in probs_by_regime.items():
        preds_df = attach_predictions_df(choice_df, task_probs)
        sub = preds_df.loc[unrecruited_mask]
        p_choose = sub["prob_opt_0"].to_numpy(dtype=np.float64)
        rows.append(
            {
                "regime": regime_name,
                "human_choose_rate": human_positive_rate,
                "mean_pred_prob": float(p_choose.mean()),
                "std_pred_prob": float(p_choose.std()),
                "p10": float(np.percentile(p_choose, 10)),
                "p50": float(np.percentile(p_choose, 50)),
                "p90": float(np.percentile(p_choose, 90)),
                "pct_extreme_lt05_or_gt95": float(100.0 * np.mean((p_choose < 0.05) | (p_choose > 0.95))),
                "binary_accuracy": float((sub["pred_choice_idx"] == sub["true_choice_idx"]).mean()),
                "heldout_model_ce_nats": float(sub["task_ce_nats"].mean()),
            }
        )
    return pd.DataFrame(rows)


def plot_partworth_comparison(
    design: DesignBundle,
    probs_by_regime: dict[str, np.ndarray],
    *,
    recruited_ids: Collection[str] | None = None,
    normalize: bool = True,
    title: str = "Vaccines 2021 part-worth comparison",
) -> plt.Figure:
    """Plot full human benchmark, optional recruited-human OLS, and model regimes across all attribute levels."""
    table_df = compare_partworths_table(
        design, probs_by_regime, normalize=normalize, recruited_ids=recruited_ids
    )
    human_vec = table_df["human_full_benchmark"].to_numpy()
    y_positions = np.arange(len(table_df))

    fig, ax = plt.subplots(figsize=(10.5, 6.5))
    ax.axvline(0.0, color="lightgray", linewidth=1, zorder=1)
    ax.scatter(human_vec, y_positions, color="black", s=75, zorder=6, label="Human full benchmark (N=1,096)")

    if "recruited_humans" in table_df.columns:
        rec_vec = table_df["recruited_humans"].to_numpy()
        rec_mse = normalized_mse(rec_vec, human_vec)
        ax.scatter(
            rec_vec,
            y_positions,
            color="dimgray",
            marker="o",
            facecolors="none",
            linewidths=1.5,
            s=75,
            zorder=5,
            label=f"Recruited humans only (n={len(recruited_ids)}, MSE={rec_mse:.4f})",
        )

    markers = ("x", "s", "D", "^", "v", "P")
    colors = ("tab:red", "tab:blue", "tab:purple", "tab:green", "tab:orange", "tab:brown")
    for idx, regime_name in enumerate(probs_by_regime):
        vec = table_df[regime_name].to_numpy()
        mse = normalized_mse(vec, human_vec)
        ax.scatter(
            vec,
            y_positions,
            color=colors[idx % len(colors)],
            marker=markers[idx % len(markers)],
            s=60,
            alpha=0.88,
            zorder=4,
            label=f"{regime_name} (MSE={mse:.4f})",
        )

    ax.set_yticks(y_positions)
    ax.set_yticklabels(table_df["level"])
    ax.invert_yaxis()
    ax.set_xlabel("Option A normalized part-worth" if normalize else "Raw OLS slope (probability points)")
    ax.set_title(title)
    ax.legend(loc="lower right")
    ax.grid(axis="x", alpha=0.3)
    plt.tight_layout()
    return fig


def plot_probability_distributions(
    choice_df: pd.DataFrame,
    unrecruited_ids: Collection[str],
    probs_by_regime: dict[str, np.ndarray],
    *,
    title: str = "Predicted P(choose vaccine) distribution on unseen respondents (U_n)",
) -> plt.Figure:
    """Plot histograms of predicted choice probabilities on unseen respondents `U_n` for each regime."""
    unrecruited_set = {str(rid) for rid in unrecruited_ids}
    unrecruited_mask = choice_df["CASEID"].astype(str).isin(unrecruited_set).to_numpy()
    human_rate = float(np.stack(choice_df.loc[unrecruited_mask, "one_hot"].to_numpy())[:, 0].mean())

    num_regimes = len(probs_by_regime)
    fig, axes = plt.subplots(1, num_regimes, figsize=(4.5 * num_regimes, 3.6), sharey=True)
    if num_regimes == 1:
        axes = [axes]

    bins = np.linspace(0.0, 1.0, 26)
    for ax, (regime_name, task_probs) in zip(axes, probs_by_regime.items(), strict=True):
        p_choose = np.asarray(task_probs, dtype=np.float64)[unrecruited_mask, 0]
        ax.hist(p_choose, bins=bins, color="tab:blue", alpha=0.75, edgecolor="white")
        ax.axvline(human_rate, color="black", linestyle="--", label=f"Human rate ({human_rate:.2f})")
        ax.axvline(float(p_choose.mean()), color="tab:red", linestyle=":", label=f"Model mean ({p_choose.mean():.2f})")
        ax.set_xlim(0.0, 1.0)
        ax.set_xlabel("Predicted P(choose vaccine)")
        ax.set_title(regime_name)
        ax.legend(fontsize=8)
        ax.grid(alpha=0.3)
    axes[0].set_ylabel("Unseen tasks count")
    fig.suptitle(title, y=1.02)
    plt.tight_layout()
    return fig


def plot_sweep_learning_curves(sweep_summary_df: pd.DataFrame) -> plt.Figure:
    """Plot strictly paired 2x2 learning curves across `n` (no Monte Carlo curve mixed in)."""
    ns = sweep_summary_df["n"].to_numpy()
    fig, axes = plt.subplots(2, 2, figsize=(13, 9))

    # Top-left: Hybrid MSE vs. paired Human-only MSE (exact same n respondents)
    ax = axes[0, 0]
    ax.plot(ns, sweep_summary_df["human_only_mse"], color="black", linestyle="--", marker="o", label="Human only (same n respondents)")
    ax.plot(ns, sweep_summary_df["off_the_shelf_hybrid_mse"], color="tab:red", marker="x", label="Off-the-shelf")
    ax.plot(ns, sweep_summary_df["ensemble_hybrid_mse"], color="tab:blue", marker="s", label="Sync-Best Ensemble")
    ax.plot(ns, sweep_summary_df["refit_hybrid_mse"], color="tab:purple", marker="D", label="Single Refit")
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xlabel("Recruited human respondents (n)")
    ax.set_ylabel("Hybrid MSE (log scale)")
    ax.set_title("1. Hybrid MSE vs. Human-only MSE (paired on exact same n)")
    ax.legend()
    ax.grid(alpha=0.3)

    # Top-right: Held-out Model MSE on unseen U_n
    ax = axes[0, 1]
    ax.plot(ns, sweep_summary_df["human_only_mse"], color="black", linestyle="--", marker="o", alpha=0.5, label="Human only (same n)")
    ax.plot(ns, sweep_summary_df["off_the_shelf_heldout_model_mse"], color="tab:red", marker="x", label="Off-the-shelf")
    ax.plot(ns, sweep_summary_df["ensemble_heldout_model_mse"], color="tab:blue", marker="s", label="Sync-Best Ensemble")
    ax.plot(ns, sweep_summary_df["refit_heldout_model_mse"], color="tab:purple", marker="D", label="Single Refit")
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xlabel("Recruited human respondents (n)")
    ax.set_ylabel("Held-out Model MSE on U_n (log scale)")
    ax.set_title("2. Out-of-sample synthetic part-worth recovery (U_n)")
    ax.legend()
    ax.grid(alpha=0.3)

    # Bottom-left: Held-out Model CE (nats) on unseen U_n
    ax = axes[1, 0]
    ax.axhline(np.log(2.0), color="gray", linestyle=":", label="Random binary (0.693 nats)")
    ax.plot(ns, sweep_summary_df["off_the_shelf_heldout_model_ce_nats"], color="tab:red", marker="x", label="Off-the-shelf")
    ax.plot(ns, sweep_summary_df["ensemble_heldout_model_ce_nats"], color="tab:blue", marker="s", label="Sync-Best Ensemble")
    ax.plot(ns, sweep_summary_df["refit_heldout_model_ce_nats"], color="tab:purple", marker="D", label="Single Refit")
    ax.set_xscale("log")
    ax.set_xlabel("Recruited human respondents (n)")
    ax.set_ylabel("Cross-entropy on U_n (nats)")
    ax.set_title("3. Out-of-sample choice probability calibration (U_n)")
    ax.legend()
    ax.grid(alpha=0.3)

    # Bottom-right: In-sample (S_n) vs. out-of-sample (U_n) model MSE for Ensemble & Refit
    ax = axes[1, 1]
    ax.plot(ns, sweep_summary_df["ensemble_recruited_model_mse"], color="tab:blue", linestyle="--", marker="o", alpha=0.7, label="Ensemble in-sample (S_n)")
    ax.plot(ns, sweep_summary_df["ensemble_heldout_model_mse"], color="tab:blue", marker="s", label="Ensemble held-out (U_n)")
    ax.plot(ns, sweep_summary_df["refit_recruited_model_mse"], color="tab:purple", linestyle="--", marker="o", alpha=0.7, label="Refit in-sample (S_n)")
    ax.plot(ns, sweep_summary_df["refit_heldout_model_mse"], color="tab:purple", marker="D", label="Refit held-out (U_n)")
    ax.set_xscale("log")
    ax.set_xlabel("Recruited human respondents (n)")
    ax.set_ylabel("Model part-worth MSE")
    ax.set_title("4. In-sample (S_n) vs. out-of-sample (U_n) gap")
    ax.legend()
    ax.grid(alpha=0.3)

    plt.tight_layout()
    return fig
