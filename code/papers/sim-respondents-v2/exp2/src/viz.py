"""Reusable plots, styled tables, and live cross-fold progress displays for Experiment 2.

All plotting and IPython display code lives here so notebooks stay concise and visual helpers can be
reused across single-n training runs, post-hoc inspection notebooks, and paper figures.
"""

from __future__ import annotations

from collections.abc import Callable, Collection

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from .diagnostics import compare_partworths_table, cv_history_pivot_table
from .ols import DesignBundle, normalized_mse
from .training import (
    SELECTION_METRIC_LABELS,
    SelectionMetric,
    get_cv_selection_series,
    select_best_step,
    summarize_cv_history,
)


# ---------------------------------------------------------------------------
# Styled DataFrame tables & live notebook progress display
# ---------------------------------------------------------------------------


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


def style_best_per_column(
    dataframe: pd.DataFrame,
    compare_columns: list[str],
    caption: str,
    *,
    eligible_mask: pd.Series | None = None,
    lower_is_better: bool = True,
    fmt: str = "{:.4f}",
):
    """Highlight the best cell in each column of `compare_columns` in light green."""
    missing = [col for col in compare_columns if col not in dataframe.columns]
    if missing:
        raise KeyError(f"compare_columns missing from dataframe: {missing}")

    mask = (
        pd.Series(True, index=dataframe.index)
        if eligible_mask is None
        else eligible_mask.reindex(dataframe.index).fillna(False).astype(bool)
    )

    def _highlight_col(col: pd.Series) -> list[str]:
        if col.name not in compare_columns:
            return [""] * len(col)
        eligible = col.loc[mask].astype(float).dropna()
        if eligible.empty:
            return [""] * len(col)
        best_idx = eligible.idxmin() if lower_is_better else eligible.idxmax()
        return [
            "background-color: #d4edda; color: #155724; font-weight: bold" if idx == best_idx else ""
            for idx in col.index
        ]

    format_map = {col: fmt for col in compare_columns}
    return dataframe.style.apply(_highlight_col, axis=0).format(format_map, na_rep="-").set_caption(caption)


def style_cv_progress_table(
    cv_df: pd.DataFrame,
    *,
    n_recruited: int | None = None,
    max_steps: int | None = None,
    selection_metric: SelectionMetric = "pooled_heldout_ce",
    include_fold_heldout_ce: bool = False,
    include_fold_heldout_mse: bool = False,
    include_fold_heldout_cosine: bool = False,
):
    """Render the compact step-by-step CV table with the best step under `selection_metric` highlighted in green."""
    table = cv_history_pivot_table(
        cv_df,
        include_fold_heldout_ce=include_fold_heldout_ce,
        include_fold_heldout_mse=include_fold_heldout_mse,
        include_fold_heldout_cosine=include_fold_heldout_cosine,
    )
    selection_series = get_cv_selection_series(cv_df, selection_metric)
    best_step = select_best_step(selection_series, selection_metric)
    best_val = float(selection_series.loc[best_step])
    best_epoch = float(table.loc[best_step, "epoch"])
    current_step = int(table.index.max())
    sel_label = SELECTION_METRIC_LABELS[selection_metric]

    # Secondary extrema markers: (direction_word, col_name, step, value) highlighted in light blue
    secondary_extrema: list[tuple[str, str, int, float]] = []
    if selection_metric != "pooled_heldout_ce" and "pooled held-out CE" in table.columns:
        ce_min_step = int(table["pooled held-out CE"].idxmin())
        secondary_extrema.append(
            ("min", "pooled held-out CE", ce_min_step, float(table.loc[ce_min_step, "pooled held-out CE"]))
        )
    if (
        selection_metric != "mean_fold_heldout_cosine"
        and "mean fold held-out cosine" in table.columns
        and table["mean fold held-out cosine"].notna().any()
    ):
        cos_max_step = int(table["mean fold held-out cosine"].idxmax())
        secondary_extrema.append(
            (
                "max",
                "mean fold held-out cosine",
                cos_max_step,
                float(table.loc[cos_max_step, "mean fold held-out cosine"]),
            )
        )
    if (
        selection_metric != "mean_fold_heldout_mse"
        and "mean fold held-out MSE" in table.columns
        and table["mean fold held-out MSE"].notna().any()
    ):
        ho_mse_min_step = int(table["mean fold held-out MSE"].idxmin())
        secondary_extrema.append(
            (
                "min",
                "mean fold held-out MSE",
                ho_mse_min_step,
                float(table.loc[ho_mse_min_step, "mean fold held-out MSE"]),
            )
        )
    if "pooled full MSE" in table.columns and table["pooled full MSE"].notna().any():
        full_mse_min_step = int(table["pooled full MSE"].idxmin())
        secondary_extrema.append(
            ("min", "pooled full MSE", full_mse_min_step, float(table.loc[full_mse_min_step, "pooled full MSE"]))
        )

    parts = [f"Cross-validation across folds (selecting on {sel_label})"]
    if n_recruited is not None:
        parts.append(f"n={n_recruited}")
    if max_steps is not None:
        parts.append(f"step {current_step}/{max_steps}")
    parts.append(f"best s*={best_step} ({best_epoch:.2f} ep, {sel_label}={best_val:.4f})")
    for direction, col_name, ext_step, ext_val in secondary_extrema:
        tag = " (diag.)" if col_name == "pooled full MSE" else ""
        parts.append(f"{direction} {col_name}={ext_val:.4f} at step {ext_step}{tag}")
    caption = " | ".join(parts)

    col_names = list(table.columns)

    def _highlight_best_step(row: pd.Series) -> list[str]:
        step_val = int(row.name)
        styles = (
            ["background-color: #d4edda; color: #155724; font-weight: bold"] * len(row)
            if step_val == best_step
            else [""] * len(row)
        )
        for _, col_name, ext_step, _ in secondary_extrema:
            if step_val == ext_step and step_val != best_step and col_name in col_names:
                styles[col_names.index(col_name)] = (
                    "background-color: #d1ecf1; color: #0c5460; font-weight: bold"
                )
        return styles

    format_map = {}
    for col in table.columns:
        if col == "epoch":
            format_map[col] = "{:.2f}"
        elif col == "lr":
            format_map[col] = "{:.2e}"
        elif col == "step_sec":
            format_map[col] = "{:.1f}s"
        else:
            format_map[col] = "{:.4f}"
    return table.style.apply(_highlight_best_step, axis=1).format(format_map, na_rep="-").set_caption(caption)


def make_live_cv_table_callback(
    *,
    n_recruited: int,
    max_steps: int | None = None,
    selection_metric: SelectionMetric = "pooled_heldout_ce",
    include_fold_heldout_ce: bool = False,
    include_fold_heldout_mse: bool = False,
    include_fold_heldout_cosine: bool = False,
) -> Callable[[pd.DataFrame], None]:
    """Return an `on_eval_end(cv_df)` callback that updates one styled cross-fold table in place."""
    from IPython.display import display

    display_handle = None

    def _on_eval_end(cv_df: pd.DataFrame) -> None:
        nonlocal display_handle
        styled = style_cv_progress_table(
            cv_df,
            n_recruited=n_recruited,
            max_steps=max_steps,
            selection_metric=selection_metric,
            include_fold_heldout_ce=include_fold_heldout_ce,
            include_fold_heldout_mse=include_fold_heldout_mse,
            include_fold_heldout_cosine=include_fold_heldout_cosine,
        )
        if display_handle is None:
            display_handle = display(styled, display_id=True)
        else:
            display_handle.update(styled)

    return _on_eval_end


def style_single_run_comparison_table(
    comparison_df: pd.DataFrame,
    *,
    n_recruited: int,
    best_step: int,
    best_epoch: float,
):
    """Render the paired full-sample, hybrid, and unseen-U_n error table with best estimators highlighted."""
    required = {"estimate", "kind", "full_sample_mse", "hybrid_mse", "unseen_un_mse", "unseen_un_ce_nats"}
    missing = required - set(comparison_df.columns)
    if missing:
        raise KeyError(f"comparison_df missing required columns: {sorted(missing)}")

    display_df = comparison_df.drop(columns=["kind"]).rename(
        columns={
            "estimate": "Estimate",
            "full_sample_mse": "Full-sample MSE vs. benchmark",
            "hybrid_mse": "Hybrid MSE vs. benchmark",
            "unseen_un_mse": "Part-worth MSE vs. U_n humans",
            "unseen_un_ce_nats": "Choice CE on U_n (nats)",
        }
    )
    # Exclude summary rows (Fold mean / Fold SD) from competing for the green best-estimator highlight
    eligible_mask = ~comparison_df["kind"].isin(["fold_mean", "fold_sd"])
    metric_cols = [
        "Full-sample MSE vs. benchmark",
        "Hybrid MSE vs. benchmark",
        "Part-worth MSE vs. U_n humans",
        "Choice CE on U_n (nats)",
    ]
    caption = (
        f"Paired part-worth MSE and choice CE at s* = {best_step} ({best_epoch:.2f} ep, "
        f"n = {n_recruited}; best estimator per column highlighted)"
    )
    return style_best_per_column(display_df, metric_cols, caption, eligible_mask=eligible_mask)


# ---------------------------------------------------------------------------
# Matplotlib figures
# ---------------------------------------------------------------------------


def plot_cv_curves(
    cv_df: pd.DataFrame,
    *,
    n_recruited: int,
    title: str | None = None,
    selection_metric: SelectionMetric = "pooled_heldout_ce",
) -> plt.Figure:
    """Plot held-out/train CE, optional held-out part-worth cosine/MSE on S_n, and optional diagnostic full-sample MSE."""
    pooled_heldout_ce, mean_train_ce, best_step, best_epoch, _ = summarize_cv_history(
        cv_df, selection_metric=selection_metric
    )
    sel_label = SELECTION_METRIC_LABELS[selection_metric]
    cv_pivot = cv_df.pivot(index="step", columns="fold", values="heldout_ce").sort_index()
    steps = pooled_heldout_ce.index.to_numpy(dtype=float)
    mean_epochs = cv_df.groupby("step", sort=True)["epoch"].mean()
    has_heldout_cosine = (
        "heldout_cosine" in cv_df.columns and cv_df["heldout_cosine"].notna().any()
    )
    has_heldout_mse = (
        "heldout_mse" in cv_df.columns and cv_df["heldout_mse"].notna().any()
    )
    show_ho_cosine = has_heldout_cosine and selection_metric in {
        "mean_fold_heldout_cosine",
        "pooled_heldout_ce",
    }
    show_ho_mse = has_heldout_mse and (
        selection_metric == "mean_fold_heldout_mse" or not has_heldout_cosine
    )
    has_full_mse = (
        {"full_sample_mse", "pooled_full_sample_mse"}.issubset(cv_df.columns)
        and cv_df["pooled_full_sample_mse"].notna().any()
    )

    def _attach_epoch_axis(axis: plt.Axes) -> None:
        max_step_val = float(steps.max())
        max_epoch_val = float(mean_epochs.iloc[-1])
        if max_step_val > 0 and max_epoch_val > 0:
            epochs_per_step = max_epoch_val / max_step_val
            sec_ax = axis.secondary_xaxis(
                "top",
                functions=(lambda s: s * epochs_per_step, lambda e: e / epochs_per_step),
            )
            sec_ax.set_xlabel("Equivalent epoch (data passes per fold)")

    marker = "o" if len(steps) <= 30 else None
    num_panels = 1 + int(show_ho_cosine) + int(show_ho_mse) + int(has_full_mse)
    if num_panels == 1:
        fig, ax_ce = plt.subplots(figsize=(8.6, 4.8))
        ax_ho_cos = None
        ax_ho_mse = None
        ax_full_mse = None
    else:
        fig_width = 14.4 if num_panels == 2 else 19.2
        fig, axes = plt.subplots(1, num_panels, figsize=(fig_width, 4.9))
        ax_list = list(axes)
        ax_ce = ax_list[0]
        cursor = 1
        ax_ho_cos = ax_list[cursor] if show_ho_cosine else None
        cursor += int(show_ho_cosine)
        ax_ho_mse = ax_list[cursor] if show_ho_mse else None
        cursor += int(show_ho_mse)
        ax_full_mse = ax_list[cursor] if has_full_mse else None

    for idx, fold_col in enumerate(cv_pivot.columns):
        ax_ce.plot(
            cv_pivot.index,
            cv_pivot[fold_col],
            color="tab:blue",
            alpha=0.28,
            linewidth=1.1,
            label="Held-out CE (individual fold)" if idx == 0 else None,
        )
    ax_ce.plot(
        steps,
        pooled_heldout_ce.to_numpy(),
        color="tab:blue",
        linewidth=2.4,
        marker=marker,
        markersize=4,
        label="Pooled held-out CE",
    )
    ax_ce.plot(
        steps,
        mean_train_ce.to_numpy(),
        color="tab:orange",
        linestyle="--",
        marker=marker,
        markersize=4,
        label="Mean train CE",
    )
    ax_ce.axvline(
        best_step,
        color="tab:green",
        linestyle=":",
        linewidth=1.9,
        label=f"Selected s* = {best_step} ({best_epoch:.2f} ep; {sel_label})",
    )
    if selection_metric != "pooled_heldout_ce":
        ce_min_step = int(pooled_heldout_ce.idxmin())
        ce_min_val = float(pooled_heldout_ce.loc[ce_min_step])
        ax_ce.axvline(
            ce_min_step,
            color="tab:cyan",
            linestyle="--",
            linewidth=1.5,
            label=f"Min pooled CE: {ce_min_val:.4f} (step {ce_min_step})",
        )
    ax_ce.axhline(np.log(2.0), color="black", linewidth=0.8, alpha=0.7, label="Coin flip (ln 2)")
    ax_ce.set_xlabel("Optimizer step")
    ax_ce.set_ylabel("Cross-entropy (nats)")
    ax_ce.legend(fontsize=8.5)
    ax_ce.grid(alpha=0.3)
    _attach_epoch_axis(ax_ce)

    if ax_ho_cos is not None:
        ho_cos_pivot = cv_df.pivot(index="step", columns="fold", values="heldout_cosine").sort_index()
        mean_ho_cos = cv_df.groupby("step", sort=True)["heldout_cosine"].mean()
        for idx, fold_col in enumerate(ho_cos_pivot.columns):
            if ho_cos_pivot[fold_col].notna().any():
                ax_ho_cos.plot(
                    ho_cos_pivot.index,
                    ho_cos_pivot[fold_col],
                    color="tab:purple",
                    alpha=0.18,
                    linewidth=1.0,
                    label="Held-out cosine (individual fold)" if idx == 0 else None,
                )
        ax_ho_cos.plot(
            mean_ho_cos.index.to_numpy(dtype=float),
            mean_ho_cos.to_numpy(dtype=float),
            color="tab:purple",
            linewidth=2.4,
            marker=marker,
            markersize=4,
            label="Mean fold held-out cosine",
        )

        best_cos_step = int(mean_ho_cos.idxmax())
        best_cos_val = float(mean_ho_cos.loc[best_cos_step])
        step0_ho_cos = float(mean_ho_cos.iloc[0])

        ax_ho_cos.axhline(
            step0_ho_cos,
            color="dimgray",
            linestyle="--",
            linewidth=1.1,
            alpha=0.85,
            label=f"Step 0 mean fold cosine ({step0_ho_cos:.4f})",
        )
        ax_ho_cos.axvline(
            best_step,
            color="tab:green",
            linestyle=":",
            linewidth=1.9,
            label=f"Selected s* = {best_step} ({sel_label})",
        )
        if best_cos_step != best_step:
            ax_ho_cos.axvline(
                best_cos_step,
                color="tab:cyan",
                linestyle="--",
                linewidth=1.5,
                label=f"Max mean fold cosine: {best_cos_val:.4f} (step {best_cos_step})",
            )
        ax_ho_cos.set_xlabel("Optimizer step")
        ax_ho_cos.set_ylabel("Part-worth cosine similarity (higher is better)")
        ax_ho_cos.set_title("Held-out part-worth cosine inside S_n")
        ax_ho_cos.legend(fontsize=8.5)
        ax_ho_cos.grid(alpha=0.3)
        _attach_epoch_axis(ax_ho_cos)

    if ax_ho_mse is not None:
        ho_mse_pivot = cv_df.pivot(index="step", columns="fold", values="heldout_mse").sort_index()
        mean_ho_mse = cv_df.groupby("step", sort=True)["heldout_mse"].mean()
        best_ho_step = int(mean_ho_mse.idxmin())
        best_ho_val = float(mean_ho_mse.loc[best_ho_step])
        step0_ho_mse = float(mean_ho_mse.iloc[0])

        for idx, fold_col in enumerate(ho_mse_pivot.columns):
            if ho_mse_pivot[fold_col].notna().any():
                ax_ho_mse.plot(
                    ho_mse_pivot.index,
                    ho_mse_pivot[fold_col],
                    color="tab:red",
                    alpha=0.22,
                    linewidth=1.0,
                    label="Held-out MSE (individual fold)" if idx == 0 else None,
                )
        ax_ho_mse.plot(
            mean_ho_mse.index.to_numpy(dtype=float),
            mean_ho_mse.to_numpy(dtype=float),
            color="tab:red",
            linewidth=2.4,
            marker=marker,
            markersize=4,
            label="Mean fold held-out MSE",
        )
        ax_ho_mse.axhline(
            step0_ho_mse,
            color="dimgray",
            linestyle="--",
            linewidth=1.1,
            alpha=0.85,
            label=f"Step 0 mean fold MSE ({step0_ho_mse:.4f})",
        )
        ax_ho_mse.axvline(
            best_step,
            color="tab:green",
            linestyle=":",
            linewidth=1.9,
            label=f"Selected s* = {best_step} ({sel_label})",
        )
        if best_ho_step != best_step:
            ax_ho_mse.axvline(
                best_ho_step,
                color="tab:cyan",
                linestyle="--",
                linewidth=1.5,
                label=f"Min mean fold MSE: {best_ho_val:.4f} (step {best_ho_step})",
            )
        ax_ho_mse.set_xlabel("Optimizer step")
        ax_ho_mse.set_ylabel("Part-worth MSE vs. S_n held-out humans")
        ax_ho_mse.set_title("Per-fold held-out part-worth MSE inside S_n")
        ax_ho_mse.legend(fontsize=8.5)
        ax_ho_mse.grid(alpha=0.3)
        _attach_epoch_axis(ax_ho_mse)

    if ax_full_mse is not None:
        mse_pivot = cv_df.pivot(index="step", columns="fold", values="full_sample_mse").sort_index()
        pooled_mse = cv_df.groupby("step", sort=True)["pooled_full_sample_mse"].first()
        best_mse_step = int(pooled_mse.idxmin())
        best_mse_val = float(pooled_mse.loc[best_mse_step])
        step0_mse = float(pooled_mse.iloc[0])

        for idx, fold_col in enumerate(mse_pivot.columns):
            ax_full_mse.plot(
                mse_pivot.index,
                mse_pivot[fold_col],
                color="tab:purple",
                alpha=0.28,
                linewidth=1.1,
                label="Full-sample MSE (individual fold)" if idx == 0 else None,
            )
        ax_full_mse.plot(
            pooled_mse.index.to_numpy(dtype=float),
            pooled_mse.to_numpy(dtype=float),
            color="tab:purple",
            linewidth=2.4,
            marker=marker,
            markersize=4,
            label="Pooled K-fold full-sample MSE",
        )
        ax_full_mse.axhline(
            step0_mse,
            color="dimgray",
            linestyle="--",
            linewidth=1.1,
            alpha=0.85,
            label=f"Step 0 full-sample MSE ({step0_mse:.4f})",
        )
        ax_full_mse.axvline(
            best_step,
            color="tab:green",
            linestyle=":",
            linewidth=1.9,
            label=f"Selected s* = {best_step} ({sel_label})",
        )
        ax_full_mse.axvline(
            best_mse_step,
            color="tab:cyan",
            linestyle="--",
            linewidth=1.6,
            label=f"Min pooled full MSE: {best_mse_val:.4f} (step {best_mse_step})",
        )
        ax_full_mse.set_xlabel("Optimizer step")
        ax_full_mse.set_ylabel("Full-sample part-worth MSE vs. human benchmark")
        ax_full_mse.set_title("Full-sample MSE trajectory (diagnostic)")
        ax_full_mse.legend(fontsize=8.5)
        ax_full_mse.grid(alpha=0.3)
        _attach_epoch_axis(ax_full_mse)

    if num_panels > 1:
        ax_ce.set_title("Held-out and train cross-entropy")
        fig.suptitle(title or f"Internal K-fold cross-validation inside S_n (n = {n_recruited})", y=1.02)
    else:
        ax_ce.set_title(title or f"Internal K-fold cross-validation inside S_n (n = {n_recruited})")

    plt.tight_layout()
    return fig


def plot_fold_and_ensemble_mse(
    comparison_df: pd.DataFrame,
    *,
    n_recruited: int,
    best_step: int,
    best_epoch: float,
    title: str | None = None,
) -> plt.Figure:
    """Plot Full-sample MSE and Hybrid MSE across S_n humans, off-the-shelf, each fold, pooled, and retrained."""
    required = {"estimate", "kind", "full_sample_mse", "hybrid_mse"}
    missing = required - set(comparison_df.columns)
    if missing:
        raise KeyError(f"comparison_df missing required columns: {sorted(missing)}")

    plot_df = comparison_df.loc[~comparison_df["kind"].isin(["fold_mean", "fold_sd"])].reset_index(drop=True)
    fold_mean_row = comparison_df.loc[comparison_df["kind"] == "fold_mean"]

    color_by_kind = {
        "human": "dimgray",
        "off_the_shelf": "tab:red",
        "fold": "#8fbce6",
        "pooled": "tab:green",
        "retrained": "tab:blue",
    }
    colors = [color_by_kind.get(kind, "tab:gray") for kind in plot_df["kind"]]
    y_positions = np.arange(len(plot_df))

    fig, axes = plt.subplots(1, 2, figsize=(12.5, 4.8), sharey=True)
    panels = (
        ("full_sample_mse", "Full-sample MSE vs. human benchmark"),
        ("hybrid_mse", "Hybrid MSE vs. human benchmark (S_n human + U_n synthetic)"),
    )
    for ax, (col, panel_title) in zip(axes, panels, strict=True):
        values = plot_df[col].to_numpy(dtype=np.float64)
        bars = ax.barh(y_positions, values, color=colors, edgecolor="white", height=0.68)
        if not fold_mean_row.empty:
            fold_mean_val = float(fold_mean_row[col].iloc[0])
            ax.axvline(
                fold_mean_val,
                color="tab:blue",
                linestyle="--",
                linewidth=1.3,
                alpha=0.8,
                label=f"Fold mean ({fold_mean_val:.4f})",
            )
            ax.legend(loc="lower right", fontsize=9)

        max_val = float(np.nanmax(values)) if np.isfinite(values).any() else 1.0
        ax.set_xlim(0.0, max_val * 1.22)
        for bar, val in zip(bars, values, strict=True):
            if np.isfinite(val):
                ax.text(
                    val + max_val * 0.018,
                    bar.get_y() + bar.get_height() / 2.0,
                    f"{val:.4f}",
                    va="center",
                    ha="left",
                    fontsize=9,
                )
        ax.set_xlabel("Normalized part-worth MSE (lower is better)")
        ax.set_title(panel_title)
        ax.grid(axis="x", alpha=0.3)

    axes[0].set_yticks(y_positions)
    axes[0].set_yticklabels(plot_df["estimate"])
    axes[0].invert_yaxis()
    fig.suptitle(
        title
        or f"Per-fold, pooled K-fold ensemble, and retrained MSE (n = {n_recruited}, s* = {best_step}, {best_epoch:.2f} ep)",
        y=1.02,
    )
    plt.tight_layout()
    return fig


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
    total_respondents = len(pd.unique(design.row_respondent_ids))

    # When comparing raw OLS slopes, exclude the fixed 0.0 reference levels from MSE
    if normalize:
        eval_mask = np.ones(len(human_vec), dtype=bool)
    else:
        eval_mask = np.array(
            [lvl_idx > 0 for attr in design.attributes for lvl_idx in range(attr.num_levels)],
            dtype=bool,
        )

    fig, ax = plt.subplots(figsize=(10.5, 6.5))
    ax.axvline(0.0, color="lightgray", linewidth=1, zorder=1)
    ax.scatter(
        human_vec,
        y_positions,
        color="black",
        s=75,
        zorder=6,
        label=f"Human full benchmark (N={total_respondents:,})",
    )

    if "recruited_humans" in table_df.columns and recruited_ids is not None:
        rec_vec = table_df["recruited_humans"].to_numpy()
        rec_mse = normalized_mse(rec_vec[eval_mask], human_vec[eval_mask])
        num_rec = len({str(rid) for rid in recruited_ids})
        ax.scatter(
            rec_vec,
            y_positions,
            color="dimgray",
            marker="o",
            facecolors="none",
            linewidths=1.5,
            s=75,
            zorder=5,
            label=f"Recruited humans only (n={num_rec}, MSE={rec_mse:.4f})",
        )

    markers = ("x", "D", "s", "^", "v", "P")
    colors = ("tab:red", "tab:green", "tab:blue", "tab:purple", "tab:orange", "tab:brown")
    for idx, regime_name in enumerate(probs_by_regime):
        vec = table_df[regime_name].to_numpy()
        mse = normalized_mse(vec[eval_mask], human_vec[eval_mask])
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
    if not probs_by_regime:
        raise ValueError("probs_by_regime must be non-empty")

    unrecruited_set = {str(rid) for rid in unrecruited_ids}
    unrecruited_mask = choice_df["CASEID"].astype(str).isin(unrecruited_set).to_numpy()
    if not unrecruited_mask.any():
        raise ValueError("unrecruited_ids matched zero rows in choice_df")
    human_rate = float(np.stack(choice_df.loc[unrecruited_mask, "one_hot"].to_numpy())[:, 0].mean())

    num_regimes = len(probs_by_regime)
    fig, axes = plt.subplots(1, num_regimes, figsize=(4.5 * num_regimes, 3.6), sharey=True)
    if num_regimes == 1:
        axes = [axes]

    bins = np.linspace(0.0, 1.0, 26)
    for ax, (regime_name, task_probs) in zip(axes, probs_by_regime.items(), strict=True):
        probs_arr = np.asarray(task_probs, dtype=np.float64)
        if probs_arr.ndim != 2 or probs_arr.shape[0] != len(choice_df):
            raise ValueError(
                f"{regime_name}: expected task_probs with {len(choice_df)} rows, got shape {probs_arr.shape}"
            )
        p_choose = probs_arr[unrecruited_mask, 0]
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


def plot_sweep_learning_curves(
    summary_df: pd.DataFrame,
    *,
    step0_label: str = "Off-the-shelf",
) -> plt.Figure:
    """Plot strictly paired 2x2 learning curves across `n` (step-0 baseline, pooled ensemble, and retrained)."""
    if summary_df.empty:
        raise ValueError("summary_df must be non-empty")

    ordered = summary_df.sort_values("n").reset_index(drop=True)
    ns = ordered["n"].to_numpy(dtype=np.float64)
    use_log_x = len(ns) > 1 and float(ns.min()) > 0.0
    has_pooled = "pooled_hybrid_mse" in ordered.columns
    fig, axes = plt.subplots(2, 2, figsize=(13, 9))

    # Top-left: Hybrid MSE vs. paired Human-only MSE (exact same n respondents)
    ax = axes[0, 0]
    ax.plot(ns, ordered["human_only_mse"], color="black", linestyle="--", marker="o", label="S_n humans only")
    ax.plot(ns, ordered["off_the_shelf_hybrid_mse"], color="tab:red", marker="x", label=f"Hybrid ({step0_label})")
    if has_pooled:
        ax.plot(ns, ordered["pooled_hybrid_mse"], color="tab:green", marker="D", label="Hybrid (pooled K-fold)")
    ax.plot(ns, ordered["trained_hybrid_mse"], color="tab:blue", marker="s", label="Hybrid (retrained)")
    if use_log_x:
        ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xlabel("Recruited human respondents (n)")
    ax.set_ylabel("MSE vs. human benchmark (log scale)")
    ax.set_title("1. Hybrid MSE vs. S_n humans only (paired on exact same n)")
    ax.legend()
    ax.grid(alpha=0.3)

    # Top-right: Distance to unseen U_n humans
    ax = axes[0, 1]
    ax.plot(
        ns,
        ordered["human_vs_unrecruited_mse"],
        color="black",
        linestyle="--",
        marker="o",
        alpha=0.7,
        label="S_n humans vs. U_n",
    )
    ax.plot(ns, ordered["off_the_shelf_heldout_model_mse"], color="tab:red", marker="x", label=f"{step0_label} on U_n")
    if "pooled_heldout_model_mse" in ordered.columns:
        ax.plot(
            ns,
            ordered["pooled_heldout_model_mse"],
            color="tab:green",
            marker="D",
            label="Pooled K-fold on U_n",
        )
    ax.plot(ns, ordered["trained_heldout_model_mse"], color="tab:blue", marker="s", label="Retrained on U_n")
    if use_log_x:
        ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xlabel("Recruited human respondents (n)")
    ax.set_ylabel("Part-worth MSE vs. U_n humans (log scale)")
    ax.set_title("2. Out-of-sample synthetic choice part-worth recovery (U_n)")
    ax.legend()
    ax.grid(alpha=0.3)

    # Bottom-left: Held-out choice CE (nats) on unseen U_n
    ax = axes[1, 0]
    ax.axhline(np.log(2.0), color="gray", linestyle=":", label="Coin flip (ln 2)")
    ax.plot(ns, ordered["off_the_shelf_heldout_model_ce_nats"], color="tab:red", marker="x", label=step0_label)
    if "pooled_heldout_model_ce_nats" in ordered.columns:
        ax.plot(
            ns,
            ordered["pooled_heldout_model_ce_nats"],
            color="tab:green",
            marker="D",
            label="Pooled K-fold",
        )
    ax.plot(ns, ordered["trained_heldout_model_ce_nats"], color="tab:blue", marker="s", label="Retrained")
    if use_log_x:
        ax.set_xscale("log")
    ax.set_xlabel("Recruited human respondents (n)")
    ax.set_ylabel("Cross-entropy on U_n (nats)")
    ax.set_title("3. Out-of-sample choice cross-entropy on U_n")
    ax.legend()
    ax.grid(alpha=0.3)

    # Bottom-right: In-sample (S_n) vs. out-of-sample (U_n) model MSE
    ax = axes[1, 1]
    ax.plot(
        ns,
        ordered["trained_recruited_model_mse"],
        color="tab:blue",
        linestyle="--",
        marker="o",
        alpha=0.75,
        label="Retrained in-sample (S_n)",
    )
    ax.plot(ns, ordered["trained_heldout_model_mse"], color="tab:blue", marker="s", label="Retrained held-out (U_n)")
    if "pooled_heldout_model_mse" in ordered.columns:
        ax.plot(
            ns,
            ordered["pooled_heldout_model_mse"],
            color="tab:green",
            marker="D",
            label="Pooled K-fold held-out (U_n)",
        )
    ax.plot(
        ns,
        ordered["off_the_shelf_heldout_model_mse"],
        color="tab:red",
        marker="x",
        alpha=0.75,
        label=f"{step0_label} held-out (U_n)",
    )
    if use_log_x:
        ax.set_xscale("log")
    ax.set_xlabel("Recruited human respondents (n)")
    ax.set_ylabel("Model part-worth MSE")
    ax.set_title("4. In-sample (S_n) vs. out-of-sample (U_n) gap")
    ax.legend()
    ax.grid(alpha=0.3)

    plt.tight_layout()
    return fig


def plot_n0_model_size_comparison(
    summary_df: pd.DataFrame,
    *,
    title: str = "Vaccines 2021 (n = 0 unseen-study baseline) across decision-model sizes",
) -> plt.Figure:
    """Plot grouped bar charts of n = 0 MSE, cosine similarity, and cross-entropy by model size and regime."""
    required = {"model_size", "regime", "full_mse", "full_cosine", "ce_nats"}
    missing = required - set(summary_df.columns)
    if missing:
        raise KeyError(f"summary_df missing required columns: {sorted(missing)}")
    if summary_df.empty:
        raise ValueError("summary_df must be non-empty")

    sizes = list(dict.fromkeys(summary_df["model_size"].tolist()))
    regimes = list(dict.fromkeys(summary_df["regime"].tolist()))
    n_sizes = len(sizes)
    n_regimes = len(regimes)

    palette = {
        "Off-the-shelf": "tab:red",
        "Exp 1 choice-trained": "tab:blue",
        "Exp 1 Drones choice-trained": "tab:green",
        "Exp 1 Electricity choice-trained": "tab:orange",
    }
    fallback_colors = ("tab:purple", "tab:brown", "tab:pink", "tab:olive")

    x = np.arange(n_sizes, dtype=np.float64)
    width = 0.72 / max(n_regimes, 1)

    fig, axes = plt.subplots(1, 3, figsize=(15.5, 4.6))
    panels = (
        ("full_mse", "Normalized part-worth MSE\n(lower is better)", "{:.4f}", False),
        ("full_cosine", "Part-worth cosine similarity\n(higher is better)", "{:.3f}", False),
        ("ce_nats", "Choice cross-entropy (nats)\n(lower is better)", "{:.3f}", True),
    )

    for ax, (col, ylabel, fmt, show_coinflip) in zip(axes, panels, strict=True):
        max_val = float(np.nanmax(summary_df[col].to_numpy(dtype=np.float64)))
        min_val = float(np.nanmin(summary_df[col].to_numpy(dtype=np.float64)))

        for r_idx, regime in enumerate(regimes):
            sub = summary_df[summary_df["regime"] == regime].set_index("model_size")
            vals = np.array([float(sub.loc[s, col]) if s in sub.index else np.nan for s in sizes])
            offset = (r_idx - (n_regimes - 1) / 2.0) * width
            color = palette.get(regime, fallback_colors[r_idx % len(fallback_colors)])
            bars = ax.bar(x + offset, vals, width=width * 0.92, color=color, edgecolor="white", label=regime)
            for bar, val in zip(bars, vals, strict=True):
                if np.isfinite(val):
                    y_text = val + (max(abs(max_val), 0.1) * 0.025 if val >= 0 else -max(abs(min_val), 0.1) * 0.04)
                    ax.text(
                        bar.get_x() + bar.get_width() / 2.0,
                        y_text,
                        fmt.format(val),
                        ha="center",
                        va="bottom" if val >= 0 else "top",
                        fontsize=8.5,
                    )

        if show_coinflip:
            ax.axhline(np.log(2.0), color="gray", linestyle=":", linewidth=1.2, label="Coin flip (ln 2)")

        if col == "full_cosine":
            ax.set_ylim(min(0.0, min_val - 0.1), min(1.08, max(max_val * 1.16, 0.2)))
        else:
            ax.set_ylim(0.0, max(max_val, np.log(2.0) if show_coinflip else 0.0) * 1.18)

        ax.set_xticks(x)
        ax.set_xticklabels(sizes)
        ax.set_ylabel(ylabel)
        ax.grid(axis="y", alpha=0.3)

    axes[0].set_title("1. Part-worth MSE vs. human benchmark")
    axes[1].set_title("2. Part-worth cosine similarity")
    axes[2].set_title("3. Choice cross-entropy")
    axes[2].legend(loc="upper right", fontsize=8.5)

    fig.suptitle(title, y=1.02)
    plt.tight_layout()
    return fig
