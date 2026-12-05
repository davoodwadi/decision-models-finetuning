"""Manuscript-ready evaluation figures comparing OLS part-worth error metrics across datasets, models, and regimes.

All plotting helpers operate strictly on CPU using cached evaluation tables produced by `src.test_eval_cache`:
  1. `beta_mse`       — Raw dummy-coded OLS slope MSE (original outcome units).
  2. `zc_raw_mse`     — Unstandardized zero-centered part-worth MSE (original outcome units).
  3. `zc_cohen_d_mse` — y-standardized part-worth MSE: zero-centered OLS part-worths scaled per regression by the
                        human outcome SD `sigma_y` (labeled `Standardized part-worth MSE` in figures).
  4. `norm_beta_mse`  — Range-normalized part-worth MSE (Sawtooth Zero-Centered Diffs, unit mean attribute range;
                        scale-free structural preference recovery).

Visual style mirrors `fig-results-overall`, `fig-results-laptops-slopes`, and `appfig-training-curves`:
  - Open white circles for `Off-the-shelf`; teal (`#2E8B78`) for `Electricity`; burnt orange (`#D55E00`) for `Drones`;
    dark navy (`#1B365D`) for `Drones + Electricity`.
  - Shared axes across model scales (`KEV-0.8B`, `KEV-4B`, `KEV-9B`) so datasets and model sizes compare directly.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
import json
from pathlib import Path

from matplotlib.figure import Figure
from matplotlib.lines import Line2D
import matplotlib.pyplot as plt
import matplotlib.ticker as mticker
import matplotlib.transforms as mtransforms
import numpy as np
import pandas as pd

from src.ols import centered_partworths_df, compute_centered_ols_metrics
from src.studies import (
    ALL_EVAL_STUDY_NAMES,
    EXTRA_TEST_STUDY_NAMES,
    TEST_STUDY_NAMES,
    VAL_STUDY_NAMES,
    get_study,
)
from src.test_eval_cache import (
    DEFAULT_SIGMA_CACHE_PATH,
    STATUS_CACHED,
    audit_test_eval_plan,
    discover_eval_targets,
    load_cached_results,
    load_study_sigmas,
)

# ---------------------------------------------------------------- canonical styling & labels

TEXT_COLOR = "#2B2B2B"
MUTED_COLOR = "#52514E"
REF_LINE_COLOR = "#6E6A64"
GRID_COLOR = "#D4D2CC"
CONNECTOR_COLOR = "#C8C4BC"
IMPROVE_TINT = "#E8F5E9"
REGRESS_TINT = "#FDECEA"

SIZE_ORDER: tuple[str, ...] = ("0.8b", "4b", "9b")
SIZE_DISPLAY_LABELS: dict[str, str] = {
    "0.8b": "KEV-0.8B",
    "4b": "KEV-4B",
    "9b": "KEV-9B",
}

REGIME_ORDER: tuple[str, ...] = ("off-the-shelf", "electricity", "drones", "drones-electricity")
REGIME_DISPLAY_LABELS: dict[str, str] = {
    "off-the-shelf": "Off-the-shelf",
    "electricity": "Electricity",
    "drones": "Drones",
    "drones-electricity": "Drones + Electricity",
}
REGIME_PLOT_COLORS: dict[str, str] = {
    "off-the-shelf": TEXT_COLOR,
    "electricity": "#2E8B78",
    "drones": "#D55E00",
    "drones-electricity": "#1B365D",
}
REGIME_Y_OFFSETS: dict[str, float] = {
    "off-the-shelf": 0.0,
    "electricity": 0.16,
    "drones": -0.16,
    "drones-electricity": 0.0,
}

DATASET_DISPLAY_LABELS: dict[str, str] = {
    "kriner2026": "Flights",
    "forsythe2023": "EV adoption",
    "kantorowicz2026": "Consumer rights",
    "magistro2025": "AI & offshoring",
    "grummon2025": "Food labels",
    "covid": "Vaccine attributes",
    "kreps2021": "Vaccine incentives",
    "grummon2023": "Vending calories",
    "grummon2023_labels": "Vending choice",
}

DEFAULT_ROW_GROUPS: tuple[tuple[str, tuple[str, ...]], ...] = (
    ("Validation", ("kriner2026", "forsythe2023")),
    ("Test", ("kantorowicz2026", "magistro2025", "kreps2021", "covid", "grummon2025", "grummon2023_labels")),
)

# Manuscript grouping organizes datasets strictly by role (Validation vs. Test)
MANUSCRIPT_ROW_GROUPS: tuple[tuple[str, tuple[str, ...]], ...] = (
    ("Validation", ("kriner2026", "forsythe2023")),
    ("Test", ("kantorowicz2026", "magistro2025", "kreps2021", "covid", "grummon2025", "grummon2023_labels")),
)


@dataclass(frozen=True)
class MetricPlotSpec:
    """Display and axis metadata for one evaluation metric."""

    column: str
    short_title: str
    xlabel: str
    unit_free: bool
    log_scale: bool
    reference_value: float | None = None


METRIC_PLOT_SPECS: dict[str, MetricPlotSpec] = {
    "beta_mse": MetricPlotSpec(
        column="beta_mse",
        short_title="Raw dummy-coded OLS MSE",
        xlabel="Raw dummy-coded OLS MSE (original units)",
        unit_free=False,
        log_scale=True,
    ),
    "zc_raw_mse": MetricPlotSpec(
        column="zc_raw_mse",
        short_title="Unstandardized part-worth MSE",
        xlabel="Unstandardized part-worth MSE (original units)",
        unit_free=False,
        log_scale=True,
    ),
    "zc_cohen_d_mse": MetricPlotSpec(
        column="zc_cohen_d_mse",
        short_title="Standardized part-worth MSE",
        xlabel="Standardized part-worth MSE",
        unit_free=True,
        log_scale=True,
    ),
    "norm_beta_mse": MetricPlotSpec(
        column="norm_beta_mse",
        short_title="Range-normalized part-worth MSE",
        xlabel="Range-normalized part-worth MSE",
        unit_free=True,
        log_scale=True,
    ),
    "ce_over_null": MetricPlotSpec(
        column="ce_over_null",
        short_title="Cross-entropy / ln(K)",
        xlabel=r"Empirical cross-entropy / $\ln(K)$",
        unit_free=True,
        log_scale=False,
        reference_value=1.0,
    ),
}

FOUR_OLS_METRICS: tuple[str, ...] = ("beta_mse", "zc_raw_mse", "zc_cohen_d_mse", "norm_beta_mse")


# ---------------------------------------------------------------- internal helpers


def _validate_metrics_df(metrics_long_df: pd.DataFrame, required_columns: Sequence[str]) -> None:
    if metrics_long_df.empty:
        raise ValueError("metrics_long_df is empty; no cached evaluation results available to plot")
    missing = [col for col in required_columns if col not in metrics_long_df.columns]
    if missing:
        raise KeyError(f"metrics_long_df missing required column(s): {missing}")


def _ordered_sizes(metrics_long_df: pd.DataFrame) -> list[str]:
    present = set(metrics_long_df["size_slug"].astype(str))
    ordered = [slug for slug in SIZE_ORDER if slug in present]
    extras = sorted(present - set(ordered))
    return [*ordered, *extras]


def _ordered_regimes(metrics_long_df: pd.DataFrame, *, include_ots: bool = True) -> list[str]:
    present = set(metrics_long_df["regime_slug"].astype(str))
    ordered = [slug for slug in REGIME_ORDER if slug in present and (include_ots or slug != "off-the-shelf")]
    extras = sorted(present - set(REGIME_ORDER))
    return [*ordered, *extras]


def _resolve_row_groups(
    datasets: Sequence[str],
    row_groups: Sequence[tuple[str, Sequence[str]]] | None = None,
) -> list[tuple[str, list[str]]]:
    """Filter row groups to `datasets` while preserving group order and appending any ungrouped datasets."""
    requested = list(dict.fromkeys(str(ds) for ds in datasets))
    requested_set = set(requested)
    base_groups = DEFAULT_ROW_GROUPS if row_groups is None else row_groups

    resolved: list[tuple[str, list[str]]] = []
    assigned: set[str] = set()
    for group_label, group_datasets in base_groups:
        kept = [ds for ds in group_datasets if ds in requested_set and ds not in assigned]
        if kept:
            resolved.append((str(group_label), kept))
            assigned.update(kept)

    leftovers = [ds for ds in requested if ds not in assigned]
    if leftovers:
        resolved.append(("Other datasets", leftovers))
    if not resolved:
        raise ValueError("No datasets available to lay out row groups")
    return resolved


def _layout_group_rows(
    row_groups: Sequence[tuple[str, Sequence[str]]],
    *,
    group_gap: float = 0.50,
) -> tuple[list[str], np.ndarray, list[tuple[str, float, float]], list[float]]:
    """Compute y-coordinates, group spans, and dashed divider positions for grouped horizontal plots."""
    ordered_keys: list[str] = []
    y_positions: list[float] = []
    group_spans: list[tuple[str, float, float]] = []
    divider_ys: list[float] = []
    cursor = 0.0

    for group_idx, (group_label, group_keys) in enumerate(row_groups):
        if group_idx > 0:
            divider_ys.append(cursor - 0.5 + group_gap / 2.0)
            cursor += group_gap
        group_start = cursor
        for key in group_keys:
            ordered_keys.append(str(key))
            y_positions.append(cursor)
            cursor += 1.0
        group_spans.append((str(group_label), group_start, cursor - 1.0))

    return ordered_keys, np.asarray(y_positions, dtype=float), group_spans, divider_ys


def _draw_group_brackets(
    ax: plt.Axes,
    group_spans: Sequence[tuple[str, float, float]],
    *,
    bracket_x: float = -0.46,
    bracket_tick: float = 0.03,
    fontsize: float = 8.5,
) -> None:
    """Draw italic group labels and clean vertical brackets to the left of the first panel's y-axis."""
    bracket_transform = mtransforms.blended_transform_factory(ax.transAxes, ax.transData)
    for group_label, group_start, group_end in group_spans:
        bracket_top = group_start - 0.32
        bracket_bottom = group_end + 0.32
        ax.plot(
            [bracket_x + bracket_tick, bracket_x, bracket_x, bracket_x + bracket_tick],
            [bracket_top, bracket_top, bracket_bottom, bracket_bottom],
            transform=bracket_transform,
            color=REF_LINE_COLOR,
            linewidth=0.9,
            clip_on=False,
        )
        ax.text(
            bracket_x - 0.03,
            0.5 * (group_start + group_end),
            group_label,
            transform=bracket_transform,
            fontsize=fontsize,
            fontstyle="italic",
            color=MUTED_COLOR,
            ha="right",
            va="center",
            clip_on=False,
        )


def _configure_log_axis(ax: plt.Axes, values: np.ndarray, *, axis: str = "x") -> None:
    """Choose clean, non-overlapping logarithmic ticks adapted to the data's decade span."""
    positive = values[np.isfinite(values) & (values > 0.0)]
    if positive.size == 0:
        return
    vmin = float(np.min(positive))
    vmax = float(np.max(positive))
    decades = np.log10(vmax) - np.log10(vmin)

    # Pad limits smoothly in log space so edge markers never clip
    pad_factor = 1.45 if decades < 3.0 else 1.85
    lo = vmin / pad_factor
    hi = vmax * pad_factor

    if axis == "x":
        ax.set_xscale("log")
        ax.set_xlim(lo, hi)
        target_axis = ax.xaxis
    else:
        ax.set_yscale("log")
        ax.set_ylim(lo, hi)
        target_axis = ax.yaxis

    if decades <= 2.8:
        # On x-axes, (1, 3) spaces ticks evenly (~0.5 decades) so long decimals like 0.0005 never collide with 0.001
        exp_lo = int(np.floor(np.log10(lo)))
        exp_hi = int(np.ceil(np.log10(hi)))
        mult_sets = ((1.0, 3.0), (1.0,)) if axis == "x" else ((1.0, 2.0, 5.0), (1.0, 3.0), (1.0,))
        max_ticks = 6 if axis == "x" else 8
        for mults in mult_sets:
            candidates = [mult * (10.0**exp) for exp in range(exp_lo, exp_hi + 1) for mult in mults]
            ticks = [t for t in candidates if lo <= t <= hi]
            if 3 <= len(ticks) <= max_ticks:
                target_axis.set_major_locator(mticker.FixedLocator(ticks))
                target_axis.set_major_formatter(mticker.FuncFormatter(lambda x, _pos: f"{x:g}"))
                target_axis.set_minor_formatter(mticker.NullFormatter())
                return

    # Wide span (e.g., raw OLS including calories): powers of 10 with clean formatting
    exp_lo = int(np.floor(np.log10(lo)))
    exp_hi = int(np.ceil(np.log10(hi)))
    step = 1 if (exp_hi - exp_lo) <= 6 else 2
    ticks = [10.0**exp for exp in range(exp_lo, exp_hi + 1, step) if lo <= 10.0**exp <= hi]
    if len(ticks) >= 2:
        target_axis.set_major_locator(mticker.FixedLocator(ticks))
    target_axis.set_major_formatter(
        mticker.FuncFormatter(lambda x, _pos: f"{x:g}" if 1e-3 <= x <= 1e4 else f"$10^{{{int(round(np.log10(x)))}}}$")
    )
    target_axis.set_minor_formatter(mticker.NullFormatter())


def _lookup_metric_value(
    frame: pd.DataFrame,
    *,
    size_slug: str,
    regime_slug: str,
    dataset: str,
    metric: str,
) -> float | None:
    """Return the unique metric value for `(size_slug, regime_slug, dataset)`, or `None` if uncached."""
    sub = frame[
        (frame["size_slug"] == size_slug)
        & (frame["regime_slug"] == regime_slug)
        & (frame["dataset"] == dataset)
    ]
    if sub.empty:
        return None
    if len(sub) > 1:
        raise ValueError(
            f"Multiple cached entries for ({size_slug}, {regime_slug}, {dataset}): "
            f"{sub['target_id'].tolist()}. Filter metrics_long_df to one run per regime first."
        )
    value = float(sub[metric].iloc[0])
    return value if np.isfinite(value) else None


def _compute_summary_rows_df(
    metrics_long_df: pd.DataFrame,
    *,
    metric: str,
    datasets: Sequence[str],
) -> tuple[pd.DataFrame, list[tuple[str, str]]]:
    """Build strict complete-case summary rows (`Validation mean`, `Core test mean`, `All test mean`).

    A summary value is computed for `(size_slug, regime_slug)` only when every dataset in that subset is cached,
    so partial runs never compare apples to oranges across different dataset counts.
    """
    present_set = set(datasets)
    val_subset = [ds for ds in VAL_STUDY_NAMES if ds in present_set]
    core_subset = [ds for ds in TEST_STUDY_NAMES if ds in present_set]
    all_test_subset = [ds for ds in (*TEST_STUDY_NAMES, *EXTRA_TEST_STUDY_NAMES) if ds in present_set]

    summary_defs: list[tuple[str, str, list[str]]] = []
    if len(val_subset) >= 2:
        summary_defs.append(("__summary_val__", f"Validation mean ({len(val_subset)})", val_subset))
    if len(core_subset) >= 2:
        summary_defs.append(("__summary_core_test__", f"Core test mean ({len(core_subset)})", core_subset))
    if len(all_test_subset) > len(core_subset):
        summary_defs.append(("__summary_all_test__", f"All test mean ({len(all_test_subset)})", all_test_subset))

    extra_rows: list[dict[str, object]] = []
    present_summary_defs: list[tuple[str, str]] = []
    for summary_key, summary_label, subset in summary_defs:
        added_any = False
        for (size_slug, regime_slug), grp in metrics_long_df.groupby(["size_slug", "regime_slug"], sort=False):
            sub = grp[grp["dataset"].isin(subset)]
            if set(sub["dataset"]) != set(subset):
                continue
            vals = sub[metric].to_numpy(dtype=float)
            if not np.all(np.isfinite(vals)):
                continue
            extra_rows.append(
                {
                    "size_slug": size_slug,
                    "size_label": str(grp["size_label"].iloc[0]),
                    "regime_slug": regime_slug,
                    "regime_label": str(grp["regime_label"].iloc[0]),
                    "target_id": str(grp["target_id"].iloc[0]),
                    "dataset": summary_key,
                    metric: float(np.mean(vals)),
                }
            )
            added_any = True
        if added_any:
            present_summary_defs.append((summary_key, summary_label))

    return pd.DataFrame(extra_rows), present_summary_defs


# ---------------------------------------------------------------- View 1: Manuscript-style dumbbell plot


def plot_metric_dumbbell(
    metrics_long_df: pd.DataFrame,
    *,
    metric: str,
    datasets: Sequence[str] = ALL_EVAL_STUDY_NAMES,
    row_groups: Sequence[tuple[str, Sequence[str]]] | None = None,
    primary_trained_regime: str = "drones-electricity",
    fallback_trained_regime: str = "electricity",
    include_summary_rows: bool | None = None,
    bracket_x: float | None = None,
    xlabel: str | None = None,
    title: str | None = None,
    show_title: bool = True,
) -> Figure:
    """Plot a manuscript-style 3-panel (`KEV-0.8B | KEV-4B | KEV-9B`) horizontal dumbbell comparison for one metric.

    Mirrors `fig-results-overall.png`: shared y-axis of grouped datasets with left-side brackets, shared log x-axis
    (linear for `ce_over_null`), open circles for `Off-the-shelf`, colored dots for each training regime, and a
    horizontal connector bar highlighting the shift from `Off-the-shelf` to the primary trained regime (with a dashed
    connector fallback to `Electricity` when `Drones + Electricity` is not yet cached for a model size).
    """
    if metric not in METRIC_PLOT_SPECS:
        raise KeyError(f"Unknown metric {metric!r}; expected one of {sorted(METRIC_PLOT_SPECS)}")
    spec = METRIC_PLOT_SPECS[metric]
    _validate_metrics_df(metrics_long_df, ["size_slug", "size_label", "regime_slug", "regime_label", "dataset", metric])

    available_datasets = [ds for ds in datasets if ds in set(metrics_long_df["dataset"])]
    if not available_datasets:
        raise ValueError("None of the requested datasets exist in metrics_long_df")

    resolved_groups = _resolve_row_groups(available_datasets, row_groups)
    display_labels = dict(DATASET_DISPLAY_LABELS)

    # Append strict complete-case mean rows only for unit-free metrics by default
    add_summaries = spec.unit_free if include_summary_rows is None else bool(include_summary_rows)
    plot_df = metrics_long_df[metrics_long_df["dataset"].isin(available_datasets)].copy()
    if add_summaries:
        summary_df, summary_defs = _compute_summary_rows_df(plot_df, metric=metric, datasets=available_datasets)
        if not summary_df.empty and summary_defs:
            plot_df = pd.concat([plot_df, summary_df], ignore_index=True)
            resolved_groups.append(("Summary", [key for key, _ in summary_defs]))
            for key, label in summary_defs:
                display_labels[key] = label

    ordered_keys, y_positions, group_spans, divider_ys = _layout_group_rows(resolved_groups)
    y_min = float(y_positions[0]) - 0.58
    y_max = float(y_positions[-1]) + 0.58

    sizes = _ordered_sizes(plot_df)
    regimes = _ordered_regimes(plot_df, include_ots=True)

    fig, axes = plt.subplots(
        1,
        len(sizes),
        figsize=(3.55 * len(sizes) + 2.8, 0.58 * (y_max - y_min) + 1.95),
        sharex=True,
        sharey=True,
        squeeze=False,
    )
    axes_list = list(axes[0])
    used_fallback_connector = False

    all_plot_values = plot_df[metric].dropna().to_numpy(dtype=float)

    for ax, size_slug in zip(axes_list, sizes, strict=True):
        # Dashed dividers separate dataset groups without tinting the main test rows
        for divider_y in divider_ys:
            ax.axhline(divider_y, color=REF_LINE_COLOR, linestyle="--", linewidth=0.85, alpha=0.65, zorder=0)
        if spec.reference_value is not None:
            ax.axvline(spec.reference_value, color=REF_LINE_COLOR, linestyle=":", linewidth=1.0, alpha=0.8, zorder=1)

        # Horizontal connector bar from Off-the-shelf to primary trained regime (dashed fallback if still training)
        for y_coord, ds_key in zip(y_positions, ordered_keys, strict=True):
            ots_val = _lookup_metric_value(
                plot_df, size_slug=size_slug, regime_slug="off-the-shelf", dataset=ds_key, metric=metric
            )
            if ots_val is None:
                continue
            primary_val = _lookup_metric_value(
                plot_df, size_slug=size_slug, regime_slug=primary_trained_regime, dataset=ds_key, metric=metric
            )
            if primary_val is not None:
                bar_y = y_coord + REGIME_Y_OFFSETS["off-the-shelf"]
                ax.plot([primary_val, ots_val], [bar_y, bar_y], color=CONNECTOR_COLOR, linewidth=2.2, zorder=1)
            else:
                fb_val = _lookup_metric_value(
                    plot_df, size_slug=size_slug, regime_slug=fallback_trained_regime, dataset=ds_key, metric=metric
                )
                if fb_val is not None:
                    used_fallback_connector = True
                    y_ots = y_coord + REGIME_Y_OFFSETS["off-the-shelf"]
                    y_fb = y_coord + REGIME_Y_OFFSETS.get(fallback_trained_regime, 0.0)
                    ax.plot(
                        [fb_val, ots_val],
                        [y_fb, y_ots],
                        color=CONNECTOR_COLOR,
                        linestyle="--",
                        linewidth=1.6,
                        alpha=0.9,
                        zorder=1,
                    )

        # Scatter each regime's cached points
        for regime_slug in regimes:
            xs: list[float] = []
            ys: list[float] = []
            y_offset = REGIME_Y_OFFSETS.get(regime_slug, 0.0)
            for y_coord, ds_key in zip(y_positions, ordered_keys, strict=True):
                val = _lookup_metric_value(
                    plot_df, size_slug=size_slug, regime_slug=regime_slug, dataset=ds_key, metric=metric
                )
                if val is not None:
                    xs.append(val)
                    ys.append(y_coord + y_offset)
            if not xs:
                continue
            label = REGIME_DISPLAY_LABELS.get(regime_slug, regime_slug)
            if regime_slug == "off-the-shelf":
                ax.scatter(
                    xs,
                    ys,
                    s=58,
                    facecolors="white",
                    edgecolors=TEXT_COLOR,
                    linewidths=1.4,
                    zorder=4,
                    label=label,
                )
            else:
                ax.scatter(
                    xs,
                    ys,
                    s=58,
                    color=REGIME_PLOT_COLORS.get(regime_slug, "#9467bd"),
                    edgecolors=TEXT_COLOR,
                    linewidths=0.5,
                    zorder=3,
                    label=label,
                )

        if spec.log_scale:
            _configure_log_axis(ax, all_plot_values, axis="x")
            ax.grid(axis="x", color=GRID_COLOR, alpha=0.55, which="both")
        else:
            if all_plot_values.size > 0:
                lo = float(np.min(all_plot_values))
                hi = float(np.max(all_plot_values))
                pad = 0.08 * max(hi - lo, 0.05)
                ax.set_xlim(lo - pad, hi + pad)
            ax.grid(axis="x", color=GRID_COLOR, alpha=0.6)

        ax.set_title(SIZE_DISPLAY_LABELS.get(size_slug, size_slug), fontsize=11, fontweight="bold", color=TEXT_COLOR)
        ax.set_xlabel(spec.xlabel if xlabel is None else xlabel, fontsize=9.5, color=TEXT_COLOR)

    axes_list[0].set_yticks(y_positions)
    axes_list[0].set_yticklabels([display_labels.get(k, k) for k in ordered_keys], fontsize=9.2, color=TEXT_COLOR)
    axes_list[0].set_ylim(y_min, y_max)
    axes_list[0].invert_yaxis()
    resolved_bracket_x = bracket_x if bracket_x is not None else (-0.62 if add_summaries else -0.47)
    _draw_group_brackets(axes_list[0], group_spans, bracket_x=resolved_bracket_x)

    # Consistent legend across all panels (even if a regime is only cached on 0.8B so far)
    legend_handles = []
    for regime_slug in regimes:
        label = REGIME_DISPLAY_LABELS.get(regime_slug, regime_slug)
        if regime_slug == "off-the-shelf":
            legend_handles.append(
                Line2D(
                    [0],
                    [0],
                    marker="o",
                    linestyle="None",
                    markersize=7.5,
                    markerfacecolor="white",
                    markeredgecolor=TEXT_COLOR,
                    markeredgewidth=1.4,
                    label=label,
                )
            )
        else:
            legend_handles.append(
                Line2D(
                    [0],
                    [0],
                    marker="o",
                    linestyle="None",
                    markersize=7.5,
                    markerfacecolor=REGIME_PLOT_COLORS.get(regime_slug, "#9467bd"),
                    markeredgecolor=TEXT_COLOR,
                    markeredgewidth=0.5,
                    label=label,
                )
            )

    left_margin = 0.15 if add_summaries else 0.11
    legend_x = 0.57 if add_summaries else 0.56
    if show_title:
        fig_title = title if title is not None else f"{spec.short_title} across datasets and model sizes (lower is better)"
        fig.suptitle(fig_title, x=legend_x, y=1.01, fontsize=12, fontweight="bold", color=TEXT_COLOR)
        legend_y = 0.965
        top_margin = 0.92
    else:
        legend_y = 0.995
        top_margin = 0.94

    fig.legend(
        handles=legend_handles,
        loc="upper center",
        bbox_to_anchor=(legend_x, legend_y),
        ncol=len(legend_handles),
        fontsize=9.2,
        frameon=False,
    )
    if used_fallback_connector:
        fig.text(
            legend_x,
            0.005,
            "Note: Solid connector joins Off-the-shelf to Drones + Electricity; dashed connector joins Off-the-shelf to Electricity where pooled runs are still training.",
            ha="center",
            va="bottom",
            fontsize=8.2,
            color=MUTED_COLOR,
            style="italic",
        )
        fig.tight_layout(rect=(left_margin, 0.03, 1.0, top_margin))
    else:
        fig.tight_layout(rect=(left_margin, 0.0, 1.0, top_margin))
    return fig


# ---------------------------------------------------------------- View 2: 4-metric training-gain ratio grid


def plot_training_gain_grid(
    metrics_long_df: pd.DataFrame,
    *,
    metrics: Sequence[str] = FOUR_OLS_METRICS,
    datasets: Sequence[str] = ALL_EVAL_STUDY_NAMES,
    row_groups: Sequence[tuple[str, Sequence[str]]] | None = None,
    title: str | None = None,
) -> Figure:
    """Plot `MSE_trained / MSE_off_the_shelf` across all 4 OLS metrics (columns) and model sizes (rows).

    Normalizing every dataset by its own same-size `Off-the-shelf` error places calories, Likert ratings, and binary
    choices on a single dimensionless improvement ratio axis (`< 1.0` left = training improves; `> 1.0` right = worse).
    Scanning horizontally across the four columns immediately exposes where the four OLS metrics agree or diverge.
    """
    for m in metrics:
        if m not in METRIC_PLOT_SPECS:
            raise KeyError(f"Unknown metric {m!r}; expected one of {sorted(METRIC_PLOT_SPECS)}")
    _validate_metrics_df(metrics_long_df, ["size_slug", "regime_slug", "dataset", *metrics])

    available_datasets = [ds for ds in datasets if ds in set(metrics_long_df["dataset"])]
    if not available_datasets:
        raise ValueError("None of the requested datasets exist in metrics_long_df")

    resolved_groups = _resolve_row_groups(available_datasets, row_groups)
    ordered_keys, y_positions, group_spans, divider_ys = _layout_group_rows(resolved_groups)
    y_min = float(y_positions[0]) - 0.58
    y_max = float(y_positions[-1]) + 0.58

    sizes = _ordered_sizes(metrics_long_df)
    trained_regimes = _ordered_regimes(metrics_long_df, include_ots=False)
    if not trained_regimes:
        raise ValueError("metrics_long_df contains no trained regimes to compare against Off-the-shelf")

    # Precompute all valid ratios across the full grid so every subplot shares one clean log x-axis
    ratio_lookup: dict[tuple[str, str, str, str], float] = {}
    all_ratios: list[float] = []
    for size_slug in sizes:
        for metric in metrics:
            for ds_key in ordered_keys:
                ots_val = _lookup_metric_value(
                    metrics_long_df, size_slug=size_slug, regime_slug="off-the-shelf", dataset=ds_key, metric=metric
                )
                if ots_val is None or ots_val <= 0.0:
                    continue
                for regime_slug in trained_regimes:
                    tr_val = _lookup_metric_value(
                        metrics_long_df, size_slug=size_slug, regime_slug=regime_slug, dataset=ds_key, metric=metric
                    )
                    if tr_val is not None and tr_val > 0.0:
                        ratio = tr_val / ots_val
                        ratio_lookup[(size_slug, regime_slug, ds_key, metric)] = ratio
                        all_ratios.append(ratio)

    if not all_ratios:
        raise ValueError("No matched (Off-the-shelf, trained) pairs found to compute training-gain ratios")

    ratios_arr = np.asarray(all_ratios, dtype=float)
    x_lo = min(float(np.min(ratios_arr)) / 1.45, 0.5)
    x_hi = max(float(np.max(ratios_arr)) * 1.45, 1.5)

    n_rows = len(sizes)
    n_cols = len(metrics)
    row_height = max(2.8, 0.42 * (y_max - y_min) + 0.55)
    fig, axes = plt.subplots(
        n_rows,
        n_cols,
        figsize=(3.25 * n_cols + 2.6, row_height * n_rows + 1.3),
        sharex=True,
        sharey=True,
        squeeze=False,
    )

    for row_idx, size_slug in enumerate(sizes):
        for col_idx, metric in enumerate(metrics):
            ax = axes[row_idx][col_idx]
            spec = METRIC_PLOT_SPECS[metric]

            # Half-plane background tints: green left of 1.0 (improvement), rose right of 1.0 (worse than OTS)
            ax.axvspan(x_lo, 1.0, color=IMPROVE_TINT, alpha=0.40, zorder=0, linewidth=0)
            ax.axvspan(1.0, x_hi, color=REGRESS_TINT, alpha=0.40, zorder=0, linewidth=0)
            ax.axvline(1.0, color=TEXT_COLOR, linestyle="--", linewidth=1.1, alpha=0.85, zorder=1)

            for divider_y in divider_ys:
                ax.axhline(divider_y, color=REF_LINE_COLOR, linestyle="--", linewidth=0.75, alpha=0.55, zorder=1)

            for regime_slug in trained_regimes:
                color = REGIME_PLOT_COLORS.get(regime_slug, "#9467bd")
                y_offset = REGIME_Y_OFFSETS.get(regime_slug, 0.0)
                xs: list[float] = []
                ys: list[float] = []
                for y_coord, ds_key in zip(y_positions, ordered_keys, strict=True):
                    ratio = ratio_lookup.get((size_slug, regime_slug, ds_key, metric))
                    if ratio is not None:
                        y_dot = y_coord + y_offset
                        ax.plot([1.0, ratio], [y_dot, y_dot], color=color, linewidth=1.2, alpha=0.45, zorder=2)
                        xs.append(ratio)
                        ys.append(y_dot)
                if xs:
                    ax.scatter(xs, ys, s=46, color=color, edgecolors=TEXT_COLOR, linewidths=0.45, zorder=3)

            ax.set_xscale("log")
            ax.set_xlim(x_lo, x_hi)
            # Sparser log ticks anchored at 1.0x so narrow 4-column panels stay crisp without label collision
            span_decades = np.log10(x_hi) - np.log10(x_lo)
            candidate_ticks = (
                [0.01, 0.05, 0.25, 1.0, 4.0]
                if span_decades > 2.2
                else [0.05, 0.1, 0.25, 0.5, 1.0, 2.0, 4.0]
            )
            ticks = [t for t in candidate_ticks if x_lo <= t <= x_hi]
            ax.xaxis.set_major_locator(mticker.FixedLocator(ticks))
            ax.xaxis.set_major_formatter(mticker.FuncFormatter(lambda x, _pos: f"{x:g}x"))
            ax.xaxis.set_minor_formatter(mticker.NullFormatter())
            ax.grid(axis="x", color=GRID_COLOR, alpha=0.55)

            if row_idx == 0:
                ax.set_title(spec.short_title, fontsize=10.5, fontweight="bold", color=TEXT_COLOR)
            if row_idx == n_rows - 1:
                ax.set_xlabel("Trained / Off-the-shelf (log scale)", fontsize=8.8, color=TEXT_COLOR)
            if col_idx == 0:
                ax.set_yticks(y_positions)
                ax.set_yticklabels([DATASET_DISPLAY_LABELS.get(k, k) for k in ordered_keys], fontsize=8.8, color=TEXT_COLOR)
                ax.set_ylim(y_min, y_max)
                ax.invert_yaxis()
                # Model-size badge on the far left of each row
                ax.text(
                    -0.52,
                    0.5,
                    SIZE_DISPLAY_LABELS.get(size_slug, size_slug),
                    transform=ax.transAxes,
                    fontsize=10.5,
                    fontweight="bold",
                    color=TEXT_COLOR,
                    ha="right",
                    va="center",
                    rotation=90,
                    clip_on=False,
                )

    legend_handles = [
        Line2D(
            [0],
            [0],
            marker="o",
            linestyle="None",
            markersize=7.0,
            markerfacecolor=REGIME_PLOT_COLORS.get(slug, "#9467bd"),
            markeredgecolor=TEXT_COLOR,
            markeredgewidth=0.5,
            label=REGIME_DISPLAY_LABELS.get(slug, slug),
        )
        for slug in trained_regimes
    ]
    legend_handles.append(
        Line2D([0], [0], color=TEXT_COLOR, linestyle="--", linewidth=1.1, label="1x = Off-the-shelf baseline")
    )

    fig_title = (
        title
        if title is not None
        else "Relative training gain across all four OLS metrics (left of 1x = training improves)"
    )
    fig.suptitle(fig_title, y=1.01, fontsize=12, fontweight="bold", color=TEXT_COLOR)
    fig.legend(
        handles=legend_handles,
        loc="upper center",
        bbox_to_anchor=(0.54, 0.975),
        ncol=len(legend_handles),
        fontsize=9.2,
        frameon=False,
    )
    fig.tight_layout(rect=(0.06, 0.0, 1.0, 0.94))
    return fig


# ---------------------------------------------------------------- View 3: Model-scaling curves


def plot_scaling_curves(
    metrics_long_df: pd.DataFrame,
    *,
    metrics: Sequence[str] = FOUR_OLS_METRICS,
    datasets: Sequence[str] = TEST_STUDY_NAMES,
    dataset_group_label: str = "4 core held-out test datasets",
    aggregation: str = "geomean",
    title: str | None = None,
) -> Figure:
    """Plot `0.8B -> 4B -> 9B` scaling curves across all 4 OLS metrics on a matched dataset subset.

    Using geometric mean (`aggregation='geomean'`) makes cross-dataset aggregation strictly invariant to per-dataset
    outcome units (even for raw OLS and centered OLS) and directly checks whether `0.8B Off-the-shelf` ever sits
    below trained `4B`/`9B` (dotted horizontal reference line from `0.8B Off-the-shelf`).
    """
    if aggregation not in ("geomean", "mean"):
        raise ValueError(f"aggregation must be 'geomean' or 'mean', got {aggregation!r}")
    for m in metrics:
        if m not in METRIC_PLOT_SPECS:
            raise KeyError(f"Unknown metric {m!r}; expected one of {sorted(METRIC_PLOT_SPECS)}")
    _validate_metrics_df(metrics_long_df, ["size_slug", "regime_slug", "dataset", *metrics])

    target_datasets = list(dict.fromkeys(str(ds) for ds in datasets))
    sub_df = metrics_long_df[metrics_long_df["dataset"].isin(target_datasets)]
    if sub_df.empty:
        raise ValueError("No cached rows match the requested datasets for scaling curves")

    sizes = _ordered_sizes(sub_df)
    regimes = _ordered_regimes(sub_df, include_ots=True)
    x_coords = np.arange(len(sizes), dtype=float)

    fig, axes = plt.subplots(
        1,
        len(metrics),
        figsize=(3.55 * len(metrics), 4.1),
        squeeze=False,
    )
    axes_list = list(axes[0])
    agg_label = "Geometric mean" if aggregation == "geomean" else "Arithmetic mean"

    for ax, metric in zip(axes_list, metrics, strict=True):
        spec = METRIC_PLOT_SPECS[metric]
        panel_vals: list[float] = []

        for regime_slug in regimes:
            xs: list[float] = []
            ys: list[float] = []
            for x_pos, size_slug in zip(x_coords, sizes, strict=True):
                grp = sub_df[(sub_df["size_slug"] == size_slug) & (sub_df["regime_slug"] == regime_slug)]
                # Strict complete-case aggregation across the matched dataset subset
                if set(grp["dataset"]) != set(target_datasets):
                    continue
                vals = grp[metric].to_numpy(dtype=float)
                if not np.all(np.isfinite(vals)):
                    continue
                if aggregation == "geomean":
                    agg_val = float(np.exp(np.mean(np.log(vals))))
                else:
                    agg_val = float(np.mean(vals))
                xs.append(x_pos)
                ys.append(agg_val)
                panel_vals.append(agg_val)

            if not xs:
                continue
            label = REGIME_DISPLAY_LABELS.get(regime_slug, regime_slug)
            if regime_slug == "off-the-shelf":
                ax.plot(
                    xs,
                    ys,
                    color=TEXT_COLOR,
                    linestyle="--",
                    linewidth=1.7,
                    marker="o",
                    markersize=7.2,
                    markerfacecolor="white",
                    markeredgecolor=TEXT_COLOR,
                    markeredgewidth=1.4,
                    zorder=4,
                    label=label,
                )
                # Reference line at smallest off-the-shelf model to visually test for small-OTS > big-trained inversion
                if 0.0 in xs:
                    ots_small_val = ys[xs.index(0.0)]
                    ax.axhline(ots_small_val, color=REF_LINE_COLOR, linestyle=":", linewidth=1.0, alpha=0.75, zorder=1)
            else:
                color = REGIME_PLOT_COLORS.get(regime_slug, "#9467bd")
                ax.plot(
                    xs,
                    ys,
                    color=color,
                    linestyle="-",
                    linewidth=2.0,
                    marker="o",
                    markersize=7.0,
                    markerfacecolor=color,
                    markeredgecolor=TEXT_COLOR,
                    markeredgewidth=0.5,
                    zorder=3,
                    label=label,
                )

        if spec.log_scale and panel_vals:
            _configure_log_axis(ax, np.asarray(panel_vals, dtype=float), axis="y")
        ax.set_xticks(x_coords)
        ax.set_xticklabels([SIZE_DISPLAY_LABELS.get(s, s) for s in sizes], fontsize=9.2, color=TEXT_COLOR)
        ax.set_xlim(-0.35, len(sizes) - 0.65)
        ax.set_title(spec.short_title, fontsize=10.5, fontweight="bold", color=TEXT_COLOR)
        ax.grid(axis="y", color=GRID_COLOR, alpha=0.6, which="both" if spec.log_scale else "major")

    axes_list[0].set_ylabel(f"{agg_label} ({dataset_group_label})", fontsize=9.5, color=TEXT_COLOR)

    handles, labels = axes_list[0].get_legend_handles_labels()
    handles.append(Line2D([0], [0], color=REF_LINE_COLOR, linestyle=":", linewidth=1.0, label="KEV-0.8B Off-the-shelf"))
    labels.append("KEV-0.8B Off-the-shelf")

    fig_title = (
        title
        if title is not None
        else f"Model scaling (0.8B -> 4B -> 9B) across the four OLS metrics ({dataset_group_label})"
    )
    fig.suptitle(fig_title, y=1.02, fontsize=12, fontweight="bold", color=TEXT_COLOR)
    fig.legend(handles, labels, loc="upper center", bbox_to_anchor=(0.5, 0.96), ncol=len(labels), fontsize=9.0, frameon=False)
    fig.tight_layout(rect=(0.0, 0.0, 1.0, 0.89))
    return fig


def plot_scaling_by_dataset(
    metrics_long_df: pd.DataFrame,
    *,
    metric: str = "zc_cohen_d_mse",
    datasets: Sequence[str] = ALL_EVAL_STUDY_NAMES,
    ncols: int = 3,
    title: str | None = None,
) -> Figure:
    """Plot a small-multiples grid (one subplot per dataset) showing `0.8B -> 4B -> 9B` scaling across regimes."""
    if metric not in METRIC_PLOT_SPECS:
        raise KeyError(f"Unknown metric {metric!r}; expected one of {sorted(METRIC_PLOT_SPECS)}")
    spec = METRIC_PLOT_SPECS[metric]
    _validate_metrics_df(metrics_long_df, ["size_slug", "regime_slug", "dataset", metric])

    available_datasets = [ds for ds in datasets if ds in set(metrics_long_df["dataset"])]
    if not available_datasets:
        raise ValueError("None of the requested datasets exist in metrics_long_df")

    sizes = _ordered_sizes(metrics_long_df)
    regimes = _ordered_regimes(metrics_long_df, include_ots=True)
    x_coords = np.arange(len(sizes), dtype=float)

    n_panels = len(available_datasets)
    n_cols = min(ncols, n_panels)
    n_rows = int(np.ceil(n_panels / n_cols))
    share_y = spec.unit_free

    fig, axes = plt.subplots(
        n_rows,
        n_cols,
        figsize=(3.55 * n_cols, 2.85 * n_rows + 1.05),
        sharex=True,
        sharey=share_y,
        squeeze=False,
    )
    flat_axes = [ax for row in axes for ax in row]

    global_vals = metrics_long_df.loc[metrics_long_df["dataset"].isin(available_datasets), metric].dropna().to_numpy(dtype=float)

    for idx, ds_key in enumerate(available_datasets):
        ax = flat_axes[idx]
        ds_sub = metrics_long_df[metrics_long_df["dataset"] == ds_key]
        ds_vals = ds_sub[metric].dropna().to_numpy(dtype=float)

        # Subtle top badge tag distinguishing Validation vs. Core test vs. Additional test
        if ds_key in VAL_STUDY_NAMES:
            split_tag = "Validation"
            title_color = "#1B365D"
        elif ds_key in TEST_STUDY_NAMES:
            split_tag = "Core test"
            title_color = TEXT_COLOR
        else:
            split_tag = "Additional test"
            title_color = MUTED_COLOR

        for regime_slug in regimes:
            # Keep NaN gaps for uncached intermediate model sizes so lines never bridge missing points
            ys_arr = np.array(
                [
                    np.nan
                    if (
                        val := _lookup_metric_value(
                            metrics_long_df, size_slug=size_slug, regime_slug=regime_slug, dataset=ds_key, metric=metric
                        )
                    )
                    is None
                    else val
                    for size_slug in sizes
                ],
                dtype=float,
            )
            if not np.any(np.isfinite(ys_arr)):
                continue
            if regime_slug == "off-the-shelf":
                ax.plot(
                    x_coords,
                    ys_arr,
                    color=TEXT_COLOR,
                    linestyle="--",
                    linewidth=1.5,
                    marker="o",
                    markersize=6.2,
                    markerfacecolor="white",
                    markeredgecolor=TEXT_COLOR,
                    markeredgewidth=1.3,
                    zorder=4,
                )
            else:
                color = REGIME_PLOT_COLORS.get(regime_slug, "#9467bd")
                ax.plot(
                    x_coords,
                    ys_arr,
                    color=color,
                    linestyle="-",
                    linewidth=1.8,
                    marker="o",
                    markersize=6.0,
                    markerfacecolor=color,
                    markeredgecolor=TEXT_COLOR,
                    markeredgewidth=0.45,
                    zorder=3,
                )

        if spec.reference_value is not None:
            ax.axhline(spec.reference_value, color=REF_LINE_COLOR, linestyle=":", linewidth=0.9, alpha=0.8)
        if spec.log_scale:
            _configure_log_axis(ax, global_vals if share_y else ds_vals, axis="y")
        ax.set_xticks(x_coords)
        ax.set_xticklabels([SIZE_DISPLAY_LABELS.get(s, s) for s in sizes], fontsize=8.8, color=TEXT_COLOR)
        ax.set_xlim(-0.35, len(sizes) - 0.65)
        ax.set_title(
            f"{DATASET_DISPLAY_LABELS.get(ds_key, ds_key)}  [{split_tag}]",
            fontsize=9.6,
            fontweight="bold",
            color=title_color,
        )
        ax.grid(axis="y", color=GRID_COLOR, alpha=0.55, which="both" if spec.log_scale else "major")

    for extra_ax in flat_axes[n_panels:]:
        extra_ax.set_visible(False)

    for row_idx in range(n_rows):
        axes[row_idx][0].set_ylabel(spec.short_title, fontsize=9.2, color=TEXT_COLOR)

    legend_handles = []
    for regime_slug in regimes:
        label = REGIME_DISPLAY_LABELS.get(regime_slug, regime_slug)
        if regime_slug == "off-the-shelf":
            legend_handles.append(
                Line2D(
                    [0],
                    [0],
                    color=TEXT_COLOR,
                    linestyle="--",
                    linewidth=1.5,
                    marker="o",
                    markersize=6.8,
                    markerfacecolor="white",
                    markeredgecolor=TEXT_COLOR,
                    markeredgewidth=1.3,
                    label=label,
                )
            )
        else:
            color = REGIME_PLOT_COLORS.get(regime_slug, "#9467bd")
            legend_handles.append(
                Line2D(
                    [0],
                    [0],
                    color=color,
                    linestyle="-",
                    linewidth=1.8,
                    marker="o",
                    markersize=6.5,
                    markerfacecolor=color,
                    markeredgecolor=TEXT_COLOR,
                    markeredgewidth=0.45,
                    label=label,
                )
            )

    fig_title = title if title is not None else f"Per-dataset scaling across model sizes ({spec.short_title})"
    fig.suptitle(fig_title, y=1.01, fontsize=12, fontweight="bold", color=TEXT_COLOR)
    fig.legend(
        handles=legend_handles,
        loc="upper center",
        bbox_to_anchor=(0.5, 0.97),
        ncol=len(legend_handles),
        fontsize=9.2,
        frameon=False,
    )
    fig.tight_layout(rect=(0.0, 0.0, 1.0, 0.93))
    return fig


# ---------------------------------------------------------------- View 4: Per-dataset slope drill-down


def plot_dataset_slopes(
    dataset: str,
    metrics_long_df: pd.DataFrame,
    betas_by_pair: Mapping[tuple[str, str], pd.DataFrame],
    partworths_by_pair: Mapping[tuple[str, str], pd.DataFrame],
    *,
    mode: str = "y_standardized",
    trained_regime: str = "drones-electricity",
    fallback_regime: str = "electricity",
    sigma_cache_path=DEFAULT_SIGMA_CACHE_PATH,
    regression_filter: str | Sequence[str] | None = None,
    strip_regression_prefix: bool = False,
    divider_after_terms: Sequence[str] = (),
    max_terms: int | None = None,
    xlabel: str | None = None,
    title: str | None = None,
    show_title: bool = True,
    legend_human_label: str = "Human",
) -> Figure:
    """Plot manuscript-style attribute slopes (`Off-the-shelf` vs. trained bars with `Human` vertical reference ticks).

    Mirrors `fig-results-laptops-slopes.png` and `fig-results-vaccines-slopes.png` across `KEV-0.8B | KEV-4B | KEV-9B`.
    Supports `mode` in:
      - `"raw"`: raw dummy-coded OLS slopes (from `betas_by_pair`)
      - `"centered"`: unstandardized zero-centered part-worths in original outcome units
      - `"y_standardized"` (alias `"cohen_d"`): zero-centered part-worths divided by human outcome SD `sigma_y`
      - `"normalized"`: range-normalized part-worths (Sawtooth ZCD, from `partworths_by_pair`)

    Optional `regression_filter` restricts multi-regression datasets to one regression (e.g. `"kantorowicz2026/computers"`
    for laptops only); `strip_regression_prefix=True` removes a leading `"<Prefix> | "` from displayed y-tick labels;
    `divider_after_terms` draws dashed horizontal dividers after matching displayed or raw term labels (e.g. separating
    price levels from non-price attributes).
    """
    valid_modes = ("raw", "centered", "y_standardized", "cohen_d", "normalized")
    if mode not in valid_modes:
        raise ValueError(f"mode must be one of {valid_modes}, got {mode!r}")
    canonical_mode = "y_standardized" if mode == "cohen_d" else mode

    ds_df = metrics_long_df[metrics_long_df["dataset"] == dataset]
    if ds_df.empty:
        raise ValueError(f"No cached entries found for dataset {dataset!r}")

    study = get_study(dataset)
    allowed_regressions: set[str] | None = None
    if regression_filter is not None:
        filter_list = [regression_filter] if isinstance(regression_filter, str) else [str(r) for r in regression_filter]
        if not filter_list:
            raise ValueError(f"{dataset}: regression_filter cannot be empty")
        unknown_regs = [r for r in filter_list if r not in study.attribute_specs]
        if unknown_regs:
            raise KeyError(
                f"regression_filter {unknown_regs!r} not in {dataset} regressions {sorted(study.attribute_specs)}"
            )
        allowed_regressions = set(filter_list)
    sigmas = (
        load_study_sigmas(dataset, sigma_cache_path=sigma_cache_path)
        if canonical_mode in ("centered", "y_standardized")
        else None
    )

    def _filter_frame(frame: pd.DataFrame) -> pd.DataFrame:
        if allowed_regressions is None:
            return frame
        if "model" not in frame.columns:
            raise KeyError(f"{dataset}: cannot apply regression_filter={regression_filter!r} without 'model' column")
        filtered = frame[frame["model"].astype(str).isin(allowed_regressions)]
        if filtered.empty:
            raise ValueError(f"{dataset}: regression_filter={regression_filter!r} matched 0 rows")
        return filtered

    def _extract_series(target_id: str) -> tuple[pd.Series, pd.Series]:
        key = (target_id, dataset)
        if canonical_mode == "raw":
            df = _filter_frame(betas_by_pair[key])
            return df["human_pop_beta"], df["model_pop_beta"]
        if canonical_mode == "normalized":
            df = _filter_frame(partworths_by_pair[key])
            return df["human_pop_beta"], df["model_pop_beta"]
        centered = centered_partworths_df(
            betas_by_pair[key],
            study.attribute_specs,
            sigmas=sigmas,
            dataset_label=f"{target_id}/{dataset}",
        )
        centered = _filter_frame(centered)
        if canonical_mode == "centered":
            return centered["human_zc"], centered["model_zc"]
        return centered["human_cohen_d"], centered["model_cohen_d"]

    sizes = _ordered_sizes(ds_df)
    panel_data: list[tuple[str, pd.Series, pd.Series | None, pd.Series | None, str | None]] = []
    used_fallback = False

    for size_slug in sizes:
        ots_rows = ds_df[(ds_df["size_slug"] == size_slug) & (ds_df["regime_slug"] == "off-the-shelf")]
        tr_rows = ds_df[(ds_df["size_slug"] == size_slug) & (ds_df["regime_slug"] == trained_regime)]
        active_regime: str | None = trained_regime
        if tr_rows.empty:
            tr_rows = ds_df[(ds_df["size_slug"] == size_slug) & (ds_df["regime_slug"] == fallback_regime)]
            active_regime = fallback_regime if not tr_rows.empty else None
            if active_regime is not None:
                used_fallback = True
        if ots_rows.empty and tr_rows.empty:
            continue

        human_ser: pd.Series | None = None
        ots_ser: pd.Series | None = None
        tr_ser: pd.Series | None = None
        if not ots_rows.empty:
            human_ser, ots_ser = _extract_series(str(ots_rows["target_id"].iloc[0]))
        if not tr_rows.empty:
            h_tr, tr_ser = _extract_series(str(tr_rows["target_id"].iloc[0]))
            if human_ser is None:
                human_ser = h_tr
        assert human_ser is not None
        panel_data.append((size_slug, human_ser, ots_ser, tr_ser, active_regime))

    if not panel_data:
        raise ValueError(f"No plottable model panels found for dataset {dataset!r}")

    term_labels = list(panel_data[0][1].index)
    if max_terms is not None and len(term_labels) > max_terms:
        # Keep the terms with largest absolute human effects while preserving original study order
        human_abs = panel_data[0][1].abs()
        top_terms = set(human_abs.nlargest(max_terms).index)
        term_labels = [t for t in term_labels if t in top_terms]

    def _display_term(label: str) -> str:
        if strip_regression_prefix and " | " in label:
            return label.split(" | ", 1)[1]
        return label

    display_term_labels = [_display_term(t) for t in term_labels]
    divider_targets = set(divider_after_terms)
    divider_ys = [
        idx + 0.5
        for idx, (raw_t, disp_t) in enumerate(zip(term_labels, display_term_labels, strict=True))
        if raw_t in divider_targets or disp_t in divider_targets
    ]

    y_coords = np.arange(len(term_labels), dtype=float)
    bar_height = 0.30

    xlabel_by_mode = {
        "raw": "Raw dummy-coded OLS slope",
        "centered": "Unstandardized part-worth",
        "y_standardized": "Standardized part-worth",
        "normalized": "Range-normalized part-worth",
    }

    fig, axes = plt.subplots(
        1,
        len(panel_data),
        figsize=(3.6 * len(panel_data) + 3.2, max(3.6, 0.36 * len(term_labels) + 1.5)),
        sharex=True,
        sharey=True,
        squeeze=False,
    )
    axes_list = list(axes[0])

    for ax, (size_slug, human_ser, ots_ser, tr_ser, active_regime) in zip(axes_list, panel_data, strict=True):
        # Alternating subtle bands per attribute row
        for row_idx in range(len(term_labels)):
            if row_idx % 2 == 1:
                ax.axhspan(row_idx - 0.5, row_idx + 0.5, color=GRID_COLOR, alpha=0.22, zorder=0, linewidth=0)
        for div_y in divider_ys:
            ax.axhline(div_y, color=REF_LINE_COLOR, linestyle="--", linewidth=0.95, alpha=0.8, zorder=3)
        ax.axvline(0.0, color=REF_LINE_COLOR, linestyle=":", linewidth=0.95, zorder=1)

        if ots_ser is not None:
            ax.barh(
                y_coords - bar_height / 2.0,
                ots_ser.loc[term_labels].to_numpy(dtype=float),
                height=bar_height,
                color="#A6A39D",
                zorder=2,
            )
        if tr_ser is not None and active_regime is not None:
            tr_color = REGIME_PLOT_COLORS.get(active_regime, "#1B365D")
            ax.barh(
                y_coords + bar_height / 2.0,
                tr_ser.loc[term_labels].to_numpy(dtype=float),
                height=bar_height,
                color=tr_color,
                zorder=2,
            )

        # Bold dark vertical tick marks for Human reference
        human_vals = human_ser.loc[term_labels].to_numpy(dtype=float)
        for y_pos, h_val in zip(y_coords, human_vals, strict=True):
            ax.plot([h_val, h_val], [y_pos - 0.38, y_pos + 0.38], color=TEXT_COLOR, linewidth=2.2, zorder=4)

        size_heading = SIZE_DISPLAY_LABELS.get(size_slug, size_slug)
        if active_regime is not None and active_regime != trained_regime:
            size_heading = f"{size_heading} ({REGIME_DISPLAY_LABELS.get(active_regime, active_regime)})"
        ax.set_title(size_heading, fontsize=10.5, fontweight="bold", color=TEXT_COLOR)
        ax.set_xlabel(xlabel_by_mode[canonical_mode] if xlabel is None else xlabel, fontsize=9.0, color=TEXT_COLOR)
        ax.grid(axis="x", color=GRID_COLOR, alpha=0.55)

    # Escape literal "$" signs so currency ranges (e.g., "$50-$100") never trigger matplotlib math mode
    escaped_term_labels = [label.replace("$", r"\$") for label in display_term_labels]
    axes_list[0].set_yticks(y_coords)
    axes_list[0].set_yticklabels(escaped_term_labels, fontsize=8.5, color=TEXT_COLOR)
    axes_list[0].set_ylim(-0.55, len(term_labels) - 0.45)
    axes_list[0].invert_yaxis()

    legend_handles = [
        Line2D([0], [0], color="#A6A39D", linewidth=6.0, label="Off-the-shelf"),
        Line2D(
            [0],
            [0],
            color=REGIME_PLOT_COLORS.get(trained_regime, "#1B365D"),
            linewidth=6.0,
            label=REGIME_DISPLAY_LABELS.get(trained_regime, trained_regime),
        ),
    ]
    if used_fallback:
        legend_handles.append(
            Line2D(
                [0],
                [0],
                color=REGIME_PLOT_COLORS.get(fallback_regime, "#2E8B78"),
                linewidth=6.0,
                label=f"{REGIME_DISPLAY_LABELS.get(fallback_regime, fallback_regime)} (fallback)",
            )
        )
    legend_handles.append(
        Line2D([0], [0], color=TEXT_COLOR, marker="|", linestyle="None", markersize=11, markeredgewidth=2.2, label=legend_human_label)
    )

    if show_title:
        ds_label = DATASET_DISPLAY_LABELS.get(dataset, dataset)
        fig_title = title if title is not None else f"{ds_label}: {xlabel_by_mode[canonical_mode].lower()}s"
        fig.suptitle(fig_title, y=1.01, fontsize=11.5, fontweight="bold", color=TEXT_COLOR)
        legend_y = 0.965
        top_margin = 0.92
    else:
        legend_y = 0.995
        top_margin = 0.95

    fig.legend(
        handles=legend_handles,
        loc="upper center",
        bbox_to_anchor=(0.58, legend_y),
        ncol=len(legend_handles),
        fontsize=9.0,
        frameon=False,
    )
    fig.tight_layout(rect=(0.0, 0.0, 1.0, top_margin))
    return fig


# ---------------------------------------------------------------- Multi-metric summary table


def build_multi_metric_summary_table(
    metrics_long_df: pd.DataFrame,
    *,
    datasets: Sequence[str] = TEST_STUDY_NAMES,
) -> pd.DataFrame:
    """Summarize all four OLS metrics, `ce_over_null`, `range_ratio`, and `% change vs. Off-the-shelf`.

    Uses geometric mean across `datasets` for the four OLS MSEs (strictly unit-invariant even for raw/centered OLS)
    and arithmetic mean for `ce_over_null` and `range_ratio`, computed only when every dataset in `datasets` is cached.
    """
    required = ["size_slug", "size_label", "regime_slug", "regime_label", "dataset", *FOUR_OLS_METRICS, "ce_over_null", "range_ratio"]
    _validate_metrics_df(metrics_long_df, required)

    target_datasets = list(dict.fromkeys(str(ds) for ds in datasets))
    sub = metrics_long_df[metrics_long_df["dataset"].isin(target_datasets)]
    if sub.empty:
        return pd.DataFrame()

    rows: list[dict[str, object]] = []
    for (size_slug, regime_slug), grp in sub.groupby(["size_slug", "regime_slug"], sort=False):
        if set(grp["dataset"]) != set(target_datasets):
            continue
        row: dict[str, object] = {
            "size_slug": size_slug,
            "Model": str(grp["size_label"].iloc[0]),
            "regime_slug": regime_slug,
            "Regime": str(grp["regime_label"].iloc[0]),
            "n_datasets": len(target_datasets),
        }
        for metric in FOUR_OLS_METRICS:
            vals = grp[metric].to_numpy(dtype=float)
            row[metric] = float(np.exp(np.mean(np.log(vals))))
        row["ce_over_null"] = float(np.mean(grp["ce_over_null"].to_numpy(dtype=float)))
        row["range_ratio"] = float(np.mean(grp["range_ratio"].to_numpy(dtype=float)))
        rows.append(row)

    if not rows:
        return pd.DataFrame()

    summary = pd.DataFrame(rows)
    size_ord = {s: i for i, s in enumerate(SIZE_ORDER)}
    reg_ord = {r: i for i, r in enumerate(REGIME_ORDER)}
    summary["_s"] = summary["size_slug"].map(lambda s: size_ord.get(s, 99))
    summary["_r"] = summary["regime_slug"].map(lambda r: reg_ord.get(r, 99))
    summary = summary.sort_values(["_s", "_r"]).drop(columns=["_s", "_r"]).reset_index(drop=True)

    # Add % change vs. same-size Off-the-shelf for each of the four OLS metrics
    ots_by_size = (
        summary[summary["regime_slug"] == "off-the-shelf"].set_index("size_slug")[list(FOUR_OLS_METRICS)].to_dict("index")
    )
    for metric in FOUR_OLS_METRICS:
        pct_col = f"{metric}_pct_vs_ots"
        pcts: list[float] = []
        for r in summary.itertuples(index=False):
            if r.regime_slug == "off-the-shelf" or r.size_slug not in ots_by_size:
                pcts.append(np.nan)
            else:
                base = float(ots_by_size[r.size_slug][metric])
                cur = float(getattr(r, metric))
                pcts.append(100.0 * (cur - base) / base)
        summary[pct_col] = pcts

    return summary.drop(columns=["size_slug", "regime_slug"]).set_index(["Model", "Regime"])


# ---------------------------------------------------------------- Shared manuscript asset helpers (CPU-only)


def save_figure_assets(fig: Figure, output_stem: Path | str, *, dpi: int = 300) -> tuple[Path, Path]:
    """Write both `<stem>.png` (raster) and `<stem>.pdf` (vector) publication assets and return both paths."""
    stem_path = Path(output_stem)
    stem_path.parent.mkdir(parents=True, exist_ok=True)
    png_path = stem_path.with_suffix(".png")
    pdf_path = stem_path.with_suffix(".pdf")
    fig.savefig(png_path, dpi=dpi, bbox_inches="tight", facecolor="white")
    fig.savefig(pdf_path, bbox_inches="tight", facecolor="white")
    return png_path, pdf_path


def load_exp1_eval_bundle(
    exp1_dir: Path | str,
    *,
    datasets: Sequence[str] = ALL_EVAL_STUDY_NAMES,
    run_subdirs: Sequence[str] = ("runs/model-size-regime",),
    require_complete: bool = True,
) -> tuple[pd.DataFrame, dict[tuple[str, str], pd.DataFrame], dict[tuple[str, str], pd.DataFrame]]:
    """Load the canonical exp1 cached evaluation tables strictly on CPU for manuscript figures and tables.

    Discovers the `Off-the-shelf` baselines plus every finished run under `run_subdirs`, audits cache coverage across
    `datasets`, and raises `RuntimeError` when `require_complete=True` and any `(model, dataset)` pair is not cached.
    """
    root = Path(exp1_dir).resolve()
    run_roots = [root / subdir for subdir in run_subdirs]
    ots_cache_dir = root / ".cache" / "test_eval" / "off_the_shelf"
    legacy_step0_cache_dir = root / ".cache" / "persona_study"
    sigma_cache_path = root / ".cache" / "test_eval" / "study_sigmas.json"

    targets = discover_eval_targets(run_roots, ots_cache_dir=ots_cache_dir)
    plan = audit_test_eval_plan(
        targets,
        datasets=datasets,
        legacy_step0_cache_dir=legacy_step0_cache_dir,
    )
    uncached = [item for item in plan.items if item.state != STATUS_CACHED]
    if require_complete and uncached:
        missing_summary = ", ".join(f"{item.target.target_id} x {item.dataset} ({item.state})" for item in uncached[:8])
        suffix = f" ... (+{len(uncached) - 8} more)" if len(uncached) > 8 else ""
        raise RuntimeError(
            f"Incomplete exp1 evaluation cache ({len(uncached)}/{len(plan.items)} uncached): {missing_summary}{suffix}. "
            "Run 01-eval-test-datasets.ipynb on GPU to populate missing cache entries first."
        )
    return load_cached_results(plan, sigma_cache_path=sigma_cache_path)


@dataclass(frozen=True)
class ValidationCurveBundle:
    """Step-by-step training and validation curves for one finished exp1 run, including y-standardized MSE."""

    run_id: str
    size_slug: str
    regime_slug: str
    validators: tuple[str, ...]
    best_step: int
    total_steps: int
    epochs: float
    steps_df: pd.DataFrame
    val_df: pd.DataFrame


def _infer_size_and_regime_from_run(run_dir: Path, run_info: Mapping[str, object]) -> tuple[str, str]:
    identity = run_info["identity"]
    config = identity["config"]
    run_metadata = identity["run_metadata"]
    # Strip `@<git_revision>` before matching size so hex bytes in the revision SHA (e.g. `4bbcd9`) never collide
    model_repo = str(run_metadata["model"]["base"]).split("@", 1)[0].lower()
    if model_repo.endswith("0.8b") or model_repo.endswith("0_8b"):
        size_slug = "0.8b"
    elif model_repo.endswith("4b"):
        size_slug = "4b"
    elif model_repo.endswith("9b"):
        size_slug = "9b"
    else:
        raise ValueError(f"{run_dir.name}: cannot infer model size from base {run_metadata['model']['base']!r}")

    raw_regime = str(config["regime_name"]).strip().lower().replace("_", "-")
    if raw_regime not in ("electricity", "drones", "drones-electricity"):
        raise ValueError(f"{run_dir.name}: unexpected regime_name {raw_regime!r}")
    return size_slug, raw_regime


def load_validation_curve_history(
    run_dir: Path | str,
    *,
    sigma_cache_path: Path | str = DEFAULT_SIGMA_CACHE_PATH,
) -> ValidationCurveBundle:
    """Load training steps and validation curves for one finished run, adding per-step y-standardized part-worth MSE.

    For every step recorded in `val_history.csv`, loads `betas/step_{step:06d}.csv` and computes each validator's
    `y-standardized part-worth MSE` (`zc_cohen_d_mse`) using the exact same `compute_centered_ols_metrics` and human
    outcome SDs `sigma_y` used in main evaluation tables and figures, plus the equal-weight composite mean
    `val/zc_cohen_d_mse` across all validators configured for the run.
    """
    run_path = Path(run_dir).resolve()
    run_json_path = run_path / "run.json"
    steps_csv_path = run_path / "steps.csv"
    val_csv_path = run_path / "val_history.csv"
    for required_file in (run_json_path, steps_csv_path, val_csv_path):
        if not required_file.is_file():
            raise FileNotFoundError(f"{run_path.name}: missing required run file {required_file}")

    run_info = json.loads(run_json_path.read_text(encoding="utf-8"))
    if run_info["status"] != "finished":
        raise ValueError(f"{run_path.name}: expected status='finished', got {run_info['status']!r}")

    size_slug, regime_slug = _infer_size_and_regime_from_run(run_path, run_info)
    config = run_info["identity"]["config"]
    summary = run_info["summary"]
    validators = tuple(str(v) for v in config["val_datasets"])
    if not validators:
        raise ValueError(f"{run_path.name}: config.val_datasets is empty")

    best_step = int(summary["best_step"])
    total_steps = int(summary["total_steps"])
    epochs = float(summary["epochs"])
    if total_steps <= 0 or epochs <= 0.0:
        raise ValueError(f"{run_path.name}: invalid total_steps={total_steps} or epochs={epochs}")

    steps_df = pd.read_csv(steps_csv_path)
    val_df = pd.read_csv(val_csv_path)
    if steps_df.empty or val_df.empty:
        raise ValueError(f"{run_path.name}: steps.csv or val_history.csv is empty")

    # Continuous epoch axis matching the v1 training curves figure (0 -> epochs)
    steps_df = steps_df.copy()
    steps_df["epoch_float"] = steps_df["step"].astype(float) * (epochs / float(total_steps))
    val_df = val_df.copy()
    val_df["epoch_float"] = val_df["step"].astype(float) * (epochs / float(total_steps))

    # Load study specs and human outcome SDs once per validator
    studies_by_val = {val_name: get_study(val_name) for val_name in validators}
    sigmas_by_val = {
        val_name: load_study_sigmas(val_name, sigma_cache_path=sigma_cache_path) for val_name in validators
    }

    per_val_zc_d: dict[str, list[float]] = {val_name: [] for val_name in validators}
    per_val_zc_raw: dict[str, list[float]] = {val_name: [] for val_name in validators}
    composite_zc_d: list[float] = []

    for val_name in validators:
        norm_col = f"{val_name}/norm_beta_mse"
        if norm_col not in val_df.columns:
            raise KeyError(f"{val_csv_path}: missing required column {norm_col!r}")

    for row in val_df.itertuples(index=False):
        step_int = int(row.step)
        betas_csv = run_path / "betas" / f"step_{step_int:06d}.csv"
        if not betas_csv.is_file():
            raise FileNotFoundError(
                f"{run_path.name}: missing per-step validation betas file {betas_csv} for step={step_int}"
            )
        step_betas_df = pd.read_csv(betas_csv)
        if "validator" not in step_betas_df.columns or "term" not in step_betas_df.columns:
            raise KeyError(f"{betas_csv}: expected 'validator' and 'term' columns")

        step_zc_d_values: list[float] = []
        for val_name in validators:
            val_betas = step_betas_df[step_betas_df["validator"].astype(str) == val_name].set_index("term")
            if val_betas.empty:
                raise ValueError(f"{betas_csv}: no rows for validator {val_name!r}")
            centered_metrics = compute_centered_ols_metrics(
                val_betas,
                studies_by_val[val_name].attribute_specs,
                sigmas=sigmas_by_val[val_name],
                dataset_label=f"{run_path.name}/step_{step_int}/{val_name}",
            )
            per_val_zc_d[val_name].append(centered_metrics["zc_cohen_d_mse"])
            per_val_zc_raw[val_name].append(centered_metrics["zc_raw_mse"])
            step_zc_d_values.append(centered_metrics["zc_cohen_d_mse"])

        composite_zc_d.append(float(np.mean(step_zc_d_values)))

    for val_name in validators:
        val_df[f"{val_name}/zc_cohen_d_mse"] = per_val_zc_d[val_name]
        val_df[f"{val_name}/zc_raw_mse"] = per_val_zc_raw[val_name]
    val_df["val/zc_cohen_d_mse"] = composite_zc_d
    # Equal-weight composite range-normalized MSE across validators for optional appendix checks
    val_df["val/norm_beta_mse"] = val_df[[f"{v}/norm_beta_mse" for v in validators]].mean(axis=1)

    return ValidationCurveBundle(
        run_id=run_path.name,
        size_slug=size_slug,
        regime_slug=regime_slug,
        validators=validators,
        best_step=best_step,
        total_steps=total_steps,
        epochs=epochs,
        steps_df=steps_df,
        val_df=val_df,
    )


def load_exp1_validation_curves(
    exp1_dir: Path | str,
    *,
    run_subdir: str = "runs/model-size-regime",
) -> list[ValidationCurveBundle]:
    """Load `ValidationCurveBundle` for every finished run under `exp1_dir / run_subdir` in canonical size/regime order."""
    root = Path(exp1_dir).resolve()
    runs_root = root / run_subdir
    if not runs_root.is_dir():
        raise FileNotFoundError(f"Run directory does not exist: {runs_root}")
    sigma_cache_path = root / ".cache" / "test_eval" / "study_sigmas.json"

    bundles = [
        load_validation_curve_history(run_json.parent, sigma_cache_path=sigma_cache_path)
        for run_json in sorted(runs_root.rglob("run.json"))
    ]
    if not bundles:
        raise ValueError(f"No finished runs found under {runs_root}")

    size_ord = {s: i for i, s in enumerate(SIZE_ORDER)}
    reg_ord = {r: i for i, r in enumerate(REGIME_ORDER)}
    bundles.sort(key=lambda b: (size_ord.get(b.size_slug, 99), reg_ord.get(b.regime_slug, 99), b.run_id))
    return bundles


def plot_training_curves(
    bundles: Sequence[ValidationCurveBundle],
    *,
    val_ce_col: str = "val/ce_over_null",
    val_mse_col: str = "val/zc_cohen_d_mse",
    val_ce_ylabel: str = r"Validation CE / $\ln(K)$",
    val_mse_ylabel: str = "Validation standardized\npart-worth MSE",
    smooth_window: int = 25,
    show_title: bool = False,
    title: str | None = None,
) -> Figure:
    """Plot a publication 3 x 3 training/validation trajectory grid (`KEV-0.8B | KEV-4B | KEV-9B`).

    Rows share y-axes across model sizes:
      - Row 1: Smoothed training cross-entropy (`steps.csv: ce_loss`)
      - Row 2: Composite validation cross-entropy (`val/ce_over_null`, checkpoint selection criterion)
      - Row 3: Composite validation y-standardized part-worth MSE (`val/zc_cohen_d_mse`, log scale) with markers at
        each run's selected `best_step` checkpoint.
    """
    if not bundles:
        raise ValueError("bundles is empty; nothing to plot")

    sizes = [s for s in SIZE_ORDER if any(b.size_slug == s for b in bundles)]
    regimes = [r for r in ("electricity", "drones", "drones-electricity") if any(b.regime_slug == r for b in bundles)]
    by_key: dict[tuple[str, str], ValidationCurveBundle] = {}
    for bundle in bundles:
        key = (bundle.size_slug, bundle.regime_slug)
        if key in by_key:
            raise ValueError(f"Duplicate bundle for {key}: {by_key[key].run_id} and {bundle.run_id}")
        by_key[key] = bundle

    fig, axes = plt.subplots(
        3,
        len(sizes),
        figsize=(3.55 * len(sizes) + 1.2, 7.6),
        sharex=True,
        sharey="row",
        squeeze=False,
    )

    all_mse_vals: list[float] = []
    for bundle in bundles:
        if val_ce_col not in bundle.val_df.columns:
            raise KeyError(f"{bundle.run_id}: missing validation column {val_ce_col!r}")
        if val_mse_col not in bundle.val_df.columns:
            raise KeyError(f"{bundle.run_id}: missing validation column {val_mse_col!r}")
        vals = bundle.val_df[val_mse_col].dropna().to_numpy(dtype=float)
        all_mse_vals.extend(vals[vals > 0.0].tolist())

    for col_idx, size_slug in enumerate(sizes):
        ax_tr = axes[0][col_idx]
        ax_ce = axes[1][col_idx]
        ax_mse = axes[2][col_idx]

        for regime_slug in regimes:
            bundle = by_key.get((size_slug, regime_slug))
            if bundle is None:
                continue
            color = REGIME_PLOT_COLORS[regime_slug]

            # Row 1: Smoothed training cross-entropy over continuous epochs
            tr_ce = bundle.steps_df["ce_loss"].rolling(window=smooth_window, min_periods=1).mean()
            ax_tr.plot(
                bundle.steps_df["epoch_float"].to_numpy(dtype=float),
                tr_ce.to_numpy(dtype=float),
                color=color,
                linewidth=1.55,
            )

            # Row 2: Validation CE / ln(K) (checkpoint selection criterion)
            val_epochs = bundle.val_df["epoch_float"].to_numpy(dtype=float)
            val_ce = bundle.val_df[val_ce_col].to_numpy(dtype=float)
            ax_ce.plot(val_epochs, val_ce, color=color, linewidth=1.6)

            # Row 3: Validation standardized part-worth MSE (log scale) + selected best_step marker
            val_mse = bundle.val_df[val_mse_col].to_numpy(dtype=float)
            ax_mse.plot(val_epochs, val_mse, color=color, linewidth=1.6)

            best_rows = bundle.val_df[bundle.val_df["step"].astype(int) == bundle.best_step]
            if best_rows.empty:
                raise ValueError(f"{bundle.run_id}: best_step={bundle.best_step} not found in val_history.csv")
            best_epoch = float(best_rows["epoch_float"].iloc[0])
            best_ce = float(best_rows[val_ce_col].iloc[0])
            best_mse = float(best_rows[val_mse_col].iloc[0])
            ax_ce.scatter([best_epoch], [best_ce], s=44, color=color, edgecolors=TEXT_COLOR, linewidths=0.9, zorder=5)
            ax_mse.scatter([best_epoch], [best_mse], s=44, color=color, edgecolors=TEXT_COLOR, linewidths=0.9, zorder=5)

        ax_tr.set_title(SIZE_DISPLAY_LABELS[size_slug], fontsize=11, fontweight="bold", color=TEXT_COLOR)
        ax_mse.set_xlabel("Epoch", fontsize=9.5, color=TEXT_COLOR)
        ax_ce.axhline(1.0, color=REF_LINE_COLOR, linestyle=":", linewidth=0.9, alpha=0.75, zorder=0)

        for ax in (ax_tr, ax_ce, ax_mse):
            ax.grid(color=GRID_COLOR, alpha=0.55)
            ax.set_xticks([0, 1, 2, 3])

        if all_mse_vals:
            _configure_log_axis(ax_mse, np.asarray(all_mse_vals, dtype=float), axis="y")
            ax_mse.grid(color=GRID_COLOR, alpha=0.55, which="both")

    axes[0][0].set_ylabel("Training CE", fontsize=9.5, color=TEXT_COLOR)
    axes[1][0].set_ylabel(val_ce_ylabel, fontsize=9.5, color=TEXT_COLOR)
    axes[2][0].set_ylabel(val_mse_ylabel, fontsize=9.5, color=TEXT_COLOR)

    legend_handles = [
        Line2D([0], [0], color=REGIME_PLOT_COLORS[slug], linewidth=1.8, label=REGIME_DISPLAY_LABELS[slug])
        for slug in regimes
    ]
    legend_handles.append(
        Line2D(
            [0],
            [0],
            marker="o",
            linestyle="None",
            markersize=6.5,
            markerfacecolor="white",
            markeredgecolor=TEXT_COLOR,
            markeredgewidth=1.1,
            label="Selected checkpoint",
        )
    )

    if show_title:
        fig_title = title if title is not None else "Training cross-entropy and validation trajectories over choice training"
        fig.suptitle(fig_title, y=1.01, fontsize=11.5, fontweight="bold", color=TEXT_COLOR)
        legend_y = 0.972
        top_margin = 0.935
    else:
        legend_y = 0.995
        top_margin = 0.95

    fig.legend(
        handles=legend_handles,
        loc="upper center",
        bbox_to_anchor=(0.53, legend_y),
        ncol=len(legend_handles),
        fontsize=9.2,
        frameon=False,
    )
    fig.tight_layout(rect=(0.0, 0.0, 1.0, top_margin))
    return fig
