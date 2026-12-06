"""Figures that compare OLS part-worth errors across datasets, model sizes, and training regimes.

All plotting functions run on the CPU and read the stored evaluation tables produced by `src.test_eval_cache`.
Four error measures are available.
  1. `beta_mse`: the MSE of the dummy-coded OLS coefficients, in the original units of the outcome.
  2. `zc_raw_mse`: the MSE of the zero-centered part-worths, in the original units of the outcome.
  3. `zc_cohen_d_mse`: the MSE of the zero-centered part-worths after dividing each regression by the standard
     deviation of the human outcome, `sigma_y`. This is the measure reported in the paper, labeled
     `Standardized part-worth MSE` in the figures.
  4. `norm_beta_mse`: the MSE of range-normalized part-worths (zero-centered differences scaled to a mean attribute
     range of one), which does not depend on the scale of the outcome.

The visual style is imported from `assets/plot_style.py`. The colors, markers, vertical offsets, line styles, and
typographic defaults of the entities `Off-the-shelf`, `Electricity`, `Drones`, `Drones + Electricity`, and `Human`
are defined in `plot_style.ENTITY_STYLES`. Panels for the model sizes (`KEV-0.8B`, `KEV-4B`, `KEV-9B`) share their
axes, so that datasets and model sizes can be compared directly.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
import json
from pathlib import Path
import sys

from matplotlib.figure import Figure
from matplotlib.lines import Line2D
import matplotlib.pyplot as plt
import matplotlib.ticker as mticker
import matplotlib.transforms as mtransforms
import numpy as np
import pandas as pd

_ASSETS_DIR = Path(__file__).resolve().parents[2] / "assets"
if not (_ASSETS_DIR / "plot_style.py").is_file():
    raise FileNotFoundError(f"Missing central plot style module at {_ASSETS_DIR / 'plot_style.py'}")
if str(_ASSETS_DIR) not in sys.path:
    sys.path.insert(0, str(_ASSETS_DIR))

from plot_style import (
    CONNECTOR_COLOR,
    CURVE_GRID_COLOR,
    DIVIDER_COLOR,
    ENTITY_STYLES,
    FIG2_STYLE,
    GRID_COLOR,
    IMPROVE_TINT,
    MARKER_DARK_EDGE,
    MUTED_COLOR,
    REF_LINE_COLOR,
    REGIME_PLOT_COLORS,
    REGIME_Y_OFFSETS,
    REGRESS_TINT,
    ROW_BAND_COLOR,
    TEXT_COLOR,
    apply_paper_style,
    get_entity_style,
    legend_bar_handle,
    legend_human_tick_handle,
    legend_line_handle,
    legend_marker_handle,
    line_kwargs,
    save_figure,
    scatter_kwargs,
)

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

# ---------------------------------------------------------------- Order and labels of datasets and regimes

SIZE_ORDER: tuple[str, ...] = ("0.8b", "4b", "9b")
SIZE_DISPLAY_LABELS: dict[str, str] = {
    "0.8b": "KEV-0.8B",
    "4b": "KEV-4B",
    "9b": "KEV-9B",
}

REGIME_ORDER: tuple[str, ...] = ("off-the-shelf", "electricity", "drones", "drones-electricity")
REGIME_DISPLAY_LABELS: dict[str, str] = {slug: ENTITY_STYLES[slug].label for slug in REGIME_ORDER}

DATASET_DISPLAY_LABELS: dict[str, str] = {
    "kriner2026": "Flights",
    "forsythe2023": "EV adoption",
    "kantorowicz2026": "Consumer rights",
    "magistro2025": "AI & offshoring",
    "grummon2025": "Food labels",
    "covid": "Vaccine attributes",
    "kreps2021": "Vaccine incentives",
    "grummon2023_labels": "Vending choice",
}

DEFAULT_ROW_GROUPS: tuple[tuple[str, tuple[str, ...]], ...] = (
    ("Validation", ("kriner2026", "forsythe2023")),
    ("Test", ("kantorowicz2026", "magistro2025", "kreps2021", "covid", "grummon2025", "grummon2023_labels")),
)

# The manuscript groups the datasets by their role (validation or test)
MANUSCRIPT_ROW_GROUPS: tuple[tuple[str, tuple[str, ...]], ...] = (
    ("Validation", ("kriner2026", "forsythe2023")),
    ("Test", ("kantorowicz2026", "magistro2025", "kreps2021", "covid", "grummon2025", "grummon2023_labels")),
)


@dataclass(frozen=True)
class MetricPlotSpec:
    """Display and axis settings of one evaluation metric."""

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


# ---------------------------------------------------------------- Internal helper functions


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
    """Restrict the row groups to `datasets`, preserving the order of the groups and appending any datasets without a group."""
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
    """Compute the y-coordinates, the extent of each group, and the positions of the dashed dividers of a grouped horizontal plot."""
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


def _bracket_x_left_of_ticklabels(fig: Figure, ax: plt.Axes, gap_inches: float = 0.08) -> float:
    """Return the x position, as a fraction of the axes, immediately to the left of the widest y tick label of `ax`."""
    renderer = fig.canvas.get_renderer()
    label_lefts = []
    for label in ax.get_yticklabels():
        if label.get_text():
            label_lefts.append(label.get_window_extent(renderer=renderer).x0)
    leftmost_pixel = min(label_lefts) - gap_inches * fig.dpi
    axes_box = ax.get_window_extent(renderer=renderer)
    return (leftmost_pixel - axes_box.x0) / axes_box.width


def _draw_group_brackets(
    ax: plt.Axes,
    group_spans: Sequence[tuple[str, float, float]],
    *,
    bracket_x: float = -0.46,
    bracket_tick: float = 0.03,
    fontsize: float = 8.5,
) -> None:
    """Draw italic group labels and vertical brackets to the left of the y-axis of the first panel."""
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
    """Choose logarithmic ticks that do not overlap, adapted to the number of decades spanned by the data."""
    positive = values[np.isfinite(values) & (values > 0.0)]
    if positive.size == 0:
        return
    vmin = float(np.min(positive))
    vmax = float(np.max(positive))
    decades = np.log10(vmax) - np.log10(vmin)

    # Pad the limits in logarithmic space so that markers at the edges are not clipped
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
        # On x-axes, ticks at (1, 3) are spaced evenly (about half a decade), so that labels such as 0.0005 and 0.001 do not overlap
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

    # Wide range (e.g., OLS coefficients including calories): powers of 10 with plain formatting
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
    """Return the unique metric value for `(size_slug, regime_slug, dataset)`, or `None` if no evaluation is stored."""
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
    """Build summary rows from complete cases (`Validation mean`, `Core test mean`, and `All test mean`).

    A summary value is computed for `(size_slug, regime_slug)` only when every dataset of the subset has a stored
    evaluation, so that summaries are never based on different sets of datasets.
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


# ---------------------------------------------------------------- View 1: dumbbell plot in the style of the manuscript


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
    """Plot a horizontal dumbbell comparison of one metric in three panels (`KEV-0.8B`, `KEV-4B`, `KEV-9B`).

    The layout follows `fig-results-overall.png`. The panels share a y-axis of grouped datasets with brackets on the
    left and a logarithmic x-axis (linear for `ce_over_null`). Each training regime is drawn as a colored marker, and a
    horizontal connector marks the change from the off-the-shelf model to the primary trained regime. When
    `Drones + Electricity` has no stored evaluation for a model size, a dashed connector to `Electricity` is drawn instead.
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

    # By default, rows with complete-case means are added only for metrics without units
    add_summaries = spec.unit_free if include_summary_rows is None else bool(include_summary_rows)
    plot_df = metrics_long_df[metrics_long_df["dataset"].isin(available_datasets)].copy()
    if add_summaries:
        summary_df, summary_defs = _compute_summary_rows_df(plot_df, metric=metric, datasets=available_datasets)
        if not summary_df.empty and summary_defs:
            plot_df = pd.concat([plot_df, summary_df], ignore_index=True)
            resolved_groups.append(("Summary", [key for key, _ in summary_defs]))
            for key, label in summary_defs:
                display_labels[key] = label

    apply_paper_style()

    ordered_keys, y_positions, group_spans, divider_ys = _layout_group_rows(
        resolved_groups,
        group_gap=FIG2_STYLE.group_gap,
    )
    y_min = float(y_positions[0]) - 0.65
    y_max = float(y_positions[-1]) + 0.65

    sizes = _ordered_sizes(plot_df)
    regimes = _ordered_regimes(plot_df, include_ots=True)
    draw_regimes = [slug for slug in FIG2_STYLE.draw_order if slug in regimes] + [
        slug for slug in regimes if slug not in FIG2_STYLE.draw_order
    ]
    legend_regimes = [slug for slug in FIG2_STYLE.legend_order if slug in regimes] + [
        slug for slug in regimes if slug not in FIG2_STYLE.legend_order
    ]

    if len(sizes) == 3 and not add_summaries and len(ordered_keys) == 8:
        figsize = FIG2_STYLE.figsize
    else:
        figsize = (3.55 * len(sizes) + 2.8, 0.58 * (y_max - y_min) + 1.95)

    fig, axes = plt.subplots(
        1,
        len(sizes),
        figsize=figsize,
        sharex=True,
        sharey=True,
        squeeze=False,
        facecolor="white",
    )
    axes_list = list(axes[0])
    used_fallback_connector = False

    all_plot_values = plot_df[metric].dropna().to_numpy(dtype=float)

    for ax, size_slug in zip(axes_list, sizes, strict=True):
        if FIG2_STYLE.row_bands:
            for row_idx, y_coord in enumerate(y_positions):
                if row_idx % 2 == 1:
                    ax.axhspan(y_coord - 0.48, y_coord + 0.48, color=FIG2_STYLE.row_band_color, zorder=0, linewidth=0)
        # Dashed lines separate the groups of datasets
        for divider_y in divider_ys:
            ax.axhline(divider_y, color=FIG2_STYLE.divider_color, linestyle="--", linewidth=0.9, zorder=1)
        if spec.reference_value is not None:
            ax.axvline(spec.reference_value, color=REF_LINE_COLOR, linestyle=":", linewidth=1.0, alpha=0.8, zorder=1)

        # Horizontal connector from the off-the-shelf model to the primary trained regime (dashed when the fallback regime is used)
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
                ax.plot(
                    [primary_val, ots_val],
                    [bar_y, bar_y],
                    color=FIG2_STYLE.connector_color,
                    linewidth=FIG2_STYLE.connector_width,
                    solid_capstyle="round",
                    zorder=2,
                )
            else:
                fb_val = _lookup_metric_value(
                    plot_df, size_slug=size_slug, regime_slug=fallback_trained_regime, dataset=ds_key, metric=metric
                )
                if fb_val is not None:
                    used_fallback_connector = True
                    y_ots = y_coord + REGIME_Y_OFFSETS["off-the-shelf"]
                    y_fb = y_coord + REGIME_Y_OFFSETS[fallback_trained_regime]
                    ax.plot(
                        [fb_val, ots_val],
                        [y_fb, y_ots],
                        color=FIG2_STYLE.connector_color,
                        linestyle="--",
                        linewidth=1.6,
                        alpha=0.9,
                        zorder=2,
                    )

        # Plot the points of each regime with the drawing order and markers defined in the shared style
        for regime_slug in draw_regimes:
            style = get_entity_style(regime_slug)
            xs: list[float] = []
            ys: list[float] = []
            for y_coord, ds_key in zip(y_positions, ordered_keys, strict=True):
                val = _lookup_metric_value(
                    plot_df, size_slug=size_slug, regime_slug=regime_slug, dataset=ds_key, metric=metric
                )
                if val is not None:
                    xs.append(val)
                    ys.append(y_coord + style.y_offset)
            if not xs:
                continue
            ax.scatter(xs, ys, label=style.label, **scatter_kwargs(regime_slug))

        if spec.log_scale:
            _configure_log_axis(ax, all_plot_values, axis="x")
            ax.grid(axis="x", which="major", color=GRID_COLOR, alpha=FIG2_STYLE.major_grid_alpha, linewidth=0.8)
            ax.grid(axis="x", which="minor", color=GRID_COLOR, alpha=FIG2_STYLE.minor_grid_alpha, linewidth=0.55)
        else:
            if all_plot_values.size > 0:
                lo = float(np.min(all_plot_values))
                hi = float(np.max(all_plot_values))
                pad = 0.08 * max(hi - lo, 0.05)
                ax.set_xlim(lo - pad, hi + pad)
            ax.grid(axis="x", color=GRID_COLOR, alpha=FIG2_STYLE.major_grid_alpha, linewidth=0.8)
        ax.set_axisbelow(True)

        ax.set_title(SIZE_DISPLAY_LABELS[size_slug], fontsize=11, fontweight="bold", color=TEXT_COLOR)
        ax.set_xlabel(spec.xlabel if xlabel is None else xlabel, fontsize=9.5, color=TEXT_COLOR)

    axes_list[0].set_yticks(y_positions)
    axes_list[0].set_yticklabels([display_labels[k] for k in ordered_keys], fontsize=9.2, color=TEXT_COLOR)
    axes_list[0].set_ylim(y_min, y_max)
    axes_list[0].invert_yaxis()

    # Common legend for all panels, ordered as in FIG2_STYLE.legend_order
    legend_handles = [legend_marker_handle(regime_slug) for regime_slug in legend_regimes]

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

    # The brackets are drawn after the layout is final, immediately to the left of the widest dataset label
    if bracket_x is None:
        resolved_bracket_x = _bracket_x_left_of_ticklabels(fig, axes_list[0])
    else:
        resolved_bracket_x = bracket_x
    _draw_group_brackets(axes_list[0], group_spans, bracket_x=resolved_bracket_x)
    return fig


# ---------------------------------------------------------------- View 2: grid of training-gain ratios for four metrics


def plot_training_gain_grid(
    metrics_long_df: pd.DataFrame,
    *,
    metrics: Sequence[str] = FOUR_OLS_METRICS,
    datasets: Sequence[str] = ALL_EVAL_STUDY_NAMES,
    row_groups: Sequence[tuple[str, Sequence[str]]] | None = None,
    title: str | None = None,
) -> Figure:
    """Plot the ratio `MSE_trained / MSE_off_the_shelf` for the four OLS metrics (columns) and the model sizes (rows).

    Dividing the error on each dataset by the error of the off-the-shelf model of the same size places outcomes measured
    in calories, rating points, and binary choices on a common dimensionless axis, on which values below 1.0 indicate
    that training reduces the error and values above 1.0 indicate that it increases the error. Comparing the four
    columns shows where the four OLS metrics agree and where they differ.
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

    # Compute all valid ratios of the grid first, so that every panel shares one logarithmic x-axis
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

    apply_paper_style()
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

            # Background shading: green left of 1.0 (improvement) and rose right of 1.0 (worse than the off-the-shelf model)
            ax.axvspan(x_lo, 1.0, color=IMPROVE_TINT, alpha=0.40, zorder=0, linewidth=0)
            ax.axvspan(1.0, x_hi, color=REGRESS_TINT, alpha=0.40, zorder=0, linewidth=0)
            ax.axvline(1.0, color=TEXT_COLOR, linestyle="--", linewidth=1.1, alpha=0.85, zorder=1)

            for divider_y in divider_ys:
                ax.axhline(divider_y, color=DIVIDER_COLOR, linestyle="--", linewidth=0.75, alpha=0.65, zorder=1)

            for regime_slug in trained_regimes:
                style = get_entity_style(regime_slug)
                xs: list[float] = []
                ys: list[float] = []
                for y_coord, ds_key in zip(y_positions, ordered_keys, strict=True):
                    ratio = ratio_lookup.get((size_slug, regime_slug, ds_key, metric))
                    if ratio is not None:
                        y_dot = y_coord + style.y_offset
                        ax.plot([1.0, ratio], [y_dot, y_dot], color=style.color, linewidth=1.2, alpha=0.45, zorder=2)
                        xs.append(ratio)
                        ys.append(y_dot)
                if xs:
                    ax.scatter(xs, ys, **scatter_kwargs(regime_slug, size=48.0))

            ax.set_xscale("log")
            ax.set_xlim(x_lo, x_hi)
            # Sparser logarithmic ticks anchored at 1.0, so that the narrow panels remain legible without overlapping labels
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
            ax.set_axisbelow(True)

            if row_idx == 0:
                ax.set_title(spec.short_title, fontsize=10.5, fontweight="bold", color=TEXT_COLOR)
            if row_idx == n_rows - 1:
                ax.set_xlabel("Trained / Off-the-shelf (log scale)", fontsize=8.8, color=TEXT_COLOR)
            if col_idx == 0:
                ax.set_yticks(y_positions)
                ax.set_yticklabels([DATASET_DISPLAY_LABELS[k] for k in ordered_keys], fontsize=8.8, color=TEXT_COLOR)
                ax.set_ylim(y_min, y_max)
                ax.invert_yaxis()
                # Label of the model size at the far left of each row
                ax.text(
                    -0.52,
                    0.5,
                    SIZE_DISPLAY_LABELS[size_slug],
                    transform=ax.transAxes,
                    fontsize=10.5,
                    fontweight="bold",
                    color=TEXT_COLOR,
                    ha="right",
                    va="center",
                    rotation=90,
                    clip_on=False,
                )

    legend_handles = [legend_marker_handle(slug, size=56.0) for slug in trained_regimes]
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


# ---------------------------------------------------------------- View 3: curves across model sizes


def plot_scaling_curves(
    metrics_long_df: pd.DataFrame,
    *,
    metrics: Sequence[str] = FOUR_OLS_METRICS,
    datasets: Sequence[str] = TEST_STUDY_NAMES,
    dataset_group_label: str = "4 core held-out test datasets",
    aggregation: str = "geomean",
    title: str | None = None,
) -> Figure:
    """Plot the change from 0.8B to 4B to 9B for the four OLS metrics on a matched subset of datasets.

    Aggregating across datasets with the geometric mean (`aggregation='geomean'`) makes the summary invariant to the
    units of the outcome of each dataset, including for the raw and centered OLS metrics. A dotted horizontal line at
    the off-the-shelf 0.8B model shows whether that model ever lies below the trained 4B or 9B models.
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

    apply_paper_style()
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
                # Complete-case aggregation over the matched subset of datasets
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
            style = get_entity_style(regime_slug)
            ax.plot(
                xs,
                ys,
                label=style.label,
                **line_kwargs(
                    regime_slug,
                    linestyle="--" if regime_slug == "off-the-shelf" else style.linestyle,
                    linewidth=style.linewidth + 0.2,
                    marker=style.marker,
                    markersize=7.0,
                ),
            )
            if regime_slug == "off-the-shelf" and 0.0 in xs:
                # Reference line at the smallest off-the-shelf model, showing whether it outperforms any larger trained model
                ots_small_val = ys[xs.index(0.0)]
                ax.axhline(ots_small_val, color=REF_LINE_COLOR, linestyle=":", linewidth=1.0, alpha=0.75, zorder=1)

        if spec.log_scale and panel_vals:
            _configure_log_axis(ax, np.asarray(panel_vals, dtype=float), axis="y")
        ax.set_xticks(x_coords)
        ax.set_xticklabels([SIZE_DISPLAY_LABELS[s] for s in sizes], fontsize=9.2, color=TEXT_COLOR)
        ax.set_xlim(-0.35, len(sizes) - 0.65)
        ax.set_title(spec.short_title, fontsize=10.5, fontweight="bold", color=TEXT_COLOR)
        ax.grid(axis="y", color=GRID_COLOR, alpha=0.6, which="both" if spec.log_scale else "major")
        ax.set_axisbelow(True)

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
    """Plot one panel per dataset, showing the change from 0.8B to 4B to 9B for each training regime."""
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

    apply_paper_style()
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

        # Label at the top of each panel indicating validation, core test, or additional test dataset
        if ds_key in VAL_STUDY_NAMES:
            split_tag = "Validation"
            title_color = ENTITY_STYLES["drones-electricity"].color
        elif ds_key in TEST_STUDY_NAMES:
            split_tag = "Core test"
            title_color = TEXT_COLOR
        else:
            split_tag = "Additional test"
            title_color = MUTED_COLOR

        for regime_slug in regimes:
            # Model sizes without stored evaluations remain gaps, so that lines are not drawn across missing points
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
            style = get_entity_style(regime_slug)
            ax.plot(
                x_coords,
                ys_arr,
                **line_kwargs(
                    regime_slug,
                    linestyle="--" if regime_slug == "off-the-shelf" else style.linestyle,
                    marker=style.marker,
                    markersize=6.2,
                ),
            )

        if spec.reference_value is not None:
            ax.axhline(spec.reference_value, color=REF_LINE_COLOR, linestyle=":", linewidth=0.9, alpha=0.8)
        if spec.log_scale:
            _configure_log_axis(ax, global_vals if share_y else ds_vals, axis="y")
        ax.set_xticks(x_coords)
        ax.set_xticklabels([SIZE_DISPLAY_LABELS[s] for s in sizes], fontsize=8.8, color=TEXT_COLOR)
        ax.set_xlim(-0.35, len(sizes) - 0.65)
        ax.set_title(
            f"{DATASET_DISPLAY_LABELS[ds_key]}  [{split_tag}]",
            fontsize=9.6,
            fontweight="bold",
            color=title_color,
        )
        ax.grid(axis="y", color=GRID_COLOR, alpha=0.55, which="both" if spec.log_scale else "major")
        ax.set_axisbelow(True)

    for extra_ax in flat_axes[n_panels:]:
        extra_ax.set_visible(False)

    for row_idx in range(n_rows):
        axes[row_idx][0].set_ylabel(spec.short_title, fontsize=9.2, color=TEXT_COLOR)

    legend_handles = [
        legend_line_handle(
            regime_slug,
            linestyle="--" if regime_slug == "off-the-shelf" else get_entity_style(regime_slug).linestyle,
            marker=get_entity_style(regime_slug).marker,
            markersize=6.5,
        )
        for regime_slug in regimes
    ]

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


# ---------------------------------------------------------------- View 4: part-worths of a single dataset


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
    """Plot attribute part-worths of the off-the-shelf and trained models as bars, with the human values as vertical ticks.

    The panels correspond to `KEV-0.8B`, `KEV-4B`, and `KEV-9B`. The argument `mode` takes one of the following values:
      - `"raw"`: dummy-coded OLS coefficients (from `betas_by_pair`);
      - `"centered"`: zero-centered part-worths in the original units of the outcome;
      - `"y_standardized"` (alias `"cohen_d"`): zero-centered part-worths divided by the standard deviation of the
        human outcome, `sigma_y`;
      - `"normalized"`: range-normalized part-worths (from `partworths_by_pair`).

    The optional argument `regression_filter` restricts datasets with several regressions to one of them (e.g.,
    `"kantorowicz2026/computers"` for the laptops only). With `strip_regression_prefix=True`, a leading `"<Prefix> | "`
    is removed from the y tick labels, and `divider_after_terms` draws dashed horizontal lines after the listed term
    labels (e.g., to separate price levels from the other attributes).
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
        # Retain the terms with the largest absolute human effects, in the original order of the study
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

    apply_paper_style()
    y_coords = np.arange(len(term_labels), dtype=float)
    bar_height = 0.34

    xlabel_by_mode = {
        "raw": "Raw dummy-coded OLS slope",
        "centered": "Unstandardized part-worth",
        "y_standardized": "Standardized part-worth",
        "normalized": "Range-normalized part-worth",
    }

    ots_color = ENTITY_STYLES["off-the-shelf"].color
    human_color = ENTITY_STYLES["human"].color

    fig, axes = plt.subplots(
        1,
        len(panel_data),
        figsize=(3.6 * len(panel_data) + 3.2, max(3.6, 0.36 * len(term_labels) + 1.5)),
        sharex=True,
        sharey=True,
        squeeze=False,
        facecolor="white",
    )
    axes_list = list(axes[0])

    for ax, (size_slug, human_ser, ots_ser, tr_ser, active_regime) in zip(axes_list, panel_data, strict=True):
        # Alternating light bands for the attribute rows
        for row_idx in range(len(term_labels)):
            if row_idx % 2 == 1:
                ax.axhspan(row_idx - 0.5, row_idx + 0.5, color=ROW_BAND_COLOR, zorder=0, linewidth=0)
        for div_y in divider_ys:
            ax.axhline(div_y, color=DIVIDER_COLOR, linestyle="--", linewidth=0.95, alpha=0.85, zorder=3)
        ax.axvline(0.0, color=REF_LINE_COLOR, linestyle=":", linewidth=0.9, zorder=1)

        if ots_ser is not None:
            ax.barh(
                y_coords - bar_height / 2.0,
                ots_ser.loc[term_labels].to_numpy(dtype=float),
                height=bar_height,
                color=ots_color,
                alpha=0.88,
                zorder=3,
            )
        if tr_ser is not None and active_regime is not None:
            tr_color = get_entity_style(active_regime).color
            ax.barh(
                y_coords + bar_height / 2.0,
                tr_ser.loc[term_labels].to_numpy(dtype=float),
                height=bar_height,
                color=tr_color,
                zorder=3,
            )

        # Dark vertical tick marks for the human reference values
        human_vals = human_ser.loc[term_labels].to_numpy(dtype=float)
        for y_pos, h_val in zip(y_coords, human_vals, strict=True):
            ax.plot([h_val, h_val], [y_pos - 0.40, y_pos + 0.40], color=human_color, linewidth=2.0, zorder=5)

        size_heading = SIZE_DISPLAY_LABELS[size_slug]
        if active_regime is not None and active_regime != trained_regime:
            size_heading = f"{size_heading} ({REGIME_DISPLAY_LABELS[active_regime]})"
        ax.set_title(size_heading, fontsize=10.5, fontweight="bold", color=TEXT_COLOR)
        ax.set_xlabel(xlabel_by_mode[canonical_mode] if xlabel is None else xlabel, fontsize=9.0, color=TEXT_COLOR)
        ax.grid(axis="x", color=GRID_COLOR, alpha=0.55, linewidth=0.6)
        ax.set_axisbelow(True)

    # Escape literal "$" signs, so that currency ranges (e.g., "$50-$100") are not interpreted as mathematical text by matplotlib
    escaped_term_labels = [label.replace("$", r"\$") for label in display_term_labels]
    axes_list[0].set_yticks(y_coords)
    axes_list[0].set_yticklabels(escaped_term_labels, fontsize=8.5, color=TEXT_COLOR)
    axes_list[0].set_ylim(-0.55, len(term_labels) - 0.45)
    axes_list[0].invert_yaxis()

    legend_handles = [
        legend_bar_handle("off-the-shelf", alpha=0.88),
        legend_bar_handle(trained_regime),
    ]
    if used_fallback:
        legend_handles.append(
            legend_bar_handle(
                fallback_regime,
                label=f"{REGIME_DISPLAY_LABELS[fallback_regime]} (fallback)",
            )
        )
    legend_handles.append(legend_human_tick_handle(label=legend_human_label))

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


# ---------------------------------------------------------------- Summary table of several metrics


def build_multi_metric_summary_table(
    metrics_long_df: pd.DataFrame,
    *,
    datasets: Sequence[str] = TEST_STUDY_NAMES,
) -> pd.DataFrame:
    """Summarize the four OLS metrics, `ce_over_null`, `range_ratio`, and the percentage change relative to the off-the-shelf model.

    The four OLS errors are averaged across `datasets` with the geometric mean, which is invariant to the units of the
    outcome, and `ce_over_null` and `range_ratio` with the arithmetic mean. Each average is computed only when every
    dataset in `datasets` has a stored evaluation.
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

    # Add the percentage change relative to the off-the-shelf model of the same size for each of the four OLS metrics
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


# ---------------------------------------------------------------- Functions shared by the manuscript tables and figures (CPU only)


def save_figure_assets(fig: Figure, output_stem: Path | str, *, dpi: int = 300) -> tuple[Path, Path]:
    """Write `<stem>.png` (raster) and `<stem>.pdf` (vector) and return the paths of both files."""
    return save_figure(fig, output_stem, dpi=dpi)


def load_exp1_eval_bundle(
    exp1_dir: Path | str,
    *,
    datasets: Sequence[str] = ALL_EVAL_STUDY_NAMES,
    run_subdirs: Sequence[str] = ("runs/model-size-regime",),
    require_complete: bool = True,
) -> tuple[pd.DataFrame, dict[tuple[str, str], pd.DataFrame], dict[tuple[str, str], pd.DataFrame]]:
    """Load the stored evaluation tables of Experiment 1 on the CPU for the manuscript tables and figures.

    The function collects the off-the-shelf baselines and every finished run under `run_subdirs`, checks which
    `(model, dataset)` pairs have stored evaluations, and raises `RuntimeError` when `require_complete=True` and any
    pair is missing.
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
    """Training and validation curves of one finished run of Experiment 1, including the standardized part-worth MSE."""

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
    # Remove `@<git_revision>` before matching the model size, so that hexadecimal characters of the revision (e.g., `4bbcd9`) are not mistaken for a size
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
    """Load the training steps and validation curves of one finished run and add the standardized part-worth MSE at each step.

    For every step recorded in `val_history.csv`, the function loads `betas/step_{step:06d}.csv` and computes the
    standardized part-worth MSE (`zc_cohen_d_mse`) of each validation dataset with the same function,
    `compute_centered_ols_metrics`, and the same standard deviations of the human outcomes, `sigma_y`, as the main
    tables and figures. It also computes the equally weighted composite `val/zc_cohen_d_mse` across the validation
    datasets of the run.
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

    # Continuous epoch axis, from 0 to the number of epochs
    steps_df = steps_df.copy()
    steps_df["epoch_float"] = steps_df["step"].astype(float) * (epochs / float(total_steps))
    val_df = val_df.copy()
    val_df["epoch_float"] = val_df["step"].astype(float) * (epochs / float(total_steps))

    # Load the study specifications and the standard deviations of the human outcomes once per validation dataset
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
    # Equally weighted composite of the range-normalized MSE across validation datasets, used for supplementary checks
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
    """Load a `ValidationCurveBundle` for every finished run under `exp1_dir / run_subdir`, ordered by model size and regime."""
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
    """Plot a 3 by 3 grid of training and validation curves, with one column per model size (`KEV-0.8B`, `KEV-4B`, `KEV-9B`).

    The rows share their y-axes across model sizes:
      - row 1: smoothed training cross-entropy (`steps.csv`, column `ce_loss`);
      - row 2: composite validation cross-entropy (`val/ce_over_null`), the checkpoint-selection criterion;
      - row 3: composite standardized part-worth MSE on the validation datasets (`val/zc_cohen_d_mse`, logarithmic
        scale), with a marker at the selected step (`best_step`) of each run.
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

    apply_paper_style()
    fig, axes = plt.subplots(
        3,
        len(sizes),
        figsize=(3.55 * len(sizes) + 1.2, 7.6),
        sharex=True,
        sharey="row",
        squeeze=False,
        facecolor="white",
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
            style = get_entity_style(regime_slug)

            # Row 1: smoothed training cross-entropy over continuous epochs
            tr_ce = bundle.steps_df["ce_loss"].rolling(window=smooth_window, min_periods=1).mean()
            ax_tr.plot(
                bundle.steps_df["epoch_float"].to_numpy(dtype=float),
                tr_ce.to_numpy(dtype=float),
                color=style.color,
                linestyle=style.linestyle,
                linewidth=style.linewidth,
                zorder=style.zorder,
            )

            # Row 2: validation cross-entropy divided by ln(K), the checkpoint-selection criterion
            val_epochs = bundle.val_df["epoch_float"].to_numpy(dtype=float)
            val_ce = bundle.val_df[val_ce_col].to_numpy(dtype=float)
            ax_ce.plot(
                val_epochs,
                val_ce,
                color=style.color,
                linestyle=style.linestyle,
                linewidth=style.linewidth,
                zorder=style.zorder,
            )

            # Row 3: standardized part-worth MSE on the validation datasets (logarithmic scale), with a marker at the selected step
            val_mse = bundle.val_df[val_mse_col].to_numpy(dtype=float)
            ax_mse.plot(
                val_epochs,
                val_mse,
                color=style.color,
                linestyle=style.linestyle,
                linewidth=style.linewidth,
                zorder=style.zorder,
            )

            best_rows = bundle.val_df[bundle.val_df["step"].astype(int) == bundle.best_step]
            if best_rows.empty:
                raise ValueError(f"{bundle.run_id}: best_step={bundle.best_step} not found in val_history.csv")
            best_epoch = float(best_rows["epoch_float"].iloc[0])
            best_ce = float(best_rows[val_ce_col].iloc[0])
            best_mse = float(best_rows[val_mse_col].iloc[0])
            ax_ce.scatter(
                [best_epoch],
                [best_ce],
                s=44,
                marker=style.marker,
                facecolors=style.color,
                edgecolors=MARKER_DARK_EDGE,
                linewidths=0.9,
                zorder=style.zorder + 2,
            )
            ax_mse.scatter(
                [best_epoch],
                [best_mse],
                s=44,
                marker=style.marker,
                facecolors=style.color,
                edgecolors=MARKER_DARK_EDGE,
                linewidths=0.9,
                zorder=style.zorder + 2,
            )

        ax_tr.set_title(SIZE_DISPLAY_LABELS[size_slug], fontsize=11, fontweight="bold", color=TEXT_COLOR)
        ax_mse.set_xlabel("Epoch", fontsize=9.5, color=TEXT_COLOR)
        ax_ce.axhline(1.0, color=REF_LINE_COLOR, linestyle="--", linewidth=0.9, alpha=0.85, zorder=1)

        for ax in (ax_tr, ax_ce, ax_mse):
            ax.grid(color=CURVE_GRID_COLOR, linewidth=0.6, zorder=0)
            ax.set_axisbelow(True)
            ax.set_xticks([0, 1, 2, 3])

        if all_mse_vals:
            _configure_log_axis(ax_mse, np.asarray(all_mse_vals, dtype=float), axis="y")
            ax_mse.grid(color=CURVE_GRID_COLOR, linewidth=0.6, which="both", zorder=0)

    axes[0][0].set_ylabel("Training CE", fontsize=9.5, color=TEXT_COLOR)
    axes[1][0].set_ylabel(val_ce_ylabel, fontsize=9.5, color=TEXT_COLOR)
    axes[2][0].set_ylabel(val_mse_ylabel, fontsize=9.5, color=TEXT_COLOR)

    legend_handles = [legend_line_handle(slug, linewidth=2.0) for slug in regimes]
    legend_handles.append(
        Line2D(
            [0],
            [0],
            marker="o",
            linestyle="None",
            markersize=6.5,
            markerfacecolor="white",
            markeredgecolor=MARKER_DARK_EDGE,
            markeredgewidth=1.0,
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
