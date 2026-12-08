"""Progress bars (`HtmlProgress`, `NullProgress`), validation row formatting, and live notebook training display."""

from __future__ import annotations

from collections.abc import Mapping
import html
import math
import time

import textwrap

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from src.config import METRIC_NAMES

PROGRESS_INTERVAL_SEC = 0.5
PROGRESS_TRACK_STYLE = "background-color: rgba(128, 128, 128, 0.25)"
PROGRESS_FILL_STYLE = "background-color: rgba(0, 160, 0, 0.65)"
BEST_ROW_STYLE = "background-color: rgba(0, 160, 0, 0.18)"
BEST_CELL_STYLE = "background-color: rgba(0, 160, 0, 0.40); font-weight: bold"

# (per-validator metric, composite column averaging it over validators, panel title)
VALIDATION_PANELS: tuple[tuple[str, str, str], ...] = (
    ("dist_kl", "val/dist_kl", "validation KL(human || model), bits"),
    ("ce", "", "validation CE, bits"),
)
# Per-segment columns copied from each validator's `segment_df` into `val_history.csv` as
# `<validator>/segment/<segment>/<column>` (e.g. `issp2022_v1_gender/segment/gender=Female/model_contrast`)
SEGMENT_HISTORY_COLUMNS: tuple[str, ...] = (
    "dist_kl",
    "human_position",
    "model_position",
    "human_contrast",
    "model_contrast",
)


# Optional multi-question metrics copied from `validator_metrics` into `val_history.csv` when present
EXTRA_VALIDATOR_METRICS: tuple[str, ...] = (
    "R2_het_avg",
    "slope_s_avg",
    "corr_rho_avg",
    "disp_ratio_avg",
    "contrast_r",
    "contrast_slope",
    "contrast_mae",
    "contrast_sign_acc",
    "prob_diff_l2",
)
# Okabe-Ito colorblind-safe palette for multi-question live diagnostic plots
LIVE_VALIDATOR_COLORS: tuple[str, ...] = (
    "#0072B2",
    "#D55E00",
    "#009E73",
    "#CC79A7",
    "#E69F00",
    "#56B4E9",
)

# Gaussian kernel bandwidth (in option units) for the answer-distribution KDE, as in the earlier jmr notebook
KDE_BANDWIDTH = 0.35
KDE_GRID_POINTS = 400


def segment_column(validator_name: str, segment: str, column: str) -> str:
    """Name of one per-segment column in `val_history.csv`."""
    return f"{validator_name}/segment/{segment}/{column}"


def option_probability_columns(segment_columns: list[str], prefix: str) -> list[str]:
    """`<prefix>_p1`, `<prefix>_p2`, ... present in `segment_columns`, in option order."""
    num_options = 0
    while f"{prefix}_p{num_options + 1}" in segment_columns:
        num_options += 1
    return [f"{prefix}_p{option_number}" for option_number in range(1, num_options + 1)]


def answer_kde(grid: np.ndarray, probabilities: np.ndarray, bandwidth: float = KDE_BANDWIDTH) -> np.ndarray:
    """Smooth a distribution over options 1..K into a density on `grid`: a Gaussian bump of mass p_k at option k."""
    option_numbers = np.arange(1, len(probabilities) + 1, dtype=np.float64)
    density = np.zeros_like(grid)
    for option_number, probability in zip(option_numbers, probabilities, strict=True):
        density += probability * np.exp(-0.5 * ((grid - option_number) / bandwidth) ** 2) / (bandwidth * np.sqrt(2 * np.pi))
    return density


def format_duration(seconds: float) -> str:
    whole_seconds = int(round(seconds))
    hours = whole_seconds // 3600
    minutes = (whole_seconds % 3600) // 60
    secs = whole_seconds % 60
    if hours > 0:
        return f"{hours}:{minutes:02d}:{secs:02d}"
    return f"{minutes:02d}:{secs:02d}"


class NullProgress:
    """Headless no-op progress bar with the same interface as `HtmlProgress`."""

    def __init__(self, total: int = 0, initial: int = 0, description: str = "", unit: str = "it") -> None:
        self.total = total
        self.n = initial
        self.description = description
        self.unit = unit
        self.postfix = ""
        self.closed = False

    def update(self, n: int = 1) -> None:
        self.n += n

    def reset(self, total: int) -> None:
        self.total = total
        self.n = 0

    def set_description(self, description: str) -> None:
        self.description = description

    def set_postfix(self, **values: str) -> None:
        self.postfix = ", ".join(f"{k}={v}" for k, v in values.items())

    def close(self) -> None:
        self.closed = True


class HtmlProgress:
    """In-place HTML notebook progress bar redrawn through an IPython display handle."""

    def __init__(
        self,
        total: int,
        initial: int,
        description: str,
        unit: str,
        min_interval_sec: float = PROGRESS_INTERVAL_SEC,
    ) -> None:
        from IPython.display import HTML, display

        for name, value in (("total", total), ("initial", initial)):
            if not isinstance(value, int) or isinstance(value, bool) or value < 0:
                raise ValueError(f"{name} must be a non-negative integer, got {value!r}")
        if initial > total:
            raise ValueError(f"initial ({initial}) is above total ({total})")
        if min_interval_sec < 0:
            raise ValueError(f"min_interval_sec must be >= 0, got {min_interval_sec!r}")
        self._html_cls = HTML
        self.total = total
        self.n = initial
        self.description = description
        self.unit = unit
        self.min_interval_sec = min_interval_sec
        self.postfix = ""
        self.closed = False
        self.start_n = initial
        self.start_time = time.perf_counter()
        self.handle = display(self._html_cls(self.render_html()), display_id=True)
        self.last_draw_time = time.perf_counter()

    def render_html(self) -> str:
        elapsed = time.perf_counter() - self.start_time
        done_since_start = self.n - self.start_n
        fraction = min(max((self.n / self.total) if self.total > 0 else 0.0, 0.0), 1.0)
        if done_since_start > 0 and elapsed > 0:
            rate = done_since_start / elapsed
            remaining = format_duration((self.total - self.n) / rate)
            rate_text = f"{rate:.2f} {self.unit}/s" if rate >= 1 else f"{1 / rate:.2f} s/{self.unit}"
        else:
            remaining = "?"
            rate_text = f"? {self.unit}/s"
        status = f"{self.n}/{self.total} ({100 * fraction:.0f}%) [{format_duration(elapsed)}<{remaining}, {rate_text}]"
        if self.postfix:
            status = f"{status} {self.postfix}"
        return (
            "<div style='font-family: monospace; font-size: 12px; display: flex; align-items: center; gap: 8px; margin: 2px 0'>"
            f"<span>{html.escape(self.description)}</span>"
            f"<div style='flex: 0 0 240px; height: 10px; border-radius: 3px; overflow: hidden; {PROGRESS_TRACK_STYLE}'>"
            f"<div style='width: {100 * fraction:.2f}%; height: 100%; {PROGRESS_FILL_STYLE}'></div></div>"
            f"<span>{html.escape(status)}</span>"
            "</div>"
        )

    def draw(self, force: bool) -> None:
        if self.closed:
            raise RuntimeError(f"progress bar {self.description!r} is closed")
        now = time.perf_counter()
        if not force and now - self.last_draw_time < self.min_interval_sec:
            return
        self.handle.update(self._html_cls(self.render_html()))
        self.last_draw_time = now

    def update(self, n: int = 1) -> None:
        self.n += n
        if self.n > self.total:
            raise ValueError(f"progress bar {self.description!r} went past its total: {self.n} > {self.total}")
        self.draw(force=self.n == self.total)

    def reset(self, total: int) -> None:
        if not isinstance(total, int) or isinstance(total, bool) or total < 0:
            raise ValueError(f"total must be a non-negative integer, got {total!r}")
        self.total = total
        self.n = 0
        self.start_n = 0
        self.start_time = time.perf_counter()
        self.draw(force=True)

    def set_description(self, description: str) -> None:
        self.description = description
        self.draw(force=False)

    def set_postfix(self, **values: str) -> None:
        self.postfix = ", ".join(f"{k}={v}" for k, v in values.items())
        self.draw(force=True)

    def close(self) -> None:
        if self.closed:
            return
        self.draw(force=True)
        self.closed = True


def make_val_row(
    step: int,
    epoch: int,
    rows_seen: int,
    train_ce: float,
    validator_names: list[str],
    validation: dict[str, tuple[dict[str, float], pd.DataFrame, pd.DataFrame]],
    lr: float,
    train_elapsed_sec: float,
    null_ce_by_validator: Mapping[str, float],
) -> dict:
    """Assemble one flat row for `val_history.csv` across all configured validators.

    Composite columns `val/ce_over_null` and `val/dist_kl` average the per-validator values and are set only when every
    configured validator ran at this step.
    """
    if set(null_ce_by_validator) != set(validator_names):
        raise ValueError(
            f"null_ce_by_validator keys {sorted(null_ce_by_validator)} != validator_names {sorted(validator_names)}"
        )
    for validator_name in validator_names:
        null_ce = float(null_ce_by_validator[validator_name])
        if not math.isfinite(null_ce) or null_ce <= 0.0:
            raise ValueError(f"{validator_name}: null_ce must be finite and positive, got {null_ce!r}")

    nan = float("nan")
    row: dict[str, float | int] = {
        "step": step,
        "epoch": epoch,
        "rows_seen": rows_seen,
        "train_ce": train_ce,
        "val/ce_over_null": nan,
        "val/dist_kl": nan,
    }
    # Record chance-normalized CE and every primary & diagnostic metric per validator (NaN if not due)
    ce_over_null_values: list[float] = []
    dist_kl_values: list[float] = []
    for validator_name in validator_names:
        if validator_name in validation:
            validator_metrics = validation[validator_name][0]
            ce_over_null = float(validator_metrics["ce"]) / float(null_ce_by_validator[validator_name])
            row[f"{validator_name}/ce_over_null"] = ce_over_null
            ce_over_null_values.append(ce_over_null)
            dist_kl_values.append(float(validator_metrics["dist_kl"]))
            for metric_name in METRIC_NAMES:
                row[f"{validator_name}/{metric_name}"] = validator_metrics[metric_name]
            # Multi-question validators also report locked het metrics (`R2_het_avg`, ...) and contrast metrics
            for extra_name in EXTRA_VALIDATOR_METRICS:
                if extra_name in validator_metrics:
                    row[f"{validator_name}/{extra_name}"] = float(validator_metrics[extra_name])
        else:
            row[f"{validator_name}/ce_over_null"] = nan
            for metric_name in METRIC_NAMES:
                row[f"{validator_name}/{metric_name}"] = nan

    # Populate composite macro-average strictly when every configured validator ran at this step
    if len(ce_over_null_values) == len(validator_names) and len(validator_names) > 0:
        row["val/ce_over_null"] = float(sum(ce_over_null_values) / len(ce_over_null_values))
        row["val/dist_kl"] = float(sum(dist_kl_values) / len(dist_kl_values))

    # Per-segment KL, mean answer positions and between-segment contrasts (only for validators that ran)
    for validator_name in validator_names:
        if validator_name in validation:
            segment_df = validation[validator_name][1]
            # One-question validators also carry each segment's full answer distribution (for the KDE panel)
            probability_columns = [
                *option_probability_columns(list(segment_df.columns), "human"),
                *option_probability_columns(list(segment_df.columns), "model"),
            ]
            for segment, segment_row in segment_df.iterrows():
                for column in (*SEGMENT_HISTORY_COLUMNS, *probability_columns):
                    row[segment_column(validator_name, str(segment), column)] = float(segment_row[column])

    row["lr"] = lr
    for validator_name in validator_names:
        row[f"{validator_name}/eval_wall_sec"] = (
            validation[validator_name][0]["eval_wall_sec"] if validator_name in validation else nan
        )
    row["train_elapsed_sec"] = train_elapsed_sec
    return row


def _table_styles(val_df: pd.DataFrame, styles: pd.DataFrame) -> pd.DataFrame:
    if not styles.index.equals(val_df.index) or not styles.columns.equals(val_df.columns):
        raise ValueError("Cell styles do not match the validation table")
    return styles


def _step_label_style(step_labels: pd.Series, styles: pd.Series) -> list[str]:
    if list(step_labels) != list(styles.index):
        raise ValueError("Step label styles do not match the validation table")
    return list(styles)


class LiveDisplay:
    """In-place notebook validation table and diagnostic figure.

    For multi-question validators (`self.kde_validator is None`), renders a clean 2x2 diagnostic figure:
      - Top-left: validation KL(human || model) in bits (lower = better)
      - Top-right: locked primary heterogeneity R2_het_avg (or contrast_r fallback; higher = better)
      - Bottom-left: calibration slope_s_avg (or contrast_slope fallback; 1.0 = calibrated)
      - Bottom-right: rolling training KL in bits (or training CE in nats if train_kl is absent)
    and a compact table of the key diagnostic metrics (while `val_history.csv` keeps every column).

    For single-question validators (`self.kde_validator is not None`), preserves the 3x4 KDE dashboard.
    """

    def __init__(
        self,
        validator_names: list[str],
        steps_per_epoch: int,
        rolling_steps: int,
        option_texts_by_validator: Mapping[str, tuple[str, ...] | None],
        question_text_by_validator: Mapping[str, str | None],
    ) -> None:
        from IPython.display import display

        if set(option_texts_by_validator) != set(validator_names):
            raise ValueError(f"option_texts_by_validator keys {sorted(option_texts_by_validator)} != {sorted(validator_names)}")
        self.validator_names = list(validator_names)
        self.steps_per_epoch = steps_per_epoch
        self.rolling_steps = rolling_steps
        # The KDE panel shows the first validator that asks a single question (None if there is none)
        kde_validators = [name for name in self.validator_names if option_texts_by_validator[name] is not None]
        self.kde_validator = kde_validators[0] if kde_validators else None
        self.kde_option_texts = option_texts_by_validator[self.kde_validator] if self.kde_validator else None
        self.kde_question_text = question_text_by_validator[self.kde_validator] if self.kde_validator else None
        self.table_handle = display(pd.DataFrame(), display_id=True)

        # Create the figure and close pyplot's auto-show handle so updates happen strictly in place
        if self.kde_validator is None:
            self.fig = plt.figure(figsize=(14, 8.5))
            grid = self.fig.add_gridspec(2, 2)
            self.panels = {
                "dist_kl": self.fig.add_subplot(grid[0, 0]),
                "het": self.fig.add_subplot(grid[0, 1]),
                "slope": self.fig.add_subplot(grid[1, 0]),
                "train": self.fig.add_subplot(grid[1, 1]),
            }
        else:
            self.fig = plt.figure(figsize=(24, 13))
            grid = self.fig.add_gridspec(3, 4)
            self.panels = {
                "kde": self.fig.add_subplot(grid[0:2, 0:2]),
                "contrast": self.fig.add_subplot(grid[0, 2]),
                "position": self.fig.add_subplot(grid[0, 3]),
                "dist_kl": self.fig.add_subplot(grid[1, 2]),
                "ce": self.fig.add_subplot(grid[1, 3]),
                "train": self.fig.add_subplot(grid[2, 0:2]),
                "grad": self.fig.add_subplot(grid[2, 2]),
                "lr": self.fig.add_subplot(grid[2, 3]),
            }
        plt.close(self.fig)
        self.plot_handle = display(self.fig, display_id=True)

    def _compact_table_columns(self, all_columns: list[str], best_metric: str) -> list[str]:
        """Select concise diagnostic columns for the live multi-question table (full columns remain in CSV)."""
        selected: list[str] = []
        if "epoch" in all_columns:
            selected.append("epoch")
        for validator_name in self.validator_names:
            if f"{validator_name}/dist_kl" in all_columns:
                selected.append(f"{validator_name}/dist_kl")
            if f"{validator_name}/R2_het_avg" in all_columns:
                for metric in ("R2_het_avg", "slope_s_avg", "disp_ratio_avg"):
                    col = f"{validator_name}/{metric}"
                    if col in all_columns:
                        selected.append(col)
            else:
                for metric in ("contrast_r", "contrast_slope"):
                    col = f"{validator_name}/{metric}"
                    if col in all_columns:
                        selected.append(col)
        if best_metric in all_columns and best_metric not in selected:
            selected.append(best_metric)
        if "train_elapsed_sec" in all_columns:
            selected.append("train_elapsed_sec")
        return selected

    def update_table(self, val_rows: list[dict], best: dict) -> None:
        """Render the validation history table and highlight the current best checkpoint row and cell."""
        precision = 4 if self.kde_validator is None else 5
        val_df = pd.DataFrame(val_rows).set_index("step").round(precision)
        # Per-segment columns are plotted, not tabulated
        non_segment_columns = [column for column in val_df.columns if "/segment/" not in column]
        table_columns = (
            self._compact_table_columns(non_segment_columns, best["metric"])
            if self.kde_validator is None
            else non_segment_columns
        )
        val_df = val_df[table_columns]
        if best["step"] not in val_df.index:
            raise KeyError(f"Best step {best['step']} is not a validation row")
        if best["metric"] not in val_df.columns:
            raise KeyError(f"Best metric {best['metric']!r} is not a column of the validation table")

        cell_styles = pd.DataFrame("", index=val_df.index, columns=val_df.columns)
        cell_styles.loc[best["step"], :] = BEST_ROW_STYLE
        cell_styles.loc[best["step"], best["metric"]] = BEST_CELL_STYLE
        step_label_styles = pd.Series("", index=val_df.index)
        step_label_styles.loc[best["step"]] = BEST_ROW_STYLE

        styled_df = (
            val_df.style.apply(_table_styles, styles=cell_styles, axis=None)
            .apply_index(_step_label_style, styles=step_label_styles)
            .format(precision=precision, na_rep="NaN")
        )
        self.table_handle.update(styled_df)

    def redraw(self, step_rows: list[dict], val_rows: list[dict], best: dict) -> None:
        """Redraw live training diagnostics (2x2 multi-question view or 3x4 single-question KDE view)."""
        for axis in self.panels.values():
            axis.clear()
        val_df = pd.DataFrame(val_rows)
        if self.kde_validator is None:
            self._redraw_multi_question(step_rows, val_df, best)
        else:
            self._redraw_single_question(step_rows, val_df, best)
        self.fig.tight_layout()
        self.plot_handle.update(self.fig)

    def _redraw_multi_question(self, step_rows: list[dict], val_df: pd.DataFrame, best: dict) -> None:
        """Draw the compact 2x2 diagnostic view for multi-question validation runs."""
        kl_axis = self.panels["dist_kl"]
        het_axis = self.panels["het"]
        slope_axis = self.panels["slope"]
        train_axis = self.panels["train"]

        has_het = any(f"{name}/R2_het_avg" in val_df.columns for name in self.validator_names)
        het_metric = "R2_het_avg" if has_het else "contrast_r"
        slope_metric = "slope_s_avg" if has_het else "contrast_slope"

        # 1. Validation panels: KL (bits), primary R2_het (or contrast_r), and calibration slope
        for v_idx, validator_name in enumerate(self.validator_names):
            color = LIVE_VALIDATOR_COLORS[v_idx % len(LIVE_VALIDATOR_COLORS)]

            kl_pts = val_df[["step", f"{validator_name}/dist_kl"]].dropna()
            if not kl_pts.empty:
                latest_kl = float(kl_pts.iloc[-1, 1])
                kl_axis.plot(
                    kl_pts["step"],
                    kl_pts[f"{validator_name}/dist_kl"],
                    color=color,
                    marker="o",
                    markersize=4.5,
                    linewidth=2.1,
                    label=f"{validator_name} ({latest_kl:.3f})",
                )

            het_col = f"{validator_name}/{het_metric}"
            if het_col in val_df.columns:
                het_pts = val_df[["step", het_col]].dropna()
                if not het_pts.empty:
                    latest_het = float(het_pts.iloc[-1, 1])
                    het_axis.plot(
                        het_pts["step"],
                        het_pts[het_col],
                        color=color,
                        marker="o",
                        markersize=4.5,
                        linewidth=2.1,
                        label=f"{validator_name} ({latest_het:+.3f})",
                    )

            slope_col = f"{validator_name}/{slope_metric}"
            if slope_col in val_df.columns:
                slope_pts = val_df[["step", slope_col]].dropna()
                if not slope_pts.empty:
                    latest_slope = float(slope_pts.iloc[-1, 1])
                    slope_axis.plot(
                        slope_pts["step"],
                        slope_pts[slope_col],
                        color=color,
                        marker="o",
                        markersize=4.5,
                        linewidth=2.1,
                        label=f"{validator_name} ({latest_slope:.3f})",
                    )

        kl_axis.set_title("Validation KL (lower = better)")
        kl_axis.set_ylabel("KL (bits)")

        het_axis.axhline(0.0, color="#666666", linestyle="--", linewidth=1.0)
        het_axis.set_title(
            r"Validation $R^2_{\mathrm{het}}$ (higher = better, 0 = baseline)"
            if has_het
            else "Validation contrast r (higher = better)"
        )
        het_axis.set_ylabel(r"$R^2_{\mathrm{het,\ avg}}$" if has_het else "Pearson r")

        slope_axis.axhline(1.0, color="#111111", linestyle="--", linewidth=1.0, label="calibrated (1.0)")
        slope_axis.axhline(0.0, color="#999999", linestyle=":", linewidth=0.9)
        slope_axis.margins(y=0.12)
        slope_axis.set_title(
            "Heterogeneity slope s (1.0 = calibrated)"
            if has_het
            else "Contrast slope (1.0 = calibrated)"
        )
        slope_axis.set_ylabel("Slope")

        for axis in (kl_axis, het_axis, slope_axis):
            axis.axvline(
                best["step"],
                color="#009E73",
                linestyle=":",
                linewidth=1.3,
                label=f"best (step {best['step']})",
            )
            axis.legend(fontsize=8.5, frameon=True, facecolor="white", framealpha=0.85, edgecolor="none")

        # 2. Training panel: zero-floor rolling train_kl (bits) when available, else rolling ce_loss (nats)
        if step_rows:
            step_df = pd.DataFrame(step_rows)
            use_train_kl = "train_kl" in step_df.columns and bool(step_df["train_kl"].notna().any())
            loss_col = "train_kl" if use_train_kl else "ce_loss"
            for ds_idx, (dataset_name, dataset_steps) in enumerate(step_df.groupby("dataset")):
                color = LIVE_VALIDATOR_COLORS[ds_idx % len(LIVE_VALIDATOR_COLORS)]
                series = dataset_steps[loss_col]
                rolling = series.rolling(self.rolling_steps, min_periods=1).mean()
                latest_val = float(rolling.iloc[-1])
                train_axis.plot(
                    dataset_steps["step"],
                    series,
                    color=color,
                    linewidth=0.7,
                    alpha=0.22,
                )
                train_axis.plot(
                    dataset_steps["step"],
                    rolling,
                    color=color,
                    linewidth=2.2,
                    label=f"{dataset_name} rolling-{self.rolling_steps} ({latest_val:.3f})",
                )
            train_axis.legend(fontsize=8.5, frameon=True, facecolor="white", framealpha=0.85, edgecolor="none")
            if use_train_kl:
                train_axis.set_ylim(bottom=0.0)
                train_axis.set_title("Training KL (lower = better)")
                train_axis.set_ylabel("KL (bits)")
            else:
                train_axis.set_title("Training CE (lower = better)")
                train_axis.set_ylabel("CE (nats)")
        else:
            train_axis.set_title("Training loss (waiting for steps)")
            train_axis.set_ylabel("Loss")

        # 3. Shared clean styling and epoch markers on all four panels
        last_step = step_rows[-1]["step"] if step_rows else 0
        for axis in self.panels.values():
            axis.set_xlabel("Step")
            axis.grid(alpha=0.25)
            axis.spines[["top", "right"]].set_visible(False)
            if self.steps_per_epoch > 1:
                for epoch_boundary in range(self.steps_per_epoch, last_step + 1, self.steps_per_epoch):
                    axis.axvline(epoch_boundary, color="#aaaaaa", linestyle="--", linewidth=0.8)

    def _redraw_single_question(self, step_rows: list[dict], val_df: pd.DataFrame, best: dict) -> None:
        """Draw the 3x4 KDE + segment dashboard for single-question validators."""
        # One color per (validator, segment), shared by the KL, answer-position and contrast panels
        color_cycle = plt.rcParams["axes.prop_cycle"].by_key()["color"]
        segment_colors = {}
        for validator_name in self.validator_names:
            for segment in self._segments(val_df, validator_name):
                segment_colors[(validator_name, segment)] = color_cycle[(len(segment_colors) + 1) % len(color_cycle)]

        # 1. Training panels: rolling train CE by dataset, grad norm, learning rate
        train_axis = self.panels["train"]
        grad_axis = self.panels["grad"]
        lr_axis = self.panels["lr"]
        if step_rows:
            step_df = pd.DataFrame(step_rows)
            for dataset_index, (dataset_name, dataset_steps) in enumerate(step_df.groupby("dataset")):
                dataset_color = color_cycle[dataset_index % len(color_cycle)]
                rolling_ce = dataset_steps["ce_loss"].rolling(self.rolling_steps, min_periods=1).mean()
                train_axis.plot(
                    dataset_steps["step"],
                    dataset_steps["ce_loss"],
                    color=dataset_color,
                    linewidth=0.6,
                    alpha=0.35,
                    label=f"{dataset_name} (per step)",
                )
                train_axis.plot(
                    dataset_steps["step"],
                    rolling_ce,
                    color=dataset_color,
                    linewidth=2.0,
                    label=f"{dataset_name} (rolling {self.rolling_steps})",
                )
            train_axis.legend(fontsize=8)
            grad_axis.plot(step_df["step"], step_df["grad_norm"], linewidth=0.6, alpha=0.5, label="per step")
            rolling_grad = step_df["grad_norm"].rolling(self.rolling_steps, min_periods=1).mean()
            grad_axis.plot(step_df["step"], rolling_grad, label=f"rolling {self.rolling_steps}")
            grad_axis.legend(fontsize=8)
            lr_axis.plot(step_df["step"], step_df["lr"])
        train_axis.set_title("train CE by dataset, nats")
        grad_axis.set_title("gradient norm (before clipping)")
        lr_axis.set_title("learning rate")

        # 2. Validation loss panels: KL (+ per-segment KL) and CE in bits
        validation_axes = [self.panels[metric_name] for metric_name, _, _ in VALIDATION_PANELS]
        for axis, (metric_name, composite_name, panel_title) in zip(validation_axes, VALIDATION_PANELS, strict=True):
            for validator_name in self.validator_names:
                metric_points = val_df[["step", f"{validator_name}/{metric_name}"]].dropna()
                axis.plot(
                    metric_points["step"],
                    metric_points[f"{validator_name}/{metric_name}"],
                    color="black" if len(self.validator_names) == 1 else None,
                    marker="o",
                    linewidth=2.0,
                    label=f"{validator_name} (mean)",
                )
                if metric_name == "dist_kl":
                    segments = self._segments(val_df, validator_name)
                    if len(segments) <= 6:
                        for segment in segments:
                            segment_points = val_df[["step", segment_column(validator_name, segment, "dist_kl")]].dropna()
                            axis.plot(
                                segment_points["step"],
                                segment_points[segment_column(validator_name, segment, "dist_kl")],
                                color=segment_colors[(validator_name, segment)],
                                marker=".",
                                linestyle="--",
                                linewidth=1.0,
                                label=segment,
                            )
            if composite_name and len(self.validator_names) > 1:
                composite_points = val_df[["step", composite_name]].dropna()
                axis.plot(
                    composite_points["step"],
                    composite_points[composite_name],
                    color="black",
                    linewidth=2.0,
                    marker="o",
                    markersize=4.5,
                    label=f"{composite_name} (mean)",
                )
            axis.set_title(panel_title)

        # 3. Per-segment mean answer position and between-segment contrast
        position_axis = self.panels["position"]
        contrast_axis = self.panels["contrast"]
        for validator_name in self.validator_names:
            for segment in self._segments(val_df, validator_name):
                color = segment_colors[(validator_name, segment)]
                position_points = val_df[["step", segment_column(validator_name, segment, "model_position")]].dropna()
                human_position = float(val_df[segment_column(validator_name, segment, "human_position")].dropna().iloc[0])
                position_axis.plot(
                    position_points["step"],
                    position_points[segment_column(validator_name, segment, "model_position")],
                    color=color,
                    marker="o",
                    label=f"{segment} model",
                )
                position_axis.axhline(
                    human_position, color=color, linestyle="--", linewidth=1.2, label=f"{segment} human ({human_position:.3f})"
                )

                human_contrast = float(val_df[segment_column(validator_name, segment, "human_contrast")].dropna().iloc[0])
                contrast_points = val_df[["step", segment_column(validator_name, segment, "model_contrast")]].dropna()
                if human_contrast == 0.0 and (contrast_points.iloc[:, 1] == 0.0).all():
                    continue
                contrast_axis.plot(
                    contrast_points["step"],
                    contrast_points[segment_column(validator_name, segment, "model_contrast")],
                    color=color,
                    marker="o",
                    label=f"{segment} model",
                )
                contrast_axis.axhline(
                    human_contrast, color=color, linestyle="--", linewidth=1.2, label=f"{segment} human ({human_contrast:+.3f})"
                )
        contrast_axis.axhline(0.0, color="gray", linewidth=0.8)
        position_axis.set_title("mean answer position by segment (0 = first option, 1 = last)")
        contrast_axis.set_title("between-segment contrast vs reference level (position difference)")

        # 4. Best-checkpoint marker on every validation panel, epoch boundaries and labels on all panels
        for axis in (*validation_axes, position_axis, contrast_axis):
            axis.axvline(
                best["step"],
                color="green",
                linestyle=":",
                linewidth=1.2,
                label=f"best {best['metric']} (step {best['step']})",
            )
            axis.legend(fontsize=7)
        last_step = step_rows[-1]["step"] if step_rows else 0
        for panel_name, axis in self.panels.items():
            if panel_name == "kde":
                continue
            axis.set_xlabel("step")
            if self.steps_per_epoch > 1:
                for epoch_boundary in range(self.steps_per_epoch, last_step + 1, self.steps_per_epoch):
                    axis.axvline(epoch_boundary, color="gray", linestyle="--", linewidth=0.8)

        # 5. KDE of human vs model answer distributions
        self._draw_kde(val_df, segment_colors)

    def _draw_kde(self, val_df: pd.DataFrame, segment_colors: Mapping[tuple[str, str], str]) -> None:
        """Human (filled), latest-validation model (dashed) and step-0 model (dotted) answer KDE for every segment."""
        kde_axis = self.panels["kde"]
        num_options = len(self.kde_option_texts)
        option_numbers = np.arange(1, num_options + 1, dtype=np.float64)
        grid = np.linspace(0.5, num_options + 0.5, KDE_GRID_POINTS)
        latest_row = val_df.dropna(subset=[f"{self.kde_validator}/dist_kl"]).iloc[-1]
        step0_rows = val_df[val_df["step"] == 0]
        if len(step0_rows) != 1:
            raise ValueError(f"Expected one step-0 validation row, got {len(step0_rows)}")
        step0_row = step0_rows.iloc[0]
        for segment in self._segments(val_df, self.kde_validator):
            color = segment_colors[(self.kde_validator, segment)]
            human_probs = np.array(
                [latest_row[segment_column(self.kde_validator, segment, f"human_p{k}")] for k in range(1, num_options + 1)]
            )
            model_probs = np.array(
                [latest_row[segment_column(self.kde_validator, segment, f"model_p{k}")] for k in range(1, num_options + 1)]
            )
            step0_probs = np.array(
                [step0_row[segment_column(self.kde_validator, segment, f"model_p{k}")] for k in range(1, num_options + 1)]
            )
            human_density = answer_kde(grid, human_probs)
            kde_axis.plot(
                grid,
                human_density,
                color=color,
                linewidth=2.2,
                label=f"{segment} human (mean {float(option_numbers @ human_probs):.2f})",
            )
            kde_axis.fill_between(grid, human_density, color=color, alpha=0.18)
            kde_axis.plot(
                grid,
                answer_kde(grid, model_probs),
                color=color,
                linewidth=2.2,
                linestyle="--",
                label=f"{segment} model, step {int(latest_row['step'])} (mean {float(option_numbers @ model_probs):.2f})",
            )
            kde_axis.plot(
                grid,
                answer_kde(grid, step0_probs),
                color=color,
                linewidth=1.0,
                linestyle=":",
                alpha=0.8,
                label=f"{segment} model, step 0 (mean {float(option_numbers @ step0_probs):.2f})",
            )
        kde_axis.set_xticks(option_numbers)
        kde_axis.set_xticklabels([textwrap.fill(text, 15) for text in self.kde_option_texts], fontsize=10)
        kde_axis.set_xlim(0.5, num_options + 0.5)
        kde_axis.set_ylim(bottom=0)
        kde_axis.set_ylabel("density")
        kde_axis.set_title(
            textwrap.fill(f"{self.kde_validator}, step {int(latest_row['step'])}: {self.kde_question_text}", 90),
            fontsize=11,
        )
        kde_axis.legend(fontsize=9, frameon=False)

    @staticmethod
    def _segments(val_df: pd.DataFrame, validator_name: str) -> list[str]:
        """Segments of `validator_name` that have columns in the validation history, in column order."""
        prefix = f"{validator_name}/segment/"
        suffix = "/dist_kl"
        segments = []
        for column in val_df.columns:
            if column.startswith(prefix) and column.endswith(suffix):
                segments.append(column[len(prefix) : -len(suffix)])
        return segments


MODEL_KDE_LINESTYLES: tuple[str, ...] = ("--", ":", "-.")


def plot_answer_kde(
    segment_dfs_by_model: Mapping[str, pd.DataFrame],
    option_texts: tuple[str, ...],
    question_text: str,
    title: str,
) -> None:
    """Static KDE of each segment's answer distribution: human (filled) vs each model (one line style per model).

    `segment_dfs_by_model` maps a model label (e.g. "Off-the-shelf", "best.pt") to a one-question validator's
    `segment_df`. Human distributions are taken from the first model's table and must be identical in all tables.
    """
    if not segment_dfs_by_model:
        raise ValueError("segment_dfs_by_model is empty")
    if len(segment_dfs_by_model) > len(MODEL_KDE_LINESTYLES):
        raise ValueError(f"At most {len(MODEL_KDE_LINESTYLES)} models per KDE plot, got {len(segment_dfs_by_model)}")
    num_options = len(option_texts)
    human_columns = [f"human_p{k}" for k in range(1, num_options + 1)]
    model_columns = [f"model_p{k}" for k in range(1, num_options + 1)]
    model_labels = list(segment_dfs_by_model)
    reference_df = segment_dfs_by_model[model_labels[0]]
    for model_label, segment_df in segment_dfs_by_model.items():
        if not segment_df.index.equals(reference_df.index):
            raise ValueError(f"{model_label}: segments {list(segment_df.index)} != {list(reference_df.index)}")
        if not np.allclose(segment_df[human_columns].to_numpy(), reference_df[human_columns].to_numpy()):
            raise ValueError(f"{model_label}: human distributions differ from {model_labels[0]}")

    option_numbers = np.arange(1, num_options + 1, dtype=np.float64)
    grid = np.linspace(0.5, num_options + 0.5, KDE_GRID_POINTS)
    color_cycle = plt.rcParams["axes.prop_cycle"].by_key()["color"]
    fig, axis = plt.subplots(figsize=(10, 5))
    for segment_index, segment in enumerate(reference_df.index):
        # Same color assignment as LiveDisplay: segments start at the second color of the cycle
        color = color_cycle[(segment_index + 1) % len(color_cycle)]
        human_probs = reference_df.loc[segment, human_columns].to_numpy(dtype=np.float64)
        human_density = answer_kde(grid, human_probs)
        axis.plot(grid, human_density, color=color, linewidth=2.2, label=f"{segment} human (mean {option_numbers @ human_probs:.2f})")
        axis.fill_between(grid, human_density, color=color, alpha=0.18)
        for model_label, linestyle in zip(model_labels, MODEL_KDE_LINESTYLES, strict=False):
            model_probs = segment_dfs_by_model[model_label].loc[segment, model_columns].to_numpy(dtype=np.float64)
            axis.plot(
                grid,
                answer_kde(grid, model_probs),
                color=color,
                linewidth=2.0,
                linestyle=linestyle,
                label=f"{segment} {model_label} (mean {option_numbers @ model_probs:.2f})",
            )
    axis.set_xticks(option_numbers)
    axis.set_xticklabels([textwrap.fill(text, 15) for text in option_texts], fontsize=9)
    axis.set_xlim(0.5, num_options + 0.5)
    axis.set_ylim(bottom=0)
    axis.set_ylabel("density")
    axis.set_title(textwrap.fill(f"{title}: {question_text}", 85), fontsize=10)
    axis.legend(fontsize=8, frameon=False)
    axis.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    plt.show()
