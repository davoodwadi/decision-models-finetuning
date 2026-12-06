"""Progress bars (`HtmlProgress` and `NullProgress`), formatting of validation rows, and the training display in notebooks."""

from __future__ import annotations

from collections.abc import Mapping
import html
import math
import time

import matplotlib.pyplot as plt
import pandas as pd

from src.ols import METRIC_NAMES

PROGRESS_INTERVAL_SEC = 0.5
PROGRESS_TRACK_STYLE = "background-color: rgba(128, 128, 128, 0.25)"
PROGRESS_FILL_STYLE = "background-color: rgba(0, 160, 0, 0.65)"
BEST_ROW_STYLE = "background-color: rgba(0, 160, 0, 0.18)"
BEST_CELL_STYLE = "background-color: rgba(0, 160, 0, 0.40); font-weight: bold"

VALIDATION_PANELS: tuple[tuple[str, str], ...] = (
    ("ce_over_null", "validation CE / uniform null (1.0 = chance)"),
    ("norm_beta_mse", "validation normalized part-worth MSE"),
    ("beta_mse", "validation raw OLS beta MSE"),
    ("partworth_cosine", "validation part-worth cosine"),
)


def format_duration(seconds: float) -> str:
    whole_seconds = int(round(seconds))
    hours = whole_seconds // 3600
    minutes = (whole_seconds % 3600) // 60
    secs = whole_seconds % 60
    if hours > 0:
        return f"{hours}:{minutes:02d}:{secs:02d}"
    return f"{minutes:02d}:{secs:02d}"


class NullProgress:
    """Progress bar without output, with the same interface as `HtmlProgress`."""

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
    """HTML progress bar for notebooks, updated in place through an IPython display handle."""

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
    """Assemble one row of `val_history.csv` across all configured validation datasets, including `val/ce_over_null`."""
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
    }
    # Record the chance-normalized cross-entropy and every primary and diagnostic metric of each validation dataset (NaN if not evaluated)
    ce_over_null_values: list[float] = []
    for validator_name in validator_names:
        if validator_name in validation:
            validator_metrics = validation[validator_name][0]
            ce_over_null = float(validator_metrics["ce"]) / float(null_ce_by_validator[validator_name])
            row[f"{validator_name}/ce_over_null"] = ce_over_null
            ce_over_null_values.append(ce_over_null)
            for metric_name in METRIC_NAMES:
                row[f"{validator_name}/{metric_name}"] = validator_metrics[metric_name]
        else:
            row[f"{validator_name}/ce_over_null"] = nan
            for metric_name in METRIC_NAMES:
                row[f"{validator_name}/{metric_name}"] = nan

    # Compute the composite average only when every configured validation dataset was evaluated at this step
    if len(ce_over_null_values) == len(validator_names) and len(validator_names) > 0:
        row["val/ce_over_null"] = float(sum(ce_over_null_values) / len(ce_over_null_values))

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
    """Validation table and figure of 2 by 3 panels, updated in place in the notebook (training cross-entropy, three primary metrics and cosine similarity, and learning rate)."""

    def __init__(self, validator_names: list[str], steps_per_epoch: int, rolling_steps: int = 25) -> None:
        from IPython.display import display

        self.validator_names = list(validator_names)
        self.steps_per_epoch = steps_per_epoch
        self.rolling_steps = rolling_steps
        self.table_handle = display(pd.DataFrame(), display_id=True)
        # Create a figure of 2 by 3 panels and close the automatic display handle of pyplot, so that updates replace the figure in place
        self.fig, self.axes = plt.subplots(2, 3, figsize=(18, 7))
        plt.close(self.fig)
        self.plot_handle = display(self.fig, display_id=True)

    def update_table(self, val_rows: list[dict], best: dict) -> None:
        """Display the validation history and highlight the row and cell of the current best checkpoint."""
        val_df = pd.DataFrame(val_rows).set_index("step").round(5)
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
            .format(precision=5, na_rep="NaN")
        )
        self.table_handle.update(styled_df)

    def redraw(self, step_rows: list[dict], val_rows: list[dict], best: dict) -> None:
        """Redraw the six training panels (rolling training cross-entropy, four validation curves, and learning rate)."""
        for axis in self.axes.flat:
            axis.clear()

        # 1. Top left: rolling training cross-entropy by training piece; bottom right: learning-rate schedule
        train_axis = self.axes[0, 0]
        lr_axis = self.axes[1, 2]
        if step_rows:
            step_df = pd.DataFrame(step_rows)
            for dataset_name, dataset_steps in step_df.groupby("dataset"):
                rolling_ce = dataset_steps["ce_loss"].rolling(self.rolling_steps, min_periods=1).mean()
                train_axis.plot(
                    dataset_steps["step"],
                    rolling_ce,
                    label=f"{dataset_name} (rolling {self.rolling_steps})",
                )
            train_axis.legend(fontsize=8)
            lr_axis.plot(step_df["step"], step_df["lr"])
        train_axis.set_title("train CE by dataset")
        lr_axis.set_title("learning rate")

        # 2. Four validation panels: chance-normalized cross-entropy (with the composite mean), normalized part-worth MSE, OLS MSE, and cosine similarity
        validation_axes = [self.axes[0, 1], self.axes[0, 2], self.axes[1, 0], self.axes[1, 1]]
        for axis, (metric_name, panel_title) in zip(validation_axes, VALIDATION_PANELS, strict=True):
            for validator_name in self.validator_names:
                plotted_steps = []
                plotted_values = []
                for row in val_rows:
                    metric_value = row[f"{validator_name}/{metric_name}"]
                    if not math.isnan(metric_value):
                        plotted_steps.append(row["step"])
                        plotted_values.append(metric_value)
                axis.plot(plotted_steps, plotted_values, marker="o", label=validator_name)
            if metric_name == "ce_over_null":
                if len(self.validator_names) > 1:
                    comp_steps = []
                    comp_values = []
                    for row in val_rows:
                        comp_val = row["val/ce_over_null"]
                        if not math.isnan(comp_val):
                            comp_steps.append(row["step"])
                            comp_values.append(comp_val)
                    axis.plot(
                        comp_steps,
                        comp_values,
                        color="black",
                        linewidth=2.0,
                        marker="o",
                        markersize=4.5,
                        label="val/ce_over_null (mean)",
                    )
                axis.axhline(1.0, color="crimson", linestyle="--", linewidth=1.0, label="uniform chance (1.0)")
            axis.axvline(
                best["step"],
                color="green",
                linestyle=":",
                linewidth=1.2,
                label=f"best {best['metric']} (step {best['step']})",
            )
            axis.set_title(panel_title)
            axis.legend(fontsize=8)

        # 3. Draw vertical dashed lines at the epoch boundaries in every panel
        last_step = step_rows[-1]["step"] if step_rows else 0
        for axis in self.axes.flat:
            axis.set_xlabel("step")
            if self.steps_per_epoch > 1:
                for epoch_boundary in range(self.steps_per_epoch, last_step + 1, self.steps_per_epoch):
                    axis.axvline(epoch_boundary, color="gray", linestyle="--", linewidth=0.8)
        self.fig.tight_layout()
        self.plot_handle.update(self.fig)
