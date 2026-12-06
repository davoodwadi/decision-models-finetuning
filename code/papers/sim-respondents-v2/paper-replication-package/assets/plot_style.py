"""Visual style shared by all manuscript and Web Appendix figures.

Every figure notebook in `assets/`, the plotting functions in `exp1/src/eval_plots.py`, and the
choice-distribution notebook import their colors, marker and line specifications, typographic defaults,
and legend and export functions from this module. A change made here therefore applies consistently to
every figure of the paper. The palette used in the paper is the preset `lancet_emerald`.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
import math
from pathlib import Path
import re

from matplotlib.figure import Figure
from matplotlib.lines import Line2D
import matplotlib.pyplot as plt

_HEX_COLOR_PATTERN = re.compile(r"^#[0-9A-Fa-f]{6}$")


def _validate_hex_color(color: str, *, field_name: str) -> str:
    """Check that a color string is a seven-character hexadecimal code of the form `#RRGGBB`."""
    if not isinstance(color, str) or not _HEX_COLOR_PATTERN.match(color):
        raise ValueError(f"{field_name} must be a 7-char hex color (#RRGGBB), got {color!r}")
    return color


@dataclass(frozen=True)
class EntityStyle:
    """Complete visual specification of one entity plotted in the paper."""

    label: str
    color: str
    marker: str
    filled: bool
    size: float
    y_offset: float
    edge_color: str
    edge_width: float
    linestyle: str
    linewidth: float
    zorder: int

    def __post_init__(self) -> None:
        _validate_hex_color(self.color, field_name=f"EntityStyle({self.label!r}).color")
        if self.size <= 0.0:
            raise ValueError(f"EntityStyle({self.label!r}).size must be positive, got {self.size}")
        if self.linewidth <= 0.0:
            raise ValueError(f"EntityStyle({self.label!r}).linewidth must be positive, got {self.linewidth}")


@dataclass(frozen=True)
class Fig2Style:
    """Layout options of the dumbbell comparison in `fig-results-overall`."""

    figsize: tuple[float, float]
    row_bands: bool
    row_band_color: str
    connector_color: str
    connector_width: float
    divider_color: str
    major_grid_alpha: float
    minor_grid_alpha: float
    group_gap: float
    draw_order: tuple[str, ...]
    legend_order: tuple[str, ...]


# ---------------------------------------------------------------- Palette of the plotted entities

PRESET_NAME = "lancet_emerald"

ENTITY_STYLES: dict[str, EntityStyle] = {
    "drones-electricity": EntityStyle(
        label="Drones + Electricity",
        color="#00468B",  # Lancet dark blue (choice-trained model on the pooled data)
        marker="o",
        filled=True,
        size=86.0,
        y_offset=0.0,
        edge_color="white",
        edge_width=1.0,
        linestyle="-",
        linewidth=1.8,
        zorder=5,
    ),
    "off-the-shelf": EntityStyle(
        label="Off-the-shelf",
        color="#AD002A",  # Lancet burgundy (off-the-shelf baseline)
        marker="o",
        filled=True,
        size=68.0,
        y_offset=0.0,
        edge_color="white",
        edge_width=1.0,
        linestyle="-",
        linewidth=1.6,
        zorder=4,
    ),
    "drones": EntityStyle(
        label="Drones",
        color="#C67D00",  # Warm ochre
        marker="o",
        filled=True,
        size=64.0,
        y_offset=-0.25,
        edge_color="white",
        edge_width=0.9,
        linestyle="-",
        linewidth=1.5,
        zorder=4,
    ),
    "electricity": EntityStyle(
        label="Electricity",
        color="#1B9E77",  # Emerald green
        marker="o",
        filled=True,
        size=64.0,
        y_offset=0.25,
        edge_color="white",
        edge_width=0.9,
        linestyle="-",
        linewidth=1.5,
        zorder=4,
    ),
    "human": EntityStyle(
        label="Human / Pilot alone",
        color="#1B1919",  # Lancet charcoal (human benchmark and pilot-only curve)
        marker="o",
        filled=True,
        size=58.0,
        y_offset=0.0,
        edge_color="white",
        edge_width=0.8,
        linestyle="-",
        linewidth=1.5,
        zorder=3,
    ),
}

# ---------------------------------------------------------------- Neutral colors and derived mappings

TEXT_COLOR = ENTITY_STYLES["human"].color
MUTED_COLOR = "#52514E"
REF_LINE_COLOR = "#6E6A64"
DIVIDER_COLOR = "#999999"
GRID_COLOR = "#D4D2CC"
CURVE_GRID_COLOR = "#E3E3E3"
ROW_BAND_COLOR = "#F6F6F4"
CONNECTOR_COLOR = "#C8C4BC"
SPINE_COLOR = "#333333"
MARKER_DARK_EDGE = "#111111"
IMPROVE_TINT = "#E8F5E9"
REGRESS_TINT = "#FDECEA"

REGIME_SLUGS: tuple[str, ...] = ("off-the-shelf", "electricity", "drones", "drones-electricity")

ENTITY_COLORS: dict[str, str] = {slug: style.color for slug, style in ENTITY_STYLES.items()}
REGIME_PLOT_COLORS: dict[str, str] = {slug: ENTITY_STYLES[slug].color for slug in REGIME_SLUGS}
REGIME_Y_OFFSETS: dict[str, float] = {slug: ENTITY_STYLES[slug].y_offset for slug in REGIME_SLUGS}

FIG2_STYLE = Fig2Style(
    figsize=(11.5, 6.8),
    row_bands=True,
    row_band_color=ROW_BAND_COLOR,
    connector_color=CONNECTOR_COLOR,
    connector_width=2.4,
    divider_color=DIVIDER_COLOR,
    major_grid_alpha=0.65,
    minor_grid_alpha=0.22,
    group_gap=0.7,
    draw_order=("electricity", "drones", "off-the-shelf", "drones-electricity"),
    legend_order=("off-the-shelf", "drones", "electricity", "drones-electricity"),
)

# Accent colors of the hand-drawn TikZ diagrams (pipeline figure and input-serialization figure)
TIKZ_STYLES: dict[str, str] = {
    "trainable_theta": "#C67D00",
    "special_tokens": "#6F5091",
}

for _tikz_key, _tikz_hex in TIKZ_STYLES.items():
    _validate_hex_color(_tikz_hex, field_name=f"TIKZ_STYLES[{_tikz_key!r}]")
for _slug in (*FIG2_STYLE.draw_order, *FIG2_STYLE.legend_order):
    if _slug not in ENTITY_STYLES:
        raise KeyError(f"FIG2_STYLE references unknown entity {_slug!r}")

# ---------------------------------------------------------------- Matplotlib defaults and helper functions

PAPER_RC_PARAMS: dict[str, object] = {
    "font.family": "DejaVu Sans",
    "axes.edgecolor": SPINE_COLOR,
    "axes.linewidth": 0.85,
    "figure.facecolor": "white",
    "axes.facecolor": "white",
    "savefig.facecolor": "white",
}


def apply_paper_style(overrides: Mapping[str, object] | None = None) -> None:
    """Apply the manuscript's matplotlib `rcParams`, optionally with figure-specific overrides."""
    params = dict(PAPER_RC_PARAMS)
    if overrides is not None:
        params.update(overrides)
    plt.rcParams.update(params)


def get_entity_style(entity: str) -> EntityStyle:
    """Return the `EntityStyle` of `entity`, and raise `KeyError` if the entity is not defined."""
    if entity not in ENTITY_STYLES:
        raise KeyError(f"Unknown entity {entity!r}; expected one of {sorted(ENTITY_STYLES)}")
    return ENTITY_STYLES[entity]


def scatter_kwargs(
    entity: str,
    *,
    size: float | None = None,
    zorder: int | None = None,
) -> dict[str, object]:
    """Return keyword arguments for `ax.scatter(...)` that reproduce the fill, edge, and size of `entity`."""
    style = get_entity_style(entity)
    resolved_size = style.size if size is None else float(size)
    resolved_zorder = style.zorder if zorder is None else int(zorder)
    if style.filled:
        return {
            "marker": style.marker,
            "s": resolved_size,
            "facecolors": style.color,
            "edgecolors": style.edge_color,
            "linewidths": style.edge_width,
            "zorder": resolved_zorder,
        }
    return {
        "marker": style.marker,
        "s": resolved_size,
        "facecolors": "white",
        "edgecolors": style.color,
        "linewidths": max(1.6, float(style.edge_width)),
        "zorder": resolved_zorder,
    }


def line_kwargs(
    entity: str,
    *,
    linewidth: float | None = None,
    linestyle: str | None = None,
    marker: str | None = None,
    markersize: float | None = None,
    zorder: int | None = None,
) -> dict[str, object]:
    """Return keyword arguments for `ax.plot(...)` that reproduce the line style of `entity`."""
    style = get_entity_style(entity)
    kwargs: dict[str, object] = {
        "color": style.color,
        "linestyle": style.linestyle if linestyle is None else linestyle,
        "linewidth": style.linewidth if linewidth is None else float(linewidth),
        "zorder": style.zorder if zorder is None else int(zorder),
    }
    if marker is not None:
        kwargs["marker"] = marker
        if markersize is not None:
            kwargs["markersize"] = float(markersize)
        if style.filled:
            kwargs["markerfacecolor"] = style.color
            kwargs["markeredgecolor"] = style.edge_color
            kwargs["markeredgewidth"] = max(0.5, float(style.edge_width) * 0.7)
        else:
            kwargs["markerfacecolor"] = "white"
            kwargs["markeredgecolor"] = style.color
            kwargs["markeredgewidth"] = max(1.4, float(style.edge_width))
    return kwargs


def legend_marker_handle(
    entity: str,
    *,
    label: str | None = None,
    size: float | None = None,
) -> Line2D:
    """Return a `Line2D` legend handle that matches the markers drawn with `scatter_kwargs(entity)`."""
    style = get_entity_style(entity)
    resolved_size = style.size if size is None else float(size)
    resolved_label = style.label if label is None else label
    markersize = math.sqrt(resolved_size) * 0.90
    if style.filled:
        return Line2D(
            [0],
            [0],
            marker=style.marker,
            linestyle="None",
            markersize=markersize,
            markerfacecolor=style.color,
            markeredgecolor=style.edge_color,
            markeredgewidth=max(0.6, float(style.edge_width) * 0.7),
            label=resolved_label,
        )
    return Line2D(
        [0],
        [0],
        marker=style.marker,
        linestyle="None",
        markersize=markersize,
        markerfacecolor="white",
        markeredgecolor=style.color,
        markeredgewidth=max(1.5, float(style.edge_width)),
        label=resolved_label,
    )


def legend_line_handle(
    entity: str,
    *,
    label: str | None = None,
    linewidth: float | None = None,
    linestyle: str | None = None,
    marker: str | None = None,
    markersize: float | None = None,
) -> Line2D:
    """Return a `Line2D` legend handle for a line of `entity`, optionally with a marker."""
    style = get_entity_style(entity)
    resolved_label = style.label if label is None else label
    kwargs: dict[str, object] = {
        "color": style.color,
        "linewidth": style.linewidth if linewidth is None else float(linewidth),
        "linestyle": style.linestyle if linestyle is None else linestyle,
        "label": resolved_label,
    }
    if marker is not None:
        kwargs["marker"] = marker
        if markersize is not None:
            kwargs["markersize"] = float(markersize)
        if style.filled:
            kwargs["markerfacecolor"] = style.color
            kwargs["markeredgecolor"] = style.edge_color
            kwargs["markeredgewidth"] = max(0.5, float(style.edge_width) * 0.7)
        else:
            kwargs["markerfacecolor"] = "white"
            kwargs["markeredgecolor"] = style.color
            kwargs["markeredgewidth"] = max(1.4, float(style.edge_width))
    return Line2D([0], [0], **kwargs)


def legend_bar_handle(
    entity: str,
    *,
    label: str | None = None,
    alpha: float = 1.0,
    linewidth: float = 6.0,
) -> Line2D:
    """Return a thick bar-shaped `Line2D` legend handle for `entity`, as used in the Web Appendix C part-worth figures."""
    style = get_entity_style(entity)
    return Line2D(
        [0],
        [0],
        color=style.color,
        linewidth=linewidth,
        alpha=alpha,
        label=style.label if label is None else label,
    )


def legend_human_tick_handle(
    *,
    label: str = "Human",
    linewidth: float = 2.0,
    markersize: float = 11.0,
) -> Line2D:
    """Return the vertical-tick `Line2D` legend handle that represents the human part-worth benchmark."""
    return Line2D(
        [0],
        [0],
        color=ENTITY_STYLES["human"].color,
        marker="|",
        linestyle="None",
        markersize=markersize,
        markeredgewidth=linewidth,
        label=label,
    )


def save_figure(fig: Figure, output_stem: Path | str, *, dpi: int = 300) -> tuple[Path, Path]:
    """Write `<stem>.png` (raster) and `<stem>.pdf` (vector) and return the paths of both files."""
    stem_path = Path(output_stem)
    stem_path.parent.mkdir(parents=True, exist_ok=True)
    png_path = stem_path.with_suffix(".png")
    pdf_path = stem_path.with_suffix(".pdf")
    fig.savefig(png_path, dpi=dpi, bbox_inches="tight", facecolor="white")
    fig.savefig(pdf_path, bbox_inches="tight", facecolor="white")
    return png_path, pdf_path
