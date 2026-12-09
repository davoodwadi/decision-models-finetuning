"""Configuration dataclass and constants for the direct heterogeneity R^2 (`het_r2`) loss."""

from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Literal

DenMode = Literal["exact", "floored", "pooled"]
VALID_DEN_MODES: tuple[str, ...] = ("exact", "floored", "pooled")


@dataclass(frozen=True)
class HetR2LossConfig:
    """Validated configuration for combined Marginal CE + direct `R2_het` optimization."""

    w_ce: float = 1.0
    w_r2: float = 1.0
    w_marginal_ce: float = 0.0
    den_mode: DenMode = "exact"
    min_attr_den_ratio: float = 1.0
    attrs_per_step: int | None = None
    normalize_r2_by_rms_shift: bool = True

    def __post_init__(self) -> None:
        for name, val in (
            ("w_ce", self.w_ce),
            ("w_r2", self.w_r2),
            ("w_marginal_ce", self.w_marginal_ce),
        ):
            if isinstance(val, bool) or not isinstance(val, (int, float)) or not math.isfinite(val) or val < 0.0:
                raise ValueError(f"{name} must be finite and >= 0, got {val!r}")
        if self.w_ce == 0.0 and self.w_r2 == 0.0 and self.w_marginal_ce == 0.0:
            raise ValueError("At least one of w_ce, w_r2, or w_marginal_ce must be > 0")
        if self.den_mode not in VALID_DEN_MODES:
            raise ValueError(f"den_mode must be one of {VALID_DEN_MODES}, got {self.den_mode!r}")
        if (
            isinstance(self.min_attr_den_ratio, bool)
            or not isinstance(self.min_attr_den_ratio, (int, float))
            or not math.isfinite(self.min_attr_den_ratio)
            or self.min_attr_den_ratio <= 0.0
            or self.min_attr_den_ratio > 1.0
        ):
            raise ValueError(f"min_attr_den_ratio must be in (0, 1], got {self.min_attr_den_ratio!r}")
        if self.attrs_per_step is not None:
            if isinstance(self.attrs_per_step, bool) or not isinstance(self.attrs_per_step, int) or self.attrs_per_step < 1:
                raise ValueError(f"attrs_per_step must be None or an int >= 1, got {self.attrs_per_step!r}")
        if not isinstance(self.normalize_r2_by_rms_shift, bool):
            raise TypeError(
                f"normalize_r2_by_rms_shift must be bool, got {type(self.normalize_r2_by_rms_shift).__name__}"
            )

    def as_dict(self) -> dict[str, float | int | str | bool | None]:
        """Serialize configuration to JSON-ready form for `run_metadata` resume identity."""
        return {
            "loss_type": "het_r2",
            "w_ce": float(self.w_ce),
            "w_r2": float(self.w_r2),
            "w_marginal_ce": float(self.w_marginal_ce),
            "den_mode": str(self.den_mode),
            "min_attr_den_ratio": float(self.min_attr_den_ratio),
            "attrs_per_step": self.attrs_per_step,
            "normalize_r2_by_rms_shift": bool(self.normalize_r2_by_rms_shift),
        }


# Locked production `het_r2` loss configuration selected from the HINTS 7 exact-denominator
# U-curve sweep (`w_r2 in {0, 1, 3, 6, 9.16, 20, 50}` at `k=(1,2,3,4)`, `lr=1e-5`, `grad_clip=2.0`).
LOCKED_HET_R2_LOSS_CONFIG = HetR2LossConfig(
    w_ce=1.0,
    w_r2=20.0,
    w_marginal_ce=0.0,
    den_mode="exact",
    attrs_per_step=4,
    normalize_r2_by_rms_shift=True,
)
