"""Direct heterogeneity R^2 (`R2_het_avg`) loss submodule: config, block table, step, and CPU checks."""

from __future__ import annotations

from src.datasets.batching import question_batch_counts
from src.losses.het_r2.config import (
    DenMode,
    HetR2LossConfig,
    LOCKED_HET_R2_LOSS_CONFIG,
    VALID_DEN_MODES,
)
from src.losses.het_r2.step import compute_block_het_r2_loss, het_r2_loss_step, make_het_r2_step_fn
from src.losses.het_r2.table import HetR2Block, HetR2Table, build_het_r2_table
from src.losses.het_r2.verify import verify_het_r2_loss_exact, verify_het_r2_step_end_to_end

__all__ = [
    "DenMode",
    "HetR2Block",
    "HetR2LossConfig",
    "HetR2Table",
    "LOCKED_HET_R2_LOSS_CONFIG",
    "VALID_DEN_MODES",
    "build_het_r2_table",
    "compute_block_het_r2_loss",
    "het_r2_loss_step",
    "make_het_r2_step_fn",
    "question_batch_counts",
    "verify_het_r2_loss_exact",
    "verify_het_r2_step_end_to_end",
]
