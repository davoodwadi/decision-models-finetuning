"""Standardized long-format Parquet builder for Food labels (Grummon et al. 2025) (`grummon2025`)."""

from __future__ import annotations

from pathlib import Path
import pandas as pd


def build_parquet(raw_dir: Path, out_dir: Path) -> pd.DataFrame:
    """Build and validate the standardized Parquet table for `grummon2025`."""
    raise NotImplementedError("TODO: Migrate Parquet exporter from code/data/nutrition/grummon2025.")
