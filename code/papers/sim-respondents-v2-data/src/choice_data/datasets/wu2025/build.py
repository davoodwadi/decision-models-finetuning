"""Standardized long-format Parquet builder for Electricity (Wu et al. 2025) (`wu2025`)."""

from __future__ import annotations

from pathlib import Path
import pandas as pd


def build_parquet(raw_dir: Path, out_dir: Path) -> pd.DataFrame:
    """Build and validate the standardized Parquet table for `wu2025`."""
    raise NotImplementedError("TODO: Migrate Parquet exporter from code/data/wu2025.")
