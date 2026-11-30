"""Standardized long-format Parquet builder for AI & offshoring (Magistro et al. 2026) (`magistro2025`)."""

from __future__ import annotations

from pathlib import Path
import pandas as pd


def build_parquet(raw_dir: Path, out_dir: Path) -> pd.DataFrame:
    """Build and validate the standardized Parquet table for `magistro2025`."""
    raise NotImplementedError("TODO: Migrate Parquet exporter from code/data/magistro2025.")
