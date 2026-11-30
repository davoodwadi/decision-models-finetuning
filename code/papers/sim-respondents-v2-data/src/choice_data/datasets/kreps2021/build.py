"""Standardized long-format Parquet builder for Vaccines 2021 (Kreps et al. 2021) (`kreps2021`)."""

from __future__ import annotations

from pathlib import Path
import pandas as pd


def build_parquet(raw_dir: Path, out_dir: Path) -> pd.DataFrame:
    """Build and validate the standardized Parquet table for `kreps2021`."""
    raise NotImplementedError("TODO: Migrate Parquet exporter from code/data/kreps2021.")
