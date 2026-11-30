"""Standardized long-format Parquet builder for Drones (Berke et al. 2023) (`berke2023`)."""

from __future__ import annotations

from pathlib import Path
import pandas as pd


def build_parquet(raw_dir: Path, out_dir: Path) -> pd.DataFrame:
    """Build and validate the standardized Parquet table for `berke2023`."""
    raise NotImplementedError("TODO: Migrate Parquet exporter from code/data/berke2023.")
