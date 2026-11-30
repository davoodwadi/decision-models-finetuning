"""Standardized long-format Parquet builder for Vaccines 2020 (Kreps et al. 2020) (`covid`)."""

from __future__ import annotations

from pathlib import Path
import pandas as pd


def build_parquet(raw_dir: Path, out_dir: Path) -> pd.DataFrame:
    """Build and validate the standardized Parquet table for `covid`."""
    raise NotImplementedError("TODO: Migrate Parquet exporter from code/data/covid.")
