"""Standardized long-format Parquet builder for Flights (Goldfarb, Kriner et al. 2026) (`kriner2026`)."""

from __future__ import annotations

from pathlib import Path
import pandas as pd


def build_parquet(raw_dir: Path, out_dir: Path) -> pd.DataFrame:
    """Build and validate the standardized Parquet table for `kriner2026`."""
    raise NotImplementedError("TODO: Migrate Parquet exporter from code/data/Kriner2026.")
