"""Standardized long-format Parquet builder for Consumer rights (Kantorowicz-Reznichenko et al. 2026) (`kantorowicz2026`)."""

from __future__ import annotations

from pathlib import Path
import pandas as pd


def build_parquet(raw_dir: Path, out_dir: Path) -> pd.DataFrame:
    """Build and validate the standardized Parquet table for `kantorowicz2026`."""
    raise NotImplementedError("TODO: Migrate Parquet exporter from code/data/kantorowicz2026.")
