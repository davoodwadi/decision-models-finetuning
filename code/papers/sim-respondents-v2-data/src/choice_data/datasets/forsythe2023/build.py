"""Standardized long-format Parquet builder for EV adoption (Forsythe et al. 2023) (`forsythe2023`)."""

from __future__ import annotations

from pathlib import Path
import pandas as pd


def build_parquet(raw_dir: Path, out_dir: Path) -> pd.DataFrame:
    """Build and validate the standardized Parquet table for `forsythe2023`."""
    raise NotImplementedError("TODO: Migrate Parquet exporter from code/data/Forsythe2023.")
