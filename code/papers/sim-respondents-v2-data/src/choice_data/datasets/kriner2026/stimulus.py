"""Verbatim stimulus and option reconstruction for Flights (Goldfarb, Kriner et al. 2026) (`kriner2026`)."""

from __future__ import annotations

from pathlib import Path
import pandas as pd


def load_raw_archive(raw_dir: Path) -> pd.DataFrame:
    """Read raw source files for `kriner2026` from `raw_dir` without extracting PII columns."""
    raise NotImplementedError("TODO: Migrate stimulus loader from code/data/Kriner2026/stimulus.py.")
