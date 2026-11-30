"""Verbatim stimulus and option reconstruction for Consumer rights (Kantorowicz-Reznichenko et al. 2026) (`kantorowicz2026`)."""

from __future__ import annotations

from pathlib import Path
import pandas as pd


def load_raw_archive(raw_dir: Path) -> pd.DataFrame:
    """Read raw source files for `kantorowicz2026` from `raw_dir` without extracting PII columns."""
    raise NotImplementedError("TODO: Migrate stimulus loader from code/data/kantorowicz2026/stimulus.py.")
