"""WVS Wave 7 (US) dataset loader, audit metadata loader, and evaluation set builder."""

from pathlib import Path
import pandas as pd

from data.base import (
    DATA_DIR,
    DEFAULT_CACHE_DIR,
    add_one_hot,
    build_eval_set,
    filter_by_qids,
    validate_persona_columns,
)

WVS_DIR = DATA_DIR / "WVS-Wave7"
WVS_PARQUET_PATH = WVS_DIR / "wvs7_US_long.parquet"
WVS_AUDIT_PATH = WVS_DIR / "question_audit.csv"
REQUIRED_TASK_COLS = ("CASEID", "v", "question", "type", "option_codes", "option_texts", "answer_code", "answer_text")


def load_wvs_audit_df(audit_path: Path = WVS_AUDIT_PATH) -> pd.DataFrame:
    """Load `data/WVS-Wave7/question_audit.csv` produced by the manual `audit_ui` review."""
    path = Path(audit_path)
    if not path.is_file():
        raise FileNotFoundError(f"WVS audit CSV not found: {path}")
    df = pd.read_csv(path)
    required = {"QuestionID", "family", "category", "include"}
    missing = required - set(df.columns)
    if missing:
        raise ValueError(f"WVS audit CSV {path} is missing required columns: {sorted(missing)}")
    return df


def load_wvs_df(qids=None, parquet_path: Path = WVS_PARQUET_PATH) -> pd.DataFrame:
    """Load `data/WVS-Wave7/wvs7_US_long.parquet`, validate persona levels against `persona_spec.yaml`,
    attach `year`/`qid`/`one_hot`, and optionally filter to `qids`.
    """
    path = Path(parquet_path)
    if not path.is_file():
        raise FileNotFoundError(f"WVS parquet not found: {path}")
    df = pd.read_parquet(path)
    missing = [col for col in REQUIRED_TASK_COLS if col not in df.columns]
    if missing:
        raise KeyError(f"WVS parquet {path} is missing required columns: {missing}")
    if df.columns[0] != "CASEID":
        raise ValueError(f"WVS parquet {path}: expected first column 'CASEID', got {df.columns[0]!r}")

    # Every column between CASEID and v is a standardized persona attribute
    persona_cols = list(df.columns[1 : df.columns.get_loc("v")])
    validate_persona_columns(df, persona_cols)

    for col in ("option_codes", "option_texts"):
        df[col] = df[col].map(list)
    df["year"] = "wvs7"
    df["qid"] = "wvs7:" + df["v"].astype(str)
    add_one_hot(df)
    return filter_by_qids(df, qids)


def load_wvs_eval(
    *,
    attr_sets,
    include_country,
    qids=None,
    min_n=None,
    grouped=True,
    name="wvs",
    valid=False,
    parquet_path=WVS_PARQUET_PATH,
    cache_dir=DEFAULT_CACHE_DIR,
):
    """Build a WVS evaluation set for the given `qids`, `attr_sets`, and `include_country`."""
    df = load_wvs_df(qids=qids, parquet_path=parquet_path)
    return build_eval_set(
        df,
        attr_sets=attr_sets,
        include_country=include_country,
        min_n=min_n,
        grouped=grouped,
        name=name,
        valid=valid,
        cache_dir=cache_dir,
    )
