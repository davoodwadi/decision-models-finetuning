"""SubPOP subgroup-marginal loader: one row per (question, subgroup) with the subgroup's answer distribution.

Splits (Suh et al. 2025, official `jjssuh/subpop` releases, exported by `code/data/subpop_export.py`):
  - `subpop_train`: Pew ATP, 3,229 questions x 22 subgroups (this paper's calibration set)
  - `subpop_eval`: GSS 2022, 133 questions x 22 subgroups (this paper's test set)
"""

import numpy as np
import pandas as pd

from data.base import DATA_DIR, validate_persona_columns

SUBPOP_SPLITS: tuple[str, ...] = ("subpop_train", "subpop_eval")
REQUIRED_MARGINAL_COLS = ("CASEID", "attribute", "v", "question", "type", "option_codes", "option_texts", "target_probs")
TARGET_SUM_TOLERANCE = 1e-6


def load_subpop_df(split: str) -> pd.DataFrame:
    """Load `data/<split>/<split>_US_marginals.parquet`, validate it, and attach `qid`.

    Each row holds one subgroup: exactly one persona column (named in `attribute`) is set, plus `country`.
    `target_probs` is the subgroup's answer distribution over `option_texts`. `qid` is `<split>:<v>`.
    """
    if split not in SUBPOP_SPLITS:
        raise KeyError(f"Unknown SubPOP split {split!r}; expected one of {SUBPOP_SPLITS}")
    parquet_path = DATA_DIR / split / f"{split}_US_marginals.parquet"
    if not parquet_path.is_file():
        raise FileNotFoundError(f"SubPOP parquet not found: {parquet_path}")

    df = pd.read_parquet(parquet_path)
    missing_cols = [col for col in REQUIRED_MARGINAL_COLS if col not in df.columns]
    if missing_cols:
        raise KeyError(f"{parquet_path}: missing required columns {missing_cols}")

    # 1. Persona columns sit between `attribute` and `v`; each must hold only canonical persona_spec.yaml levels
    persona_cols = list(df.columns[df.columns.get_loc("attribute") + 1 : df.columns.get_loc("v")])
    validate_persona_columns(df, persona_cols)

    # 2. The subgroup's own attribute is the only non-country persona value set on its row
    for row_index, row in enumerate(df[["attribute", *persona_cols]].to_dict("records")):
        set_cols = [col for col in persona_cols if col != "country" and pd.notna(row[col])]
        if set_cols != [row["attribute"]]:
            raise ValueError(f"{split} row {row_index}: attribute={row['attribute']!r} but persona columns set: {set_cols}")

    # 3. Plain lists, one probability per option summing to 1
    for col in ("option_codes", "option_texts"):
        df[col] = df[col].map(list)
    df["target_probs"] = df["target_probs"].map(lambda probs: np.asarray(probs, dtype=np.float64))
    for row_index, (options, probs) in enumerate(zip(df["option_texts"], df["target_probs"], strict=True)):
        if len(options) != len(probs):
            raise ValueError(f"{split} row {row_index}: {len(options)} options but {len(probs)} target_probs")
        if abs(float(probs.sum()) - 1.0) > TARGET_SUM_TOLERANCE:
            raise ValueError(f"{split} row {row_index}: target_probs sum to {float(probs.sum())}, not 1")

    df["qid"] = f"{split}:" + df["v"].astype(str)
    return df
