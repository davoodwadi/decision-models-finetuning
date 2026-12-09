"""Write the human split-half ceiling for the live validation segment metrics (CPU only).

For every hints_diag sweep folder under `runs/` (one with a `hints7_split.json`), this computes
`compute_human_segment_split_half` for the live validators (`hints7_val20`, `shed2025`) and writes
`<sweep>/het_eval/human_segment_split_half.json`. The dashboard draws these values as the human bars of
its "Live per-attribute breakdown" (Segment R² proxy and Contrast r).

Usage (from `code/papers/jmr`):

    CUDA_VISIBLE_DEVICES="" uv run python -m src.pipelines.hints_diag.segment_split_half
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

from data.benchmarks import REQUIRED_RAW_COLS, get_benchmark_spec, load_benchmark_raw_df
from data.persona_spec import DEFAULT_SPEC_PATH, load_persona_spec
from src.core import runs
from src.core.cache import file_sha256
from src.evaluation.het_metrics import compute_human_segment_split_half
from src.pipelines.hints_diag.data_prep import _eligible_score_or_binary_vs
from src.pipelines.hints_diag.spec import LIVE_VALIDATORS, VAL_CROSS_SURVEY, VAL_IN_SURVEY

OUTPUT_NAME = "human_segment_split_half.json"
N_SPLITS = 20
SEED = 42


def load_hints_val20_raw(split_manifest_path: Path) -> pd.DataFrame:
    """Respondent rows of the HINTS 7 validation questions named by a sweep's `hints7_split.json`.

    Mirrors `prepare_hints_diag_data`: eligible ordinal/binary questions only, `qid = "hints7_val20:<v>"`.
    """
    hints_spec = get_benchmark_spec("hints7")
    split_info = json.loads(split_manifest_path.read_text(encoding="utf-8"))
    val_vs = split_info["val_vs"]
    hints_cols = list(dict.fromkeys((*REQUIRED_RAW_COLS, *hints_spec.attributes)))
    hints_raw = pd.read_parquet(hints_spec.parquet_path, columns=hints_cols)
    eligible_vs, _num_options = _eligible_score_or_binary_vs(hints_raw, source="HINTS 7")
    missing_vs = sorted(set(map(str, val_vs)) - eligible_vs)
    if missing_vs:
        raise ValueError(f"{split_manifest_path}: val_vs not eligible in HINTS 7: {missing_vs}")
    val_raw = hints_raw[hints_raw["v"].isin(val_vs)].copy()
    if val_raw["v"].nunique() != len(val_vs):
        raise ValueError(f"Expected {len(val_vs)} HINTS validation questions, got {val_raw['v'].nunique()}")
    val_raw["qid"] = f"{VAL_IN_SURVEY}:" + val_raw["v"].astype(str)
    return val_raw


def split_half_payload(by_attr: pd.DataFrame) -> dict[str, dict[str, object]]:
    """JSON-ready per-attribute values; NaN (contrast r with < 3 levels) becomes null."""

    def finite_or_none(value: float) -> float | None:
        return None if np.isnan(value) else float(value)

    return {
        str(attr): {
            "segment_r2_split_half": float(row["segment_r2_split_half"]),
            "segment_r2_split_half_median": float(row["segment_r2_split_half_median"]),
            "contrast_r_split_half": finite_or_none(row["contrast_r_split_half"]),
            "contrast_r_split_half_sd": finite_or_none(row["contrast_r_split_half_sd"]),
            "n_levels": int(row["n_levels"]),
            "n_questions": int(row["n_questions"]),
        }
        for attr, row in by_attr.iterrows()
    }


def main() -> None:
    """Compute once per distinct HINTS split and write the result into every matching sweep folder."""
    paper_dir = Path(__file__).resolve().parents[3]
    split_manifests = sorted((paper_dir / "runs").rglob("hints7_split.json"))
    if not split_manifests:
        raise FileNotFoundError(f"No hints7_split.json under {paper_dir / 'runs'}")

    persona_specs = load_persona_spec(DEFAULT_SPEC_PATH)
    level_order = {attr: list(spec.levels) for attr, spec in persona_specs.items()}

    # SHED 2025 does not depend on the HINTS split: compute it once
    shed_attrs = get_benchmark_spec("shed2025").attributes
    shed_by_attr = compute_human_segment_split_half(
        load_benchmark_raw_df("shed2025"),
        attributes=shed_attrs,
        level_order=level_order,
        n_splits=N_SPLITS,
        seed=SEED,
    )
    print(f"{VAL_CROSS_SURVEY}:\n{shed_by_attr.round(4)}\n")

    hints_attrs = get_benchmark_spec("hints7").attributes
    hints_by_split: dict[str, pd.DataFrame] = {}
    for manifest_path in split_manifests:
        split_sha256 = file_sha256(manifest_path)
        if split_sha256 not in hints_by_split:
            hints_by_split[split_sha256] = compute_human_segment_split_half(
                load_hints_val20_raw(manifest_path),
                attributes=hints_attrs,
                level_order=level_order,
                n_splits=N_SPLITS,
                seed=SEED,
            )
            print(f"{VAL_IN_SURVEY} (split {split_sha256[:12]}):\n{hints_by_split[split_sha256].round(4)}\n")

        payload = {
            "split_sha256": split_sha256,
            "n_splits": N_SPLITS,
            "seed": SEED,
            "definition": (
                "Within each (qid, attribute, level) cell with n >= 2, respondents split 50/50; each half's "
                "segment position is the question-averaged cell mean answer position. Half B predicts Half A "
                "on level-centered positions: segment R2 = 1 - sum((dB - dA)^2) / sum(dA^2), pooled over splits "
                "(sums over splits before the ratio); contrast r = Pearson(dA, dB) for >= 3 levels, mean over "
                "splits."
            ),
            "benchmarks": {
                VAL_IN_SURVEY: {"by_attr": split_half_payload(hints_by_split[split_sha256])},
                VAL_CROSS_SURVEY: {"by_attr": split_half_payload(shed_by_attr)},
            },
        }
        assert set(payload["benchmarks"]) == set(LIVE_VALIDATORS)
        het_eval_dir = manifest_path.parent / "het_eval"
        het_eval_dir.mkdir(parents=True, exist_ok=True)
        output_path = het_eval_dir / OUTPUT_NAME
        runs.write_text_atomic(output_path, json.dumps(payload, indent=2) + "\n")
        print(f"wrote {output_path.relative_to(paper_dir)}")


if __name__ == "__main__":
    main()
