"""Reusable HINTS 7 (80/20 stem-grouped) -> SHED 2025 diagnostic pipeline for compact training notebooks.

Keeps ablation notebooks (e.g. `train/k-ablation/01-k1-ce-vs-r2.ipynb`, `02-k12-ce-vs-r2.ipynb`)
short and readable (~50 lines of config + calls) while matching `05-diag-hints7-to-shed2025.ipynb`
on the exact 80/20 stem-grouped split, full-N unsampled respondents (7,278 respondents, 595,221 rows),
locked JMR `het_metrics` evaluation, and checkpoint verification.
"""

from __future__ import annotations

import dataclasses
from dataclasses import dataclass
import json
from pathlib import Path
import random
import sys
import time

from IPython.display import Markdown, display
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
import numpy as np
import pandas as pd
import torch

from data.base import (
    DATA_DIR,
    DEFAULT_CACHE_DIR,
    EVAL_GRAPH_LIMITS,
    add_one_hot,
    build_long_records,
    fused_eval_context,
    group_eval_views,
    group_records_by_state,
    make_view,
    predict_probs_grouped,
    validate_persona_columns,
)
from data.benchmarks import (
    REQUIRED_RAW_COLS,
    build_benchmark_marginals_df,
    get_benchmark_spec,
    load_benchmark_raw_df,
)
from data.persona_spec import DEFAULT_SPEC_PATH
from src import runs
from src.cache import dataframe_fingerprint, file_sha256
from src.config import FIXED_LORA_ALPHA, METRIC_NAMES, TrainConfig
from src.contrast_loss import (
    ContrastLossConfig,
    build_question_grouped_epoch_samples,
    make_contrast_step_fn,
    question_grouped_steps_per_epoch,
    verify_contrast_two_pass_exact,
)
from src.display import HtmlProgress
from src.het_metrics import compute_het_metrics, compute_human_split_half
from src.het_r2_loss import (
    HetR2LossConfig,
    HetR2Table,
    build_het_r2_table,
    make_het_r2_step_fn,
    question_batch_counts,
    verify_het_r2_loss_exact,
)
from src.items import build_items, items_summary
from src.marginal_trainer import MarginalConfig, load_run, run_marginal_training
from src.marginals import (
    augment_item_with_marginal,
    build_marginal_lookups,
    summarize_marginal_lookup,
)
from src.memory_tune import auto_tune_memory_config
from src.model_state import (
    assert_matches_shipped_adapter,
    build_kev_model,
    free_gpu,
    reset_trainable,
    snapshot_trainable,
)
from src.studies import Study
from src.validation import (
    PopulationValidator,
    check_training_mode_restored,
    validate_all,
    validate_all_cached,
)

# ---------------------------------------------------------------- locked diagnostic constants

KEV_BASE_CHECKPOINT = "jaredpalmer/kev-0.8b@bf75a6a8848ea6960ff2ed108d9ed44c2941174f"
LORA_RANK = 128
LORA_ALPHA = FIXED_LORA_ALPHA
SHIPPED_LORA_RANK = 16
SHIPPED_LORA_ALPHA = 32
WEIGHTS_DTYPE = "bf16"
HEAD_TEMPERATURE = 1.0
INCLUDE_COUNTRY = False

TRAIN_DATASET = "hints7_train80"
VAL_IN_SURVEY = "hints7_val20"
VAL_CROSS_SURVEY = "shed2025"
EVAL_CROSS_DOMAIN = "wvs7_val50"
LIVE_VALIDATORS: tuple[str, ...] = (VAL_IN_SURVEY, VAL_CROSS_SURVEY)
HET_EVAL_BENCHMARKS: tuple[str, ...] = (VAL_IN_SURVEY, VAL_CROSS_SURVEY, EVAL_CROSS_DOMAIN)
BEST_METRIC = f"{VAL_IN_SURVEY}/dist_kl"

HINTS_TRAIN_PERSONAS: tuple[str, ...] = (
    "gender",
    "age",
    "education",
    "family_income",
    "race",
    "region",
    "political_ideology",
    "hispanic",
    "marital_status",
    "employment_status",
    "household_size",
    "children_in_household",
    "urban_rural",
)

EVAL_DISPLAY_NAMES: dict[str, str] = {
    VAL_IN_SURVEY: "HINTS 7 Val (20% held-out Q)",
    VAL_CROSS_SURVEY: "SHED 2025 (zero-shot)",
    EVAL_CROSS_DOMAIN: "WVS7 val50 (cross-domain)",
}

ISSP_REFERENCE_SPECS: tuple[dict[str, str], ...] = (
    {"key": "02_iid_marg_ce_last", "label": "ISSP 2022: 02 IID Marg CE (last)", "short": "ISSP 02 Marg", "color": "#9467bd"},
    {"key": "03_marg_ce_last", "label": "ISSP 2022: 03 Q-grp Marg CE (last)", "short": "ISSP 03 w=0", "color": "#8c564b"},
    {"key": "04_w3_best", "label": "ISSP 2022: 04 Q-grp w=3 (best KL)", "short": "ISSP 04 w=3", "color": "#E69F00"},
    {"key": "04_w25_best", "label": "ISSP 2022: 04 Q-grp w=25 (best KL)", "short": "ISSP 04 w=25", "color": "#CC79A7"},
)

BEST_RELOAD_REL_TOL = 5e-3


def resolve_paper_dir(start: Path | None = None) -> Path:
    """Walk upward from `start` (default cwd) to `code/papers/jmr` and place it first on `sys.path`."""
    paper_dir = (Path.cwd() if start is None else Path(start)).resolve()
    while not (paper_dir / "src" / "trainer.py").is_file():
        if paper_dir.parent == paper_dir:
            raise RuntimeError(f"Could not find paper folder (with src/trainer.py) above {Path.cwd().resolve()}")
        paper_dir = paper_dir.parent
    if str(paper_dir) not in sys.path:
        sys.path.insert(0, str(paper_dir))
    return paper_dir


# ---------------------------------------------------------------- experiment & context dataclasses


@dataclass(frozen=True)
class RegimeSpec:
    """One training regime (loss objective + display styling) inside a diagnostic notebook."""

    name: str
    label: str
    short: str
    color: str
    loss_config: ContrastLossConfig | HetR2LossConfig

    def __post_init__(self) -> None:
        if not self.name or not isinstance(self.name, str):
            raise ValueError(f"RegimeSpec.name must be a non-empty string, got {self.name!r}")
        if not isinstance(self.loss_config, (ContrastLossConfig, HetR2LossConfig)):
            raise TypeError(
                f"RegimeSpec.loss_config must be ContrastLossConfig or HetR2LossConfig, "
                f"got {type(self.loss_config).__name__}"
            )

    @property
    def kind(self) -> str:
        return "het_r2" if isinstance(self.loss_config, HetR2LossConfig) else "contrast"


@dataclass(frozen=True)
class DiagExperiment:
    """Validated specification for a HINTS 7 (80% Q, full N) -> SHED 2025 ablation notebook."""

    notebook_name: str
    k_schedule: tuple[int | str, ...]
    regimes: tuple[RegimeSpec, ...]
    run_group: str = "k-ablation"
    epochs: int = 1
    sample_size: int = 128
    lr: float = 1e-5
    lr_schedule: str = "onecycle"
    weight_decay: float = 0.01
    grad_clip: float = 1.0
    seed: int = 0
    split_seed: int = 42
    split_half_n: int = 20
    split_half_seed: int = 42
    eval_every_steps: int = 200
    het_r2_min_level_n: int = 20
    auto_tune_memory: bool = True
    auto_tune_max_vram_fraction: float = 0.82
    micro_chunk: int = 16
    gradient_checkpointing: bool = False
    validation_max_questions: int = 512
    validation_max_chars: int = 500_000
    from_scratch: bool = False

    def __post_init__(self) -> None:
        if not self.regimes:
            raise ValueError("DiagExperiment.regimes must be non-empty")
        names = [r.name for r in self.regimes]
        if len(set(names)) != len(names):
            raise ValueError(f"Duplicate regime names in DiagExperiment: {names}")
        # Validate k_schedule immediately via MarginalConfig
        MarginalConfig(k_schedule=self.k_schedule)

    @property
    def k_tag(self) -> str:
        return "-".join(str(k) for k in self.k_schedule)

    @property
    def run_tag(self) -> str:
        regime_tag = "-".join(r.name for r in self.regimes)
        return f"lr{self.lr:g}_ep{self.epochs}_full_k{self.k_tag}_{regime_tag}"

    def paths(self, paper_dir: Path) -> dict[str, Path]:
        explore_dir = paper_dir / "runs" / "explore" / self.run_group / self.notebook_name
        run_root = explore_dir / self.run_tag
        return {
            "paper_dir": paper_dir,
            "cache_dir": paper_dir / ".cache",
            "explore_dir": explore_dir,
            "memory_tune_dir": paper_dir / "runs" / "explore" / self.run_group / "_memory_tune",
            "run_root": run_root,
            "het_eval_dir": run_root / "het_eval",
            "split_manifest": run_root / "hints7_split.json",
            "issp_eval_dir": paper_dir / "runs" / "eval" / "01-het-candidates",
        }


@dataclass
class DiagData:
    """Prepared split, lookups, R2_het table, training items, validators, and split-half ceilings."""

    paths: dict[str, Path]
    base_train_config: TrainConfig
    shipped_config: TrainConfig
    marginal_config: MarginalConfig
    model_key: dict[str, object]
    shipped_model_key: dict[str, object]
    base_run_metadata: dict[str, object]
    eval_attrs_by_bench: dict[str, tuple[str, ...]]
    eval_core_attrs_by_bench: dict[str, tuple[str, ...]]
    train_vs: list[str]
    val_vs: list[str]
    split_info: dict[str, object]
    split_sha256: str
    marginal_lookups_by_dataset: dict[str, object]
    het_r2_table: HetR2Table | None
    train_items_by_dataset: dict[str, list[dict]]
    train_q_batches: dict[str, int]
    epoch_steps: int
    total_steps: int
    eval_marginals: dict[str, pd.DataFrame]
    validators: dict[str, PopulationValidator]
    eval_bundles: dict[str, dict]
    eval_manifest_sha256: str
    human_split_half: dict[str, dict[str, object]]


@dataclass
class ModelContext:
    """Initialized GPU training model, step-0 snapshot/validation, and auto-tuned TrainConfig."""

    kev_model: object
    init_trainable_state: dict[str, torch.Tensor]
    shipped_validation: dict[str, tuple[dict[str, float], object]]
    step0_validation: dict[str, tuple[dict[str, float], object]]
    tuned_config: TrainConfig


@dataclass
class EvalOutput:
    """Cached locked JMR `het_metrics` results for all trained regimes, baselines, and ISSP refs."""

    compare_specs: list[dict[str, object]]
    het_results: dict[str, dict[str, dict[str, object]]]
    summary_path: Path


# ---------------------------------------------------------------- 1. split & data preparation


def build_stem_grouped_80_20_split(df: pd.DataFrame, *, seed: int) -> tuple[list[str], list[str], dict[str, object]]:
    """Split eligible HINTS 7 questions 80/20 by prefix stem, stratified across binary vs. ordinal stems."""
    q_meta = (
        df.groupby("v", sort=False)
        .agg(q_type=("type", "first"), num_options=("num_options", "first"))
        .reset_index()
    )
    q_meta["is_binary"] = q_meta["num_options"] == 2
    q_meta["stem"] = q_meta["v"].astype(str).str.split("_").str[0]

    stem_counts = q_meta.groupby("stem").agg(
        n_q=("v", "count"),
        n_bin=("is_binary", "sum"),
        n_ord=("is_binary", lambda s: (~s).sum()),
    )
    rng = np.random.RandomState(seed)
    bin_stems = sorted(stem_counts[stem_counts["n_bin"] > stem_counts["n_ord"]].index.tolist())
    ord_stems = sorted(stem_counts[stem_counts["n_bin"] <= stem_counts["n_ord"]].index.tolist())
    rng.shuffle(bin_stems)
    rng.shuffle(ord_stems)

    def _pick_val_stems(stems: list[str], target_q: int) -> list[str]:
        picked: list[str] = []
        total = 0
        for stem in stems:
            count = int(stem_counts.loc[stem, "n_q"])
            if total + count <= target_q + 2:
                picked.append(stem)
                total += count
            if total >= target_q:
                break
        return picked

    val_stems = set(
        _pick_val_stems(bin_stems, round(0.2 * int(q_meta["is_binary"].sum())))
        + _pick_val_stems(ord_stems, round(0.2 * int((~q_meta["is_binary"]).sum())))
    )
    train_vs = sorted(q_meta.loc[~q_meta["stem"].isin(val_stems), "v"].astype(str).tolist())
    val_vs = sorted(q_meta.loc[q_meta["stem"].isin(val_stems), "v"].astype(str).tolist())

    train_stems = {v.split("_")[0] for v in train_vs}
    heldout_stems = {v.split("_")[0] for v in val_vs}
    if set(train_vs) & set(val_vs):
        raise AssertionError("Question leakage detected between HINTS 7 train and val splits")
    if train_stems & heldout_stems:
        raise AssertionError(f"Stem leakage detected between HINTS 7 train and val: {sorted(train_stems & heldout_stems)}")
    if len(train_vs) + len(val_vs) != len(q_meta):
        raise AssertionError("Split does not partition all eligible HINTS 7 questions")

    q_train = q_meta[q_meta["v"].isin(train_vs)]
    q_val = q_meta[q_meta["v"].isin(val_vs)]
    split_info = {
        "seed": int(seed),
        "n_total_q": int(len(q_meta)),
        "n_train_q": int(len(train_vs)),
        "n_train_binary": int(q_train["is_binary"].sum()),
        "n_train_ordinal": int((~q_train["is_binary"]).sum()),
        "n_train_stems": int(len(train_stems)),
        "n_val_q": int(len(val_vs)),
        "n_val_binary": int(q_val["is_binary"].sum()),
        "n_val_ordinal": int((~q_val["is_binary"]).sum()),
        "n_val_stems": int(len(heldout_stems)),
        "train_vs": train_vs,
        "val_vs": val_vs,
        "val_stems": sorted(heldout_stems),
    }
    return train_vs, val_vs, split_info


def prepare_hints_diag_data(exp: DiagExperiment, *, paper_dir: Path | None = None) -> DiagData:
    """Prepare the full-N HINTS 7 80/20 split, lookups, R2_het table, validators, and split-half ceilings."""
    resolved_paper = resolve_paper_dir() if paper_dir is None else Path(paper_dir).resolve()
    assert DATA_DIR == resolved_paper / "data", f"Expected DATA_DIR under {resolved_paper / 'data'}, got {DATA_DIR}"
    assert DEFAULT_SPEC_PATH.resolve() == resolved_paper / "data" / "persona_spec.yaml"
    assert DEFAULT_CACHE_DIR == resolved_paper / ".cache"

    paths = exp.paths(resolved_paper)
    paths["run_root"].mkdir(parents=True, exist_ok=True)
    paths["het_eval_dir"].mkdir(parents=True, exist_ok=True)

    hints_spec = get_benchmark_spec("hints7")
    shed_spec = get_benchmark_spec("shed2025")
    wvs_spec = get_benchmark_spec("wvs7_val50")

    eval_attrs_by_bench: dict[str, tuple[str, ...]] = {
        VAL_IN_SURVEY: hints_spec.attributes,
        VAL_CROSS_SURVEY: shed_spec.attributes,
        EVAL_CROSS_DOMAIN: wvs_spec.attributes,
    }
    eval_core_attrs_by_bench: dict[str, tuple[str, ...]] = {
        VAL_IN_SURVEY: hints_spec.core_attributes,
        VAL_CROSS_SURVEY: shed_spec.core_attributes,
        EVAL_CROSS_DOMAIN: wvs_spec.core_attributes,
    }

    base_train_config = TrainConfig(
        regime_name=f"{exp.notebook_name}_{exp.run_tag}",
        train_datasets=(TRAIN_DATASET,),
        sample_size_by_dataset={TRAIN_DATASET: exp.sample_size},
        val_datasets=LIVE_VALIDATORS,
        eval_every_by_validator={VAL_IN_SURVEY: exp.eval_every_steps, VAL_CROSS_SURVEY: exp.eval_every_steps},
        best_metric=BEST_METRIC,
        best_mode="min",
        persona_cols={
            TRAIN_DATASET: HINTS_TRAIN_PERSONAS,
            VAL_IN_SURVEY: eval_attrs_by_bench[VAL_IN_SURVEY],
            VAL_CROSS_SURVEY: eval_attrs_by_bench[VAL_CROSS_SURVEY],
        },
        include_country=INCLUDE_COUNTRY,
        epochs=exp.epochs,
        lr=exp.lr,
        lr_schedule=exp.lr_schedule,
        weight_decay=exp.weight_decay,
        grad_clip=exp.grad_clip,
        micro_chunk=exp.micro_chunk,
        gradient_checkpointing=exp.gradient_checkpointing,
        seed=exp.seed,
        lora_rank=LORA_RANK,
        lora_alpha=LORA_ALPHA,
    )
    marginal_config = MarginalConfig(k_schedule=exp.k_schedule)
    shipped_config = dataclasses.replace(base_train_config, lora_rank=SHIPPED_LORA_RANK, lora_alpha=SHIPPED_LORA_ALPHA)

    model_key = {
        "base": KEV_BASE_CHECKPOINT,
        "lora_rank": LORA_RANK,
        "lora_alpha": LORA_ALPHA,
        "weights_dtype": WEIGHTS_DTYPE,
        "head_temperature": HEAD_TEMPERATURE,
    }
    shipped_model_key = {**model_key, "lora_rank": SHIPPED_LORA_RANK, "lora_alpha": SHIPPED_LORA_ALPHA}
    base_run_metadata = {
        "notebook": exp.notebook_name,
        "model": model_key,
        "train_personas": list(HINTS_TRAIN_PERSONAS),
        "respondent_subsampling": None,
        "split_seed": exp.split_seed,
        "include_country": INCLUDE_COUNTRY,
        "validation_max_questions": exp.validation_max_questions,
        "validation_max_chars": exp.validation_max_chars,
    }

    print(f"RUN_ROOT    : {paths['run_root']}")
    print(f"K_SCHEDULE  : {marginal_config.k_schedule}")
    print(f"Hyperparams : lr={exp.lr:g}, epochs={exp.epochs} (full unsampled), eval_every={exp.eval_every_steps}")
    display(
        pd.DataFrame(
            [
                {"regime": r.name, "kind": r.kind, "label": r.label, **r.loss_config.as_dict()}
                for r in exp.regimes
            ]
        ).set_index("regime")
    )

    # 1. Load full HINTS 7 respondent microdata and build stem-grouped 80/20 split
    hints_cols = list(dict.fromkeys((*REQUIRED_RAW_COLS, *HINTS_TRAIN_PERSONAS)))
    hints_all_raw = pd.read_parquet(hints_spec.parquet_path, columns=hints_cols)
    validate_persona_columns(hints_all_raw, HINTS_TRAIN_PERSONAS)
    if hints_all_raw["answer_code"].isna().any():
        raise ValueError(f"HINTS 7 contains {int(hints_all_raw['answer_code'].isna().sum())} NaN answer_code rows")

    q_first = hints_all_raw.groupby("v", sort=False).agg(
        q_type=("type", "first"),
        option_codes=("option_codes", "first"),
        n_q_texts=("question", "nunique"),
        n_q_types=("type", "nunique"),
    )
    if (q_first["n_q_texts"] > 1).any() or (q_first["n_q_types"] > 1).any():
        raise ValueError("HINTS 7 has inconsistent question texts or types within a variable v")
    q_num_options = q_first["option_codes"].map(len)
    eligible_vs = set(q_first.index[(q_first["q_type"] == "score") | (q_num_options == 2)].tolist())
    hints_all_raw = hints_all_raw[hints_all_raw["v"].isin(eligible_vs)].copy()
    hints_all_raw["num_options"] = hints_all_raw["v"].map(q_num_options).astype(int)

    train_vs, val_vs, split_info = build_stem_grouped_80_20_split(hints_all_raw, seed=exp.split_seed)
    runs.write_text_atomic(paths["split_manifest"], json.dumps(split_info, indent=2) + "\n")
    split_sha256 = file_sha256(paths["split_manifest"])
    print(
        f"HINTS 7 80/20 split (seed={exp.split_seed}): "
        f"TRAIN={split_info['n_train_q']} Q ({split_info['n_train_binary']} bin / {split_info['n_train_ordinal']} ord) | "
        f"VAL20={split_info['n_val_q']} Q ({split_info['n_val_binary']} bin / {split_info['n_val_ordinal']} ord)"
    )

    # 2. Build full-N MarginalLookup, optional HetR2Table, and unsampled train_items
    t_lookup = time.perf_counter()
    hints_train80_full = hints_all_raw[hints_all_raw["v"].isin(train_vs)].copy().reset_index(drop=True)
    hints_train80_full["qid"] = f"{TRAIN_DATASET}:" + hints_train80_full["v"].astype(str)
    add_one_hot(hints_train80_full)

    marginal_lookups_by_dataset = build_marginal_lookups(
        {TRAIN_DATASET: hints_train80_full},
        {TRAIN_DATASET: HINTS_TRAIN_PERSONAS},
        include_country=INCLUDE_COUNTRY,
    )
    lookup = marginal_lookups_by_dataset[TRAIN_DATASET]
    print(
        f"MarginalLookup ({len(hints_train80_full):,} rows, {hints_train80_full['CASEID'].nunique():,} respondents) "
        f"built in {time.perf_counter() - t_lookup:.2f}s"
    )

    has_r2_regime = any(r.kind == "het_r2" for r in exp.regimes)
    het_r2_table: HetR2Table | None = None
    if has_r2_regime:
        t_r2 = time.perf_counter()
        het_r2_table = build_het_r2_table(
            hints_train80_full,
            dataset_name=TRAIN_DATASET,
            attributes=HINTS_TRAIN_PERSONAS,
            include_country=INCLUDE_COUNTRY,
            min_level_n=exp.het_r2_min_level_n,
        )
        all_blocks = [b for qb in het_r2_table.blocks_by_qid.values() for b in qb]
        print(
            f"HetR2Table (min_level_n={exp.het_r2_min_level_n}) built in {time.perf_counter() - t_r2:.2f}s: "
            f"{len(all_blocks)} blocks, {sum(len(b.items) for b in all_blocks):,} cells, "
            f"max_block_len={max(len(b.items) for b in all_blocks)}"
        )

    train_study = Study(name=TRAIN_DATASET, role="train", load_df=lambda: hints_train80_full, human_dist_col="one_hot")
    train_items_by_dataset = build_items(
        {TRAIN_DATASET: train_study},
        {TRAIN_DATASET: hints_train80_full},
        {TRAIN_DATASET: HINTS_TRAIN_PERSONAS},
        include_country=INCLUDE_COUNTRY,
    )
    del hints_train80_full

    display(items_summary(train_items_by_dataset, {TRAIN_DATASET: HINTS_TRAIN_PERSONAS}))
    display(
        summarize_marginal_lookup(
            train_items_by_dataset[TRAIN_DATASET],
            lookup,
            marginal_config.k_schedule,
            seed=exp.seed,
        )
    )

    # 3. Build 1-trait marginal validators, eval bundles, and cached 20-split human split-half
    hints_val20_raw = hints_all_raw[hints_all_raw["v"].isin(val_vs)].copy()
    hints_val20_raw["qid"] = f"{VAL_IN_SURVEY}:" + hints_val20_raw["v"].astype(str)
    del hints_all_raw

    raw_eval_dfs: dict[str, pd.DataFrame] = {
        VAL_IN_SURVEY: hints_val20_raw,
        VAL_CROSS_SURVEY: load_benchmark_raw_df("shed2025"),
        EVAL_CROSS_DOMAIN: load_benchmark_raw_df("wvs7_val50"),
    }
    eval_marginals: dict[str, pd.DataFrame] = {
        VAL_IN_SURVEY: build_benchmark_marginals_df("hints7", raw_df=raw_eval_dfs[VAL_IN_SURVEY]),
        VAL_CROSS_SURVEY: build_benchmark_marginals_df("shed2025", raw_df=raw_eval_dfs[VAL_CROSS_SURVEY]),
        EVAL_CROSS_DOMAIN: build_benchmark_marginals_df("wvs7_val50", raw_df=raw_eval_dfs[EVAL_CROSS_DOMAIN]),
    }

    validators: dict[str, PopulationValidator] = {}
    eval_bundles: dict[str, dict] = {}
    for bench_name in HET_EVAL_BENCHMARKS:
        marg_df = eval_marginals[bench_name]
        attrs = eval_attrs_by_bench[bench_name]
        if bench_name in LIVE_VALIDATORS:
            val_study = Study(name=bench_name, role="val", load_df=lambda m=marg_df: m, human_dist_col="target_probs")
            validator = PopulationValidator(
                val_study,
                marg_df,
                persona_cols=attrs,
                include_country=INCLUDE_COUNTRY,
                max_questions=exp.validation_max_questions,
                max_chars=exp.validation_max_chars,
            )
            validators[bench_name] = validator
            eval_bundles[bench_name] = validator.bundle
        else:
            records = build_long_records(
                marg_df,
                persona_cols=list(attrs),
                include_country=INCLUDE_COUNTRY,
                year=bench_name,
                human_dist_col="target_probs",
            )
            eval_bundles[bench_name] = group_records_by_state(records, view_fn=make_view, name=f"{bench_name}_1trait", valid=True)

    eval_manifest = {
        "include_country": INCLUDE_COUNTRY,
        "persona_spec_sha256": file_sha256(DEFAULT_SPEC_PATH),
        "split_sha256": split_sha256,
        "benchmarks": {
            b: {
                "display_name": EVAL_DISPLAY_NAMES[b],
                "attributes": list(eval_attrs_by_bench[b]),
                "core_attributes": list(eval_core_attrs_by_bench[b]),
                "n_questions": int(eval_marginals[b]["qid"].nunique()),
                "n_cells": int(len(eval_marginals[b])),
                "dataframe_fingerprint": dataframe_fingerprint(eval_marginals[b]),
            }
            for b in HET_EVAL_BENCHMARKS
        },
    }
    eval_manifest_path = paths["het_eval_dir"] / "manifest.json"
    runs.write_text_atomic(eval_manifest_path, json.dumps(eval_manifest, indent=2) + "\n")
    eval_manifest_sha256 = file_sha256(eval_manifest_path)

    split_half_path = paths["het_eval_dir"] / "human_split_half.json"
    human_split_half: dict[str, dict[str, object]] = {}
    if split_half_path.is_file():
        cached_sh = json.loads(split_half_path.read_text(encoding="utf-8"))
        if (
            cached_sh["manifest_sha256"] == eval_manifest_sha256
            and cached_sh["n_splits"] == exp.split_half_n
            and cached_sh["seed"] == exp.split_half_seed
        ):
            human_split_half = cached_sh["benchmarks"]

    if not human_split_half:
        for bench_name in HET_EVAL_BENCHMARKS:
            sh_sum, sh_by_attr = compute_human_split_half(
                raw_eval_dfs[bench_name],
                attributes=eval_attrs_by_bench[bench_name],
                n_splits=exp.split_half_n,
                seed=exp.split_half_seed,
            )
            core_avg = float(sh_by_attr.loc[list(eval_core_attrs_by_bench[bench_name]), "R2_het_split_half"].mean())
            human_split_half[bench_name] = {
                "R2_het_split_half_avg": float(sh_sum["R2_het_split_half_avg"]),
                "R2_het_split_half_core_avg": core_avg,
                "by_attr": {
                    attr: {
                        "R2_het_split_half": float(sh_by_attr.loc[attr, "R2_het_split_half"]),
                        "R2_het_split_half_sd": float(sh_by_attr.loc[attr, "R2_het_split_half_sd"]),
                    }
                    for attr in eval_attrs_by_bench[bench_name]
                },
            }
        runs.write_text_atomic(
            split_half_path,
            json.dumps(
                {
                    "manifest_sha256": eval_manifest_sha256,
                    "n_splits": exp.split_half_n,
                    "seed": exp.split_half_seed,
                    "benchmarks": human_split_half,
                },
                indent=2,
            )
            + "\n",
        )
    del raw_eval_dfs

    # 4. Verify step budget, B_q counts, and CPU autograd exactness
    epoch_steps = question_grouped_steps_per_epoch(train_items_by_dataset, base_train_config)
    total_steps = epoch_steps * exp.epochs
    train_q_batches = question_batch_counts(train_items_by_dataset, base_train_config, dataset_name=TRAIN_DATASET)
    assert sum(train_q_batches.values()) == epoch_steps
    print(
        f"Schedule: {epoch_steps} steps/epoch x {exp.epochs} epoch(s) = {total_steps} steps | "
        f"B_q min={min(train_q_batches.values())}, max={max(train_q_batches.values())}"
    )

    checked_w: set[float] = set()
    for r in exp.regimes:
        if isinstance(r.loss_config, ContrastLossConfig) and r.loss_config.w_contrast not in checked_w:
            checked_w.add(r.loss_config.w_contrast)
            diffs = verify_contrast_two_pass_exact(w_ce=r.loss_config.w_ce, w_contrast=r.loss_config.w_contrast)
            print(f"CPU contrast autograd check (w_contrast={r.loss_config.w_contrast:g}): {diffs}")
    if has_r2_regime:
        print(f"CPU direct R2_het autograd & epoch-parity check: {verify_het_r2_loss_exact()}")

    return DiagData(
        paths=paths,
        base_train_config=base_train_config,
        shipped_config=shipped_config,
        marginal_config=marginal_config,
        model_key=model_key,
        shipped_model_key=shipped_model_key,
        base_run_metadata=base_run_metadata,
        eval_attrs_by_bench=eval_attrs_by_bench,
        eval_core_attrs_by_bench=eval_core_attrs_by_bench,
        train_vs=train_vs,
        val_vs=val_vs,
        split_info=split_info,
        split_sha256=split_sha256,
        marginal_lookups_by_dataset=marginal_lookups_by_dataset,
        het_r2_table=het_r2_table,
        train_items_by_dataset=train_items_by_dataset,
        train_q_batches=train_q_batches,
        epoch_steps=epoch_steps,
        total_steps=total_steps,
        eval_marginals=eval_marginals,
        validators=validators,
        eval_bundles=eval_bundles,
        eval_manifest_sha256=eval_manifest_sha256,
        human_split_half=human_split_half,
    )


def preview_training_batch(
    exp: DiagExperiment,
    data: DiagData,
    *,
    n_rows: int = 10,
) -> pd.DataFrame:
    """Display the first `n_rows` observations of Batch 0 after `k_schedule` marginal augmentation."""
    rng = random.Random(exp.seed)
    epoch_samples = build_question_grouped_epoch_samples(
        rng, data.train_items_by_dataset, data.base_train_config
    )
    dataset_name, batch = epoch_samples[0]
    lookup = data.marginal_lookups_by_dataset[dataset_name]
    aug_batch = [
        augment_item_with_marginal(item, lookup, data.marginal_config.k_schedule, rng=rng)
        for item in batch
    ]

    qid = str(batch[0]["qids"][0])
    question_text = str(batch[0]["record"]["question"])
    k_counts = {
        k_val: sum(1 for a in aug_batch if a["marginal_k"] == k_val)
        for k_val in dict.fromkeys(data.marginal_config.k_schedule)
    }
    unique_subpersonas = len({a["record"]["persona"] for a in aug_batch})
    print(f"Batch 0 preview — {qid} ({question_text[:90]}{'...' if len(question_text) > 90 else ''})")
    print(
        f"Batch size: {len(batch)} (question, respondent) rows | "
        f"batches for this Q per epoch: {data.train_q_batches[qid]} | "
        f"k counts: {k_counts} | unique sub-personas in batch: {unique_subpersonas}"
    )

    rows = [
        {
            "obs": idx,
            "caseid": raw_it["caseid"],
            "k": aug_it["marginal_k"],
            "shown_persona": aug_it["record"]["persona"],
            "n_pooled": aug_it["marginal_n"],
            "raw_1hot": [int(round(v)) for v in raw_it["y_flat"].tolist()],
            "soft_target": [round(float(v), 3) for v in aug_it["y_flat"].tolist()],
        }
        for idx, (raw_it, aug_it) in enumerate(zip(batch[:n_rows], aug_batch[:n_rows], strict=True))
    ]
    preview_df = pd.DataFrame(rows).set_index("obs")
    with pd.option_context("display.max_colwidth", None):
        display(preview_df)
    return preview_df


# ---------------------------------------------------------------- 2. fused eval caching & model init


def _het_pred_path(data: DiagData, model_key: str, bench_name: str) -> Path:
    return data.paths["het_eval_dir"] / model_key / f"{bench_name}_preds.parquet"


def _het_model_cached(exp: DiagExperiment, data: DiagData, model_key: str) -> bool:
    meta_path = data.paths["het_eval_dir"] / model_key / "meta.json"
    if exp.from_scratch or not meta_path.is_file():
        return False
    meta = json.loads(meta_path.read_text(encoding="utf-8"))
    if meta["manifest_sha256"] != data.eval_manifest_sha256:
        return False
    return all(_het_pred_path(data, model_key, b).is_file() for b in HET_EVAL_BENCHMARKS)


@torch.no_grad()
def predict_het_benchmark_df(
    model,
    exp: DiagExperiment,
    data: DiagData,
    bench_name: str,
    progress_bar: HtmlProgress,
) -> tuple[pd.DataFrame, float]:
    """Run fused GPU inference for one benchmark and return validated full K-option probabilities."""
    bundle = data.eval_bundles[bench_name]
    marg_df = data.eval_marginals[bench_name]
    num_batches = len(
        group_eval_views(
            bundle["packed_views"],
            max_questions=exp.validation_max_questions,
            max_chars=exp.validation_max_chars,
        )
    )
    progress_bar.set_description(f"het_eval: {bench_name}")
    progress_bar.reset(total=num_batches)

    def on_batch_done(_done: int, total_batches: int) -> None:
        if total_batches != num_batches:
            raise ValueError(f"{bench_name}: inference made {total_batches} batches, expected {num_batches}")
        progress_bar.update(1)

    torch.cuda.synchronize()
    t0 = time.perf_counter()
    was_training = model.training
    model.eval()
    free_gpu()
    try:
        with torch.autocast("cuda", dtype=torch.bfloat16), fused_eval_context(
            model, eval_dtype=torch.bfloat16, graph_limits=EVAL_GRAPH_LIMITS
        ):
            predictions, _stats = predict_probs_grouped(
                model,
                bundle,
                max_questions=exp.validation_max_questions,
                max_chars=exp.validation_max_chars,
                show_progress=False,
                return_stats=True,
                progress_fn=on_batch_done,
            )
    finally:
        if was_training:
            model.train()
        free_gpu()
    check_training_mode_restored(model, was_training)
    wall_sec = time.perf_counter() - t0

    records = bundle["records"]
    if len(records) != len(predictions) or len(records) != len(marg_df):
        raise ValueError(f"{bench_name}: length mismatch records={len(records)}, preds={len(predictions)}, marg={len(marg_df)}")

    rows: list[dict[str, object]] = []
    for rec, pred in zip(records, predictions, strict=True):
        row_idx = int(rec["row_idx"])
        src_row = marg_df.iloc[row_idx]
        if str(rec["qid"]) != str(src_row["qid"]):
            raise AssertionError(f"{bench_name} row {row_idx}: qid mismatch {rec['qid']!r} != {src_row['qid']!r}")
        if len(rec["personas"]) != 1:
            raise AssertionError(f"{bench_name} row {row_idx}: expected 1-trait persona, got {rec['personas']}")
        attr, level = next(iter(rec["personas"].items()))
        if attr != str(src_row["attribute"]) or level != str(src_row["level"]):
            raise AssertionError(
                f"{bench_name} row {row_idx}: persona mismatch ({attr}={level}) vs ({src_row['attribute']}={src_row['level']})"
            )
        h_probs = np.asarray(src_row["target_probs"], dtype=np.float64)
        m_probs = np.asarray(pred, dtype=np.float64)
        if h_probs.shape != m_probs.shape:
            raise ValueError(f"{bench_name} {src_row['qid']}: shape mismatch human={h_probs.shape}, model={m_probs.shape}")
        rows.append(
            {
                "qid": str(src_row["qid"]),
                "v": str(src_row["v"]),
                "attribute": attr,
                "level": level,
                "type": str(src_row["type"]),
                "num_options": int(src_row["num_options"]),
                "n_respondents": int(src_row["n_respondents"]),
                "sigma_q": float(src_row["sigma_q"]),
                "human_probs": h_probs.tolist(),
                "model_probs": m_probs.tolist(),
            }
        )
    return pd.DataFrame(rows), wall_sec


def eval_and_cache_het(
    model,
    exp: DiagExperiment,
    data: DiagData,
    model_key: str,
    label: str,
    extra_meta: dict,
    progress_bar: HtmlProgress,
) -> None:
    """Run (or reuse cached) full K-option predictions across all evaluation benchmarks."""
    if _het_model_cached(exp, data, model_key):
        preview = []
        for b in HET_EVAL_BENCHMARKS:
            s, _ = compute_het_metrics(
                pd.read_parquet(_het_pred_path(data, model_key, b)),
                attributes=data.eval_attrs_by_bench[b],
            )
            preview.append(f"{b}={s['R2_het_avg']:+.3f}")
        print(f"[{model_key:20s}] (cached) | " + "  ".join(preview))
        return

    out_dir = data.paths["het_eval_dir"] / model_key
    out_dir.mkdir(parents=True, exist_ok=True)
    timings: dict[str, float] = {}
    preview: list[str] = []
    t_start = time.perf_counter()
    for b in HET_EVAL_BENCHMARKS:
        pred_df, wall_sec = predict_het_benchmark_df(model, exp, data, b, progress_bar)
        pred_df.to_parquet(_het_pred_path(data, model_key, b), index=False)
        timings[b] = round(wall_sec, 2)
        s, _ = compute_het_metrics(pred_df, attributes=data.eval_attrs_by_bench[b])
        preview.append(f"{b}={s['R2_het_avg']:+.3f}")

    meta_payload = {
        "model_key": model_key,
        "label": label,
        "manifest_sha256": data.eval_manifest_sha256,
        "meta": extra_meta,
        "wall_sec_by_benchmark": timings,
        "total_wall_sec": round(time.perf_counter() - t_start, 2),
    }
    runs.write_text_atomic(out_dir / "meta.json", json.dumps(meta_payload, indent=2) + "\n")
    print(f"[{model_key:20s}] ({meta_payload['total_wall_sec']:5.1f}s) | " + "  ".join(preview))


def init_models_and_tune(exp: DiagExperiment, data: DiagData) -> ModelContext:
    """Evaluate off-the-shelf + step-0 baselines, display baseline table, and auto-tune GPU memory."""
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA GPU is required to run Kev-0.8B bf16 training and fused evaluation")

    het_bar = HtmlProgress(total=0, initial=0, description="het_eval", unit="batch")

    # 1. Off-the-shelf shipped Kev-0.8B baseline
    free_gpu()
    assert_matches_shipped_adapter(KEV_BASE_CHECKPOINT, data.shipped_config)
    shipped_model = build_kev_model(
        KEV_BASE_CHECKPOINT,
        data.shipped_config,
        device="cuda",
        weights_dtype=WEIGHTS_DTYPE,
        head_temperature=HEAD_TEMPERATURE,
    )
    shipped_snapshot = snapshot_trainable(shipped_model)
    shipped_validation, _ = validate_all_cached(
        shipped_model,
        data.validators,
        shipped_snapshot,
        model_key=data.shipped_model_key,
        cache_dir=data.paths["cache_dir"],
    )
    eval_and_cache_het(shipped_model, exp, data, "shipped_kev", "Off-the-shelf Kev-0.8B (r16)", {"kind": "shipped"}, het_bar)
    del shipped_model, shipped_snapshot
    free_gpu()

    # 2. Fresh LoRA rank-128 training model + step-0 validation + auto-tune
    torch.manual_seed(exp.seed)
    kev_model = build_kev_model(
        KEV_BASE_CHECKPOINT,
        data.base_train_config,
        device="cuda",
        weights_dtype=WEIGHTS_DTYPE,
        head_temperature=HEAD_TEMPERATURE,
    )
    init_trainable_state = snapshot_trainable(kev_model)
    step0_validation, _ = validate_all_cached(
        kev_model,
        data.validators,
        init_trainable_state,
        model_key=data.model_key,
        cache_dir=data.paths["cache_dir"],
    )
    eval_and_cache_het(kev_model, exp, data, "step0_fresh", "Step 0 (fresh r128)", {"kind": "step0"}, het_bar)
    het_bar.close()

    baseline_rows = []
    for b_label, val_out in (("off_the_shelf", shipped_validation), ("step0_fresh", step0_validation)):
        row: dict[str, object] = {"model": b_label}
        for vname in LIVE_VALIDATORS:
            m = val_out[vname][0]
            row[f"{vname}/dist_kl"] = float(m["dist_kl"])
            row[f"{vname}/R2_het_avg"] = float(m["R2_het_avg"])
            row[f"{vname}/slope_s_avg"] = float(m["slope_s_avg"])
            row[f"{vname}/disp_ratio_avg"] = float(m["disp_ratio_avg"])
        baseline_rows.append(row)
    display(pd.DataFrame(baseline_rows).set_index("model").round(4))

    tuned_config = data.base_train_config
    if exp.auto_tune_memory:
        memory_tune = auto_tune_memory_config(
            model=kev_model,
            init_snapshot=init_trainable_state,
            items_by_dataset=data.train_items_by_dataset,
            config=data.base_train_config,
            run_dir=data.paths["memory_tune_dir"],
            from_scratch=exp.from_scratch,
            max_vram_fraction=exp.auto_tune_max_vram_fraction,
        )
        tuned_config = memory_tune.config
        if not memory_tune.summary_df.empty:
            display(memory_tune.summary_df)

    print(
        f"Active memory settings: micro_chunk={tuned_config.micro_chunk_for(TRAIN_DATASET)}, "
        f"gradient_checkpointing={tuned_config.gradient_checkpointing}"
    )
    return ModelContext(
        kev_model=kev_model,
        init_trainable_state=init_trainable_state,
        shipped_validation=shipped_validation,
        step0_validation=step0_validation,
        tuned_config=tuned_config,
    )


# ---------------------------------------------------------------- 3. training loop


def run_diag_regimes(exp: DiagExperiment, data: DiagData, ctx: ModelContext) -> dict[str, object]:
    """Train every `RegimeSpec` in `exp.regimes` from the identical step-0 initialization."""
    rolling_steps = max(1, data.epoch_steps // 20)
    results_by_regime: dict[str, object] = {}

    for regime in exp.regimes:
        regime_dir = data.paths["run_root"] / regime.name
        regime_config = dataclasses.replace(
            ctx.tuned_config,
            regime_name=f"{exp.notebook_name}_{exp.run_tag}_{regime.name}",
        )
        if isinstance(regime.loss_config, ContrastLossConfig):
            step_fn = make_contrast_step_fn(regime.loss_config)
            loss_meta = regime.loss_config.as_dict()
        elif isinstance(regime.loss_config, HetR2LossConfig):
            if data.het_r2_table is None:
                raise RuntimeError("HetR2Table was not built for het_r2 regime")
            step_fn = make_het_r2_step_fn(
                regime.loss_config,
                data.het_r2_table,
                q_batches_by_qid=data.train_q_batches,
            )
            loss_meta = {
                "kind": "het_r2",
                **regime.loss_config.as_dict(),
                "min_level_n": exp.het_r2_min_level_n,
                "q_batch_weighted": True,
            }
        else:
            raise TypeError(f"Unsupported loss_config type: {type(regime.loss_config).__name__}")

        regime_metadata = {
            **data.base_run_metadata,
            "training_regime": regime_config.regime_name,
            "split_sha256": data.split_sha256,
            "batching": "question_grouped",
            "loss": loss_meta,
        }
        display(Markdown(f"### Regime `{regime.name}`: {regime.label} (`k_schedule={exp.k_schedule}`)"))
        run_result = run_marginal_training(
            model=ctx.kev_model,
            init_snapshot=ctx.init_trainable_state,
            items_by_dataset=data.train_items_by_dataset,
            lookups_by_dataset=data.marginal_lookups_by_dataset,
            validators=data.validators,
            step0_validation=ctx.step0_validation,
            config=regime_config,
            marginal_config=data.marginal_config,
            run_dir=regime_dir,
            run_metadata=regime_metadata,
            from_scratch=exp.from_scratch,
            live_display=True,
            rolling_steps=rolling_steps,
            step_fn=step_fn,
            batch_builder=build_question_grouped_epoch_samples,
            steps_per_epoch_fn=question_grouped_steps_per_epoch,
        )
        results_by_regime[regime.name] = run_result
        best_step = int(run_result.best["step"])
        best_row = run_result.val_history_df.loc[run_result.val_history_df["step"] == best_step].iloc[0]
        print(
            f"[{regime.name}] Done -> {run_result.run_dir} | "
            f"best {BEST_METRIC}={run_result.best['value']:.5f} @step {best_step} | "
            f"hints7_val20 R2_het={best_row[f'{VAL_IN_SURVEY}/R2_het_avg']:+.4f} "
            f"(s={best_row[f'{VAL_IN_SURVEY}/slope_s_avg']:.4f}) | "
            f"shed2025 KL={best_row[f'{VAL_CROSS_SURVEY}/dist_kl']:.5f}, "
            f"R2_het={best_row[f'{VAL_CROSS_SURVEY}/R2_het_avg']:+.4f} "
            f"(s={best_row[f'{VAL_CROSS_SURVEY}/slope_s_avg']:.4f})"
        )
        free_gpu()

    return results_by_regime


# ---------------------------------------------------------------- 4. evaluation tables & plots


def evaluate_diag_results(
    exp: DiagExperiment,
    data: DiagData,
    ctx: ModelContext,
    results_by_regime: dict[str, object],
) -> EvalOutput:
    """Evaluate `best.pt` and `last.pt` on all 3 benchmarks, render tables, and write `diag_summary.json`."""
    het_bar = HtmlProgress(total=0, initial=0, description="het_eval trained", unit="batch")
    trained_specs: list[dict[str, object]] = [
        {"key": "shipped_kev", "label": "Off-the-shelf Kev-0.8B (r16)", "short": "Off-the-shelf", "color": "#666666", "source": "hints_run"},
        {"key": "step0_fresh", "label": "Step 0 (fresh r128)", "short": "Step 0", "color": "#999999", "source": "hints_run"},
    ]

    for regime in exp.regimes:
        res = results_by_regime[regime.name]
        best_payload = runs.load_best(res.run_dir)
        last_payload = runs.load_last(res.run_dir)
        for milestone, payload in (("best", best_payload), ("last", last_payload)):
            ckpt_step = int(payload["best"]["step"]) if milestone == "best" else int(payload["step"])
            mkey = f"{regime.name}_{milestone}"
            mlabel = f"{regime.label} ({milestone} @{ckpt_step})"
            mshort = f"{regime.short} ({milestone})"
            if not _het_model_cached(exp, data, mkey):
                reset_trainable(ctx.kev_model, payload["trainable"])
            eval_and_cache_het(
                ctx.kev_model,
                exp,
                data,
                mkey,
                mlabel,
                {"regime": regime.name, "milestone": milestone, "step": ckpt_step},
                het_bar,
            )
            trained_specs.append(
                {
                    "key": mkey,
                    "label": mlabel,
                    "short": mshort,
                    "color": regime.color,
                    "source": "hints_run",
                }
            )
    het_bar.close()

    compare_specs: list[dict[str, object]] = list(trained_specs)
    issp_eval_dir = data.paths["issp_eval_dir"]
    for issp_spec in ISSP_REFERENCE_SPECS:
        ref_dir = issp_eval_dir / issp_spec["key"]
        needed = [ref_dir / f"{('hints7' if b == VAL_IN_SURVEY else b)}_preds.parquet" for b in HET_EVAL_BENCHMARKS]
        if all(p.is_file() for p in needed):
            compare_specs.append({**issp_spec, "source": "issp_ref"})

    def _load_pred_df(spec: dict[str, object], bench_name: str) -> pd.DataFrame:
        key = str(spec["key"])
        if spec["source"] == "issp_ref":
            src_bench = "hints7" if bench_name == VAL_IN_SURVEY else bench_name
            df = pd.read_parquet(issp_eval_dir / key / f"{src_bench}_preds.parquet")
            if bench_name == VAL_IN_SURVEY:
                df = df[df["v"].astype(str).isin(data.val_vs)].copy().reset_index(drop=True)
                if int(df["v"].nunique()) != len(data.val_vs):
                    raise AssertionError(
                        f"ISSP ref {key} matched {int(df['v'].nunique())} HINTS val Qs, expected {len(data.val_vs)}"
                    )
            return df
        return pd.read_parquet(_het_pred_path(data, key, bench_name))

    het_results: dict[str, dict[str, dict[str, object]]] = {}
    for spec in compare_specs:
        key = str(spec["key"])
        het_results[key] = {}
        for b in HET_EVAL_BENCHMARKS:
            pred_df = _load_pred_df(spec, b)
            sum_all, attr_all = compute_het_metrics(pred_df, attributes=data.eval_attrs_by_bench[b])
            sum_core, _ = compute_het_metrics(pred_df, attributes=data.eval_core_attrs_by_bench[b])
            bin_df = pred_df[pred_df["num_options"] == 2]
            ord_df = pred_df[pred_df["num_options"] > 2]
            bin_r2 = (
                compute_het_metrics(bin_df, attributes=data.eval_attrs_by_bench[b])[0]["R2_het_avg"]
                if len(bin_df) > 0
                else float("nan")
            )
            ord_r2 = (
                compute_het_metrics(ord_df, attributes=data.eval_attrs_by_bench[b])[0]["R2_het_avg"]
                if len(ord_df) > 0
                else float("nan")
            )
            het_results[key][b] = {
                "summary": sum_all,
                "core_summary": sum_core,
                "by_attr": attr_all,
                "R2_het_binary": float(bin_r2),
                "R2_het_ordinal": float(ord_r2),
            }

    # Headline cross-benchmark table
    headline_rows = [
        {
            "model": "Human split-half (20 splits)",
            **{f"{EVAL_DISPLAY_NAMES[b]} (all)": data.human_split_half[b]["R2_het_split_half_avg"] for b in HET_EVAL_BENCHMARKS},
            **{f"{EVAL_DISPLAY_NAMES[b]} (core)": data.human_split_half[b]["R2_het_split_half_core_avg"] for b in HET_EVAL_BENCHMARKS},
        }
    ]
    for spec in compare_specs:
        key = str(spec["key"])
        headline_rows.append(
            {
                "model": spec["label"],
                **{f"{EVAL_DISPLAY_NAMES[b]} (all)": het_results[key][b]["summary"]["R2_het_avg"] for b in HET_EVAL_BENCHMARKS},
                **{f"{EVAL_DISPLAY_NAMES[b]} (core)": het_results[key][b]["core_summary"]["R2_het_avg"] for b in HET_EVAL_BENCHMARKS},
            }
        )
    display(Markdown(f"### Headline comparison (`k_schedule={exp.k_schedule}`): $R^2_{{\\text{{het, avg}}}}$"))
    display(pd.DataFrame(headline_rows).set_index("model").round(3))

    # Detailed leaderboards + per-attribute breakdown for hints7_val20 and shed2025
    for b in (VAL_IN_SURVEY, VAL_CROSS_SURVEY):
        sh = data.human_split_half[b]
        board_rows = [
            {
                "model": "Human split-half (20 splits)",
                "R2_het_avg": sh["R2_het_split_half_avg"],
                "R2_het_core": sh["R2_het_split_half_core_avg"],
                "R2_binary": float("nan"),
                "R2_ordinal": float("nan"),
                "slope_s_avg": float("nan"),
                "corr_rho_avg": float("nan"),
                "disp_ratio_avg": 1.0,
            }
        ]
        model_rows = []
        for spec in compare_specs:
            key = str(spec["key"])
            entry = het_results[key][b]
            s = entry["summary"]
            model_rows.append(
                {
                    "model": spec["label"],
                    "R2_het_avg": s["R2_het_avg"],
                    "R2_het_core": entry["core_summary"]["R2_het_avg"],
                    "R2_binary": entry["R2_het_binary"],
                    "R2_ordinal": entry["R2_het_ordinal"],
                    "slope_s_avg": s["slope_s_avg"],
                    "corr_rho_avg": s["corr_rho_avg"],
                    "disp_ratio_avg": s["disp_ratio_avg"],
                }
            )
        model_rows.sort(key=lambda r: float(r["R2_het_avg"]), reverse=True)
        display(Markdown(f"### {EVAL_DISPLAY_NAMES[b]}: leaderboard + Binary vs. Ordinal"))
        display(pd.DataFrame([*board_rows, *model_rows]).set_index("model").round(3))

        attrs = data.eval_attrs_by_bench[b]
        attr_rows = [
            {
                "model": "Human split-half (20 splits)",
                **{a: sh["by_attr"][a]["R2_het_split_half"] for a in attrs},
                "attr_avg": sh["R2_het_split_half_avg"],
            }
        ]
        for spec in compare_specs:
            key = str(spec["key"])
            by_attr = het_results[key][b]["by_attr"]
            attr_rows.append(
                {
                    "model": spec["label"],
                    **{a: float(by_attr.loc[a, "R2_het"]) for a in attrs},
                    "attr_avg": float(het_results[key][b]["summary"]["R2_het_avg"]),
                }
            )
        display(Markdown(f"#### {EVAL_DISPLAY_NAMES[b]}: per-attribute $R^2_{{\\text{{het}}}}(d)$"))
        display(pd.DataFrame(attr_rows).set_index("model").round(3))

    summary_path = data.paths["het_eval_dir"] / "diag_summary.json"
    diag_summary = {
        "notebook": exp.notebook_name,
        "run_tag": exp.run_tag,
        "k_schedule": list(exp.k_schedule),
        "split": data.split_info,
        "manifest_sha256": data.eval_manifest_sha256,
        "human_split_half": data.human_split_half,
        "models": {
            str(spec["key"]): {
                "label": str(spec["label"]),
                "benchmarks": {
                    b: {
                        "summary": het_results[str(spec["key"])][b]["summary"],
                        "core_summary": het_results[str(spec["key"])][b]["core_summary"],
                        "R2_het_binary": het_results[str(spec["key"])][b]["R2_het_binary"],
                        "R2_het_ordinal": het_results[str(spec["key"])][b]["R2_het_ordinal"],
                        "by_attr": het_results[str(spec["key"])][b]["by_attr"].to_dict(orient="index"),
                    }
                    for b in HET_EVAL_BENCHMARKS
                },
            }
            for spec in compare_specs
        },
    }
    runs.write_text_atomic(summary_path, json.dumps(diag_summary, indent=2) + "\n")
    print(f"Saved summary JSON -> {summary_path}")
    return EvalOutput(compare_specs=compare_specs, het_results=het_results, summary_path=summary_path)


def plot_diag_results(
    exp: DiagExperiment,
    data: DiagData,
    ctx: ModelContext,
    results_by_regime: dict[str, object],
    eval_out: EvalOutput,
) -> None:
    """Plot live validation trajectories (Figure 1) and per-attribute R2_het heatmaps (Figure 2)."""
    rolling_steps = max(1, data.epoch_steps // 20)
    fig, axes = plt.subplots(2, 3, figsize=(18.5, 9.2))

    for regime in exp.regimes:
        res = results_by_regime[regime.name]
        val_df = res.val_history_df
        step_df = res.step_df
        post0 = val_df.loc[val_df["step"] > 0]
        best_step = int(res.best["step"])
        best_row = val_df.loc[val_df["step"] == best_step].iloc[0]

        axes[0, 0].plot(post0["step"], post0[f"{VAL_IN_SURVEY}/dist_kl"], marker="o", markersize=4, linewidth=2.1, color=regime.color, label=regime.short)
        axes[0, 0].scatter([best_step], [float(best_row[f"{VAL_IN_SURVEY}/dist_kl"])], s=80, color=regime.color, edgecolors="black", zorder=5)

        axes[0, 1].plot(post0["step"], post0[f"{VAL_IN_SURVEY}/R2_het_avg"], marker="o", markersize=4, linewidth=2.1, color=regime.color)
        axes[0, 1].scatter([best_step], [float(best_row[f"{VAL_IN_SURVEY}/R2_het_avg"])], s=80, color=regime.color, edgecolors="black", zorder=5)

        axes[0, 2].plot(post0["step"], post0[f"{VAL_IN_SURVEY}/slope_s_avg"], marker="o", markersize=4, linewidth=2.1, color=regime.color)

        axes[1, 0].plot(post0["step"], post0[f"{VAL_CROSS_SURVEY}/dist_kl"], marker="o", markersize=4, linewidth=2.1, color=regime.color)
        axes[1, 1].plot(post0["step"], post0[f"{VAL_CROSS_SURVEY}/R2_het_avg"], marker="o", markersize=4, linewidth=2.1, color=regime.color)
        axes[1, 2].plot(
            step_df["step"],
            step_df["train_kl"].rolling(rolling_steps, min_periods=1).mean(),
            linewidth=2.0,
            color=regime.color,
        )

    axes[0, 0].axhline(float(ctx.step0_validation[VAL_IN_SURVEY][0]["dist_kl"]), color="dimgray", linestyle=":", linewidth=1.2)
    axes[0, 0].set_title("hints7_val20 dist_kl (bits, black ring = best.pt)")
    axes[0, 0].set_ylabel("Mean KL (bits)")

    axes[0, 1].axhline(0.0, color="#666666", linestyle="--", linewidth=1.0, alpha=0.6)
    axes[0, 1].axhline(float(ctx.step0_validation[VAL_IN_SURVEY][0]["R2_het_avg"]), color="dimgray", linestyle=":", linewidth=1.2)
    axes[0, 1].set_title(r"hints7_val20 $R^2_{\mathrm{het}}$ (in-survey, higher = better)")
    axes[0, 1].set_ylabel(r"$R^2_{\mathrm{het}}$")

    axes[0, 2].axhline(1.0, color="black", linestyle="--", linewidth=1.0, alpha=0.5)
    axes[0, 2].set_title("hints7_val20 slope s (1.0 = calibrated)")
    axes[0, 2].set_ylabel("Slope s")

    axes[1, 0].axhline(float(ctx.step0_validation[VAL_CROSS_SURVEY][0]["dist_kl"]), color="dimgray", linestyle=":", linewidth=1.2)
    axes[1, 0].set_title("shed2025 dist_kl (bits, zero-shot cross-survey)")
    axes[1, 0].set_ylabel("Mean KL (bits)")

    axes[1, 1].axhline(0.0, color="#666666", linestyle="--", linewidth=1.0, alpha=0.6)
    axes[1, 1].axhline(float(ctx.step0_validation[VAL_CROSS_SURVEY][0]["R2_het_avg"]), color="dimgray", linestyle=":", linewidth=1.2)
    axes[1, 1].set_title(r"shed2025 $R^2_{\mathrm{het}}$ (zero-shot, higher = better)")
    axes[1, 1].set_ylabel(r"$R^2_{\mathrm{het}}$")

    axes[1, 2].set_title(f"Rolling training KL ({rolling_steps}-step window)")
    axes[1, 2].set_ylabel("Train KL (bits)")
    axes[1, 2].set_ylim(bottom=0.0)

    for ax in axes.flat:
        for ep in range(1, exp.epochs):
            ax.axvline(ep * data.epoch_steps, color="#aaaaaa", linestyle=":", linewidth=1.0)
        ax.set_xlabel("Training step")
        ax.grid(alpha=0.25)
        ax.spines[["top", "right"]].set_visible(False)

    handles = [
        Line2D([0], [0], color=r.color, marker="o", markersize=5, linewidth=2.2, label=r.label)
        for r in exp.regimes
    ] + [Line2D([0], [0], color="dimgray", linestyle=":", linewidth=1.4, label="Step-0 init")]
    fig.suptitle(f"{exp.notebook_name}: live trajectories (k_schedule={exp.k_schedule})", fontsize=13, y=0.995)
    fig.legend(handles=handles, loc="upper center", ncol=len(handles), frameon=False, fontsize=9.8, bbox_to_anchor=(0.5, 0.958))
    fig.tight_layout(rect=(0.0, 0.0, 1.0, 0.925))
    plt.show()

    # Figure 2: per-attribute R2_het(d) heatmaps
    fig2, axes2 = plt.subplots(1, 2, figsize=(15.5, 5.8), constrained_layout=True)
    for ax, b in zip(axes2, (VAL_IN_SURVEY, VAL_CROSS_SURVEY), strict=True):
        attrs = list(data.eval_attrs_by_bench[b])
        row_labels = ["Human split-half", *[str(s["short"]) for s in eval_out.compare_specs]]
        mat = np.zeros((len(row_labels), len(attrs)), dtype=np.float64)
        for j, a in enumerate(attrs):
            mat[0, j] = float(data.human_split_half[b]["by_attr"][a]["R2_het_split_half"])
        for i, spec in enumerate(eval_out.compare_specs, start=1):
            by_attr = eval_out.het_results[str(spec["key"])][b]["by_attr"]
            for j, a in enumerate(attrs):
                mat[i, j] = float(by_attr.loc[a, "R2_het"])
        im = ax.imshow(mat, cmap="RdYlGn", vmin=-0.5, vmax=1.0, aspect="auto")
        ax.set_xticks(np.arange(len(attrs)))
        ax.set_xticklabels([a.replace("_", "\n") for a in attrs], fontsize=9.0)
        ax.set_yticks(np.arange(len(row_labels)))
        ax.set_yticklabels(row_labels, fontsize=8.8)
        ax.set_title(f"{EVAL_DISPLAY_NAMES[b]}: per-attribute $R^2_{{\\text{{het}}}}(d)$", fontsize=11, fontweight="bold")
        for i in range(mat.shape[0]):
            for j in range(mat.shape[1]):
                val = mat[i, j]
                txt_color = "white" if (val < -0.25 or val > 0.78) else "#111111"
                ax.text(j, i, f"{val:+.2f}", ha="center", va="center", fontsize=8.2, color=txt_color)
        ax.axhline(0.5, color="#111111", linewidth=1.2)

    fig2.colorbar(im, ax=axes2.ravel().tolist(), shrink=0.84, label=r"$R^2_{\mathrm{het}}(d)$")
    fig2.suptitle(f"{exp.notebook_name}: within-survey vs. zero-shot consumer transfer", fontsize=12.5)
    plt.show()


# ---------------------------------------------------------------- 5. checkpoint verification


def verify_diag_checkpoints(
    exp: DiagExperiment,
    data: DiagData,
    ctx: ModelContext,
    results_by_regime: dict[str, object],
) -> None:
    """Reload each regime's `best.pt` and assert metric parity on `hints7_val20`."""
    for regime in exp.regimes:
        res = results_by_regime[regime.name]
        reloaded = load_run(res.run_dir)
        assert reloaded.best["metric"] == res.best["metric"]
        assert reloaded.best["mode"] == res.best["mode"]
        assert int(reloaded.best["step"]) == int(res.best["step"])
        assert np.isclose(float(reloaded.best["value"]), float(res.best["value"]), rtol=0.0, atol=1e-12)
        assert len(reloaded.step_df) == len(res.step_df) == data.total_steps
        assert len(reloaded.val_history_df) == len(res.val_history_df)

        best_payload = runs.load_best(res.run_dir)
        stored_step = int(best_payload["best"]["step"])
        assert stored_step == int(res.best["step"])
        reset_trainable(ctx.kev_model, best_payload["trainable"])
        reverified = validate_all(ctx.kev_model, {VAL_IN_SURVEY: data.validators[VAL_IN_SURVEY]})[VAL_IN_SURVEY][0]
        for metric_name in (*METRIC_NAMES, "R2_het_avg", "slope_s_avg"):
            logged = float(res.best_row[f"{VAL_IN_SURVEY}/{metric_name}"])
            reloaded_val = float(reverified[metric_name])
            rel_diff = abs(reloaded_val - logged) / max(abs(logged), 1e-8)
            assert rel_diff < BEST_RELOAD_REL_TOL, (
                f"[{regime.name}] best.pt mismatch on {VAL_IN_SURVEY}/{metric_name}: "
                f"reloaded={reloaded_val:.6f} vs logged={logged:.6f} (rel_diff={rel_diff:.2e})"
            )
        print(
            f"[{regime.name}] load_run + best.pt verified @step {stored_step}: "
            f"hints7_val20 dist_kl={reverified['dist_kl']:.5f}, "
            f"R2_het={reverified['R2_het_avg']:+.4f}, slope_s={reverified['slope_s_avg']:.4f}"
        )
