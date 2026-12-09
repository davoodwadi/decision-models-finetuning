"""Locked constants, path resolution, and dataclasses for the HINTS 7 (+ ISSP) -> SHED 2025 diagnostic pipeline."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
import sys

import pandas as pd
import torch

from data.issp import ISSP_YEARS
from src.core.config import FIXED_LORA_ALPHA, TrainConfig
from src.datasets.batching import validate_rows_per_question
from src.evaluation.validation import PopulationValidator
from src.losses.contrast import ContrastLossConfig
from src.losses.het_r2 import HetR2LossConfig, HetR2Table
from src.training.marginal_trainer import MarginalConfig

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
ISSP_TRAIN_DATASETS: tuple[str, ...] = tuple(f"issp{year}" for year in ISSP_YEARS)
SUPPORTED_TRAIN_DATASETS: tuple[str, ...] = (TRAIN_DATASET, *ISSP_TRAIN_DATASETS)
VAL_IN_SURVEY = "hints7_val20"
VAL_CROSS_SURVEY = "shed2025"
EVAL_CROSS_DOMAIN = "wvs7_val50"
LIVE_VALIDATORS: tuple[str, ...] = (VAL_IN_SURVEY, VAL_CROSS_SURVEY)
HET_EVAL_BENCHMARKS: tuple[str, ...] = (VAL_IN_SURVEY, VAL_CROSS_SURVEY, EVAL_CROSS_DOMAIN)
BEST_METRIC = f"{VAL_IN_SURVEY}/R2_het_avg"
BEST_MODE = "max"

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

# ISSP respondent attributes used for training; every wave uses the subset it carries (2022 lacks `union_member`),
# plus `political_ideology` on the waves that have it (2023, 2024). Excluded: `ancestry`, `occupation`,
# `personal_income`, `spouse_employment` (and `spouse_education`).
ISSP_TRAIN_PERSONAS: tuple[str, ...] = (
    "gender",
    "age",
    "region",
    "education",
    "family_income",
    "religion",
    "religious_attendance",
    "political_party",
    "marital_status",
    "employment_status",
    "household_size",
    "urban_rural",
    "voted_last_election",
    "union_member",
    "employer_sector",
)
ISSP_OPTIONAL_TRAIN_PERSONAS: tuple[str, ...] = ("political_ideology",)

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
    origin = (Path.cwd() if start is None else Path(start)).resolve()
    paper_dir = origin
    while not ((paper_dir / "src" / "__init__.py").is_file() and (paper_dir / "data" / "persona_spec.yaml").is_file()):
        if paper_dir.parent == paper_dir:
            raise RuntimeError(
                f"Could not find paper folder (with src/__init__.py and data/persona_spec.yaml) above {origin}"
            )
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
    """Validated specification for a HINTS 7 (80% Q, full N) [+ ISSP waves] -> SHED 2025 ablation notebook."""

    notebook_name: str
    k_schedule: tuple[int | str, ...]
    regimes: tuple[RegimeSpec, ...]
    # Training surveys, each kept as its own dataset (own B_q, R2_het table, and rms_human_shift)
    train_datasets: tuple[str, ...] = (TRAIN_DATASET,)
    run_group: str = "k-ablation"
    regime_group_tag: str | None = None
    epochs: int = 1
    sample_size: int = 128
    lr: float = 1e-5
    lr_schedule: str = "onecycle"
    weight_decay: float = 0.01
    grad_clip: float = 2.0
    best_metric: str = BEST_METRIC
    best_mode: str = BEST_MODE
    seed: int = 0
    split_seed: int = 42
    split_half_n: int = 20
    split_half_seed: int = 42
    eval_every_steps: int = 200
    # ASSUMPTION: training 1-trait blocks require min_level_n=20 to filter tiny multi-select race cells while eval keeps n>=1
    het_r2_min_level_n: int = 20
    auto_tune_memory: bool = True
    auto_tune_max_vram_fraction: float = 0.82
    micro_chunk: int = 16
    gradient_checkpointing: bool = False
    validation_max_questions: int = 512
    validation_max_chars: int = 500_000
    from_scratch: bool = False
    # None = full pass over every (question, respondent) row in same-question batches (run_tag `_full_`);
    # an int n = mixed-question balanced epochs: exactly n rows per question, pooled and shuffled across questions
    # within each dataset, then cut into ~sample_size batches that mix questions (run_tag `_rq{n}_`)
    rows_per_question: int | None = None

    def __post_init__(self) -> None:
        if not self.regimes:
            raise ValueError("DiagExperiment.regimes must be non-empty")
        if not isinstance(self.train_datasets, tuple) or not self.train_datasets:
            raise ValueError(f"DiagExperiment.train_datasets must be a non-empty tuple, got {self.train_datasets!r}")
        if len(set(self.train_datasets)) != len(self.train_datasets):
            raise ValueError(f"Duplicate entries in DiagExperiment.train_datasets: {self.train_datasets}")
        unsupported = [ds for ds in self.train_datasets if ds not in SUPPORTED_TRAIN_DATASETS]
        if unsupported:
            raise ValueError(
                f"Unsupported train_datasets {unsupported}; expected entries of {list(SUPPORTED_TRAIN_DATASETS)}"
            )
        names = [r.name for r in self.regimes]
        if len(set(names)) != len(names):
            raise ValueError(f"Duplicate regime names in DiagExperiment: {names}")
        if self.regime_group_tag is not None:
            if (
                not isinstance(self.regime_group_tag, str)
                or not self.regime_group_tag
                or any(ch.isspace() or ch in "/\\" for ch in self.regime_group_tag)
            ):
                raise ValueError(
                    f"DiagExperiment.regime_group_tag must be a non-empty path-safe string, got {self.regime_group_tag!r}"
                )
        if self.rows_per_question is not None:
            validate_rows_per_question(self.rows_per_question)
            # The contrast loss needs same-question batches; mixed-question batches only suit het_r2 regimes
            contrast_regimes = [r.name for r in self.regimes if isinstance(r.loss_config, ContrastLossConfig)]
            if contrast_regimes:
                raise ValueError(
                    f"rows_per_question={self.rows_per_question} builds mixed-question batches, which the contrast "
                    f"loss does not support; contrast regimes: {contrast_regimes}"
                )
        # Validate k_schedule immediately via MarginalConfig
        MarginalConfig(k_schedule=self.k_schedule)

    @property
    def k_tag(self) -> str:
        return "-".join(str(k) for k in self.k_schedule)

    @property
    def run_tag(self) -> str:
        regime_tag = self.regime_group_tag if self.regime_group_tag is not None else "-".join(r.name for r in self.regimes)
        return f"lr{self.lr:g}_ep{self.epochs}_{self.sampling_tag}_k{self.k_tag}_{regime_tag}"

    @property
    def sampling_tag(self) -> str:
        """`full` for full-pass question-grouped epochs, `rq{n}` for mixed-question balanced epochs."""
        return "full" if self.rows_per_question is None else f"rq{self.rows_per_question}"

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
    """Prepared split, per-dataset lookups / R2_het tables, training items, validators, and split-half ceilings."""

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
    # Keyed by `exp.train_datasets`; `het_r2_tables` is empty when no regime uses the `het_r2` loss
    het_r2_tables: dict[str, HetR2Table]
    train_items_by_dataset: dict[str, list[dict]]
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
