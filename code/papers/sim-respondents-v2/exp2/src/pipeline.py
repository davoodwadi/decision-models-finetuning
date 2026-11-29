"""Reusable 4-block single-n Experiment 2 pipeline for notebooks and scripts.

Blocks:
  1. `prepare_single_n_data(cfg)` — loads Vaccines 2021, builds OLS design + respondent split +
     K-fold budget, resolves `run_config` / `run_dir`, and prints concise split & stratification diagnostics.
  2. `load_single_n_model(data)` — builds `KevPointerModel` (with optional warm-start `.pt` weights),
     computes/loads cached step-0 predictions, and tokenizes $S_n$ tasks on CPU (or loads cached
     step-0 predictions directly without GPU when reusing a finished run).
  3. `train_single_n_cv(data, model_bundle)` — runs step-based respondent K-fold CV with the live
     per-step statistics table, selects $s^*$, and optionally plots the CV curves.
  4. `score_and_plot_single_n(data, model_bundle, cv_outcome)` — scores each fold at $s^*$, pools
     the K-fold ensemble, retrains on 100% of $S_n$, saves run artifacts atomically, displays the
     paired error table, and plots full-sample and hybrid MSE.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
import gc
from pathlib import Path
import sys
from typing import Any, Literal

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
from IPython.display import display
from tqdm.auto import tqdm

from data.base import (
    CODE_DIR,
    build_long_records,
    group_records_by_state,
    predict_probs_grouped,
    release_cuda_graphs,
)
from data.kreps2021 import KREPS2021_PARQUET_PATH, load_kreps2021_df
from data.persona_spec import DEFAULT_SPEC_PATH, load_persona_spec
from data.vaccines2020 import (
    VACCINES_2020_PARQUET_PATH,
    VACCINES_2020_STRATIFY_COLS,
    VALID_PERSONA_REGIMES,
    PersonaRegime,
    load_vaccines2020_df,
    resolve_vaccines2020_persona_cols,
)

from .cache import (
    DEFAULT_EVAL_CACHE_DIR,
    DEFAULT_SINGLE_N_STORE,
    file_sha256,
    load_matching_epoch0_2021_probs,
    load_matching_epoch0_probs,
    load_or_compute_probs,
    load_saved_run,
    save_run_artifacts,
    single_n_run_dir,
)
from .diagnostics import (
    build_single_run_comparison_table,
    summarize_persona_balance,
    summarize_persona_value_distributions,
    summarize_split_stratification,
)
from .ols import (
    DesignBundle,
    RespondentSplit,
    SamplingStrategy,
    build_respondent_split,
    build_vaccines_2020_design,
    build_vaccines_2021_design,
    compute_full_sample_mse,
    fit_ols_slopes,
    mean_attribute_range,
    normalize_partworths,
    normalized_mse,
    partworth_cosine_similarity,
    task_probs_to_ols_outcomes,
)
from .training import (
    LRSchedule,
    RefitStepsMode,
    SELECTION_METRIC_LABELS,
    SelectionMetric,
    VALID_SELECTION_METRICS,
    epochs_to_steps,
    get_cv_selection_series,
    load_trainable_checkpoint,
    prepare_binary_training_items,
    resolve_refit_steps,
    restore_trainable_weights,
    run_step_kfold_cv,
    snapshot_trainable_weights,
    summarize_cv_history,
    train_full_sample_steps,
)
from .viz import (
    make_live_cv_table_callback,
    plot_cv_curves,
    plot_fold_and_ensemble_mse,
    style_cv_progress_table,
    style_single_run_comparison_table,
)

KEV_08B_CHECKPOINT = "jaredpalmer/kev-0.8b@bf75a6a8848ea6960ff2ed108d9ed44c2941174f"
KEV_4B_CHECKPOINT = "jaredpalmer/kev-4b@6cfce5c2fa4b4bd64026336ab649c5ca78857d52"
KEV_9B_CHECKPOINT = "jaredpalmer/kev-9b@db029f08b290afd9fee4aa4bbcd9ae48602d1eb0"
DEFAULT_KEV_08B_CHECKPOINT = KEV_08B_CHECKPOINT

DEFAULT_CORE_PERSONA_PREVIEW = (
    "gender",
    "age",
    "education",
    "income",
    "race",
    "political_party",
    "flu_vaccination_frequency",
    "trump_approval",
)
DEFAULT_TOP3_DIAG_PERSONAS = ("gender", "education", "political_party")


@dataclass(frozen=True)
class ModelSpec:
    """Explicit specification of a starting KEV model (off-the-shelf or Experiment 1 checkpoint)."""

    name: str
    kev_base_checkpoint: str
    lora_rank: int
    init_weights_pt: Path | None = None
    init_model_slug: str | None = None
    init_model_label: str = "Off-the-shelf (step 0)"

    def __post_init__(self) -> None:
        if not self.name or not str(self.name).strip():
            raise ValueError("ModelSpec.name must be a non-empty string")
        if not self.kev_base_checkpoint or not str(self.kev_base_checkpoint).strip():
            raise ValueError("ModelSpec.kev_base_checkpoint must be a non-empty string")
        if self.lora_rank < 1:
            raise ValueError(f"ModelSpec.lora_rank must be >= 1, got {self.lora_rank}")
        if self.init_weights_pt is not None:
            object.__setattr__(self, "init_weights_pt", Path(self.init_weights_pt))
            if not self.init_model_slug or not str(self.init_model_slug).strip():
                raise ValueError("ModelSpec.init_model_slug must be provided when init_weights_pt is set")


_EXP1_ROOT = CODE_DIR / "papers" / "sim-respondents"


def _build_model_presets() -> dict[str, ModelSpec]:
    base_specs = (
        ("kev-0.8b", KEV_08B_CHECKPOINT, _EXP1_ROOT / "runs-rorqual" / "kev-0.8b"),
        ("kev-4b", KEV_4B_CHECKPOINT, _EXP1_ROOT / "runs-rorqual" / "kev-4b"),
        ("kev-9b", KEV_9B_CHECKPOINT, _EXP1_ROOT / "runs-nibi" / "kev-9b"),
    )
    exp1_regimes = (
        ("exp1-row5", "row5_full_berke_wu_ce_oracle", "Exp 1 choice-trained"),
        ("exp1-row3", "row3_berke_ce_only", "Exp 1 Drones choice-trained"),
        ("exp1-row2b", "row2b_wu_ce_oracle", "Exp 1 Electricity choice-trained"),
    )
    presets: dict[str, ModelSpec] = {}
    for base_name, ckpt, run_root in base_specs:
        presets[base_name] = ModelSpec(
            name=base_name,
            kev_base_checkpoint=ckpt,
            lora_rank=16,
        )
        for slug, run_folder, label in exp1_regimes:
            preset_name = f"{base_name}-{slug}"
            presets[preset_name] = ModelSpec(
                name=preset_name,
                kev_base_checkpoint=ckpt,
                lora_rank=64,
                init_weights_pt=run_root / run_folder / "checkpoints" / "best.pt",
                init_model_slug=slug,
                init_model_label=label,
            )
    return presets


MODEL_PRESETS: dict[str, ModelSpec] = _build_model_presets()


def list_model_presets() -> pd.DataFrame:
    """Return a summary table of all built-in off-the-shelf (rank 16) and Experiment 1 (rank 64) model presets."""
    rows: list[dict[str, Any]] = []
    for name, spec in MODEL_PRESETS.items():
        rows.append(
            {
                "model": name,
                "lora_rank": spec.lora_rank,
                "starting_weights": "Off-the-shelf" if spec.init_weights_pt is None else spec.init_model_label,
                "base_checkpoint": spec.kev_base_checkpoint.split("@", 1)[0],
                "init_weights_exists": True if spec.init_weights_pt is None else spec.init_weights_pt.is_file(),
            }
        )
    return pd.DataFrame(rows)


def resolve_model_spec(
    model: str | ModelSpec,
    *,
    lora_rank: int | None = None,
) -> ModelSpec:
    """Resolve a preset name or `ModelSpec` with fail-fast validation on unknown names or rank conflicts."""
    if isinstance(model, ModelSpec):
        spec = model
    elif isinstance(model, str):
        if model not in MODEL_PRESETS:
            available = ", ".join(MODEL_PRESETS.keys())
            raise KeyError(
                f"Unknown model preset {model!r}. Available presets: {available}. "
                "For a custom checkpoint, pass a ModelSpec(...) or set kev_base_checkpoint/lora_rank directly."
            )
        spec = MODEL_PRESETS[model]
    else:
        raise TypeError(f"model must be a preset name (str) or ModelSpec, got {type(model).__name__}")

    if lora_rank is not None:
        if lora_rank < 1:
            raise ValueError(f"lora_rank must be >= 1, got {lora_rank}")
        if spec.init_weights_pt is not None and int(lora_rank) != int(spec.lora_rank):
            raise ValueError(
                f"Cannot override lora_rank={lora_rank} for checkpoint preset {spec.name!r}: "
                f"saved weights require lora_rank={spec.lora_rank}"
            )
        if int(lora_rank) != int(spec.lora_rank):
            spec = ModelSpec(
                name=f"{spec.name}-r{int(lora_rank)}",
                kev_base_checkpoint=spec.kev_base_checkpoint,
                lora_rank=int(lora_rank),
                init_weights_pt=spec.init_weights_pt,
                init_model_slug=spec.init_model_slug,
                init_model_label=spec.init_model_label,
            )
    return spec


DatasetName = Literal["vaccines_2021", "vaccines_2020"]
VALID_DATASETS: tuple[DatasetName, ...] = ("vaccines_2021", "vaccines_2020")


@dataclass
class SingleNConfig:
    """Explicit experimental design for one single-n Experiment 2 run."""

    # Respondents & stratification
    n_recruited: int = 25
    seed: int = 0
    n_folds: int = 5
    sampling: SamplingStrategy = "stratified_marginal"
    stratify_cols: Sequence[str] | None = None
    stratify_top_k: int = 10

    # Dataset & persona
    dataset: DatasetName = "vaccines_2021"
    vaccines_2021_task: str = "vax_bin"
    vaccines_2020_task: str = "vax_choice"
    include_country: bool = False
    persona_regime: PersonaRegime | None = None
    persona_cols: Sequence[str] | None = None

    # Model preset (e.g. "kev-0.8b", "kev-0.8b-exp1-row5", "kev-4b", "kev-4b-exp1-row5", "kev-9b", "kev-9b-exp1-row5")
    # or explicit custom checkpoint + lora_rank + optional init_weights_pt
    model: str | ModelSpec | None = None
    kev_base_checkpoint: str | None = None
    lora_rank: int | None = None
    weights_dtype: str = "bf16"
    head_temperature: float = 1.0
    gradient_checkpointing: bool = False
    init_weights_pt: Path | str | None = None
    init_model_slug: str | None = None
    init_model_label: str = "Off-the-shelf (step 0)"

    # Step-based choice training & CV selection
    max_epochs: float = 10
    eval_every_steps: int = 1
    selection_metric: SelectionMetric = "mean_fold_heldout_cosine"
    refit_steps_mode: RefitStepsMode = "raw_steps"
    learning_rate: float = 1e-6
    lr_schedule: LRSchedule = "onecycle"
    onecycle_pct_start: float = 0.1
    onecycle_div_factor: float = 25.0
    onecycle_final_div_factor: float = 1e4
    weight_decay: float = 0.01
    batch_size: int = 32
    micro_batch_size: int = 16
    eval_batch_size: int = 64
    grad_clip_norm: float = 1.0
    train_shuffle_seed: int = 0
    group_tasks_per_respondent: int = 1

    # Display & diagnostic toggles
    include_fold_heldout_ce: bool = False
    include_fold_heldout_mse: bool = False
    include_fold_heldout_cosine: bool = False
    track_full_sample_mse_every_eval: bool = False

    # Storage & cache control
    runs_dir: Path | str = DEFAULT_SINGLE_N_STORE
    eval_cache_dir: Path | str = DEFAULT_EVAL_CACHE_DIR
    retrain: bool = True

    def __post_init__(self) -> None:
        if self.model is not None:
            spec = resolve_model_spec(self.model, lora_rank=self.lora_rank)
            conflicting = [
                field_name
                for field_name, val, expected in (
                    ("kev_base_checkpoint", self.kev_base_checkpoint, spec.kev_base_checkpoint),
                    (
                        "init_weights_pt",
                        None if self.init_weights_pt is None else Path(self.init_weights_pt),
                        spec.init_weights_pt,
                    ),
                    ("init_model_slug", self.init_model_slug, spec.init_model_slug),
                )
                if val is not None and val != expected
            ]
            if conflicting:
                raise ValueError(
                    f"Cannot combine model={self.model!r} with explicit {conflicting}; "
                    "specify either a model preset/ModelSpec or manual checkpoint fields"
                )
            self.kev_base_checkpoint = spec.kev_base_checkpoint
            self.lora_rank = spec.lora_rank
            self.init_weights_pt = spec.init_weights_pt
            self.init_model_slug = spec.init_model_slug
            if self.init_model_label == "Off-the-shelf (step 0)":
                self.init_model_label = spec.init_model_label
        else:
            if self.kev_base_checkpoint is None:
                self.kev_base_checkpoint = DEFAULT_KEV_08B_CHECKPOINT
            if self.lora_rank is None:
                if self.init_weights_pt is not None:
                    raise ValueError(
                        "lora_rank must be set explicitly when init_weights_pt is provided without a model preset "
                        "(e.g. lora_rank=64 for Experiment 1 checkpoints)"
                    )
                self.lora_rank = 16

        if self.dataset not in VALID_DATASETS:
            raise ValueError(f"Unsupported dataset: {self.dataset!r}; expected one of {VALID_DATASETS}")
        if self.persona_regime is not None and self.persona_cols is not None:
            raise ValueError("Cannot specify both persona_regime and explicit persona_cols")
        if self.persona_regime is not None:
            if self.dataset != "vaccines_2020":
                raise ValueError("persona_regime is only supported for dataset='vaccines_2020'")
            if self.persona_regime not in VALID_PERSONA_REGIMES:
                raise ValueError(
                    f"Unsupported persona_regime={self.persona_regime!r}; expected one of {VALID_PERSONA_REGIMES}"
                )
        if self.persona_cols is not None:
            self.persona_cols = tuple(str(c) for c in self.persona_cols)
        if self.n_recruited < 1:
            raise ValueError(f"n_recruited must be >= 1, got {self.n_recruited}")
        if self.n_folds < 2:
            raise ValueError(f"n_folds must be >= 2, got {self.n_folds}")
        if self.n_recruited < self.n_folds:
            raise ValueError(
                f"n_recruited ({self.n_recruited}) must be >= n_folds ({self.n_folds})"
            )
        if self.sampling not in ("random", "stratified_marginal", "stratified_joint"):
            raise ValueError(f"Unsupported sampling strategy: {self.sampling!r}")
        if self.stratify_cols is not None:
            cols = tuple(str(c) for c in self.stratify_cols)
            if not cols:
                raise ValueError("stratify_cols must be None or a non-empty sequence of column names")
            self.stratify_cols = cols
        if self.stratify_top_k < 1:
            raise ValueError(f"stratify_top_k must be >= 1, got {self.stratify_top_k}")
        if self.lora_rank < 1:
            raise ValueError(f"lora_rank must be >= 1, got {self.lora_rank}")
        if self.head_temperature <= 0:
            raise ValueError(f"head_temperature must be > 0, got {self.head_temperature}")
        if self.max_epochs <= 0:
            raise ValueError(f"max_epochs must be > 0, got {self.max_epochs}")
        if self.eval_every_steps < 1:
            raise ValueError(f"eval_every_steps must be >= 1, got {self.eval_every_steps}")
        if self.selection_metric not in VALID_SELECTION_METRICS:
            raise ValueError(
                f"selection_metric must be one of {VALID_SELECTION_METRICS}, got {self.selection_metric!r}"
            )
        if self.refit_steps_mode not in ("raw_steps", "match_epochs"):
            raise ValueError(f"Unsupported refit_steps_mode: {self.refit_steps_mode!r}")
        if self.learning_rate <= 0:
            raise ValueError(f"learning_rate must be > 0, got {self.learning_rate}")
        if self.lr_schedule not in ("constant", "onecycle"):
            raise ValueError(f"Unsupported lr_schedule: {self.lr_schedule!r}")
        if self.weight_decay < 0:
            raise ValueError(f"weight_decay must be >= 0, got {self.weight_decay}")
        if self.batch_size < 1 or self.micro_batch_size < 1 or self.eval_batch_size < 1:
            raise ValueError("batch_size, micro_batch_size, and eval_batch_size must be >= 1")
        if self.grad_clip_norm < 0:
            raise ValueError(f"grad_clip_norm must be >= 0, got {self.grad_clip_norm}")
        if self.group_tasks_per_respondent < 1:
            raise ValueError(
                f"group_tasks_per_respondent must be >= 1, got {self.group_tasks_per_respondent}"
            )

        if self.init_weights_pt is not None:
            self.init_weights_pt = Path(self.init_weights_pt)
            if not self.init_model_slug or not str(self.init_model_slug).strip():
                raise ValueError("init_model_slug must be provided when init_weights_pt is set")
        self.runs_dir = Path(self.runs_dir)
        self.eval_cache_dir = Path(self.eval_cache_dir)

    def to_model_spec(self) -> ModelSpec:
        """Return the resolved `ModelSpec` represented by this config."""
        assert self.kev_base_checkpoint is not None and self.lora_rank is not None
        spec_name = (
            self.model.name
            if isinstance(self.model, ModelSpec)
            else str(self.model)
            if self.model is not None
            else (self.init_model_slug or self.kev_base_checkpoint.split("@", 1)[0].rsplit("/", 1)[-1])
        )
        return ModelSpec(
            name=spec_name,
            kev_base_checkpoint=self.kev_base_checkpoint,
            lora_rank=int(self.lora_rank),
            init_weights_pt=Path(self.init_weights_pt) if self.init_weights_pt is not None else None,
            init_model_slug=self.init_model_slug,
            init_model_label=self.init_model_label,
        )


@dataclass
class SingleNData:
    """Outputs of Block 1 (`prepare_single_n_data`): dataset, OLS design, splits, budget, and run folder."""

    cfg: SingleNConfig
    vaccines_2021_df: pd.DataFrame
    persona_cols: list[str]
    resolved_stratify_cols: list[str] | None
    design: DesignBundle
    split: RespondentSplit
    recruited_ids: frozenset[str]
    unrecruited_ids: frozenset[str]
    recruited_df: pd.DataFrame
    fold_table: pd.DataFrame
    mean_fold_train_tasks: float
    max_steps: int
    run_config: dict[str, Any]
    run_dir: Path
    saved_run: dict[str, Any] | None
    should_train: bool
    strat_diag_df: pd.DataFrame | None = None


    @property
    def choice_df(self) -> pd.DataFrame:
        """Dataset-agnostic alias for the loaded task-level choice DataFrame."""
        return self.vaccines_2021_df


@dataclass
class SingleNModelBundle:
    """Outputs of Block 2 (`load_single_n_model`): model, step-0 predictions, and tokenized S_n tasks."""

    kev: Any | None
    initial_weights: dict[str, torch.Tensor] | None
    eval_bundle_2021: Any | None
    recruited_items: list[dict[str, Any]] | None
    step0_probs: np.ndarray
    step0_from_cache: bool
    step0_label: str
    model_spec: ModelSpec | None = None


@dataclass
class SingleNCVOutcome:
    """Outputs of Block 3 (`train_single_n_cv`): CV history, selected s*, refit budget, and fold weights."""

    cv_df: pd.DataFrame
    best_step: int
    best_epoch: float
    best_pooled_heldout_ce: float
    best_selection_value: float
    refit_steps: int
    best_fold_weights: list[dict[str, torch.Tensor]] | None
    fig_cv: plt.Figure | None = None


@dataclass
class SingleNResult:
    """Outputs of Block 4 (`score_and_plot_single_n`): scored predictions, paired table, and MSE figure."""

    fold_probs: np.ndarray
    pooled_probs: np.ndarray
    retrained_probs: np.ndarray
    comparison_df: pd.DataFrame
    best_step: int
    best_epoch: float
    refit_steps: int
    run_dir: Path
    fig_mse: plt.Figure | None = None


def _build_run_config(
    cfg: SingleNConfig,
    *,
    persona_cols: list[str],
    resolved_stratify_cols: list[str] | None,
    max_steps: int,
) -> dict[str, Any]:
    """Assemble the exact JSON-serializable run identity dict (backward-compatible with existing runs)."""
    run_config: dict[str, Any] = {
        "n_recruited": int(cfg.n_recruited),
        "seed": int(cfg.seed),
        "n_folds": int(cfg.n_folds),
        "include_country": bool(cfg.include_country),
        "persona_cols": list(persona_cols),
        "kev_base_checkpoint": cfg.kev_base_checkpoint,
        "lora_rank": int(cfg.lora_rank),
        "weights_dtype": cfg.weights_dtype,
        "head_temperature": float(cfg.head_temperature),
        "max_epochs": cfg.max_epochs,
        "max_steps": int(max_steps),
        "eval_every_steps": int(cfg.eval_every_steps),
        "refit_steps_mode": cfg.refit_steps_mode,
        "learning_rate": float(cfg.learning_rate),
        "weight_decay": float(cfg.weight_decay),
        "batch_size": int(cfg.batch_size),
        "micro_batch_size": int(cfg.micro_batch_size),
        "grad_clip_norm": float(cfg.grad_clip_norm),
        "train_shuffle_seed": int(cfg.train_shuffle_seed),
        "persona_spec_sha256": file_sha256(DEFAULT_SPEC_PATH),
    }

    if cfg.dataset == "vaccines_2021":
        run_config["vaccines_2021_task"] = cfg.vaccines_2021_task
        run_config["vaccines_2021_parquet_sha256"] = file_sha256(KREPS2021_PARQUET_PATH)
    else:
        run_config["dataset"] = cfg.dataset
        run_config["vaccines_2020_task"] = cfg.vaccines_2020_task
        run_config["vaccines_2020_parquet_sha256"] = file_sha256(VACCINES_2020_PARQUET_PATH)
        if cfg.persona_regime is not None:
            run_config["persona_regime"] = cfg.persona_regime

    if cfg.sampling != "random":
        run_config["sampling"] = cfg.sampling
        run_config["stratify_cols"] = list(resolved_stratify_cols or [])
        run_config["stratify_top_k"] = int(cfg.stratify_top_k)

    if cfg.selection_metric != "pooled_heldout_ce":
        run_config["selection_metric"] = cfg.selection_metric

    if cfg.lr_schedule != "constant":
        run_config["lr_schedule"] = cfg.lr_schedule
        run_config["onecycle_pct_start"] = float(cfg.onecycle_pct_start)
        run_config["onecycle_div_factor"] = float(cfg.onecycle_div_factor)
        run_config["onecycle_final_div_factor"] = float(cfg.onecycle_final_div_factor)

    if cfg.init_weights_pt is not None:
        if not cfg.init_weights_pt.is_file():
            raise FileNotFoundError(f"Starting checkpoint not found: {cfg.init_weights_pt}")
        try:
            init_weights_rel_path = str(cfg.init_weights_pt.resolve().relative_to(CODE_DIR.resolve()))
        except ValueError:
            init_weights_rel_path = str(cfg.init_weights_pt.resolve())
        run_config["init_model_slug"] = str(cfg.init_model_slug)
        run_config["init_model_label"] = str(cfg.init_model_label)
        run_config["init_weights_path"] = init_weights_rel_path
        run_config["init_weights_sha256"] = file_sha256(cfg.init_weights_pt)

    if cfg.group_tasks_per_respondent > 1:
        run_config["group_tasks_per_respondent"] = int(cfg.group_tasks_per_respondent)

    if cfg.track_full_sample_mse_every_eval:
        run_config["track_full_sample_mse_every_eval"] = True

    return run_config


def _resolve_step0_label(cfg: SingleNConfig) -> str:
    if cfg.init_weights_pt is None:
        return "Off-the-shelf (step 0)"
    label = str(cfg.init_model_label).strip()
    return label if "step 0" in label.lower() else f"{label} (step 0)"


# ---------------------------------------------------------------------------
# Block 1: Data, splits, step budget, and run folder
# ---------------------------------------------------------------------------


def prepare_single_n_data(
    cfg: SingleNConfig,
    *,
    show_summary: bool = True,
    show_stratification_diagnostics: bool | None = None,
    top_diag_personas: Sequence[str] = DEFAULT_TOP3_DIAG_PERSONAS,
) -> SingleNData:
    """Load the configured dataset, construct OLS design + respondent split + K-fold budget, and check saved runs."""
    persona_specs = load_persona_spec()

    if cfg.dataset == "vaccines_2021":
        raw_df = load_kreps2021_df()
        choice_df = raw_df[raw_df["v"] == cfg.vaccines_2021_task].reset_index(drop=True)
        if choice_df.empty:
            raise ValueError(f"No rows found for task {cfg.vaccines_2021_task!r} in Vaccines 2021 dataset")
        if cfg.persona_cols is None:
            persona_cols = [
                col
                for col in persona_specs
                if col in choice_df.columns and (cfg.include_country or col != "country")
            ]
            if not persona_cols:
                raise ValueError("No matching persona columns found in Vaccines 2021 dataset")
        else:
            persona_cols = list(cfg.persona_cols)
            missing_p = [c for c in persona_cols if c not in choice_df.columns]
            if missing_p:
                raise KeyError(f"persona_cols missing from Vaccines 2021 dataset: {missing_p}")
        default_stratify_cols: Sequence[str] = persona_cols
        design = build_vaccines_2021_design(choice_df)
    else:
        raw_df = load_vaccines2020_df()
        choice_df = raw_df[raw_df["v"] == cfg.vaccines_2020_task].reset_index(drop=True)
        if choice_df.empty:
            raise ValueError(f"No rows found for task {cfg.vaccines_2020_task!r} in Vaccines 2020 dataset")
        if cfg.persona_cols is not None:
            persona_cols = list(cfg.persona_cols)
            missing_p = [c for c in persona_cols if c not in choice_df.columns]
            if missing_p:
                raise KeyError(f"persona_cols missing from Vaccines 2020 dataset: {missing_p}")
        else:
            resolved_regime: PersonaRegime = "all" if cfg.persona_regime is None else cfg.persona_regime
            persona_cols = resolve_vaccines2020_persona_cols(
                resolved_regime,
                available_columns=choice_df.columns,
                include_country=cfg.include_country,
            )
        # Default stratification uses the 7 fixed shared demographic columns so 0p / shared / all
        # persona regimes recruit the exact same S_n respondents and identical K-fold partitions.
        default_stratify_cols = VACCINES_2020_STRATIFY_COLS
        design = build_vaccines_2020_design(choice_df)

    resolved_stratify_cols = (
        None
        if cfg.sampling == "random"
        else list(default_stratify_cols if cfg.stratify_cols is None else cfg.stratify_cols)
    )
    if resolved_stratify_cols is not None:
        if not resolved_stratify_cols:
            raise ValueError(
                f"Stratified sampling ({cfg.sampling!r}) requires non-empty stratify_cols when persona_cols is empty"
            )
        missing_cols = [c for c in resolved_stratify_cols if c not in choice_df.columns]
        if missing_cols:
            raise KeyError(f"stratify_cols missing from {cfg.dataset} dataset: {missing_cols}")

    split = build_respondent_split(
        choice_df,
        n_recruited=cfg.n_recruited,
        seed=cfg.seed,
        n_folds=cfg.n_folds,
        sampling=cfg.sampling,
        stratify_cols=resolved_stratify_cols,
        stratify_top_k=cfg.stratify_top_k,
    )
    recruited_ids = frozenset(split.recruited_ids)
    unrecruited_ids = frozenset(split.unrecruited_ids)
    recruited_df = choice_df[
        choice_df["CASEID"].astype(str).isin(recruited_ids)
    ].reset_index(drop=True)

    diag_balance_cols = (
        list(resolved_stratify_cols)
        if resolved_stratify_cols
        else (list(persona_cols) if persona_cols else list(VACCINES_2020_STRATIFY_COLS))
    )
    diag_balance_cols = [c for c in diag_balance_cols if c in choice_df.columns]

    run_strat_diag = (
        (cfg.sampling != "random")
        if show_stratification_diagnostics is None
        else bool(show_stratification_diagnostics)
    )
    rand_split: RespondentSplit | None = None
    strat_diag_df: pd.DataFrame | None = None
    if run_strat_diag and diag_balance_cols:
        rand_split = build_respondent_split(
            choice_df,
            n_recruited=cfg.n_recruited,
            seed=cfg.seed,
            n_folds=cfg.n_folds,
            sampling="random",
        )
        strat_diag_df = summarize_split_stratification(
            choice_df, split, diag_balance_cols, reference_split=rand_split
        )

    fold_rows: list[dict[str, Any]] = []
    for fold_idx, val_ids in enumerate(split.fold_val_id_sets):
        n_val_tasks = int(recruited_df["CASEID"].astype(str).isin(val_ids).sum())
        row: dict[str, Any] = {
            "fold": fold_idx,
            "held-out respondents": len(val_ids),
            "held-out tasks": n_val_tasks,
            "training tasks": len(recruited_df) - n_val_tasks,
        }
        if strat_diag_df is not None:
            fold_diag = strat_diag_df.iloc[fold_idx + 1]
            row["val TVD"] = round(float(fold_diag["mean_tvd"]), 4)
            row["train TVD"] = round(float(fold_diag["train_split_mean_tvd"]), 4)
        fold_rows.append(row)
    fold_table = pd.DataFrame(fold_rows)
    mean_fold_train_tasks = float(fold_table["training tasks"].mean())
    max_steps = epochs_to_steps(
        cfg.max_epochs,
        num_tasks=int(round(mean_fold_train_tasks)),
        batch_size=cfg.batch_size,
    )

    run_config = _build_run_config(
        cfg,
        persona_cols=persona_cols,
        resolved_stratify_cols=resolved_stratify_cols,
        max_steps=max_steps,
    )
    run_dir = single_n_run_dir(run_config, store_dir=cfg.runs_dir)
    saved_run = (
        None
        if cfg.retrain
        else load_saved_run(
            run_dir,
            expected_config=run_config,
            expected_num_tasks=len(choice_df),
            expected_num_options=design.num_options,
        )
    )
    should_train = saved_run is None

    if show_summary:
        split_summary = pd.DataFrame(
            [
                {"group": "S_n (recruited)", "respondents": len(recruited_ids), "tasks": len(recruited_df)},
                {
                    "group": "U_n (unrecruited)",
                    "respondents": len(unrecruited_ids),
                    "tasks": len(choice_df) - len(recruited_df),
                },
            ]
        )
        persona_tag = (
            f"regime={cfg.persona_regime!r} ({len(persona_cols)} attrs)"
            if cfg.persona_regime is not None
            else f"{len(persona_cols)} attrs"
        )
        print(
            f"Dataset: {cfg.dataset} ({design.num_options}-option, {design.rows_per_task} OLS row(s)/task) | "
            f"Model personas: {persona_tag}"
        )
        print(
            f"Sampling: {cfg.sampling} "
            f"(stratify_cols={len(resolved_stratify_cols) if resolved_stratify_cols else 0}, "
            f"top_k={cfg.stratify_top_k}, seed={cfg.seed})"
        )
        print(split_summary.to_string(index=False))

        if run_strat_diag and strat_diag_df is not None and rand_split is not None:
            print(
                f"\nStratification diagnostics (mean TVD vs. full population across "
                f"{len(diag_balance_cols)} demographic attributes):"
            )
            print(strat_diag_df.round(4).to_string(index=False))

            bal_strat = summarize_persona_balance(choice_df, recruited_ids, diag_balance_cols)
            bal_rand = summarize_persona_balance(choice_df, rand_split.recruited_ids, diag_balance_cols)
            balance_cmp = bal_strat.merge(
                bal_rand[["attribute", "tvd"]],
                on="attribute",
                suffixes=("_stratified", "_random"),
            )
            preview_cols = [c for c in DEFAULT_CORE_PERSONA_PREVIEW if c in balance_cmp["attribute"].values]
            if preview_cols:
                print("\nHeadline S_n persona marginals (TVD vs. full population):")
                print(
                    balance_cmp[balance_cmp["attribute"].isin(preview_cols)][
                        ["attribute", "num_levels", "covered_levels", "tvd_stratified", "tvd_random"]
                    ]
                    .round(4)
                    .to_string(index=False)
                )

            valid_top = [c for c in top_diag_personas if c in choice_df.columns]
            if valid_top:
                dist_tables = summarize_persona_value_distributions(
                    choice_df, split, valid_top, reference_split=rand_split
                )
                for col, tbl in dist_tables.items():
                    print(f"\nValue distribution (%) — {col}:")
                    print(tbl.round(1).to_string())

        print()
        print(fold_table.to_string(index=False))
        group_tag = (
            "i.i.d. shuffle"
            if cfg.group_tasks_per_respondent == 1
            else f"grouped t={cfg.group_tasks_per_respondent} tasks/respondent"
        )
        print(
            f"\nStep budget: max_epochs={cfg.max_epochs} -> max_steps={max_steps} optimizer steps per fold "
            f"({cfg.batch_size} tasks/step, {group_tag}, eval every {cfg.eval_every_steps} step(s), "
            f"lr_schedule={cfg.lr_schedule!r}, lr={cfg.learning_rate:g}, "
            f"selection={cfg.selection_metric!r}, refit={cfg.refit_steps_mode!r})"
        )
        if should_train:
            print(f"Run folder: will train and save to {run_dir}")
        else:
            print(f"Run folder: loaded finished run from {run_dir}")

    return SingleNData(
        cfg=cfg,
        vaccines_2021_df=choice_df,
        persona_cols=persona_cols,
        resolved_stratify_cols=resolved_stratify_cols,
        design=design,
        split=split,
        recruited_ids=recruited_ids,
        unrecruited_ids=unrecruited_ids,
        recruited_df=recruited_df,
        fold_table=fold_table,
        mean_fold_train_tasks=mean_fold_train_tasks,
        max_steps=max_steps,
        run_config=run_config,
        run_dir=run_dir,
        saved_run=saved_run,
        should_train=should_train,
        strat_diag_df=strat_diag_df,
    )


# ---------------------------------------------------------------------------
# Block 2: Model loading, step-0 baseline predictions, and S_n tokenization
# ---------------------------------------------------------------------------


def _default_build_kev_model(
    checkpoint: str,
    *,
    device: str,
    lora_rank: int,
    weights_dtype: str,
) -> Any:
    if str(CODE_DIR) not in sys.path:
        sys.path.append(str(CODE_DIR))
    from models.kev_pointer import KevPointerModel

    return KevPointerModel.build(
        checkpoint,
        device=device,
        lora_rank=lora_rank,
        weights_dtype=weights_dtype,
    )


def load_kev_model(
    model: str | ModelSpec = "kev-0.8b",
    *,
    lora_rank: int | None = None,
    device: str = "cuda",
    weights_dtype: str = "bf16",
    head_temperature: float = 1.0,
    gradient_checkpointing: bool = False,
) -> tuple[Any, ModelSpec, dict[str, Any]]:
    """Build any KEV model: off-the-shelf (rank 16 or expanded) or an Experiment 1 rank-64 checkpoint.

    Args:
        model: A preset key from `MODEL_PRESETS` (e.g. `"kev-0.8b"`, `"kev-0.8b-exp1-row5"`,
            `"kev-4b"`, `"kev-4b-exp1-row5"`, `"kev-9b"`, `"kev-9b-exp1-row5"`) or an explicit
            `ModelSpec`.
        lora_rank: Optional LoRA rank override (valid for off-the-shelf models; fails fast if it
            disagrees with a saved `.pt` checkpoint's rank).
        device: Target PyTorch device (`"cuda"` by default; fails fast if CUDA is unavailable).
        weights_dtype: Frozen backbone dtype (`"bf16"` or `"fp32"`).
        head_temperature: Pointer head temperature (`1.0` for raw probabilities).
        gradient_checkpointing: If `True`, enables gradient checkpointing on the backbone (useful
            for `kev-4b` and `kev-9b` on single GPUs).

    Returns:
        `(kev_model, resolved_spec, init_meta)` where `init_meta` is `{}` for off-the-shelf models
        or the saved `"best"` metadata dict from the Experiment 1 `.pt` checkpoint.
    """
    spec = resolve_model_spec(model, lora_rank=lora_rank)
    if head_temperature <= 0:
        raise ValueError(f"head_temperature must be > 0, got {head_temperature}")
    if spec.init_weights_pt is not None and not spec.init_weights_pt.is_file():
        raise FileNotFoundError(f"Starting checkpoint not found: {spec.init_weights_pt}")
    if device.startswith("cuda") and not torch.cuda.is_available():
        raise RuntimeError("CUDA GPU required for KEV choice training.")

    kev = _default_build_kev_model(
        spec.kev_base_checkpoint,
        device=device,
        lora_rank=spec.lora_rank,
        weights_dtype=weights_dtype,
    )
    kev.net.head.temperature = float(head_temperature)
    if kev.meta.lora != spec.lora_rank:
        raise ValueError(f"Model lora_rank={kev.meta.lora} != spec lora_rank={spec.lora_rank}")
    if gradient_checkpointing:
        kev.enable_checkpointing()

    init_meta: dict[str, Any] = {}
    if spec.init_weights_pt is not None:
        init_meta = load_trainable_checkpoint(kev, spec.init_weights_pt)
        print(
            f"Loaded {spec.name} ({spec.init_model_label}, lora_rank={spec.lora_rank}, "
            f"weights={spec.init_weights_pt.name}, meta={init_meta})"
        )
    else:
        print(
            f"Loaded {spec.name} (Off-the-shelf, base={spec.kev_base_checkpoint.split('@', 1)[0]}, "
            f"lora_rank={spec.lora_rank}, dtype={weights_dtype})"
        )
    return kev, spec, init_meta


def _build_step0_cache_key(
    spec: ModelSpec,
    *,
    weights_dtype: str,
    head_temperature: float,
    vaccines_2021_task: str,
    include_country: bool,
    persona_cols: Sequence[str],
    parquet_sha256: str,
    persona_spec_sha256: str,
    init_weights_sha256: str | None = None,
    dataset: DatasetName = "vaccines_2021",
) -> dict[str, Any]:
    """Build the canonical content-addressed cache key for step-0 predictions."""
    key: dict[str, Any] = {
        "checkpoint": spec.kev_base_checkpoint,
        "weights_dtype": weights_dtype,
        "head_temperature": float(head_temperature),
        "task": vaccines_2021_task,
        "include_country": bool(include_country),
        "persona_cols": list(persona_cols),
        "parquet_sha256": parquet_sha256,
        "persona_spec_sha256": persona_spec_sha256,
    }
    if dataset != "vaccines_2021":
        key["dataset"] = dataset
    if spec.init_weights_pt is not None:
        key["init_weights_sha256"] = (
            init_weights_sha256 if init_weights_sha256 is not None else file_sha256(spec.init_weights_pt)
        )
        key["lora_rank"] = int(spec.lora_rank)
    return key


def load_single_n_model(
    data: SingleNData,
    *,
    device: str = "cuda",
    show_progress: bool = True,
    preloaded: SingleNModelBundle | None = None,
) -> SingleNModelBundle:
    """Load the configured KEV model (off-the-shelf or Exp 1) + step-0 predictions + tokenized S_n tasks.

    Pass `preloaded` (a previous `SingleNModelBundle` with a loaded `kev` model) inside multi-seed
    loops to reuse the loaded weights, step-0 predictions, and eval bundle without reloading the
    backbone across seeds; restores `initial_weights` and re-tokenizes only the new `S_n` tasks.
    """
    cfg = data.cfg
    step0_label = _resolve_step0_label(cfg)
    spec = cfg.to_model_spec()
    choice_df = data.choice_df

    if cfg.dataset == "vaccines_2021":
        task_name = cfg.vaccines_2021_task
        parquet_sha256 = data.run_config["vaccines_2021_parquet_sha256"]
        record_year = "kreps2021"
        bundle_name = "exp2_vaccines_2021"
        cache_prefix = "vaccines_2021_epoch0"
    else:
        task_name = cfg.vaccines_2020_task
        parquet_sha256 = data.run_config["vaccines_2020_parquet_sha256"]
        record_year = "covid"
        bundle_name = f"exp2_vaccines_2020_{cfg.persona_regime or f'p{len(data.persona_cols)}'}"
        cache_prefix = "vaccines_2020_epoch0"

    step0_cache_key = _build_step0_cache_key(
        spec,
        weights_dtype=cfg.weights_dtype,
        head_temperature=cfg.head_temperature,
        vaccines_2021_task=task_name,
        include_country=cfg.include_country,
        persona_cols=data.persona_cols,
        parquet_sha256=parquet_sha256,
        persona_spec_sha256=data.run_config["persona_spec_sha256"],
        init_weights_sha256=data.run_config.get("init_weights_sha256"),
        dataset=cfg.dataset,
    )

    if not data.should_train:
        step0_probs, cache_path = load_matching_epoch0_probs(
            data.run_config,
            expected_num_tasks=len(choice_df),
            expected_num_options=data.design.num_options,
            cache_dir=cfg.eval_cache_dir,
        )
        print(f"Loaded cached {step0_label} predictions: {cache_path.name}")
        return SingleNModelBundle(
            kev=None,
            initial_weights=None,
            eval_bundle_2021=None,
            recruited_items=None,
            step0_probs=step0_probs,
            step0_from_cache=True,
            step0_label=step0_label,
            model_spec=spec,
        )

    if preloaded is not None and preloaded.kev is not None:
        if preloaded.initial_weights is None or preloaded.eval_bundle_2021 is None:
            raise ValueError("preloaded bundle must have initial_weights and eval_bundle_2021 populated")
        if preloaded.model_spec is not None and preloaded.model_spec != spec:
            raise ValueError(
                f"preloaded model_spec={preloaded.model_spec} does not match cfg model_spec={spec}"
            )
        if preloaded.kev.meta.lora != spec.lora_rank:
            raise ValueError(
                f"preloaded model lora_rank={preloaded.kev.meta.lora} != cfg lora_rank={spec.lora_rank}"
            )
        restore_trainable_weights(preloaded.kev, preloaded.initial_weights)
        all_records = build_long_records(
            choice_df,
            persona_cols=data.persona_cols,
            include_country=cfg.include_country,
            year=record_year,
        )
        recruited_records = [rec for rec in all_records if str(rec["CASEID"]) in data.recruited_ids]
        recruited_items = prepare_binary_training_items(
            recruited_records, preloaded.kev.encoder, show_progress=show_progress
        )
        print(
            f"Reused loaded {spec.name} (lora_rank={spec.lora_rank}); "
            f"tokenized {len(recruited_items)} S_n tasks on CPU"
        )
        return SingleNModelBundle(
            kev=preloaded.kev,
            initial_weights=preloaded.initial_weights,
            eval_bundle_2021=preloaded.eval_bundle_2021,
            recruited_items=recruited_items,
            step0_probs=preloaded.step0_probs,
            step0_from_cache=True,
            step0_label=step0_label,
            model_spec=spec,
        )

    if device.startswith("cuda") and not torch.cuda.is_available():
        raise RuntimeError("CUDA GPU required for KEV choice training.")

    all_records = build_long_records(
        choice_df,
        persona_cols=data.persona_cols,
        include_country=cfg.include_country,
        year=record_year,
    )
    eval_bundle = group_records_by_state(all_records, name=bundle_name)
    recruited_records = [rec for rec in all_records if str(rec["CASEID"]) in data.recruited_ids]

    kev, _, _ = load_kev_model(
        spec,
        device=device,
        weights_dtype=cfg.weights_dtype,
        head_temperature=cfg.head_temperature,
        gradient_checkpointing=cfg.gradient_checkpointing,
    )

    initial_weights = snapshot_trainable_weights(kev)
    step0_probs, step0_hit = load_or_compute_probs(
        cache_prefix,
        step0_cache_key,
        lambda: np.stack(
            predict_probs_grouped(kev, eval_bundle, show_progress=show_progress)
        ).astype(np.float64),
        cache_dir=cfg.eval_cache_dir,
    )
    expected_shape = (len(choice_df), data.design.num_options)
    if step0_probs.shape != expected_shape:
        raise ValueError(
            f"Expected step-0 probs shape {expected_shape}, got {step0_probs.shape}"
        )

    recruited_items = prepare_binary_training_items(
        recruited_records, kev.encoder, show_progress=show_progress
    )
    print(f"Tokenized {len(recruited_items)} S_n tasks on CPU")
    return SingleNModelBundle(
        kev=kev,
        initial_weights=initial_weights,
        eval_bundle_2021=eval_bundle,
        recruited_items=recruited_items,
        step0_probs=step0_probs,
        step0_from_cache=step0_hit,
        step0_label=step0_label,
        model_spec=spec,
    )


# ---------------------------------------------------------------------------
# Block 3: K-fold training with live per-step statistics and s* selection
# ---------------------------------------------------------------------------


def train_single_n_cv(
    data: SingleNData,
    model_bundle: SingleNModelBundle,
    *,
    show_progress: bool = True,
    show_live_table: bool = True,
    show_cv_curves: bool = True,
) -> SingleNCVOutcome:
    """Run step-based K-fold CV with live per-step table (or display saved CV table) and select s*."""
    cfg = data.cfg

    if data.should_train:
        if (
            model_bundle.kev is None
            or model_bundle.initial_weights is None
            or model_bundle.recruited_items is None
        ):
            raise ValueError("model_bundle must contain loaded kev, initial_weights, and recruited_items")

        live_cv_cb = (
            make_live_cv_table_callback(
                n_recruited=cfg.n_recruited,
                max_steps=data.max_steps,
                selection_metric=cfg.selection_metric,
                include_fold_heldout_ce=cfg.include_fold_heldout_ce,
                include_fold_heldout_mse=cfg.include_fold_heldout_mse,
                include_fold_heldout_cosine=cfg.include_fold_heldout_cosine,
            )
            if show_live_table
            else None
        )

        full_mse_kwargs: dict[str, Any] = {}
        if cfg.track_full_sample_mse_every_eval:
            if model_bundle.eval_bundle_2021 is None:
                raise ValueError("eval_bundle_2021 is required when track_full_sample_mse_every_eval=True")
            full_mse_kwargs = {
                "full_sample_predict_fn": lambda m: np.stack(
                    predict_probs_grouped(m, model_bundle.eval_bundle_2021, show_progress=False)
                ).astype(np.float64),
                "full_sample_mse_fn": lambda probs: compute_full_sample_mse(data.design, probs),
                "step0_full_probs": model_bundle.step0_probs,
            }

        cv_result = run_step_kfold_cv(
            model_bundle.kev,
            model_bundle.initial_weights,
            model_bundle.recruited_items,
            data.split.fold_val_id_sets,
            max_epochs=cfg.max_epochs,
            max_steps=data.max_steps,
            eval_every_steps=cfg.eval_every_steps,
            learning_rate=cfg.learning_rate,
            lr_schedule=cfg.lr_schedule,
            onecycle_pct_start=cfg.onecycle_pct_start,
            onecycle_div_factor=cfg.onecycle_div_factor,
            onecycle_final_div_factor=cfg.onecycle_final_div_factor,
            weight_decay=cfg.weight_decay,
            batch_size=cfg.batch_size,
            micro_batch_size=cfg.micro_batch_size,
            eval_batch_size=cfg.eval_batch_size,
            grad_clip_norm=cfg.grad_clip_norm,
            train_shuffle_seed=cfg.train_shuffle_seed,
            group_tasks_per_respondent=cfg.group_tasks_per_respondent,
            show_progress=show_progress,
            verbose=False,
            on_eval_end=live_cv_cb,
            design=data.design,
            selection_metric=cfg.selection_metric,
            **full_mse_kwargs,
        )
        cv_df = cv_result.cv_df
        best_step = cv_result.best_step
        best_epoch = cv_result.best_epoch
        best_pooled_heldout_ce = cv_result.best_pooled_heldout_ce
        best_selection_value = cv_result.best_selection_value
        best_fold_weights = cv_result.best_fold_weights
    else:
        if data.saved_run is None:
            raise ValueError("data.saved_run is None while data.should_train is False")
        cv_df = data.saved_run["cv_df"]
        _, _, best_step, best_epoch, best_pooled_heldout_ce = summarize_cv_history(
            cv_df, selection_metric=cfg.selection_metric
        )
        best_selection_value = float(get_cv_selection_series(cv_df, cfg.selection_metric).loc[best_step])
        best_fold_weights = None
        if show_live_table:
            display(
                style_cv_progress_table(
                    cv_df,
                    n_recruited=cfg.n_recruited,
                    max_steps=data.max_steps,
                    selection_metric=cfg.selection_metric,
                    include_fold_heldout_ce=cfg.include_fold_heldout_ce,
                    include_fold_heldout_mse=cfg.include_fold_heldout_mse,
                    include_fold_heldout_cosine=cfg.include_fold_heldout_cosine,
                )
            )

    refit_steps = resolve_refit_steps(
        best_step,
        mode=cfg.refit_steps_mode,
        full_train_tasks=len(data.recruited_df),
        mean_fold_train_tasks=data.mean_fold_train_tasks,
    )
    sel_label = SELECTION_METRIC_LABELS[cfg.selection_metric]
    ce_series = get_cv_selection_series(cv_df, "pooled_heldout_ce")
    ce_min_step = int(ce_series.idxmin())
    print(
        f"Selected best step s* = {best_step} ({best_epoch:.2f} ep, {sel_label} = {best_selection_value:.4f}, "
        f"pooled held-out CE@s* = {best_pooled_heldout_ce:.4f} nats; "
        f"CE min = {float(ce_series.loc[ce_min_step]):.4f} at step {ce_min_step}) "
        f"-> full-S_n retrain = {refit_steps} steps (mode={cfg.refit_steps_mode!r})"
    )

    fig_cv: plt.Figure | None = None
    if show_cv_curves:
        fig_cv = plot_cv_curves(
            cv_df, n_recruited=cfg.n_recruited, selection_metric=cfg.selection_metric
        )
        plt.show()

    return SingleNCVOutcome(
        cv_df=cv_df,
        best_step=best_step,
        best_epoch=best_epoch,
        best_pooled_heldout_ce=best_pooled_heldout_ce,
        best_selection_value=best_selection_value,
        refit_steps=refit_steps,
        best_fold_weights=best_fold_weights,
        fig_cv=fig_cv,
    )


# ---------------------------------------------------------------------------
# Block 4: Score at s*, retrain on full S_n, persist, and plot full-sample MSE
# ---------------------------------------------------------------------------


def score_and_plot_single_n(
    data: SingleNData,
    model_bundle: SingleNModelBundle,
    cv_outcome: SingleNCVOutcome,
    *,
    show_progress: bool = True,
    show_table: bool = True,
    show_plot: bool = True,
    release_model: bool = True,
) -> SingleNResult:
    """Score every fold at s*, pool across folds, retrain on full S_n, save, and plot full-sample MSE."""
    cfg = data.cfg

    if data.should_train:
        if (
            model_bundle.kev is None
            or model_bundle.initial_weights is None
            or model_bundle.eval_bundle_2021 is None
            or model_bundle.recruited_items is None
            or cv_outcome.best_fold_weights is None
        ):
            raise ValueError(
                "Active model_bundle and cv_outcome.best_fold_weights are required to score a trained run"
            )

        kev = model_bundle.kev
        fold_probs_list: list[np.ndarray] = []
        fold_iter = range(cfg.n_folds)
        if show_progress:
            fold_iter = tqdm(fold_iter, desc=f"Scoring folds at s*={cv_outcome.best_step}", unit="fold")
        for fold_idx in fold_iter:
            restore_trainable_weights(kev, cv_outcome.best_fold_weights[fold_idx])
            fold_p = np.stack(
                predict_probs_grouped(kev, model_bundle.eval_bundle_2021, show_progress=False)
            ).astype(np.float64)
            fold_probs_list.append(fold_p)
        fold_probs = np.stack(fold_probs_list, axis=0)
        pooled_probs = fold_probs.mean(axis=0)

        final_weights, _ = train_full_sample_steps(
            kev,
            model_bundle.initial_weights,
            model_bundle.recruited_items,
            num_steps=cv_outcome.refit_steps,
            learning_rate=cfg.learning_rate,
            lr_schedule=cfg.lr_schedule,
            scheduler_total_steps=(
                max(data.max_steps, cv_outcome.refit_steps) if cfg.lr_schedule == "onecycle" else None
            ),
            onecycle_pct_start=cfg.onecycle_pct_start,
            onecycle_div_factor=cfg.onecycle_div_factor,
            onecycle_final_div_factor=cfg.onecycle_final_div_factor,
            weight_decay=cfg.weight_decay,
            batch_size=cfg.batch_size,
            micro_batch_size=cfg.micro_batch_size,
            grad_clip_norm=cfg.grad_clip_norm,
            train_shuffle_seed=cfg.train_shuffle_seed + cfg.n_folds,
            group_tasks_per_respondent=cfg.group_tasks_per_respondent,
            show_progress=show_progress,
            verbose=False,
        )
        restore_trainable_weights(kev, final_weights)
        retrained_probs = np.stack(
            predict_probs_grouped(kev, model_bundle.eval_bundle_2021, show_progress=show_progress)
        ).astype(np.float64)

        data.run_dir.mkdir(parents=True, exist_ok=True)
        kev.save(
            data.run_dir / "final_model",
            extra={
                "exp2_run_config": data.run_config,
                "best_step": int(cv_outcome.best_step),
                "best_epoch": float(cv_outcome.best_epoch),
                "refit_steps": int(cv_outcome.refit_steps),
            },
        )
        save_run_artifacts(
            data.run_dir,
            data.run_config,
            cv_outcome.cv_df,
            retrained_probs,
            fold_probs=fold_probs,
            pooled_probs=pooled_probs,
        )
        print(f"Saved complete run artifacts to {data.run_dir}")

        if release_model:
            model_bundle.kev = None
            model_bundle.initial_weights = None
            cv_outcome.best_fold_weights = None
            del kev, final_weights
            gc.collect()
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
    else:
        if data.saved_run is None:
            raise ValueError("data.saved_run is None while data.should_train is False")
        fold_probs = data.saved_run["fold_probs"]
        pooled_probs = data.saved_run["pooled_probs"]
        retrained_probs = data.saved_run["trained_probs"]

    comparison_df = build_single_run_comparison_table(
        data.design,
        data.vaccines_2021_df,
        data.recruited_ids,
        off_the_shelf_probs=model_bundle.step0_probs,
        fold_probs=fold_probs,
        pooled_probs=pooled_probs,
        retrained_probs=retrained_probs,
        best_step=cv_outcome.best_step,
        best_epoch=cv_outcome.best_epoch,
        refit_steps=cv_outcome.refit_steps,
        refit_steps_mode=cfg.refit_steps_mode,
        step0_label=model_bundle.step0_label,
    )
    if show_table:
        display(
            style_single_run_comparison_table(
                comparison_df,
                n_recruited=cfg.n_recruited,
                best_step=cv_outcome.best_step,
                best_epoch=cv_outcome.best_epoch,
            )
        )

    fig_mse: plt.Figure | None = None
    if show_plot:
        fig_mse = plot_fold_and_ensemble_mse(
            comparison_df,
            n_recruited=cfg.n_recruited,
            best_step=cv_outcome.best_step,
            best_epoch=cv_outcome.best_epoch,
        )
        plt.show()

    return SingleNResult(
        fold_probs=fold_probs,
        pooled_probs=pooled_probs,
        retrained_probs=retrained_probs,
        comparison_df=comparison_df,
        best_step=cv_outcome.best_step,
        best_epoch=cv_outcome.best_epoch,
        refit_steps=cv_outcome.refit_steps,
        run_dir=data.run_dir,
        fig_mse=fig_mse,
    )


# ---------------------------------------------------------------------------
# n = 0 unseen-study baseline evaluation across model sizes and regimes
# ---------------------------------------------------------------------------


@dataclass
class N0EvaluationResult:
    """Outputs of evaluating one or more models at n = 0 on Vaccines 2021."""

    summary_df: pd.DataFrame
    probs_by_model: dict[str, np.ndarray]
    specs_by_model: dict[str, ModelSpec]
    vaccines_2021_df: pd.DataFrame
    design: DesignBundle
    persona_cols: list[str]
    human_stats: dict[str, float | int]


def _model_size_label(spec: ModelSpec) -> str:
    """Extract a canonical display label such as `KEV-0.8B`, `KEV-4B`, or `KEV-9B`."""
    repo_part = spec.kev_base_checkpoint.split("@", 1)[0].rsplit("/", 1)[-1].lower()
    if repo_part.startswith("kev-"):
        return "KEV-" + repo_part.removeprefix("kev-").upper()
    return repo_part.upper()


def _regime_label(spec: ModelSpec) -> str:
    """Return canonical paper-terminology regime label (`Off-the-shelf` or Exp 1 training label)."""
    if spec.init_weights_pt is None:
        return "Off-the-shelf"
    return spec.init_model_label


def evaluate_n0_models(
    models: Sequence[str | ModelSpec],
    *,
    vaccines_2021_task: str = "vax_bin",
    include_country: bool = False,
    persona_cols: Sequence[str] | None = None,
    weights_dtype: str = "bf16",
    head_temperature: float = 1.0,
    device: str = "cuda",
    eval_cache_dir: Path = DEFAULT_EVAL_CACHE_DIR,
    force_recompute: bool = False,
    show_progress: bool = True,
) -> N0EvaluationResult:
    """Score a sequence of KEV models at n = 0 on `Vaccines 2021` with exact step-0 disk caching.

    Cached models are loaded directly from `eval_cache_dir` without touching the GPU. Uncached
    models are loaded one at a time, scored via `predict_probs_grouped`, cached atomically under
    the same `vaccines_2021_epoch0` cache key used by `load_single_n_model`, and explicitly freed
    (including `release_cuda_graphs`) before moving to the next model.
    """
    if not models:
        raise ValueError("models must be a non-empty sequence of preset names or ModelSpec objects")

    specs = [resolve_model_spec(m) for m in models]
    seen_names: set[str] = set()
    for spec in specs:
        if spec.name in seen_names:
            raise ValueError(f"Duplicate model name in evaluate_n0_models: {spec.name!r}")
        seen_names.add(spec.name)

    vaccines_2021_df = load_kreps2021_df()
    vaccines_2021_df = vaccines_2021_df[vaccines_2021_df["v"] == vaccines_2021_task].reset_index(drop=True)
    if vaccines_2021_df.empty:
        raise ValueError(f"No Vaccines 2021 rows matched v == {vaccines_2021_task!r}")

    persona_specs = load_persona_spec()
    if persona_cols is None:
        resolved_persona_cols = [
            col
            for col in persona_specs
            if col in vaccines_2021_df.columns and (include_country or col != "country")
        ]
        if not resolved_persona_cols:
            raise ValueError("No matching persona columns found in Vaccines 2021 dataset")
    else:
        resolved_persona_cols = list(persona_cols)
    missing_cols = [c for c in resolved_persona_cols if c not in vaccines_2021_df.columns]
    if missing_cols:
        raise KeyError(f"Requested persona columns missing from Vaccines 2021: {missing_cols}")

    design = build_vaccines_2021_design(vaccines_2021_df)
    parquet_sha256 = file_sha256(KREPS2021_PARQUET_PATH)
    persona_spec_sha256 = file_sha256(DEFAULT_SPEC_PATH)

    human_raw_slopes = fit_ols_slopes(design.design_matrix, design.human_outcomes)
    human_partworths = normalize_partworths(human_raw_slopes, design.attributes)
    human_mean_raw_range = mean_attribute_range(human_raw_slopes, design.attributes)
    human_one_hot = np.stack(vaccines_2021_df["one_hot"].to_numpy()).astype(np.float64)
    if human_one_hot.shape != (len(vaccines_2021_df), 2):
        raise ValueError(f"Expected binary human one_hot shape {(len(vaccines_2021_df), 2)}, got {human_one_hot.shape}")
    human_stats: dict[str, float | int] = {
        "n_respondents": int(vaccines_2021_df["CASEID"].nunique()),
        "n_tasks": int(len(vaccines_2021_df)),
        "human_positive_rate": float(human_one_hot[:, 0].mean()),
        "human_mean_raw_range": float(human_mean_raw_range),
    }

    eval_bundle_2021: dict[str, Any] | None = None

    def _get_eval_bundle() -> dict[str, Any]:
        nonlocal eval_bundle_2021
        if eval_bundle_2021 is None:
            all_records = build_long_records(
                vaccines_2021_df,
                persona_cols=resolved_persona_cols,
                include_country=include_country,
                year="kreps2021",
            )
            eval_bundle_2021 = group_records_by_state(all_records, name="exp2_vaccines_2021")
        return eval_bundle_2021

    probs_by_model: dict[str, np.ndarray] = {}
    specs_by_model: dict[str, ModelSpec] = {}
    rows: list[dict[str, Any]] = []

    for spec in specs:
        step0_cache_key = _build_step0_cache_key(
            spec,
            weights_dtype=weights_dtype,
            head_temperature=head_temperature,
            vaccines_2021_task=vaccines_2021_task,
            include_country=include_country,
            persona_cols=resolved_persona_cols,
            parquet_sha256=parquet_sha256,
            persona_spec_sha256=persona_spec_sha256,
        )

        def _compute_for_spec(active_spec: ModelSpec = spec) -> np.ndarray:
            bundle = _get_eval_bundle()
            kev, _, _ = load_kev_model(
                active_spec,
                device=device,
                weights_dtype=weights_dtype,
                head_temperature=head_temperature,
            )
            try:
                return np.stack(
                    predict_probs_grouped(kev, bundle, show_progress=show_progress)
                ).astype(np.float64)
            finally:
                if hasattr(kev, "net") and hasattr(kev.net, "graphs"):
                    release_cuda_graphs(kev)
                del kev
                gc.collect()
                if torch.cuda.is_available():
                    torch.cuda.empty_cache()

        probs, from_cache = load_or_compute_probs(
            "vaccines_2021_epoch0",
            step0_cache_key,
            _compute_for_spec,
            cache_dir=eval_cache_dir,
            force_recompute=force_recompute,
        )
        if probs.shape != (len(vaccines_2021_df), 2) or not np.all(np.isfinite(probs)):
            raise ValueError(
                f"{spec.name}: expected finite probs shape {(len(vaccines_2021_df), 2)}, got {probs.shape}"
            )

        model_outcomes = task_probs_to_ols_outcomes(probs, design)
        model_raw_slopes = fit_ols_slopes(design.design_matrix, model_outcomes)
        model_partworths = normalize_partworths(model_raw_slopes, design.attributes)

        full_mse = normalized_mse(model_partworths, human_partworths)
        full_cosine = partworth_cosine_similarity(model_partworths, human_partworths)
        model_raw_range = mean_attribute_range(model_raw_slopes, design.attributes)

        clipped = np.clip(probs, 1e-12, 1.0)
        ce_nats = float(-(human_one_hot * np.log(clipped)).sum(axis=1).mean())
        accuracy = float((probs.argmax(axis=1) == human_one_hot.argmax(axis=1)).mean())

        probs_by_model[spec.name] = probs
        specs_by_model[spec.name] = spec
        rows.append(
            {
                "model": spec.name,
                "model_size": _model_size_label(spec),
                "regime": _regime_label(spec),
                "lora_rank": int(spec.lora_rank),
                "full_mse": float(full_mse),
                "full_cosine": float(full_cosine),
                "ce_nats": ce_nats,
                "accuracy": accuracy,
                "mean_raw_range": float(model_raw_range),
                "mean_prob": float(probs[:, 0].mean()),
                "std_prob": float(probs[:, 0].std()),
                "from_cache": bool(from_cache),
            }
        )

    summary_df = pd.DataFrame(rows)

    # Add within-size percentage deltas relative to Off-the-shelf when present
    ots_by_size = (
        summary_df[summary_df["regime"] == "Off-the-shelf"]
        .set_index("model_size")[["full_mse", "ce_nats"]]
        .to_dict(orient="index")
    )
    mse_pct_changes: list[float] = []
    ce_pct_changes: list[float] = []
    for _, row in summary_df.iterrows():
        ref = ots_by_size.get(row["model_size"])
        if ref is None or row["regime"] == "Off-the-shelf":
            mse_pct_changes.append(np.nan)
            ce_pct_changes.append(np.nan)
        else:
            mse_pct_changes.append(100.0 * (row["full_mse"] - ref["full_mse"]) / ref["full_mse"])
            ce_pct_changes.append(100.0 * (row["ce_nats"] - ref["ce_nats"]) / ref["ce_nats"])
    summary_df["mse_pct_vs_ots"] = mse_pct_changes
    summary_df["ce_pct_vs_ots"] = ce_pct_changes

    return N0EvaluationResult(
        summary_df=summary_df,
        probs_by_model=probs_by_model,
        specs_by_model=specs_by_model,
        vaccines_2021_df=vaccines_2021_df,
        design=design,
        persona_cols=resolved_persona_cols,
        human_stats=human_stats,
    )
