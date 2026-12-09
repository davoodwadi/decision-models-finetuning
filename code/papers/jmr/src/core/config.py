"""Validated training configuration (`TrainConfig`) and metric constants for jmr survey-answer training."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Literal

PersonaColsSpec = Literal["all", "core", "none"] | Sequence[str]

# Validation metrics, all in bits and averaged over (question, persona) records:
#   ce      cross-entropy H(human, model)
#   dist_kl KL divergence KL(human || model)
METRIC_NAMES: tuple[str, ...] = ("ce", "dist_kl")
# Multi-question heterogeneity and contrast metrics emitted by PopulationValidator when applicable
EXTRA_VALIDATOR_METRICS: tuple[str, ...] = (
    "R2_het_avg",
    "slope_s_avg",
    "corr_rho_avg",
    "disp_ratio_avg",
    "contrast_r",
    "contrast_slope",
    "contrast_mae",
    "contrast_sign_acc",
    "prob_diff_l2",
)
VALID_LR_SCHEDULES: tuple[str, ...] = ("onecycle", "constant")
VALID_BEST_MODES: tuple[str, ...] = ("min", "max")
VALID_SINGLE_VALIDATOR_METRICS: tuple[str, ...] = (*METRIC_NAMES, "ce_over_null", *EXTRA_VALIDATOR_METRICS)
# Composite metrics average one per-validator metric over every validator at the same step
COMPOSITE_SELECTION_METRICS: tuple[str, ...] = ("val/ce_over_null", "val/dist_kl")

# OneCycleLR shape (fixed across runs; only peak `lr` varies). Same values as exp1 and the earlier jmr trainer.
ONECYCLE_PCT_START = 0.1
ONECYCLE_DIV_FACTOR = 25.0
ONECYCLE_FINAL_DIV_FACTOR = 1e4

# Fixed LoRA alpha across ranks, as in the Marketing Science paper (exp1): scaling s = alpha / r cancels the
# linear-in-r growth of AdamW updates (s = 1 at r = 128). Never use kev's default 2 * r.
FIXED_LORA_ALPHA = 128


def _normalize_persona_spec(spec: PersonaColsSpec) -> str | list[str]:
    """Serialize a persona spec (`'all'`, `'core'`, `'none'`, or explicit column sequence) to JSON-ready form."""
    if isinstance(spec, str):
        return spec
    return [str(column_name) for column_name in spec]


def _check_positive_int(value: object, name: str) -> None:
    if not isinstance(value, int) or isinstance(value, bool) or value < 1:
        raise ValueError(f"{name} must be a positive int, got {value!r}")


@dataclass(frozen=True)
class TrainConfig:
    """Validated hyperparameter and dataset configuration for one training run.

    `sample_size_by_dataset[d]` is the number of (respondent, question) rows in one optimizer step drawn from
    training dataset `d`; every step holds rows of a single dataset. `micro_chunk` and `gradient_checkpointing`
    only change memory use, not the gradient, so they may change when a run resumes.
    """

    regime_name: str
    train_datasets: tuple[str, ...]
    sample_size_by_dataset: dict[str, int]
    val_datasets: tuple[str, ...]
    eval_every_by_validator: dict[str, int]
    best_metric: str
    best_mode: Literal["min", "max"]
    persona_cols: PersonaColsSpec | Mapping[str, PersonaColsSpec]
    include_country: bool
    epochs: int
    lr: float
    lr_schedule: Literal["onecycle", "constant"]
    weight_decay: float
    grad_clip: float
    micro_chunk: int | Mapping[str, int]
    gradient_checkpointing: bool
    seed: int
    lora_rank: int
    lora_alpha: int

    def __post_init__(self) -> None:
        if not self.regime_name or not isinstance(self.regime_name, str):
            raise ValueError(f"regime_name must be a non-empty string, got {self.regime_name!r}")
        if not self.train_datasets:
            raise ValueError("train_datasets must be non-empty")
        if len(set(self.train_datasets)) != len(self.train_datasets):
            raise ValueError(f"train_datasets contains duplicates: {self.train_datasets}")
        if set(self.sample_size_by_dataset) != set(self.train_datasets):
            raise ValueError(
                f"sample_size_by_dataset keys {sorted(self.sample_size_by_dataset)} != "
                f"train_datasets {sorted(self.train_datasets)}"
            )
        for dataset_name, sample_size in self.sample_size_by_dataset.items():
            _check_positive_int(sample_size, f"sample_size_by_dataset[{dataset_name!r}]")

        if not self.val_datasets:
            raise ValueError("val_datasets must be non-empty")
        if len(set(self.val_datasets)) != len(self.val_datasets):
            raise ValueError(f"val_datasets contains duplicates: {self.val_datasets}")
        overlap = set(self.train_datasets) & set(self.val_datasets)
        if overlap:
            raise ValueError(f"Datasets used for both training and validation: {sorted(overlap)}")
        if set(self.eval_every_by_validator) != set(self.val_datasets):
            raise ValueError(
                f"eval_every_by_validator keys {sorted(self.eval_every_by_validator)} != "
                f"val_datasets {sorted(self.val_datasets)}"
            )
        for validator_name, interval in self.eval_every_by_validator.items():
            _check_positive_int(interval, f"eval_every_by_validator[{validator_name!r}]")

        # Checkpoint selection is either a composite metric (requiring synchronized eval cadence)
        # or '<validator>/<metric>' targeting one configured validator and a supported metric.
        if self.best_metric in COMPOSITE_SELECTION_METRICS:
            if len(set(self.eval_every_by_validator.values())) != 1:
                raise ValueError(
                    f"Composite best_metric {self.best_metric!r} requires synchronized eval_every across all "
                    f"val_datasets, got {self.eval_every_by_validator}"
                )
        else:
            if "/" not in self.best_metric:
                raise ValueError(
                    f"best_metric must be in {COMPOSITE_SELECTION_METRICS} or have form '<validator>/<metric>' "
                    f"where metric is in {VALID_SINGLE_VALIDATOR_METRICS}, got {self.best_metric!r}"
                )
            validator_name, metric_name = self.best_metric.split("/", 1)
            if validator_name not in self.val_datasets:
                raise ValueError(
                    f"best_metric validator {validator_name!r} is not in val_datasets {self.val_datasets}"
                )
            if metric_name not in VALID_SINGLE_VALIDATOR_METRICS:
                raise ValueError(
                    f"best_metric suffix {metric_name!r} must be one of {VALID_SINGLE_VALIDATOR_METRICS}"
                )
        if self.best_mode not in VALID_BEST_MODES:
            raise ValueError(f"best_mode must be one of {VALID_BEST_MODES}, got {self.best_mode!r}")

        if not isinstance(self.include_country, bool):
            raise TypeError(f"include_country must be bool, got {self.include_country!r}")
        _check_positive_int(self.epochs, "epochs")
        if self.lr <= 0.0:
            raise ValueError(f"lr must be positive, got {self.lr!r}")
        if self.lr_schedule not in VALID_LR_SCHEDULES:
            raise ValueError(f"lr_schedule must be one of {VALID_LR_SCHEDULES}, got {self.lr_schedule!r}")
        if self.weight_decay < 0.0:
            raise ValueError(f"weight_decay must be >= 0, got {self.weight_decay!r}")
        if self.grad_clip <= 0.0:
            raise ValueError(f"grad_clip must be positive, got {self.grad_clip!r}")
        if isinstance(self.micro_chunk, Mapping):
            if set(self.micro_chunk) != set(self.train_datasets):
                raise ValueError(
                    f"micro_chunk mapping keys {sorted(self.micro_chunk)} != "
                    f"train_datasets {sorted(self.train_datasets)}"
                )
            validated_chunks: dict[str, int] = {}
            for dataset_name, chunk_size in self.micro_chunk.items():
                _check_positive_int(chunk_size, f"micro_chunk[{dataset_name!r}]")
                validated_chunks[str(dataset_name)] = int(chunk_size)
            object.__setattr__(self, "micro_chunk", validated_chunks)
        else:
            _check_positive_int(self.micro_chunk, "micro_chunk")
        if not isinstance(self.gradient_checkpointing, bool):
            raise TypeError(f"gradient_checkpointing must be bool, got {self.gradient_checkpointing!r}")
        if not isinstance(self.seed, int) or isinstance(self.seed, bool):
            raise TypeError(f"seed must be int, got {self.seed!r}")
        _check_positive_int(self.lora_rank, "lora_rank")
        _check_positive_int(self.lora_alpha, "lora_alpha")

    def micro_chunk_for(self, dataset_name: str) -> int:
        """Return the micro-chunk size for `dataset_name` (supports both scalar and per-dataset mappings)."""
        if isinstance(self.micro_chunk, Mapping):
            if dataset_name not in self.micro_chunk:
                raise KeyError(
                    f"Per-dataset micro_chunk dict is missing {dataset_name!r}; keys are {sorted(self.micro_chunk)}"
                )
            return int(self.micro_chunk[dataset_name])
        return int(self.micro_chunk)

    def persona_spec_for(self, dataset_name: str) -> PersonaColsSpec:
        """Return the configured persona preset (`'all'`, `'core'`, `'none'`) or explicit columns for `dataset_name`."""
        if isinstance(self.persona_cols, Mapping):
            if dataset_name not in self.persona_cols:
                raise KeyError(
                    f"Per-dataset persona_cols dict is missing entry for {dataset_name!r}; "
                    f"keys are {sorted(self.persona_cols)}"
                )
            return self.persona_cols[dataset_name]
        return self.persona_cols

    def as_dict(self) -> dict:
        """Return a JSON-ready dict of every field (written into `run.json`)."""
        if isinstance(self.persona_cols, Mapping):
            persona_serialized: object = {
                str(key): _normalize_persona_spec(value) for key, value in sorted(self.persona_cols.items())
            }
        else:
            persona_serialized = _normalize_persona_spec(self.persona_cols)
        return {
            "regime_name": self.regime_name,
            "train_datasets": list(self.train_datasets),
            "sample_size_by_dataset": dict(self.sample_size_by_dataset),
            "val_datasets": list(self.val_datasets),
            "eval_every_by_validator": dict(self.eval_every_by_validator),
            "best_metric": self.best_metric,
            "best_mode": self.best_mode,
            "persona_cols": persona_serialized,
            "include_country": self.include_country,
            "epochs": self.epochs,
            "lr": self.lr,
            "lr_schedule": self.lr_schedule,
            "weight_decay": self.weight_decay,
            "grad_clip": self.grad_clip,
            "micro_chunk": (
                dict(self.micro_chunk) if isinstance(self.micro_chunk, Mapping) else int(self.micro_chunk)
            ),
            "gradient_checkpointing": self.gradient_checkpointing,
            "seed": self.seed,
            "lora_rank": self.lora_rank,
            "lora_alpha": self.lora_alpha,
        }
