"""Configuration of Experiment 1 and specification of its three training regimes."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Literal

from src.ols import PRIMARY_METRIC_NAMES
from src.studies import PersonaColsSpec

VALID_LR_SCHEDULES: tuple[str, ...] = ("onecycle", "constant")
VALID_BEST_MODES: tuple[str, ...] = ("min", "max")
VALID_SELECTION_METRICS: tuple[str, ...] = PRIMARY_METRIC_NAMES
VALID_SINGLE_VALIDATOR_METRICS: tuple[str, ...] = (*PRIMARY_METRIC_NAMES, "ce_over_null")
COMPOSITE_SELECTION_METRICS: tuple[str, ...] = ("val/ce_over_null",)

# Shape of the OneCycleLR schedule (the same for all runs; only the peak learning rate varies)
ONECYCLE_PCT_START = 0.1
ONECYCLE_DIV_FACTOR = 25.0
ONECYCLE_FINAL_DIV_FACTOR = 1e4

# Berke et al. (2023) is divided into its four vendor tasks, so that every mini-batch contains a single vendor
BERKE_TASK_PIECES: tuple[str, ...] = (
    "berke2023/delivery_choice_v0",
    "berke2023/delivery_choice_v1",
    "berke2023/delivery_choice_v2",
    "berke2023/delivery_choice_v3",
)

REGIME_TRAIN_DATASETS: dict[str, tuple[str, ...]] = {
    "electricity": ("wu2025",),
    "drones": BERKE_TASK_PIECES,
    "drones_electricity": ("wu2025", *BERKE_TASK_PIECES),
}

REGIME_LABELS: dict[str, str] = {
    "electricity": "Electricity",
    "drones": "Drones",
    "drones_electricity": "Drones + Electricity",
}

DEFAULT_SAMPLE_SIZE = 40
DEFAULT_VAL_DATASETS: tuple[str, ...] = ("kriner2026", "forsythe2023")
DEFAULT_EVAL_EVERY = 128
# Common validation interval for all regimes, chosen to give approximately 7 to 11 evaluations per epoch
DEFAULT_EVAL_EVERY_BY_REGIME: dict[str, int] = {
    "electricity": 64,
    "drones": 128,
    "drones_electricity": 128,
}
DEFAULT_BEST_METRIC = "val/ce_over_null"

# The LoRA alpha is fixed across ranks, so that the scaling s = alpha / r offsets the approximately linear growth of
# AdamW updates with the rank (s = 2 at r = 64, s = 1 at r = 128, and s = 0.5 at r = 256), unlike the convention alpha = 2r.
DEFAULT_LORA_RANK = 64
FIXED_LORA_ALPHA = 128


def _normalize_persona_spec(spec: PersonaColsSpec) -> str | list[str]:
    """Convert an attribute specification (`'all'`, `'core'`, `'none'`, or an explicit sequence of columns) to a JSON-compatible form."""
    if isinstance(spec, str):
        return spec
    return [str(column_name) for column_name in spec]


@dataclass(frozen=True)
class Exp1TrainConfig:
    """Validated hyperparameters and regime of one training run of Experiment 1."""

    regime_name: str
    train_datasets: tuple[str, ...]
    sample_size_by_dataset: dict[str, int]
    val_datasets: tuple[str, ...] = DEFAULT_VAL_DATASETS
    eval_every_by_validator: dict[str, int] | None = None
    best_metric: str = DEFAULT_BEST_METRIC
    best_mode: Literal["min", "max"] = "min"
    persona_cols: PersonaColsSpec | Mapping[str, PersonaColsSpec] = "all"
    include_country: bool = False
    epochs: int = 3
    lr: float = 5e-6
    lr_schedule: Literal["onecycle", "constant"] = "onecycle"
    weight_decay: float = 0.01
    grad_clip: float = 1.0
    micro_chunk: int | Mapping[str, int] = 8
    gradient_checkpointing: bool = False
    seed: int = 42
    lora_rank: int = DEFAULT_LORA_RANK
    lora_alpha: int = FIXED_LORA_ALPHA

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
        for ds, size in self.sample_size_by_dataset.items():
            if not isinstance(size, int) or isinstance(size, bool) or size < 1:
                raise ValueError(f"sample_size_by_dataset[{ds!r}] must be a positive int, got {size!r}")

        if not self.val_datasets:
            raise ValueError("val_datasets must be non-empty")
        if len(set(self.val_datasets)) != len(self.val_datasets):
            raise ValueError(f"val_datasets contains duplicates: {self.val_datasets}")

        if self.eval_every_by_validator is None:
            object.__setattr__(
                self, "eval_every_by_validator", {name: DEFAULT_EVAL_EVERY for name in self.val_datasets}
            )
        if set(self.eval_every_by_validator) != set(self.val_datasets):
            raise ValueError(
                f"eval_every_by_validator keys {sorted(self.eval_every_by_validator)} != "
                f"val_datasets {sorted(self.val_datasets)}"
            )
        for name, interval in self.eval_every_by_validator.items():
            if not isinstance(interval, int) or isinstance(interval, bool) or interval < 1:
                raise ValueError(f"eval_every_by_validator[{name!r}] must be a positive int, got {interval!r}")

        # Checkpoint selection uses either a supported composite metric, which requires the same validation interval for all
        # validation datasets, or a metric of the form '<validator>/<metric>' for one configured validation dataset.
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
            val_name, metric_name = self.best_metric.split("/", 1)
            if val_name not in self.val_datasets:
                raise ValueError(
                    f"best_metric validator {val_name!r} is not in val_datasets {self.val_datasets}"
                )
            if metric_name not in VALID_SINGLE_VALIDATOR_METRICS:
                raise ValueError(
                    f"best_metric suffix {metric_name!r} must be one of {VALID_SINGLE_VALIDATOR_METRICS}"
                )
        if self.best_mode not in VALID_BEST_MODES:
            raise ValueError(f"best_mode must be one of {VALID_BEST_MODES}, got {self.best_mode!r}")

        if not isinstance(self.include_country, bool):
            raise TypeError(f"include_country must be bool, got {self.include_country!r}")
        if not isinstance(self.epochs, int) or isinstance(self.epochs, bool) or self.epochs < 1:
            raise ValueError(f"epochs must be a positive int, got {self.epochs!r}")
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
            for ds, chunk_size in self.micro_chunk.items():
                if not isinstance(chunk_size, int) or isinstance(chunk_size, bool) or chunk_size < 1:
                    raise ValueError(
                        f"micro_chunk[{ds!r}] must be a positive int, got {chunk_size!r}"
                    )
                validated_chunks[str(ds)] = int(chunk_size)
            object.__setattr__(self, "micro_chunk", validated_chunks)
        elif not isinstance(self.micro_chunk, int) or isinstance(self.micro_chunk, bool) or self.micro_chunk < 1:
            raise ValueError(f"micro_chunk must be a positive int or per-dataset mapping, got {self.micro_chunk!r}")
        if not isinstance(self.gradient_checkpointing, bool):
            raise TypeError(f"gradient_checkpointing must be bool, got {self.gradient_checkpointing!r}")
        if not isinstance(self.seed, int) or isinstance(self.seed, bool):
            raise TypeError(f"seed must be int, got {self.seed!r}")
        if not isinstance(self.lora_rank, int) or isinstance(self.lora_rank, bool) or self.lora_rank < 1:
            raise ValueError(f"lora_rank must be a positive int, got {self.lora_rank!r}")
        if not isinstance(self.lora_alpha, int) or isinstance(self.lora_alpha, bool) or self.lora_alpha < 1:
            raise ValueError(f"lora_alpha must be a positive int, got {self.lora_alpha!r}")

    def micro_chunk_for(self, dataset_name: str) -> int:
        """Return the micro-batch size for `dataset_name`, given either a single value or a mapping by dataset."""
        if isinstance(self.micro_chunk, Mapping):
            if dataset_name not in self.micro_chunk:
                raise KeyError(
                    f"Per-dataset micro_chunk dict is missing {dataset_name!r}; keys are {sorted(self.micro_chunk)}"
                )
            return int(self.micro_chunk[dataset_name])
        return int(self.micro_chunk)

    def persona_spec_for(self, study_name: str) -> PersonaColsSpec:
        """Return the configured use of respondent attributes (`'none'`, `'shared'`, `'all'`, `'core'`, or an explicit sequence) for `study_name`."""
        if isinstance(self.persona_cols, Mapping):
            if study_name not in self.persona_cols:
                raise KeyError(
                    f"Per-study persona_cols dict is missing entry for {study_name!r}; "
                    f"keys are {sorted(self.persona_cols)}"
                )
            return self.persona_cols[study_name]
        return self.persona_cols

    def as_dict(self) -> dict:
        if isinstance(self.persona_cols, Mapping):
            persona_serialized: object = {
                str(k): _normalize_persona_spec(v) for k, v in sorted(self.persona_cols.items())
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


def build_regime_config(
    regime_name: str,
    *,
    sample_size: int = DEFAULT_SAMPLE_SIZE,
    val_datasets: Sequence[str] = DEFAULT_VAL_DATASETS,
    eval_every: int | Mapping[str, int] | None = None,
    best_metric: str = DEFAULT_BEST_METRIC,
    best_mode: Literal["min", "max"] = "min",
    persona_cols: PersonaColsSpec | Mapping[str, PersonaColsSpec] = "all",
    include_country: bool = False,
    epochs: int = 3,
    lr: float = 5e-6,
    lr_schedule: Literal["onecycle", "constant"] = "onecycle",
    weight_decay: float = 0.01,
    grad_clip: float = 1.0,
    micro_chunk: int | Mapping[str, int] = 8,
    gradient_checkpointing: bool = False,
    seed: int = 42,
    lora_rank: int = DEFAULT_LORA_RANK,
    lora_alpha: int = FIXED_LORA_ALPHA,
) -> Exp1TrainConfig:
    """Build a validated `Exp1TrainConfig` for one of the three regimes of the paper (`electricity`, `drones`, `drones_electricity`)."""
    if regime_name not in REGIME_TRAIN_DATASETS:
        raise KeyError(
            f"Unknown Experiment 1 regime {regime_name!r}; expected one of {sorted(REGIME_TRAIN_DATASETS)}"
        )
    train_datasets = REGIME_TRAIN_DATASETS[regime_name]
    val_tuple = tuple(val_datasets)
    if eval_every is None:
        regime_cadence = DEFAULT_EVAL_EVERY_BY_REGIME[regime_name]
        eval_every_map = {name: regime_cadence for name in val_tuple}
    elif isinstance(eval_every, Mapping):
        eval_every_map = {str(k): int(v) for k, v in eval_every.items()}
    else:
        eval_every_map = {name: int(eval_every) for name in val_tuple}
    return Exp1TrainConfig(
        regime_name=regime_name,
        train_datasets=train_datasets,
        sample_size_by_dataset={ds: int(sample_size) for ds in train_datasets},
        val_datasets=val_tuple,
        eval_every_by_validator=eval_every_map,
        best_metric=best_metric,
        best_mode=best_mode,
        persona_cols=persona_cols,
        include_country=include_country,
        epochs=epochs,
        lr=lr,
        lr_schedule=lr_schedule,
        weight_decay=weight_decay,
        grad_clip=grad_clip,
        micro_chunk=micro_chunk,
        gradient_checkpointing=gradient_checkpointing,
        seed=seed,
        lora_rank=lora_rank,
        lora_alpha=lora_alpha,
    )
