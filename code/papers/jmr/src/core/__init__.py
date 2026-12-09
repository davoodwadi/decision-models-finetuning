"""Shared Layer-0 foundations: config, model state, disk caching, atomic runs, and progress bars."""

from __future__ import annotations

from src.core import runs
from src.core.cache import cache_file, dataframe_fingerprint, file_sha256, load_or_compute, source_fingerprint
from src.core.config import (
    COMPOSITE_SELECTION_METRICS,
    EXTRA_VALIDATOR_METRICS,
    FIXED_LORA_ALPHA,
    METRIC_NAMES,
    ONECYCLE_DIV_FACTOR,
    ONECYCLE_FINAL_DIV_FACTOR,
    ONECYCLE_PCT_START,
    PersonaColsSpec,
    TrainConfig,
    VALID_BEST_MODES,
    VALID_LR_SCHEDULES,
    VALID_SINGLE_VALIDATOR_METRICS,
)
from src.core.model_state import (
    assert_matches_shipped_adapter,
    assert_model_lora_config,
    build_kev_model,
    check_training_mode_restored,
    free_gpu,
    get_model_lora_config,
    model_device_str,
    reset_trainable,
    set_checkpointing,
    snapshot_trainable,
    sync_device,
)
from src.core.progress import (
    HtmlProgress,
    NullProgress,
    PROGRESS_FILL_STYLE,
    PROGRESS_INTERVAL_SEC,
    PROGRESS_TRACK_STYLE,
    format_duration,
)

__all__ = [
    "COMPOSITE_SELECTION_METRICS",
    "EXTRA_VALIDATOR_METRICS",
    "FIXED_LORA_ALPHA",
    "HtmlProgress",
    "METRIC_NAMES",
    "NullProgress",
    "ONECYCLE_DIV_FACTOR",
    "ONECYCLE_FINAL_DIV_FACTOR",
    "ONECYCLE_PCT_START",
    "PROGRESS_FILL_STYLE",
    "PROGRESS_INTERVAL_SEC",
    "PROGRESS_TRACK_STYLE",
    "PersonaColsSpec",
    "TrainConfig",
    "VALID_BEST_MODES",
    "VALID_LR_SCHEDULES",
    "VALID_SINGLE_VALIDATOR_METRICS",
    "assert_matches_shipped_adapter",
    "assert_model_lora_config",
    "build_kev_model",
    "cache_file",
    "check_training_mode_restored",
    "dataframe_fingerprint",
    "file_sha256",
    "format_duration",
    "free_gpu",
    "get_model_lora_config",
    "load_or_compute",
    "model_device_str",
    "reset_trainable",
    "runs",
    "set_checkpointing",
    "snapshot_trainable",
    "source_fingerprint",
    "sync_device",
]
