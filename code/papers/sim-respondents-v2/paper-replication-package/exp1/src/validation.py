"""Evaluation on the validation and test datasets, computing `ce`, `beta_mse`, and `norm_beta_mse`.

Two validators share the interface `.validate(model, progress_bar) -> (metrics, beta_df, norm_pw_df)`:
  - `PopulationValidator` (`"fused"`) merges the LoRA weights and runs the fused Qwen3.5 kernels and CUDA graphs over
    respondents grouped by state, which provides fast inference on a GPU;
  - `TrainingPathValidator` (`"training_path"`) runs the unmerged training forward pass in evaluation mode on the CPU
    or a GPU, which is used in the CPU unit tests and for verifying agreement between the two paths.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
import contextlib
import math
from pathlib import Path
import sys
import time

import numpy as np
import pandas as pd
import torch

import data.base
import data.persona_spec
import kev.cuda_graphs
import kev.fused_qwen35
import kev.shared_prefix
from data.base import (
    EVAL_GRAPH_LIMITS,
    _validate_graph_limits,
    build_long_records,
    fused_eval_context,
    group_eval_views,
    group_records_by_state,
    make_view,
    predict_probs_grouped,
)
from data.persona_spec import DEFAULT_SPEC_PATH

import src.items
import src.ols
import src.studies
from src.batching import split_into_chunks
from src.cache import dataframe_fingerprint, file_sha256, load_or_compute, source_fingerprint
from src.display import HtmlProgress, NullProgress, PROGRESS_INTERVAL_SEC
from src.model_state import free_gpu, reset_trainable
from src.ols import (
    METRIC_NAMES,
    build_population_eval,
    evaluate_predictions,
    iter_respondents,
)
from src.studies import Study

THIS_MODULE = sys.modules[__name__]
FORWARD_MODULES = (kev.shared_prefix, kev.fused_qwen35, kev.cuda_graphs)


def sync_device(device: str) -> None:
    """Synchronize CUDA kernels for accurate measurement of elapsed time; on the CPU, the function has no effect."""
    if device == "cuda":
        torch.cuda.synchronize()
    elif device != "cpu":
        raise ValueError(f"Unsupported device {device!r}; expected 'cuda' or 'cpu'")


def model_device_str(model) -> str:
    """Return the type of device (`'cuda'` or `'cpu'`) that holds the trainable parameters of the model."""
    trainable_params = list(model.trainable_parameters())
    if not trainable_params:
        raise ValueError("Model has zero trainable parameters")
    return trainable_params[0].device.type


def forward_chunk_logits(model, chunk: list[dict], device: str) -> torch.Tensor:
    """Run the KEV forward pass with a shared prefix on one micro-batch and return the flat option logits in float64."""
    encoded_batch = [item["enc"] for item in chunk]

    # Run the forward pass in bf16 on CUDA, as in training, and convert the option logits to float64 for the loss
    if device == "cuda":
        autocast_context = torch.autocast("cuda", dtype=torch.bfloat16)
    elif device == "cpu":
        autocast_context = contextlib.nullcontext()
    else:
        raise ValueError(f"Unsupported device {device!r}; expected 'cuda' or 'cpu'")
    with autocast_context:
        logits_per_item = model.forward(encoded_batch, shared_prefix=True)

    if len(logits_per_item) != len(chunk):
        raise ValueError(f"model.forward returned {len(logits_per_item)} items, expected {len(chunk)}")

    # Verify that the number of options of each question matches the OLS coding of the item before flattening
    flat_logit_parts: list[torch.Tensor] = []
    for item, item_logits in zip(chunk, logits_per_item, strict=True):
        observed_option_counts = [int(question_logits.shape[0]) for question_logits in item_logits]
        if observed_option_counts != item["num_options"]:
            raise ValueError(
                f"{item['caseid']}: logits option counts {observed_option_counts} != expected {item['num_options']}"
            )
        for question_logits in item_logits:
            flat_logit_parts.append(question_logits.to(dtype=torch.float64))
    return torch.cat(flat_logit_parts, dim=0)


def check_training_mode_restored(model, was_training: bool) -> None:
    """Verify that validation has left `model.training` and the flags of the trainable parameters unchanged."""
    if model.training != was_training:
        raise AssertionError(f"Expected model.training={was_training} after validation, got {model.training}")
    if any((not param.requires_grad) or param.numel() == 0 for param in model.trainable_parameters()):
        raise AssertionError("Trainable parameters were not cleanly restored after validation")


def _forward_modules() -> tuple:
    """Return the KEV forward and inference modules whose source enters the cache keys of the step-0 evaluations."""
    return FORWARD_MODULES


def uniform_null_ce(eval_ops: Mapping[str, object]) -> float:
    """Return the cross-entropy of a uniform choice, mean(ln(K_i)), across all tasks in `eval_ops`."""
    record_positions = eval_ops["record_positions"]
    if not record_positions:
        raise ValueError("eval_ops['record_positions'] must be non-empty")
    log_option_counts: list[float] = []
    for _, option_count in record_positions:
        if not isinstance(option_count, int) or isinstance(option_count, bool) or option_count < 2:
            raise ValueError(f"Expected task option_count >= 2 for uniform null CE, got {option_count!r}")
        log_option_counts.append(math.log(option_count))
    null_ce = float(np.mean(log_option_counts))
    if not math.isfinite(null_ce) or null_ce <= 0.0:
        raise ValueError(f"Uniform null CE must be finite and positive, got {null_ce!r}")
    return null_ce


class PopulationValidator:
    """Fused GPU evaluation of one dataset: inference grouped by state and the three evaluation metrics."""

    KIND = "fused"

    def __init__(
        self,
        study: Study,
        choice_df: pd.DataFrame,
        specs: Mapping,
        *,
        persona_cols: Sequence[str],
        include_country: bool = False,
        max_questions: int = 1024,
        max_chars: int = 1_000_000,
        graph_limits: Mapping[str, int] = EVAL_GRAPH_LIMITS,
    ) -> None:
        for budget_name, budget in (("max_questions", max_questions), ("max_chars", max_chars)):
            if not isinstance(budget, int) or isinstance(budget, bool) or budget < 1:
                raise ValueError(f"{budget_name} must be a positive integer, got {budget!r}")
        _validate_graph_limits(graph_limits)

        prep_start_time = time.perf_counter()
        self.name = study.name
        self.study = study
        self.persona_cols = tuple(persona_cols)
        self.include_country = bool(include_country)
        self.choice_fingerprint = dataframe_fingerprint(choice_df)
        self.max_questions = max_questions
        self.max_chars = max_chars
        self.graph_limits = dict(graph_limits)

        # 1. Combine all choice records that share the same rendered respondent state, for evaluation with a shared prefix
        long_records = build_long_records(
            choice_df,
            persona_cols=list(self.persona_cols),
            include_country=self.include_country,
            year=study.name,
        )
        self.bundle = group_records_by_state(
            long_records, view_fn=make_view, name=f"{self.name}_validation", valid=True
        )

        # 2. Extract and validate the index of the human choice of each record (used for the cross-entropy)
        self.human_choices: list[int] = []
        for record_index, record in enumerate(self.bundle["records"]):
            human_distribution = [float(value) for value in record["human_dist"]]
            if sorted(human_distribution) != [0.0] * (len(human_distribution) - 1) + [1.0]:
                raise ValueError(
                    f"{self.name} record {record_index}: expected one-hot human choice, got {human_distribution}"
                )
            self.human_choices.append(human_distribution.index(1.0))

        # 3. Compute the linear OLS operators, the uniform-choice entropy, and the positions of each record once at the outset
        self.eval_ops = build_population_eval(study, choice_df, specs, self.bundle["records"])
        self.null_ce = uniform_null_ce(self.eval_ops)
        self.prep_sec = time.perf_counter() - prep_start_time

    def describe(self) -> dict:
        """Return a summary of the size, batching, and preparation time of this validator."""
        return {
            "validator": self.name,
            "kind": self.KIND,
            "tasks": len(self.bundle["records"]),
            "null_ce": round(self.null_ce, 5),
            "packed_persona_states": len(self.bundle["packed_views"]),
            "persona_cols": len(self.persona_cols),
            "include_country": self.include_country,
            "regressions": ", ".join(self.eval_ops["specs"]),
            "max_questions": self.max_questions,
            "max_chars": self.max_chars,
            "graph_limits": ", ".join(f"{name}={value}" for name, value in self.graph_limits.items()),
            "prep_sec": round(self.prep_sec, 3),
        }

    @torch.no_grad()
    def validate(
        self,
        model,
        progress_bar: HtmlProgress | NullProgress | None = None,
    ) -> tuple[dict[str, float], pd.DataFrame, pd.DataFrame]:
        """Run fused inference grouped by state and return `(metrics, raw_betas_df, normalized_partworths_df)`."""
        active_bar = progress_bar if progress_bar is not None else NullProgress()
        num_batches = len(
            group_eval_views(
                self.bundle["packed_views"], max_questions=self.max_questions, max_chars=self.max_chars
            )
        )
        active_bar.set_description(f"validating {self.name} (fused)")
        active_bar.reset(total=num_batches)

        def on_batch_done(_done: int, total_batches: int) -> None:
            if total_batches != num_batches:
                raise ValueError(f"{self.name}: inference made {total_batches} batches, expected {num_batches}")
            active_bar.update(1)

        # Merge the LoRA adapters within fused_eval_context, evaluate all combined states, and then restore the training state
        torch.cuda.synchronize()
        eval_start_time = time.perf_counter()
        was_training = model.training
        model.eval()
        free_gpu()
        try:
            with torch.autocast("cuda", dtype=torch.bfloat16), fused_eval_context(
                model, eval_dtype=torch.bfloat16, graph_limits=self.graph_limits
            ):
                predictions, inference_stats = predict_probs_grouped(
                    model,
                    self.bundle,
                    max_questions=self.max_questions,
                    max_chars=self.max_chars,
                    show_progress=False,
                    return_stats=True,
                    progress_fn=on_batch_done,
                )
        finally:
            if was_training:
                model.train()
            free_gpu()
        check_training_mode_restored(model, was_training)

        core_metrics, beta_df, normalized_partworths_table = evaluate_predictions(
            self.eval_ops, predictions, self.human_choices
        )
        eval_wall_sec = time.perf_counter() - eval_start_time
        metrics = {
            **core_metrics,
            "eval_prep_sec": float(inference_stats["prep_sec"]),
            "eval_gpu_sec": float(inference_stats["gpu_sec"]),
            "eval_wall_sec": eval_wall_sec,
            "eval_ms_per_task": (eval_wall_sec * 1000.0) / len(predictions),
        }
        return metrics, beta_df, normalized_partworths_table


class TrainingPathValidator:
    """Evaluation of one dataset through `model.forward(..., shared_prefix=True)` in evaluation mode, on the CPU or a GPU."""

    KIND = "training_path"

    def __init__(
        self,
        study: Study,
        choice_df: pd.DataFrame,
        specs: Mapping,
        items: list[dict],
        *,
        persona_cols: Sequence[str],
        include_country: bool = False,
        eval_chunk: int = 32,
    ) -> None:
        if not isinstance(eval_chunk, int) or isinstance(eval_chunk, bool) or eval_chunk < 1:
            raise ValueError(f"eval_chunk must be a positive integer, got {eval_chunk!r}")

        prep_start_time = time.perf_counter()
        self.name = study.name
        self.study = study
        self.persona_cols = tuple(persona_cols)
        self.include_country = bool(include_country)
        self.choice_fingerprint = dataframe_fingerprint(choice_df)
        self.items = items
        self.eval_chunk = eval_chunk

        # 1. Verify that the tokenized items match the rows of choice_df in the order of respondents and tasks
        expected_row_keys = []
        task_records = []
        for caseid, respondent_df in iter_respondents(choice_df):
            for qid in respondent_df["qid"]:
                expected_row_keys.append((caseid, [str(qid)]))
                task_records.append({"CASEID": caseid, "qid": str(qid)})
        actual_item_keys = [(item["caseid"], item["qids"]) for item in items]
        if actual_item_keys != expected_row_keys:
            raise ValueError(f"{self.name}: items are not this study's rows in respondent order")
        for item in items:
            if item["dataset"] != self.name:
                raise ValueError(f"{self.name}: got an item from dataset {item['dataset']!r}")

        # 2. Extract the chosen option indices from the one-hot targets and compute the OLS operators for the full sample
        self.human_choices: list[int] = []
        for item in items:
            for task_one_hot in torch.split(item["y_flat"], item["num_options"]):
                self.human_choices.append(int(torch.argmax(task_one_hot)))

        self.eval_ops = build_population_eval(study, choice_df, specs, task_records)
        self.null_ce = uniform_null_ce(self.eval_ops)
        self.prep_sec = time.perf_counter() - prep_start_time

    def describe(self) -> dict:
        """Return a summary of the size and the micro-batching of this validator."""
        return {
            "validator": self.name,
            "kind": self.KIND,
            "tasks": len(self.human_choices),
            "null_ce": round(self.null_ce, 5),
            "items (rows)": len(self.items),
            "persona_cols": len(self.persona_cols),
            "include_country": self.include_country,
            "regressions": ", ".join(self.eval_ops["specs"]),
            "eval_chunk": self.eval_chunk,
            "prep_sec": round(self.prep_sec, 3),
        }

    @torch.no_grad()
    def validate(
        self,
        model,
        progress_bar: HtmlProgress | NullProgress | None = None,
    ) -> tuple[dict[str, float], pd.DataFrame, pd.DataFrame]:
        """Run the unmerged forward pass with a shared prefix over all items and compute all evaluation metrics."""
        active_bar = progress_bar if progress_bar is not None else NullProgress()
        device = model_device_str(model)
        sync_device(device)
        eval_start_time = time.perf_counter()
        was_training = model.training
        model.eval()
        predictions: list[np.ndarray] = []
        item_chunks = split_into_chunks(self.items, self.eval_chunk)
        active_bar.set_description(f"validating {self.name} (training path)")
        active_bar.reset(total=len(item_chunks))
        try:
            for chunk in item_chunks:
                flat_logits = forward_chunk_logits(model, chunk, device)
                chunk_option_counts: list[int] = []
                for item in chunk:
                    chunk_option_counts.extend(item["num_options"])
                for task_logits in torch.split(flat_logits, chunk_option_counts):
                    predictions.append(torch.softmax(task_logits, dim=-1).cpu().numpy())
                active_bar.update(1)
            sync_device(device)
        finally:
            if was_training:
                model.train()
            free_gpu()
        gpu_sec = time.perf_counter() - eval_start_time
        check_training_mode_restored(model, was_training)

        core_metrics, beta_df, normalized_partworths_table = evaluate_predictions(
            self.eval_ops, predictions, self.human_choices
        )
        eval_wall_sec = time.perf_counter() - eval_start_time
        metrics = {
            **core_metrics,
            "eval_prep_sec": 0.0,
            "eval_gpu_sec": gpu_sec,
            "eval_wall_sec": eval_wall_sec,
            "eval_ms_per_task": (eval_wall_sec * 1000.0) / len(predictions),
        }
        return metrics, beta_df, normalized_partworths_table


def validate_all(
    model,
    validators: Mapping[str, PopulationValidator | TrainingPathValidator],
    progress_bar: HtmlProgress | NullProgress | None = None,
) -> dict[str, tuple[dict[str, float], pd.DataFrame, pd.DataFrame]]:
    """Run each validator in `validators` in turn and return a mapping of the validation results."""
    return {name: validator.validate(model, progress_bar) for name, validator in validators.items()}


def validate_all_cached(
    model,
    validators: Mapping[str, PopulationValidator | TrainingPathValidator],
    init_snapshot: dict[str, torch.Tensor],
    model_key: dict,
    cache_dir: Path,
    *,
    show_progress: bool = True,
) -> tuple[dict[str, tuple[dict[str, float], pd.DataFrame, pd.DataFrame]], pd.DataFrame]:
    """Evaluation of the off-the-shelf model at step 0, stored atomically for each validator."""
    # Reset to the initial off-the-shelf state, so that the stored entries never reflect trained weights
    reset_trainable(model, init_snapshot)
    results: dict[str, tuple[dict[str, float], pd.DataFrame, pd.DataFrame]] = {}
    report_rows = []
    persona_spec_sha256 = file_sha256(DEFAULT_SPEC_PATH)
    progress_bar = (
        HtmlProgress(
            total=0,
            initial=0,
            description="step-0 validation (waiting)",
            unit="batch",
            min_interval_sec=PROGRESS_INTERVAL_SEC,
        )
        if show_progress
        else NullProgress()
    )

    for validator_name, validator in validators.items():
        # The cache key includes every module that affects tokenization, the forward pass, or the OLS evaluation
        code_modules = [
            src.studies,
            src.ols,
            THIS_MODULE,
            *src.items.encoding_modules(),
            *_forward_modules(),
        ]
        if validator.KIND == "training_path":
            code_modules.append(src.items)
        cache_key = {
            "kind": "exp1_step0_validation",
            "validator": validator_name,
            "validator_kind": validator.KIND,
            "model": model_key,
            "tokenizer": str(model.tok.name_or_path),
            "option_isolation": bool(model.encoder.option_isolation),
            "persona_cols": list(validator.persona_cols),
            "include_country": bool(validator.include_country),
            "persona_spec_sha256": persona_spec_sha256,
            "choice_rows": validator.choice_fingerprint,
            "code": source_fingerprint(*code_modules),
        }

        def _compute(target_validator=validator):
            return target_validator.validate(model, progress_bar)

        results[validator_name], loaded_from_cache = load_or_compute(
            cache_dir, f"step0_{validator_name}", cache_key, _compute
        )
        report_rows.append({"validator": validator_name, "source": "cache" if loaded_from_cache else "computed"})
    progress_bar.set_description("step-0 validation (done)")
    progress_bar.close()
    return results, pd.DataFrame(report_rows).set_index("validator")


def validation_metrics_frame(
    validation: Mapping[str, tuple[dict[str, float], pd.DataFrame, pd.DataFrame]],
) -> pd.DataFrame:
    """Return a summary table with the metrics as rows and the datasets as columns."""
    ordered_metric_keys = [*METRIC_NAMES, "eval_wall_sec", "eval_ms_per_task"]
    columns = {}
    for dataset_name, (metrics, _, _) in validation.items():
        columns[dataset_name] = pd.Series(
            {metric_key: metrics[metric_key] for metric_key in ordered_metric_keys if metric_key in metrics}
        )
    return pd.DataFrame(columns)
