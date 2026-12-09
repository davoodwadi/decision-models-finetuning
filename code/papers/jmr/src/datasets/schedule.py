"""Explicit DataFrame training schedules: what a schedule DataFrame lists is exactly what the trainer trains on.

A run is driven by up to two pandas DataFrames that a notebook can build, inspect, and edit:

* **Stream A** (`stream_a_df`): one row per training example, in training order.
  Columns `step` (1-based optimizer step), `epoch` (optional, defaults to 1), `dataset`, `question` (the qid
  without its `"{dataset}:"` prefix), `respondent_id` (`str(item["caseid"])`), and `k` (number of persona traits
  shown: an int >= 1 or `"full"`). Rows of one step form that step's mini-batch, in row order.
* **Stream B** (`stream_b_df`, `het_r2` only): one row per `(question, attribute)` `R2_het` block per step.
  Columns `step`, `dataset`, `question`, `attribute`. Its steps must match Stream A exactly.

This module (layer `datasets`) validates and compiles Stream A, validates Stream B's structure, hashes and
canonicalizes both, and builds Stream A DataFrames. Stream B builders and the block lookup live in
`src.losses.het_r2.schedule`, because they need `HetR2Table`s.

The only randomness left at training time is inside collation (`collate_stream_a_step`): for each row, which
`k` of the respondent's traits are shown and the persona prompt order, both drawn from the trainer's RNG.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
import hashlib
import random

import numpy as np
import pandas as pd

from src.core.config import TrainConfig
from src.datasets.batching import (
    balanced_chunk_sizes,
    build_mixed_question_balanced_epoch_samples,
    build_question_grouped_epoch_samples,
    validate_rows_per_question,
)
from src.datasets.marginals import MarginalLookup, augment_item_with_marginal, validate_k_schedule

STREAM_A_COLUMNS: tuple[str, ...] = ("step", "epoch", "dataset", "question", "respondent_id", "k")
STREAM_A_REQUIRED_COLUMNS: tuple[str, ...] = ("step", "dataset", "question", "respondent_id", "k")
STREAM_B_COLUMNS: tuple[str, ...] = ("step", "dataset", "question", "attribute")

KValue = int | str


# ---------------------------------------------------------------- question names and the item index


def question_short_name(dataset_name: str, qid: str) -> str:
    """Return `qid` without its `"{dataset_name}:"` prefix (the `question` column of schedule DataFrames)."""
    prefix = f"{dataset_name}:"
    if not qid.startswith(prefix):
        raise ValueError(f"qid {qid!r} does not start with {prefix!r}")
    return qid[len(prefix) :]


def qualified_qid(dataset_name: str, question: str) -> str:
    """Inverse of `question_short_name`: the full `"{dataset}:{question}"` qid."""
    return f"{dataset_name}:{question}"


def _single_qid(item: Mapping[str, object]) -> str:
    """The one qid of a single-question training item."""
    qids = item["qids"]
    if len(qids) != 1:
        raise ValueError(f"Expected a single-question item, got qids={qids!r}")
    return str(qids[0])


@dataclass(frozen=True)
class ScheduleIndex:
    """Lookup `(dataset, question, respondent_id) -> item` over the training items, built once per run.

    `respondent_id` is `str(item["caseid"])`. Every key must be unique, so a schedule row names exactly one item.
    """

    items_by_key: Mapping[tuple[str, str, str], dict]

    @classmethod
    def from_items(cls, items_by_dataset: Mapping[str, Sequence[dict]]) -> ScheduleIndex:
        """Index every item of every dataset, failing fast on dataset mismatches or duplicate keys."""
        items_by_key: dict[tuple[str, str, str], dict] = {}
        for dataset_name, dataset_items in items_by_dataset.items():
            for item in dataset_items:
                if item["dataset"] != dataset_name:
                    raise ValueError(f"Item dataset {item['dataset']!r} listed under {dataset_name!r}")
                key = (dataset_name, question_short_name(dataset_name, _single_qid(item)), str(item["caseid"]))
                if key in items_by_key:
                    raise ValueError(f"Duplicate (dataset, question, respondent_id) training item {key!r}")
                items_by_key[key] = item
        if not items_by_key:
            raise ValueError("items_by_dataset holds no items")
        return cls(items_by_key=items_by_key)

    def item(self, dataset_name: str, question: str, respondent_id: str) -> dict:
        """Return the item for one schedule row, raising `KeyError` if no such training item exists."""
        key = (dataset_name, question, respondent_id)
        if key not in self.items_by_key:
            raise KeyError(f"No training item for (dataset, question, respondent_id)={key!r}")
        return self.items_by_key[key]


def base_rows_df(items_by_dataset: Mapping[str, Sequence[dict]]) -> pd.DataFrame:
    """Every training item as one row `(dataset, question, respondent_id)`, in `items_by_dataset` order.

    A convenient starting point for hand-made schedules: filter, sample, or reorder these rows in pandas, then add
    `step` and `k` columns.
    """
    rows = [
        (dataset_name, question_short_name(dataset_name, _single_qid(item)), str(item["caseid"]))
        for dataset_name, dataset_items in items_by_dataset.items()
        for item in dataset_items
    ]
    return pd.DataFrame(rows, columns=["dataset", "question", "respondent_id"])


def assign_k(
    rows_df: pd.DataFrame,
    *,
    k_schedule: Sequence[KValue],
    seed: int,
) -> pd.DataFrame:
    """Attach a `k` column drawn from `k_schedule` to an unshuffled `(dataset, question, respondent_id)` DataFrame."""
    required = ("dataset", "question", "respondent_id")
    _require_columns(rows_df, required, required, "rows_df")
    if isinstance(seed, bool) or not isinstance(seed, int):
        raise TypeError(f"seed must be an int, got {seed!r}")
    schedule = validate_k_schedule(k_schedule)
    rng = random.Random(seed)
    out = rows_df.loc[:, list(required)].reset_index(drop=True).copy()
    out["k"] = pd.Series([rng.choice(schedule) for _ in range(len(out))], dtype=object)
    return out


def assign_steps(
    rows_df: pd.DataFrame,
    *,
    sample_size: int | Mapping[str, int],
    epoch: int = 1,
    interleave_datasets_seed: int | None = None,
) -> pd.DataFrame:
    """Cut an ordered `(dataset, question, respondent_id, k)` DataFrame into balanced pure-dataset steps `1..T`.

    Within each dataset, rows stay in their exact input order and are partitioned using `balanced_chunk_sizes`
    so every batch is near `sample_size` and never mixes datasets. When multiple datasets are present, pass
    `interleave_datasets_seed` to shuffle batch order across datasets; single-dataset inputs keep exact row order.
    """
    required = ("dataset", "question", "respondent_id", "k")
    _require_columns(rows_df, required, required, "rows_df")
    if isinstance(epoch, bool) or not isinstance(epoch, int) or epoch < 1:
        raise ValueError(f"epoch must be an int >= 1, got {epoch!r}")
    if interleave_datasets_seed is not None and (
        isinstance(interleave_datasets_seed, bool) or not isinstance(interleave_datasets_seed, int)
    ):
        raise TypeError(f"interleave_datasets_seed must be an int or None, got {interleave_datasets_seed!r}")

    work = rows_df.loc[:, list(required)].reset_index(drop=True)
    datasets = _str_column(work, "dataset", "rows_df")
    dataset_order = list(dict.fromkeys(datasets.tolist()))

    # Partition each dataset's rows into balanced pure-dataset slices in exact input order
    batch_frames: list[pd.DataFrame] = []
    for dataset_name in dataset_order:
        if isinstance(sample_size, Mapping):
            if dataset_name not in sample_size:
                raise KeyError(f"sample_size mapping missing dataset {dataset_name!r}")
            target_size = sample_size[dataset_name]
        else:
            target_size = sample_size
        if isinstance(target_size, bool) or not isinstance(target_size, int) or target_size < 1:
            raise ValueError(f"sample_size for {dataset_name!r} must be an int >= 1, got {target_size!r}")

        ds_frame = work.loc[datasets == dataset_name]
        start = 0
        for chunk_len in balanced_chunk_sizes(len(ds_frame), target_size):
            batch_frames.append(ds_frame.iloc[start : start + chunk_len])
            start += chunk_len

    if interleave_datasets_seed is not None and len(dataset_order) > 1:
        random.Random(interleave_datasets_seed).shuffle(batch_frames)

    step_numbers = np.concatenate(
        [np.full(len(batch), step_idx, dtype=np.int64) for step_idx, batch in enumerate(batch_frames, start=1)]
    )
    out = pd.concat(batch_frames, ignore_index=True)
    out.insert(0, "epoch", np.full(len(out), epoch, dtype=np.int64))
    out.insert(0, "step", step_numbers)
    out["k"] = out["k"].astype(object)
    return out.loc[:, list(STREAM_A_COLUMNS)]


# ---------------------------------------------------------------- shared column validation


def _require_columns(frame: pd.DataFrame, required: Sequence[str], allowed: Sequence[str], name: str) -> None:
    """Require every `required` column, allow only `allowed` columns, and forbid missing values."""
    if not isinstance(frame, pd.DataFrame):
        raise TypeError(f"{name} must be a pandas DataFrame, got {type(frame).__name__}")
    missing = [col for col in required if col not in frame.columns]
    if missing:
        raise KeyError(f"{name} is missing required columns {missing}; has {list(frame.columns)}")
    unexpected = [col for col in frame.columns if col not in allowed]
    if unexpected:
        raise KeyError(f"{name} has unexpected columns {unexpected}; allowed columns are {list(allowed)}")
    if frame.empty:
        raise ValueError(f"{name} has no rows")
    null_counts = frame.isna().sum()
    if bool((null_counts > 0).any()):
        raise ValueError(f"{name} has missing values: {null_counts[null_counts > 0].to_dict()}")


def _int_column(frame: pd.DataFrame, column: str, name: str) -> np.ndarray:
    """Return `frame[column]` as int64, requiring an integer (not bool) dtype."""
    series = frame[column]
    if pd.api.types.is_bool_dtype(series) or not pd.api.types.is_integer_dtype(series):
        raise TypeError(f"{name}.{column} must have an integer dtype, got {series.dtype}")
    return series.to_numpy(dtype=np.int64)


def _str_column(frame: pd.DataFrame, column: str, name: str) -> np.ndarray:
    """Return `frame[column]` as an object array, requiring every value to be a non-empty `str`."""
    values = frame[column].to_numpy(dtype=object)
    bad = [value for value in pd.unique(values) if not isinstance(value, str) or not value]
    if bad:
        raise TypeError(f"{name}.{column} must hold non-empty strings; found {bad[:5]!r}")
    return values


def _step_boundaries(steps: np.ndarray, name: str) -> np.ndarray:
    """Validate that `steps` is sorted and covers exactly 1..T; return each step's first row index (plus `len`)."""
    if int(steps[0]) != 1:
        raise ValueError(f"{name}.step must start at 1, got {int(steps[0])}")
    step_diffs = np.diff(steps)
    if bool((step_diffs < 0).any()):
        first_bad = int(np.flatnonzero(step_diffs < 0)[0]) + 1
        raise ValueError(f"{name} rows must be sorted by step; row {first_bad} goes back to step {int(steps[first_bad])}")
    if bool((step_diffs > 1).any()):
        first_gap = int(np.flatnonzero(step_diffs > 1)[0])
        raise ValueError(f"{name}.step is not contiguous: step {int(steps[first_gap])} is followed by {int(steps[first_gap + 1])}")
    return np.concatenate([[0], np.flatnonzero(step_diffs) + 1, [len(steps)]])


def _constant_within_steps(values: np.ndarray, boundaries: np.ndarray, column: str, name: str) -> list:
    """Require `values` to be constant inside every step; return the per-step value."""
    per_step = []
    for step_idx in range(len(boundaries) - 1):
        start, end = int(boundaries[step_idx]), int(boundaries[step_idx + 1])
        step_values = pd.unique(values[start:end])
        if len(step_values) != 1:
            raise ValueError(f"{name} step {step_idx + 1} mixes several {column} values: {list(step_values)}")
        per_step.append(step_values[0])
    return per_step


def canonical_k(value: object) -> KValue:
    """Return a schedule `k` as a plain `int >= 1` or `"full"`, raising on anything else (bools, floats, ...)."""
    if isinstance(value, str):
        if value != "full":
            raise ValueError(f"k must be an int >= 1 or 'full', got {value!r}")
        return value
    if isinstance(value, (bool, np.bool_)) or not isinstance(value, (int, np.integer)) or int(value) < 1:
        raise ValueError(f"k must be an int >= 1 or 'full', got {value!r}")
    return int(value)


# ---------------------------------------------------------------- Stream A


@dataclass(frozen=True)
class CompiledStreamAStep:
    """One optimizer step of a compiled Stream A schedule (no DataFrame access at training time)."""

    step: int
    epoch: int
    dataset: str
    items: tuple[dict, ...]
    ks: tuple[KValue, ...]


@dataclass(frozen=True)
class CompiledStreamA:
    """A validated Stream A schedule compiled to per-step item tuples, with its canonical frame and hash."""

    steps: tuple[CompiledStreamAStep, ...]
    canonical_frame: pd.DataFrame
    sha256: str

    @property
    def total_steps(self) -> int:
        return len(self.steps)

    @property
    def total_rows(self) -> int:
        return int(len(self.canonical_frame))

    @property
    def num_epochs(self) -> int:
        return int(self.steps[-1].epoch)

    @property
    def datasets(self) -> frozenset[str]:
        return frozenset(step.dataset for step in self.steps)

    @property
    def k_values(self) -> frozenset[KValue]:
        return frozenset(k for step in self.steps for k in step.ks)

    def steps_in_epoch(self, epoch: int) -> int:
        """Number of optimizer steps scheduled in `epoch`."""
        count = sum(1 for step in self.steps if step.epoch == epoch)
        if count == 0:
            raise ValueError(f"Epoch {epoch} has no steps (schedule has epochs 1..{self.num_epochs})")
        return count


def canonical_stream_a_frame(stream_a_df: pd.DataFrame) -> pd.DataFrame:
    """Validate Stream A's columns and values and return it in canonical form.

    Canonical form: columns `STREAM_A_COLUMNS` in that order (`epoch` filled with 1 when omitted), `step` / `epoch`
    as int64, string `dataset` / `question` / `respondent_id`, and `k` as strings (`"1"`, `"2"`, ..., `"full"`) so the
    frame hashes and stores in Parquet unambiguously. Step structure is checked by `validate_and_compile_stream_a`.
    """
    name = "stream_a_df"
    _require_columns(stream_a_df, STREAM_A_REQUIRED_COLUMNS, STREAM_A_COLUMNS, name)
    steps = _int_column(stream_a_df, "step", name)
    if "epoch" in stream_a_df.columns:
        epochs = _int_column(stream_a_df, "epoch", name)
    else:
        epochs = np.ones(len(stream_a_df), dtype=np.int64)
    k_strings = {value: str(canonical_k(value)) for value in pd.unique(stream_a_df["k"].to_numpy(dtype=object))}
    return pd.DataFrame(
        {
            "step": steps,
            "epoch": epochs,
            "dataset": _str_column(stream_a_df, "dataset", name),
            "question": _str_column(stream_a_df, "question", name),
            "respondent_id": _str_column(stream_a_df, "respondent_id", name),
            "k": stream_a_df["k"].map(k_strings).to_numpy(dtype=object),
        }
    )


def stream_a_frame_from_canonical(canonical_frame: pd.DataFrame) -> pd.DataFrame:
    """Turn a canonical (e.g. Parquet-loaded) Stream A frame back into user form, with `k` as ints or `"full"`."""
    user_frame = canonical_frame.loc[:, list(STREAM_A_COLUMNS)].copy()
    user_frame["k"] = [value if value == "full" else int(value) for value in user_frame["k"]]
    return user_frame


def validate_and_compile_stream_a(stream_a_df: pd.DataFrame, index: ScheduleIndex) -> CompiledStreamA:
    """Validate every Stream A invariant up front and compile per-step `(epoch, dataset, items, ks)` tuples.

    Checks: required columns and no missing values; integer `step` sorted and contiguous over `1..T`; every step
    within one `dataset` and one `epoch`; epochs non-decreasing and contiguous from 1; every row names an existing
    training item; every `k` is an int >= 1 or `"full"`. A respondent may appear several times (a hand-made schedule
    may repeat rows on purpose).
    """
    name = "stream_a_df"
    frame = canonical_stream_a_frame(stream_a_df)
    steps = frame["step"].to_numpy()
    boundaries = _step_boundaries(steps, name)
    datasets_by_step = _constant_within_steps(frame["dataset"].to_numpy(dtype=object), boundaries, "dataset", name)
    epochs_by_step = [int(e) for e in _constant_within_steps(frame["epoch"].to_numpy(), boundaries, "epoch", name)]
    if epochs_by_step[0] != 1:
        raise ValueError(f"{name}.epoch must start at 1, got {epochs_by_step[0]}")
    epoch_diffs = np.diff(epochs_by_step)
    if bool(((epoch_diffs < 0) | (epoch_diffs > 1)).any()):
        raise ValueError(f"{name}.epoch must be non-decreasing and contiguous over steps, got {sorted(set(epochs_by_step))}")

    # Resolve every row to its training item (the original object, not a copy)
    row_items = [
        index.item(dataset_name, question, respondent_id)
        for dataset_name, question, respondent_id in zip(
            frame["dataset"].to_numpy(dtype=object),
            frame["question"].to_numpy(dtype=object),
            frame["respondent_id"].to_numpy(dtype=object),
            strict=True,
        )
    ]
    k_by_string = {value: canonical_k(value if value == "full" else int(value)) for value in pd.unique(frame["k"])}
    row_ks = [k_by_string[value] for value in frame["k"].to_numpy(dtype=object)]

    compiled_steps = tuple(
        CompiledStreamAStep(
            step=step_idx + 1,
            epoch=epochs_by_step[step_idx],
            dataset=str(datasets_by_step[step_idx]),
            items=tuple(row_items[int(boundaries[step_idx]) : int(boundaries[step_idx + 1])]),
            ks=tuple(row_ks[int(boundaries[step_idx]) : int(boundaries[step_idx + 1])]),
        )
        for step_idx in range(len(boundaries) - 1)
    )
    return CompiledStreamA(steps=compiled_steps, canonical_frame=frame, sha256=schedule_sha256(frame, STREAM_A_COLUMNS))


def stream_a_datasets_by_step(stream_a_df: pd.DataFrame) -> tuple[str, ...]:
    """The single dataset of every step `1..T`, validating only Stream A's `step` / `dataset` structure."""
    name = "stream_a_df"
    if not isinstance(stream_a_df, pd.DataFrame):
        raise TypeError(f"{name} must be a pandas DataFrame, got {type(stream_a_df).__name__}")
    _require_columns(stream_a_df.loc[:, ["step", "dataset"]], ("step", "dataset"), ("step", "dataset"), name)
    boundaries = _step_boundaries(_int_column(stream_a_df, "step", name), name)
    datasets = _str_column(stream_a_df, "dataset", name)
    return tuple(str(ds) for ds in _constant_within_steps(datasets, boundaries, "dataset", name))


def collate_stream_a_step(
    items: Sequence[dict],
    ks: Sequence[KValue],
    lookup: MarginalLookup,
    rng: random.Random,
) -> list[dict]:
    """Augment each scheduled item with the marginal target for its scheduled `k`.

    `k` is fixed by the schedule; `rng` still draws which `k` of the respondent's traits are shown.
    """
    if not items:
        raise ValueError("A Stream A step must hold at least one item")
    return [augment_item_with_marginal(item, lookup, (k,), rng) for item, k in zip(items, ks, strict=True)]


# ---------------------------------------------------------------- Stream B (structure only; tables in losses)


def canonical_stream_b_frame(stream_b_df: pd.DataFrame, stream_a_datasets: Sequence[str]) -> pd.DataFrame:
    """Validate Stream B's structure against Stream A's per-step datasets and return it in canonical form.

    Checks: required columns only, no missing values; integer `step` sorted and covering exactly Stream A's `1..T`;
    every step's `dataset` equals Stream A's dataset for that step; at least one block per step; no duplicate
    `(question, attribute)` inside a step. Whether each block exists is checked against the `HetR2Table`s by
    `src.losses.het_r2.schedule.compile_stream_b`.
    """
    name = "stream_b_df"
    _require_columns(stream_b_df, STREAM_B_COLUMNS, STREAM_B_COLUMNS, name)
    frame = pd.DataFrame(
        {
            "step": _int_column(stream_b_df, "step", name),
            "dataset": _str_column(stream_b_df, "dataset", name),
            "question": _str_column(stream_b_df, "question", name),
            "attribute": _str_column(stream_b_df, "attribute", name),
        }
    )
    boundaries = _step_boundaries(frame["step"].to_numpy(), name)
    num_steps = len(boundaries) - 1
    if num_steps != len(stream_a_datasets):
        raise ValueError(f"{name} covers steps 1..{num_steps}, but stream_a_df covers 1..{len(stream_a_datasets)}")
    datasets_by_step = _constant_within_steps(frame["dataset"].to_numpy(dtype=object), boundaries, "dataset", name)
    mismatched = [
        step_idx + 1 for step_idx, (b_ds, a_ds) in enumerate(zip(datasets_by_step, stream_a_datasets, strict=True)) if b_ds != a_ds
    ]
    if mismatched:
        first = mismatched[0]
        raise ValueError(
            f"{name} dataset differs from stream_a_df on {len(mismatched)} step(s); step {first}: "
            f"{datasets_by_step[first - 1]!r} vs {stream_a_datasets[first - 1]!r}"
        )
    duplicated = frame.duplicated(subset=["step", "question", "attribute"])
    if bool(duplicated.any()):
        first_dup = frame.loc[duplicated].iloc[0]
        raise ValueError(
            f"{name} repeats block ({first_dup['question']!r}, {first_dup['attribute']!r}) within step {int(first_dup['step'])}"
        )
    return frame


# ---------------------------------------------------------------- hashing


def schedule_sha256(frame: pd.DataFrame, columns: Sequence[str]) -> str:
    """SHA-256 of `frame[columns]` serialized as text with `\\n` line endings (canonical frames hash identically)."""
    text = frame.loc[:, list(columns)].astype(str).to_csv(index=False, lineterminator="\n")
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


# ---------------------------------------------------------------- Stream A builders


def _epoch_samples_to_rows(
    epoch: int,
    first_step: int,
    epoch_samples: Sequence[tuple[str, Sequence[dict]]],
    k_schedule: Sequence[KValue],
    rng: random.Random,
) -> list[tuple[int, int, str, str, str, KValue]]:
    """Flatten `(dataset, batch)` samples into schedule rows, drawing one `k` per row from `k_schedule`."""
    rows = []
    for offset, (dataset_name, batch) in enumerate(epoch_samples):
        for item in batch:
            rows.append(
                (
                    first_step + offset,
                    epoch,
                    dataset_name,
                    question_short_name(dataset_name, _single_qid(item)),
                    str(item["caseid"]),
                    rng.choice(k_schedule),
                )
            )
    return rows


def _build_stream_a_df(
    items_by_dataset: Mapping[str, Sequence[dict]],
    config: TrainConfig,
    *,
    k_schedule: Sequence[KValue],
    seed: int,
    epoch_builder,
) -> pd.DataFrame:
    """Run `epoch_builder(rng)` once per `config.epochs` epoch and flatten the batches into one Stream A frame."""
    k_schedule = validate_k_schedule(k_schedule)
    if set(items_by_dataset) != set(config.train_datasets):
        raise ValueError(f"items_by_dataset keys {sorted(items_by_dataset)} != config.train_datasets {sorted(config.train_datasets)}")
    rng = random.Random(seed)
    rows: list[tuple[int, int, str, str, str, KValue]] = []
    next_step = 1
    for epoch in range(1, config.epochs + 1):
        epoch_samples = epoch_builder(rng)
        rows.extend(_epoch_samples_to_rows(epoch, next_step, epoch_samples, k_schedule, rng))
        next_step += len(epoch_samples)
    frame = pd.DataFrame(rows, columns=list(STREAM_A_COLUMNS))
    frame["k"] = frame["k"].astype(object)
    return frame


def build_iid_stream_a_df(
    items_by_dataset: Mapping[str, Sequence[dict]],
    config: TrainConfig,
    *,
    k_schedule: Sequence[KValue],
    seed: int,
) -> pd.DataFrame:
    """IID full pass: every training item exactly once per epoch, shuffled across questions within its dataset.

    Each dataset's shuffled items are cut into `balanced_chunk_sizes(N_ds, sample_size_ds)` batches (all near the
    target size), batch order is shuffled across datasets, and each row gets one `k` drawn from `k_schedule`.
    """

    def epoch_builder(rng: random.Random) -> list[tuple[str, list[dict]]]:
        epoch_samples: list[tuple[str, list[dict]]] = []
        for dataset_name in config.train_datasets:
            shuffled = list(items_by_dataset[dataset_name])
            rng.shuffle(shuffled)
            start = 0
            for chunk_size in balanced_chunk_sizes(len(shuffled), config.sample_size_by_dataset[dataset_name]):
                epoch_samples.append((dataset_name, shuffled[start : start + chunk_size]))
                start += chunk_size
        rng.shuffle(epoch_samples)
        return epoch_samples

    return _build_stream_a_df(items_by_dataset, config, k_schedule=k_schedule, seed=seed, epoch_builder=epoch_builder)


def build_question_grouped_stream_a_df(
    items_by_dataset: Mapping[str, Sequence[dict]],
    config: TrainConfig,
    *,
    k_schedule: Sequence[KValue],
    seed: int,
) -> pd.DataFrame:
    """Same-question full pass (`build_question_grouped_epoch_samples`): every row once, one question per batch."""
    return _build_stream_a_df(
        items_by_dataset,
        config,
        k_schedule=k_schedule,
        seed=seed,
        epoch_builder=lambda rng: build_question_grouped_epoch_samples(rng, items_by_dataset, config),
    )


def build_balanced_stream_a_df(
    items_by_dataset: Mapping[str, Sequence[dict]],
    config: TrainConfig,
    *,
    rows_per_question: int,
    k_schedule: Sequence[KValue],
    seed: int,
) -> pd.DataFrame:
    """Mixed-question balanced epochs (`build_mixed_question_balanced_epoch_samples`): `rows_per_question` per question."""
    validate_rows_per_question(rows_per_question)
    return _build_stream_a_df(
        items_by_dataset,
        config,
        k_schedule=k_schedule,
        seed=seed,
        epoch_builder=lambda rng: build_mixed_question_balanced_epoch_samples(
            rng, items_by_dataset, config, rows_per_question=rows_per_question
        ),
    )
