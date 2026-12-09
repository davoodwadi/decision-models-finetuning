"""Single-dataset IID mini-batching, micro-chunk splitting, and same-question grouped batching."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
import math
import random

from src.core.config import TrainConfig


# ---------------------------------------------------------------- IID batching


def split_into_chunks(items: list, chunk_size: int) -> list[list]:
    """Partition `items` into contiguous slices of at most `chunk_size` elements."""
    if not isinstance(chunk_size, int) or isinstance(chunk_size, bool) or chunk_size < 1:
        raise ValueError(f"chunk_size must be a positive int, got {chunk_size!r}")
    return [items[start : start + chunk_size] for start in range(0, len(items), chunk_size)]


def steps_per_epoch(items_by_dataset: dict[str, list[dict]], config: TrainConfig) -> int:
    """Count total optimizer steps in one epoch across all training datasets."""
    return sum(
        math.ceil(len(items_by_dataset[dataset_name]) / config.sample_size_by_dataset[dataset_name])
        for dataset_name in config.train_datasets
    )


def build_epoch_samples(
    rng: random.Random,
    items_by_dataset: dict[str, list[dict]],
    config: TrainConfig,
) -> list[tuple[str, list[dict]]]:
    """Shuffle items within each training dataset into pure-dataset samples, then shuffle sample order."""
    epoch_samples: list[tuple[str, list[dict]]] = []

    for dataset_name in config.train_datasets:
        shuffled_dataset_items = list(items_by_dataset[dataset_name])
        rng.shuffle(shuffled_dataset_items)
        batch_size = config.sample_size_by_dataset[dataset_name]
        for sample_items in split_into_chunks(shuffled_dataset_items, batch_size):
            epoch_samples.append((dataset_name, sample_items))

    rng.shuffle(epoch_samples)
    return epoch_samples


# ---------------------------------------------------------------- same-question grouped batching


def balanced_chunk_sizes(num_items: int, target_batch_size: int) -> list[int]:
    """Split `num_items` into balanced chunk sizes near `target_batch_size` with every chunk >= 2."""
    if not isinstance(target_batch_size, int) or isinstance(target_batch_size, bool) or target_batch_size < 2:
        raise ValueError(f"target_batch_size must be an int >= 2 for same-question batching, got {target_batch_size!r}")
    if num_items < 2:
        raise ValueError(f"Need at least 2 items per question for same-question batching, got {num_items}")

    num_chunks = max(1, round(num_items / target_batch_size))
    base_size, remainder = divmod(num_items, num_chunks)
    sizes = [base_size + (1 if idx < remainder else 0) for idx in range(num_chunks)]
    if min(sizes) < 2:
        raise ValueError(
            f"Balanced chunking for num_items={num_items}, target_batch_size={target_batch_size} "
            f"produced chunk smaller than 2: {sizes}"
        )
    return sizes


def group_dataset_items_by_qid(dataset_name: str, dataset_items: Sequence[dict]) -> dict[str, list[dict]]:
    """Group single-question items by `qid` while validating uniform option counts per question."""
    items_by_qid: dict[str, list[dict]] = {}
    for item in dataset_items:
        qids = item["qids"]
        num_options = item["num_options"]
        if len(qids) != 1 or len(num_options) != 1:
            raise ValueError(f"{dataset_name}: expected single-question item, got qids={qids!r}")
        items_by_qid.setdefault(str(qids[0]), []).append(item)

    for qid, q_items in items_by_qid.items():
        if len(q_items) < 2:
            raise ValueError(f"{dataset_name}/{qid}: has {len(q_items)} items, need >= 2 for same-question batching")
        option_counts = {int(item["num_options"][0]) for item in q_items}
        if len(option_counts) != 1:
            raise ValueError(f"{dataset_name}/{qid}: inconsistent option counts {sorted(option_counts)}")
    return items_by_qid


def question_batch_counts(
    items_by_dataset: Mapping[str, list[dict]],
    config: TrainConfig,
    *,
    dataset_name: str,
) -> dict[str, int]:
    """Return exact per-question batch count `B_q` under `build_question_grouped_epoch_samples`."""
    target_batch_size = config.sample_size_by_dataset[dataset_name]
    items_by_qid = group_dataset_items_by_qid(dataset_name, items_by_dataset[dataset_name])
    return {qid: len(balanced_chunk_sizes(len(q_items), target_batch_size)) for qid, q_items in items_by_qid.items()}


def question_grouped_steps_per_epoch(
    items_by_dataset: Mapping[str, list[dict]],
    config: TrainConfig,
) -> int:
    """Count exact deterministic same-question optimizer steps in one epoch across `config.train_datasets`."""
    total_steps = 0
    for dataset_name in config.train_datasets:
        total_steps += sum(question_batch_counts(items_by_dataset, config, dataset_name=dataset_name).values())
    return total_steps


def build_question_grouped_epoch_samples(
    rng: random.Random,
    items_by_dataset: Mapping[str, list[dict]],
    config: TrainConfig,
) -> list[tuple[str, list[dict]]]:
    """Partition each training dataset into balanced same-question batches preserving original item objects.

    Every returned batch holds exact item-dict references from `items_by_dataset[dataset_name]` (not copies),
    satisfying `src.core.runs.epoch_plan_positions`'s `id(item)` lookup for atomic mid-epoch resume.
    """
    epoch_samples: list[tuple[str, list[dict]]] = []

    for dataset_name in config.train_datasets:
        dataset_items = items_by_dataset[dataset_name]
        target_batch_size = config.sample_size_by_dataset[dataset_name]
        items_by_qid = group_dataset_items_by_qid(dataset_name, dataset_items)

        dataset_rows_covered = 0
        for qid in sorted(items_by_qid):
            q_items = list(items_by_qid[qid])
            rng.shuffle(q_items)
            start = 0
            for chunk_size in balanced_chunk_sizes(len(q_items), target_batch_size):
                batch = q_items[start : start + chunk_size]
                epoch_samples.append((dataset_name, batch))
                dataset_rows_covered += len(batch)
                start += chunk_size

        if dataset_rows_covered != len(dataset_items):
            raise AssertionError(
                f"{dataset_name}: same-question batches covered {dataset_rows_covered} items, "
                f"expected {len(dataset_items)}"
            )

    rng.shuffle(epoch_samples)
    return epoch_samples
