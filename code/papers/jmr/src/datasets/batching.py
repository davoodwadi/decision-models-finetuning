"""Single-dataset IID mini-batching, micro-chunk splitting, same-question grouped and mixed-question balanced batching."""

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
        raise ValueError(f"target_batch_size must be an int >= 2 for balanced batching, got {target_batch_size!r}")
    if num_items < 2:
        raise ValueError(f"Need at least 2 items for balanced batching, got {num_items}")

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
    so schedule builders and resume lookups can identify each item by object.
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


# ---------------------------------------------------------------- mixed-question balanced batching
#
# `build_question_grouped_epoch_samples` makes one full pass over every (question, respondent) row in
# same-question batches, so a question's share of rows scales with its respondent count N_q. The mixed-question
# balanced sampler instead draws exactly `rows_per_question = n` rows from every question, pools a dataset's
# `Q_ds * n` rows, shuffles them across questions, and cuts the pool into balanced batches near the target batch
# size. Every batch therefore mixes many questions (and option counts) but stays within one dataset.


def validate_rows_per_question(rows_per_question: int) -> int:
    """Return `rows_per_question` unchanged if it is a plain int >= 1, else raise `ValueError`."""
    if not isinstance(rows_per_question, int) or isinstance(rows_per_question, bool) or rows_per_question < 1:
        raise ValueError(f"rows_per_question must be an int >= 1, got {rows_per_question!r}")
    return rows_per_question


def _validated_target_batch_size(config: TrainConfig, dataset_name: str) -> int:
    """Read `config.sample_size_by_dataset[dataset_name]` and require a plain int >= 2."""
    target_batch_size = config.sample_size_by_dataset[dataset_name]
    if not isinstance(target_batch_size, int) or isinstance(target_batch_size, bool) or target_batch_size < 2:
        raise ValueError(
            f"{dataset_name}: target_batch_size must be an int >= 2 for mixed-question balanced batching, "
            f"got {target_batch_size!r}"
        )
    return target_batch_size


def stratified_question_rows(rng: random.Random, q_items: Sequence[dict], rows_per_question: int) -> list[dict]:
    """Draw exactly `rows_per_question` rows from one question by concatenating freshly shuffled full passes.

    `rows_per_question // N_q` complete shuffled passes are followed by the first `rows_per_question % N_q` items of
    one more shuffled pass, so every respondent is used `floor(n / N_q)` or `ceil(n / N_q)` times. Returned rows are
    the original item objects (no copies); a respondent can repeat only when `n > N_q`.
    """
    validate_rows_per_question(rows_per_question)
    if not q_items:
        raise ValueError("q_items must not be empty")
    num_full_passes, remainder = divmod(rows_per_question, len(q_items))
    rows: list[dict] = []
    for _ in range(num_full_passes):
        full_pass = list(q_items)
        rng.shuffle(full_pass)
        rows.extend(full_pass)
    if remainder:
        last_pass = list(q_items)
        rng.shuffle(last_pass)
        rows.extend(last_pass[:remainder])
    return rows


def mixed_question_balanced_steps_per_epoch(
    items_by_dataset: Mapping[str, list[dict]],
    config: TrainConfig,
    *,
    rows_per_question: int,
) -> int:
    """Count optimizer steps in one mixed-question balanced epoch: balanced chunks of `Q_ds * n` rows per dataset."""
    validate_rows_per_question(rows_per_question)
    total_steps = 0
    for dataset_name in config.train_datasets:
        target_batch_size = _validated_target_batch_size(config, dataset_name)
        num_questions = len(group_dataset_items_by_qid(dataset_name, items_by_dataset[dataset_name]))
        total_steps += len(balanced_chunk_sizes(num_questions * rows_per_question, target_batch_size))
    return total_steps


def build_mixed_question_balanced_epoch_samples(
    rng: random.Random,
    items_by_dataset: Mapping[str, list[dict]],
    config: TrainConfig,
    *,
    rows_per_question: int,
) -> list[tuple[str, list[dict]]]:
    """Draw `rows_per_question` rows per question, shuffle each dataset's pool across questions, and batch it.

    Within each dataset: questions are visited in sorted order (deterministic RNG consumption), each contributes
    exactly `rows_per_question` rows via `stratified_question_rows`, the pooled `Q_ds * n` rows are shuffled across
    questions, and the pool is cut into `balanced_chunk_sizes` batches. Batches from all datasets are then shuffled
    together. Every batch holds exact item-dict references from `items_by_dataset[dataset_name]` (not copies),
    so schedule builders and resume lookups can identify each item by object.
    """
    validate_rows_per_question(rows_per_question)
    epoch_samples: list[tuple[str, list[dict]]] = []

    for dataset_name in config.train_datasets:
        target_batch_size = _validated_target_batch_size(config, dataset_name)
        items_by_qid = group_dataset_items_by_qid(dataset_name, items_by_dataset[dataset_name])

        pool: list[dict] = []
        for qid in sorted(items_by_qid):
            pool.extend(stratified_question_rows(rng, items_by_qid[qid], rows_per_question))
        expected_rows = len(items_by_qid) * rows_per_question
        if len(pool) != expected_rows:
            raise AssertionError(f"{dataset_name}: pooled {len(pool)} rows, expected {expected_rows}")
        rng.shuffle(pool)

        start = 0
        for chunk_size in balanced_chunk_sizes(len(pool), target_batch_size):
            epoch_samples.append((dataset_name, pool[start : start + chunk_size]))
            start += chunk_size
        if start != len(pool):
            raise AssertionError(f"{dataset_name}: batches covered {start} of {len(pool)} pooled rows")

    rng.shuffle(epoch_samples)
    return epoch_samples
