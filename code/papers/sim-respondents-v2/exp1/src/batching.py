"""Single-dataset mini-batch sampling and micro-chunk splitting."""

from __future__ import annotations

import math
import random

from src.config import Exp1TrainConfig


def split_into_chunks(items: list, chunk_size: int) -> list[list]:
    """Partition `items` into contiguous slices of at most `chunk_size` elements."""
    if not isinstance(chunk_size, int) or isinstance(chunk_size, bool) or chunk_size < 1:
        raise ValueError(f"chunk_size must be a positive int, got {chunk_size!r}")
    return [items[start : start + chunk_size] for start in range(0, len(items), chunk_size)]


def steps_per_epoch(items_by_dataset: dict[str, list[dict]], config: Exp1TrainConfig) -> int:
    """Count total optimizer steps in one epoch across all training dataset pieces."""
    # Each training dataset piece is rounded up so every choice row is seen once per epoch
    return sum(
        math.ceil(len(items_by_dataset[dataset_name]) / config.sample_size_by_dataset[dataset_name])
        for dataset_name in config.train_datasets
    )


def build_epoch_samples(
    rng: random.Random,
    items_by_dataset: dict[str, list[dict]],
    config: Exp1TrainConfig,
) -> list[tuple[str, list[dict]]]:
    """Shuffle items within each training dataset into pure-dataset samples, then shuffle sample order."""
    epoch_samples: list[tuple[str, list[dict]]] = []

    # 1. Shuffle each training dataset piece independently and cut it into pure-dataset mini-batches
    for dataset_name in config.train_datasets:
        shuffled_dataset_items = list(items_by_dataset[dataset_name])
        rng.shuffle(shuffled_dataset_items)
        batch_size = config.sample_size_by_dataset[dataset_name]
        for sample_items in split_into_chunks(shuffled_dataset_items, batch_size):
            epoch_samples.append((dataset_name, sample_items))

    # 2. Shuffle mini-batch order across pieces so multi-dataset regimes interleave evenly
    rng.shuffle(epoch_samples)
    return epoch_samples
