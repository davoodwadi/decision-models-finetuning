"""Sampling of mini-batches from single datasets and division of mini-batches into micro-batches."""

from __future__ import annotations

import math
import random

from src.config import Exp1TrainConfig


def split_into_chunks(items: list, chunk_size: int) -> list[list]:
    """Divide `items` into contiguous slices of at most `chunk_size` elements."""
    if not isinstance(chunk_size, int) or isinstance(chunk_size, bool) or chunk_size < 1:
        raise ValueError(f"chunk_size must be a positive int, got {chunk_size!r}")
    return [items[start : start + chunk_size] for start in range(0, len(items), chunk_size)]


def steps_per_epoch(items_by_dataset: dict[str, list[dict]], config: Exp1TrainConfig) -> int:
    """Count the optimizer steps of one epoch across all training pieces."""
    # Each training piece is rounded up, so that every choice row is used once per epoch
    return sum(
        math.ceil(len(items_by_dataset[dataset_name]) / config.sample_size_by_dataset[dataset_name])
        for dataset_name in config.train_datasets
    )


def build_epoch_samples(
    rng: random.Random,
    items_by_dataset: dict[str, list[dict]],
    config: Exp1TrainConfig,
) -> list[tuple[str, list[dict]]]:
    """Shuffle the items within each training piece, form mini-batches from single pieces, and shuffle the order of the mini-batches."""
    epoch_samples: list[tuple[str, list[dict]]] = []

    # 1. Shuffle each training piece independently and divide it into mini-batches drawn from that piece alone
    for dataset_name in config.train_datasets:
        shuffled_dataset_items = list(items_by_dataset[dataset_name])
        rng.shuffle(shuffled_dataset_items)
        batch_size = config.sample_size_by_dataset[dataset_name]
        for sample_items in split_into_chunks(shuffled_dataset_items, batch_size):
            epoch_samples.append((dataset_name, sample_items))

    # 2. Shuffle the order of the mini-batches across pieces, so that the datasets of a pooled regime are interleaved
    rng.shuffle(epoch_samples)
    return epoch_samples
