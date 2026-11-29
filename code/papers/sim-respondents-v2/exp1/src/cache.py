"""Fail-fast atomic disk cache for tokenized items and step-0 baseline evaluations."""

from __future__ import annotations

import hashlib
import inspect
import json
import os
from pathlib import Path
import pickle

import pandas as pd


def file_sha256(path: Path) -> str:
    """Return the exact SHA-256 hex digest of a file (e.g., `persona_spec.yaml`)."""
    file_path = Path(path)
    if not file_path.is_file():
        raise FileNotFoundError(f"Expected file to hash at {file_path}")
    return hashlib.sha256(file_path.read_bytes()).hexdigest()


def dataframe_fingerprint(df: pd.DataFrame) -> str:
    """Return a content hash covering every cell, column name, and row order of `df`."""
    # Stringify cells first because choice DataFrames hold Python lists (option_texts, one_hot)
    text_df = df.astype(str)
    row_hashes = pd.util.hash_pandas_object(text_df, index=False).to_numpy()
    digest = hashlib.sha256()
    digest.update(json.dumps(list(df.columns)).encode())
    digest.update(row_hashes.tobytes())
    return digest.hexdigest()


def source_fingerprint(*modules) -> str:
    """Return a combined SHA-256 hash of the source files of every given Python module."""
    digest = hashlib.sha256()
    for module in modules:
        source_file = inspect.getsourcefile(module)
        if source_file is None:
            raise ValueError(f"Could not locate source file for module {module!r}")
        source_path = Path(source_file)
        digest.update(source_path.name.encode())
        digest.update(source_path.read_bytes())
    return digest.hexdigest()


def cache_file(cache_dir: Path, name: str, key: dict) -> Path:
    """Map a logical cache name and JSON-serializable key dict to its `.pkl` path."""
    key_digest = hashlib.sha256(json.dumps(key, sort_keys=True).encode()).hexdigest()[:16]
    # Replace "/" in task-split dataset names (e.g. "berke2023/delivery_choice_v0") so cache stays flat
    file_stem = name.replace("/", "__")
    return Path(cache_dir) / f"{file_stem}_{key_digest}.pkl"


def load_or_compute(cache_dir: Path, name: str, key: dict, compute_fn):
    """Return `(value, loaded_from_cache)`, writing atomically on cache miss."""
    target_path = cache_file(cache_dir, name, key)

    # 1. Cache hit: verify full key equality to guard against 16-hex-char prefix collisions
    if target_path.exists():
        stored_entry = pickle.loads(target_path.read_bytes())
        if stored_entry["key"] != key:
            raise ValueError(f"Cache file {target_path} holds a different key (hash collision?)")
        return stored_entry["value"], True

    # 2. Cache miss: compute, write to a PID-scoped temp file, and atomically rename into place
    computed_value = compute_fn()
    Path(cache_dir).mkdir(parents=True, exist_ok=True)
    temp_path = target_path.with_name(f"{target_path.name}.{os.getpid()}.tmp")
    temp_path.write_bytes(
        pickle.dumps({"key": key, "value": computed_value}, protocol=pickle.HIGHEST_PROTOCOL)
    )
    temp_path.replace(target_path)
    return computed_value, False
