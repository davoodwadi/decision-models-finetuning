"""Output table schema validation, one-hot encoding, manifest loading, and PII guardrails."""

from __future__ import annotations

import hashlib
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

from choice_data.persona_spec import PersonaAttribute

DEFAULT_SOURCES_PATH = Path(__file__).resolve().parents[2] / "sources.yaml"

REQUIRED_COLUMNS: tuple[str, ...] = (
    "CASEID",
    "qid",
    "year",
    "v",
    "type",
    "question",
    "option_texts",
    "option_descriptions",
    "option_codes",
    "answer_code",
    "country",
)

NON_NULL_COLUMNS: tuple[str, ...] = (
    "CASEID",
    "qid",
    "year",
    "v",
    "type",
    "question",
    "option_texts",
    "option_codes",
    "answer_code",
    "country",
)

VALID_QUESTION_TYPES: frozenset[str] = frozenset({"choice", "score"})

FORBIDDEN_PII_COLUMNS: frozenset[str] = frozenset(
    {
        "ipaddress",
        "ip_address",
        "locationlatitude",
        "locationlongitude",
        "latitude",
        "longitude",
        "recipientemail",
        "recipientfirstname",
        "recipientlastname",
        "email",
    }
)


def option_descriptions_or_none(value: object) -> list[object] | None:
    """Return `option_descriptions` as a Python list, or None when absent (`None` or scalar `NaN`)."""
    if value is None or (isinstance(value, float) and np.isnan(value)):
        return None
    if isinstance(value, (list, tuple, np.ndarray)):
        return list(value)
    raise TypeError(f"option_descriptions must be a list, None, or NaN; got {type(value).__name__}: {value!r}")


def add_one_hot(choice_dataframe: pd.DataFrame) -> pd.DataFrame:
    """Attach one-hot human choice vectors in column `one_hot` and return a copy of `choice_dataframe`."""
    one_hot_vectors: list[np.ndarray] = []
    for qid, codes, texts, answer_code in zip(
        choice_dataframe["qid"],
        choice_dataframe["option_codes"],
        choice_dataframe["option_texts"],
        choice_dataframe["answer_code"],
        strict=True,
    ):
        codes_list = [int(code) for code in codes]
        if len(codes_list) != len(texts):
            raise ValueError(f"{qid}: option_codes ({len(codes_list)}) != option_texts ({len(texts)})")
        if len(set(codes_list)) != len(codes_list):
            raise ValueError(f"{qid}: duplicate entries in option_codes {codes_list!r}")
        answer_int = int(answer_code)
        if answer_int not in codes_list:
            raise ValueError(f"{qid}: answer_code {answer_int!r} not in option_codes {codes_list!r}")
        vector = np.zeros(len(codes_list), dtype=np.float64)
        vector[codes_list.index(answer_int)] = 1.0
        one_hot_vectors.append(vector)

    result = choice_dataframe.copy()
    result["one_hot"] = one_hot_vectors
    return result


def validate_choice_table(
    choice_dataframe: pd.DataFrame,
    dataset_key: str,
    *,
    expected_respondents: int | None = None,
    expected_tasks: int | None = None,
    expected_num_options: int | None = None,
    persona_specs: dict[str, PersonaAttribute] | None = None,
) -> None:
    """Validate required columns, PII absence, option-list invariants, counts, and canonical covariates."""
    if choice_dataframe.empty:
        raise ValueError(f"{dataset_key}: standardized choice table must not be empty")

    # Reject any direct-identifier or geolocation column immediately.
    pii_hits = [col for col in choice_dataframe.columns if str(col).lower() in FORBIDDEN_PII_COLUMNS]
    if pii_hits:
        raise ValueError(f"{dataset_key}: forbidden PII columns present: {pii_hits}")

    missing_columns = [col for col in REQUIRED_COLUMNS if col not in choice_dataframe.columns]
    if missing_columns:
        raise KeyError(f"{dataset_key}: missing required columns: {missing_columns}")

    for col in NON_NULL_COLUMNS:
        if choice_dataframe[col].isna().any():
            raise ValueError(f"{dataset_key}: required column {col!r} contains null values")

    bad_types = set(choice_dataframe["type"].unique()) - VALID_QUESTION_TYPES
    if bad_types:
        raise ValueError(f"{dataset_key}: invalid question type(s) {sorted(bad_types)}")

    # Validate row-level option alignment and answer membership.
    for row_index, (qid, codes, texts, descs, answer_code) in enumerate(
        zip(
            choice_dataframe["qid"],
            choice_dataframe["option_codes"],
            choice_dataframe["option_texts"],
            choice_dataframe["option_descriptions"],
            choice_dataframe["answer_code"],
            strict=True,
        )
    ):
        codes_list = [int(code) for code in codes]
        texts_list = list(texts)
        if len(codes_list) < 2:
            raise ValueError(f"{dataset_key} row {row_index} ({qid}): fewer than 2 options ({len(codes_list)})")
        if len(codes_list) != len(texts_list):
            raise ValueError(
                f"{dataset_key} row {row_index} ({qid}): option_codes ({len(codes_list)}) != option_texts ({len(texts_list)})"
            )
        if len(set(codes_list)) != len(codes_list):
            raise ValueError(f"{dataset_key} row {row_index} ({qid}): duplicate option_codes {codes_list!r}")
        if int(answer_code) not in codes_list:
            raise ValueError(
                f"{dataset_key} row {row_index} ({qid}): answer_code {answer_code!r} not in option_codes {codes_list!r}"
            )
        parsed_descs = option_descriptions_or_none(descs)
        if parsed_descs is not None and len(parsed_descs) != len(texts_list):
            raise ValueError(
                f"{dataset_key} row {row_index} ({qid}): option_descriptions ({len(parsed_descs)}) != option_texts ({len(texts_list)})"
            )
        if expected_num_options is not None and len(texts_list) != expected_num_options:
            raise ValueError(
                f"{dataset_key} row {row_index} ({qid}): expected {expected_num_options} options, got {len(texts_list)}"
            )

    if expected_tasks is not None and len(choice_dataframe) != expected_tasks:
        raise ValueError(f"{dataset_key}: expected {expected_tasks} tasks, got {len(choice_dataframe)}")

    if expected_respondents is not None:
        observed_respondents = int(choice_dataframe["CASEID"].nunique())
        if observed_respondents != expected_respondents:
            raise ValueError(
                f"{dataset_key}: expected {expected_respondents} unique respondents, got {observed_respondents}"
            )

    # Validate canonical covariate levels whenever persona_specs are supplied.
    if persona_specs is not None:
        for col in choice_dataframe.columns:
            if col not in persona_specs:
                continue
            spec = persona_specs[col]
            allowed_levels = set(spec.levels)
            for value in choice_dataframe[col].dropna().unique():
                if value in allowed_levels:
                    continue
                if spec.multi_select and isinstance(value, str) and "; " in value:
                    tokens = value.split("; ")
                    unknown_tokens = [tok for tok in tokens if tok not in allowed_levels]
                    if not unknown_tokens and tokens == sorted(set(tokens)):
                        continue
                raise ValueError(f"{dataset_key}.{col}: non-canonical level {value!r}")


def load_sources_manifest(manifest_path: Path = DEFAULT_SOURCES_PATH) -> dict[str, dict[str, object]]:
    """Load the `datasets` mapping from `sources.yaml` with strict structure validation."""
    with open(manifest_path, encoding="utf-8") as handle:
        raw_manifest = yaml.safe_load(handle)
    if not isinstance(raw_manifest, dict) or "datasets" not in raw_manifest:
        raise ValueError(f"{manifest_path}: expected top-level 'datasets' mapping")
    datasets_map = raw_manifest["datasets"]
    if not isinstance(datasets_map, dict) or not datasets_map:
        raise ValueError(f"{manifest_path}: 'datasets' must be a non-empty mapping")
    return datasets_map


def compute_file_sha256(file_path: Path) -> str:
    """Compute the lowercase hex SHA-256 digest of `file_path` in streaming 1 MiB chunks."""
    digest = hashlib.sha256()
    with open(file_path, "rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def resolve_raw_archive_path(
    dataset_key: str,
    raw_dir: Path,
    manifest: dict[str, dict[str, object]] | None = None,
) -> Path:
    """Resolve `raw_dir / dataset_key / raw_filename` and verify the archive exists."""
    datasets_map = manifest if manifest is not None else load_sources_manifest()
    entry = datasets_map[dataset_key]
    raw_filename = str(entry["raw_filename"])
    archive_path = Path(raw_dir) / dataset_key / raw_filename
    if not archive_path.is_file():
        raise FileNotFoundError(
            f"{dataset_key}: expected raw archive at {archive_path} "
            f"(download from {entry['archive_url']})"
        )
    return archive_path


def verify_raw_archive(
    dataset_key: str,
    raw_dir: Path,
    manifest: dict[str, dict[str, object]] | None = None,
) -> Path:
    """Verify byte size and SHA-256 checksum of `dataset_key`'s raw archive against `sources.yaml`."""
    datasets_map = manifest if manifest is not None else load_sources_manifest()
    entry = datasets_map[dataset_key]
    archive_path = resolve_raw_archive_path(dataset_key, raw_dir, manifest=datasets_map)

    expected_size = int(entry["raw_size_bytes"])
    actual_size = archive_path.stat().st_size
    if actual_size != expected_size:
        raise ValueError(
            f"{dataset_key}: size mismatch for {archive_path} (expected {expected_size} bytes, got {actual_size})"
        )

    expected_sha256 = str(entry["sha256"]).lower()
    actual_sha256 = compute_file_sha256(archive_path)
    if actual_sha256 != expected_sha256:
        raise ValueError(
            f"{dataset_key}: SHA-256 mismatch for {archive_path} (expected {expected_sha256}, got {actual_sha256})"
        )
    return archive_path
