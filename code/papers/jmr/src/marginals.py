"""Exact boolean-mask empirical k-trait marginal lookup and item/group augmentation.

Decoupled from training and batching so both IID per-row marginal training and respondent-grouped
marginal training reuse the same precomputed per-dataset lookup tables and validation invariants.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
import random

import numpy as np
import pandas as pd
import torch

from data.base import ALL_PERSONA_NAMES, COUNTRY_COLS, _resolve_country_col
from src.items import item_chars

DEFAULT_K_SCHEDULE: tuple[int | str, ...] = (1, 2, 3, 4, 5, "full", "full")
SIMPLEX_TOL = 1e-6


def validate_k_schedule(k_schedule: Sequence[int | str]) -> tuple[int | str, ...]:
    """Validate and normalize `k_schedule` as a non-empty tuple of positive ints and/or `'full'`."""
    if isinstance(k_schedule, (str, bytes)):
        raise TypeError(f"k_schedule must be a sequence of positive ints and/or 'full', got {k_schedule!r}")
    normalized = tuple(k_schedule)
    if not normalized:
        raise ValueError("k_schedule must not be empty")
    for entry in normalized:
        if entry == "full":
            continue
        if isinstance(entry, bool) or not isinstance(entry, int) or entry < 1:
            raise ValueError(f"Each entry in k_schedule must be an int >= 1 or 'full', got {entry!r}")
    return normalized


def validate_probability_distribution(
    dist: np.ndarray,
    *,
    context: str,
    atol: float = SIMPLEX_TOL,
) -> np.ndarray:
    """Validate that `dist` is a 1D finite float64 probability simplex with at least 2 options."""
    arr = np.asarray(dist, dtype=np.float64)
    if arr.ndim != 1 or len(arr) < 2:
        raise ValueError(f"{context}: expected 1D distribution with >= 2 options, got shape {arr.shape}")
    if not bool(np.isfinite(arr).all()):
        raise ValueError(f"{context}: distribution contains non-finite values: {arr}")
    if bool((arr < 0.0).any()):
        raise ValueError(f"{context}: distribution contains negative probabilities: {arr}")
    total_mass = float(arr.sum())
    if abs(total_mass - 1.0) > atol:
        raise ValueError(f"{context}: distribution sums to {total_mass:.10f}, expected 1.0 within {atol}")
    return arr


@dataclass(frozen=True)
class MarginalLookup:
    """Precomputed `(trait, value)` boolean masks and per-question unique-persona vote arrays for one dataset."""

    dataset_name: str
    persona_cols: tuple[str, ...]
    include_country: bool
    num_unique_personas: int
    trait_masks: dict[tuple[str, object], np.ndarray]
    qid_persona_ids: dict[str, np.ndarray]
    qid_vote_counts: dict[str, np.ndarray]


def _resolve_lookup_columns(
    df: pd.DataFrame,
    persona_cols: Sequence[str],
    *,
    dataset_name: str,
    include_country: bool,
) -> tuple[str, ...]:
    """Match `data.base.build_long_records` column ordering and country-column inclusion rules."""
    if not isinstance(include_country, bool):
        raise TypeError(f"include_country must be bool, got {include_country!r}")
    country_col = _resolve_country_col(df.columns)
    if include_country and country_col is None:
        raise KeyError(f"{dataset_name}: expected 'country' or 'c_alphan' column when include_country=True")

    non_country_cols = [str(col) for col in persona_cols if col not in COUNTRY_COLS]
    ordered_cols = tuple([country_col, *non_country_cols] if include_country else non_country_cols)
    if not ordered_cols:
        raise ValueError(f"{dataset_name}: persona_cols resolved to an empty column list")
    missing_cols = [col for col in ordered_cols if col not in df.columns]
    if missing_cols:
        raise KeyError(f"{dataset_name}: persona columns missing from DataFrame: {missing_cols}")
    return ordered_cols


def build_marginal_lookup(
    df: pd.DataFrame,
    persona_cols: Sequence[str],
    *,
    dataset_name: str,
    include_country: bool,
) -> MarginalLookup:
    """Index unique full personas in one survey DataFrame into boolean masks and per-qid vote arrays."""
    if df.empty:
        raise ValueError(f"{dataset_name}: cannot build MarginalLookup from an empty DataFrame")
    for required_col in ("qid", "one_hot"):
        if required_col not in df.columns:
            raise KeyError(f"{dataset_name}: expected column {required_col!r} in DataFrame")

    resolved_cols = _resolve_lookup_columns(
        df, persona_cols, dataset_name=dataset_name, include_country=include_country
    )

    # 1. Assign a compact integer ID to every unique full-persona vector (preserving NaN as a distinct level)
    work = df.reset_index(drop=True)
    persona_groups = work.groupby(list(resolved_cols), dropna=False, sort=False)
    row_persona_id = persona_groups.ngroup().to_numpy(dtype=np.int64)
    unique_personas_df = persona_groups.size().rename("obs_count").reset_index()
    num_unique_personas = len(unique_personas_df)

    # 2. Precompute a boolean membership mask over unique personas for every observed non-missing (trait, value)
    trait_masks: dict[tuple[str, object], np.ndarray] = {}
    for persona_id, persona_row in enumerate(unique_personas_df[list(resolved_cols)].to_dict("records")):
        for col, value in persona_row.items():
            if pd.notna(value):
                key = (col, value)
                if key not in trait_masks:
                    trait_masks[key] = np.zeros(num_unique_personas, dtype=bool)
                trait_masks[key][persona_id] = True

    # 3. For each question, sum one-hot respondent answers per unique persona ID
    qid_persona_ids: dict[str, np.ndarray] = {}
    qid_vote_counts: dict[str, np.ndarray] = {}
    for raw_qid, q_sub in work.groupby("qid", sort=False):
        qid = str(raw_qid)
        p_ids = row_persona_id[q_sub.index.to_numpy()]
        one_hots = np.stack([np.asarray(vec, dtype=np.float64) for vec in q_sub["one_hot"].to_numpy()])
        if one_hots.ndim != 2 or one_hots.shape[1] < 2:
            raise ValueError(f"{dataset_name}/{qid}: expected 2D one_hot array with >= 2 options, got {one_hots.shape}")
        if not bool(np.isfinite(one_hots).all()) or bool((one_hots < 0.0).any()):
            raise ValueError(f"{dataset_name}/{qid}: one_hot contains negative or non-finite values")
        if not np.allclose(one_hots.sum(axis=1), 1.0, rtol=0.0, atol=SIMPLEX_TOL):
            raise ValueError(f"{dataset_name}/{qid}: not all one_hot rows sum to 1.0")

        uniq_p_ids, inverse_idx = np.unique(p_ids, return_inverse=True)
        summed_votes = np.zeros((len(uniq_p_ids), one_hots.shape[1]), dtype=np.float64)
        np.add.at(summed_votes, inverse_idx, one_hots)
        qid_persona_ids[qid] = uniq_p_ids
        qid_vote_counts[qid] = summed_votes

    return MarginalLookup(
        dataset_name=dataset_name,
        persona_cols=resolved_cols,
        include_country=include_country,
        num_unique_personas=num_unique_personas,
        trait_masks=trait_masks,
        qid_persona_ids=qid_persona_ids,
        qid_vote_counts=qid_vote_counts,
    )


def build_marginal_lookups(
    dfs_by_dataset: Mapping[str, pd.DataFrame],
    persona_cols_by_dataset: Mapping[str, Sequence[str]],
    *,
    include_country: bool,
) -> dict[str, MarginalLookup]:
    """Build one isolated `MarginalLookup` per training dataset."""
    lookups: dict[str, MarginalLookup] = {}
    for dataset_name, df in dfs_by_dataset.items():
        lookups[dataset_name] = build_marginal_lookup(
            df,
            persona_cols_by_dataset[dataset_name],
            dataset_name=dataset_name,
            include_country=include_country,
        )
    return lookups


def sample_subpersona(
    full_persona: Mapping[str, object],
    k_schedule: Sequence[int | str],
    rng: random.Random,
) -> tuple[dict[str, object], int | str, bool]:
    """Sample a `k`-trait sub-persona from `full_persona`.

    Returns `(subpersona, sampled_k, is_full)` where `sampled_k` is the drawn entry from `k_schedule`
    and `is_full` is True whenever all available attributes in `full_persona` were retained.
    """
    if not full_persona:
        raise ValueError("Cannot sample a sub-persona from an empty persona dict")
    sampled_k = rng.choice(k_schedule)
    if sampled_k == "full":
        return dict(full_persona), sampled_k, True
    if isinstance(sampled_k, bool) or not isinstance(sampled_k, int) or sampled_k < 1:
        raise ValueError(f"Expected sampled_k to be int >= 1 or 'full', got {sampled_k!r}")

    available_keys = list(full_persona.keys())
    if sampled_k >= len(available_keys):
        return dict(full_persona), sampled_k, True
    selected_keys = rng.sample(available_keys, sampled_k)
    subpersona = {key: full_persona[key] for key in selected_keys}
    return subpersona, sampled_k, False


def matching_persona_mask(lookup: MarginalLookup, subpersona: Mapping[str, object]) -> np.ndarray:
    """Intersect boolean `(trait, value)` masks over unique personas for `subpersona`."""
    if not subpersona:
        raise ValueError("subpersona must not be empty")
    mask = np.ones(lookup.num_unique_personas, dtype=bool)
    for col, value in subpersona.items():
        mask &= lookup.trait_masks[(col, value)]
    return mask


def lookup_marginal_dist(
    lookup: MarginalLookup,
    qid: str,
    subpersona: Mapping[str, object],
    *,
    matching_mask: np.ndarray | None = None,
) -> tuple[np.ndarray, int]:
    """Return exact `(empirical_dist, matching_n)` for `(qid, subpersona)`."""
    qid_key = str(qid)
    mask = matching_persona_mask(lookup, subpersona) if matching_mask is None else matching_mask
    qid_p_ids = lookup.qid_persona_ids[qid_key]
    qid_votes = lookup.qid_vote_counts[qid_key]

    matched = mask[qid_p_ids]
    vote_counts = qid_votes[matched].sum(axis=0)
    raw_total = float(vote_counts.sum())
    matching_n = int(round(raw_total))
    if matching_n < 1:
        raise ValueError(
            f"{lookup.dataset_name}/{qid_key}: expected matching_n >= 1 for subpersona={dict(subpersona)!r}, got {matching_n}"
        )
    if abs(raw_total - matching_n) > SIMPLEX_TOL:
        raise ValueError(
            f"{lookup.dataset_name}/{qid_key}: summed vote total {raw_total:.8f} is not an integer count"
        )
    prob_dist = validate_probability_distribution(
        vote_counts / float(matching_n),
        context=f"{lookup.dataset_name}/{qid_key}",
    )
    return prob_dist, matching_n


def _build_augmented_item(
    item: dict,
    *,
    subpersona: dict[str, object],
    prob_dist: np.ndarray,
    matching_n: int,
    sampled_k: int | str,
    is_full: bool,
    persona_names: Mapping[str, str] = ALL_PERSONA_NAMES,
) -> dict:
    """Return a shallow-copied item dict with updated record, soft target `y_flat`, and marginal metadata."""
    expected_options = item["num_options"][0]
    if len(prob_dist) != expected_options:
        raise ValueError(
            f"{item['dataset']}/{item['caseid']}/{item['qids']}: marginal dist length {len(prob_dist)} != "
            f"expected {expected_options}"
        )
    base_record = item["record"]
    updated_record = {
        **base_record,
        "personas": subpersona,
        "attribute": "+".join(subpersona.keys()) if subpersona else "none",
        "persona": ", ".join(f"{persona_names[col]}={val}" for col, val in subpersona.items()) if subpersona else "All",
        "n": matching_n,
        "human_dist": prob_dist,
    }
    return {
        **item,
        "record": updated_record,
        "y_flat": torch.from_numpy(prob_dist.copy()),
        "chars": item_chars(updated_record),
        "marginal_k": sampled_k,
        "marginal_effective_k": len(subpersona),
        "marginal_is_full": is_full,
        "marginal_n": matching_n,
    }


def augment_item_with_marginal(
    item: dict,
    lookup: MarginalLookup,
    k_schedule: Sequence[int | str],
    rng: random.Random,
    *,
    exact_full_target: bool = False,
) -> dict:
    """Augment one IID `(respondent, question)` item with a sampled `k`-trait empirical marginal.

    By default (`exact_full_target=False`), always pools over all respondents matching the shown traits —
    including `sampled_k == "full"` when multiple respondents share or cover that full persona — and reduces
    naturally to one-hot with `marginal_n == 1` whenever the persona is unique. Set `exact_full_target=True`
    only to force `k == "full"` items to keep the single respondent's one-hot target with `marginal_n == 1`.
    """
    if item["dataset"] != lookup.dataset_name:
        raise ValueError(f"Item dataset {item['dataset']!r} != lookup dataset {lookup.dataset_name!r}")
    if len(item["qids"]) != 1:
        raise ValueError(f"Expected single-question item, got qids={item['qids']!r}")

    full_persona = item["record"]["personas"]
    subpersona, sampled_k, is_full = sample_subpersona(full_persona, k_schedule, rng)

    if sampled_k == "full" and exact_full_target:
        prob_dist = validate_probability_distribution(
            item["record"]["human_dist"],
            context=f"{item['dataset']}/{item['caseid']}/{item['qids'][0]}",
        )
        matching_n = 1
    else:
        prob_dist, matching_n = lookup_marginal_dist(lookup, item["qids"][0], subpersona)

    return _build_augmented_item(
        item,
        subpersona=subpersona,
        prob_dist=prob_dist,
        matching_n=matching_n,
        sampled_k=sampled_k,
        is_full=is_full,
    )


def augment_batch_with_marginals(
    sample_items: Sequence[dict],
    lookup: MarginalLookup,
    k_schedule: Sequence[int | str],
    rng: random.Random,
    *,
    exact_full_target: bool = False,
) -> list[dict]:
    """Independently augment every item in an IID mini-batch with its own sampled sub-persona marginal."""
    if not sample_items:
        raise ValueError("sample_items must not be empty")
    return [
        augment_item_with_marginal(item, lookup, k_schedule, rng, exact_full_target=exact_full_target)
        for item in sample_items
    ]


def augment_group_with_marginal(
    group_items: Sequence[dict],
    lookup: MarginalLookup,
    k_schedule: Sequence[int | str],
    rng: random.Random,
    *,
    exact_full_target: bool = False,
) -> list[dict]:
    """Augment all questions of one respondent group with a single shared sampled sub-persona.

    Designed for respondent-grouped marginal training: samples `(k, subpersona)` once per respondent,
    intersects the persona mask once, and looks up exact empirical marginals for every question in the group.
    """
    if not group_items:
        raise ValueError("group_items must not be empty")
    first_persona = group_items[0]["record"]["personas"]
    for item in group_items:
        if item["dataset"] != lookup.dataset_name:
            raise ValueError(f"Item dataset {item['dataset']!r} != lookup dataset {lookup.dataset_name!r}")
        if len(item["qids"]) != 1:
            raise ValueError(f"Expected single-question item in group, got qids={item['qids']!r}")
        if item["record"]["personas"] != first_persona:
            raise ValueError(
                f"All items in a respondent group must share the same full persona "
                f"(caseid {item['caseid']!r} differs from {group_items[0]['caseid']!r})"
            )

    subpersona, sampled_k, is_full = sample_subpersona(first_persona, k_schedule, rng)
    use_exact_full = sampled_k == "full" and exact_full_target
    shared_mask = None if use_exact_full else matching_persona_mask(lookup, subpersona)

    augmented_group: list[dict] = []
    for item in group_items:
        if use_exact_full:
            prob_dist = validate_probability_distribution(
                item["record"]["human_dist"],
                context=f"{item['dataset']}/{item['caseid']}/{item['qids'][0]}",
            )
            matching_n = 1
        else:
            prob_dist, matching_n = lookup_marginal_dist(
                lookup, item["qids"][0], subpersona, matching_mask=shared_mask
            )
        augmented_group.append(
            _build_augmented_item(
                item,
                subpersona=subpersona,
                prob_dist=prob_dist,
                matching_n=matching_n,
                sampled_k=sampled_k,
                is_full=is_full,
            )
        )
    return augmented_group


def _entropy_bits(dist: np.ndarray) -> float:
    """Shannon entropy H(p) in bits of a probability distribution."""
    positive = dist[dist > 0.0]
    return float(-np.sum(positive * np.log2(positive)))


def summarize_marginal_lookup(
    items: Sequence[dict],
    lookup: MarginalLookup,
    k_schedule: Sequence[int | str],
    *,
    exact_full_target: bool = False,
    seed: int = 0,
    max_items: int = 2000,
) -> pd.DataFrame:
    """Inspect empirical subgroup size (`n`) and target entropy across each unique `k` in `k_schedule`."""
    schedule = validate_k_schedule(k_schedule)
    if not items:
        raise ValueError("items must not be empty")
    if not isinstance(max_items, int) or isinstance(max_items, bool) or max_items < 1:
        raise ValueError(f"max_items must be a positive int, got {max_items!r}")

    rng = random.Random(seed)
    probe_items = list(items) if len(items) <= max_items else rng.sample(list(items), max_items)

    # Deduplicate schedule entries while preserving order, and record each entry's sampling weight
    unique_ks: list[int | str] = []
    for entry in schedule:
        if entry not in unique_ks:
            unique_ks.append(entry)

    rows = []
    for k_entry in unique_ks:
        k_weight = schedule.count(k_entry) / len(schedule)
        ns: list[int] = []
        entropies: list[float] = []
        eff_ks: list[int] = []
        for item in probe_items:
            aug = augment_item_with_marginal(
                item, lookup, (k_entry,), rng, exact_full_target=exact_full_target
            )
            ns.append(aug["marginal_n"])
            eff_ks.append(aug["marginal_effective_k"])
            entropies.append(_entropy_bits(aug["record"]["human_dist"]))
        n_arr = np.asarray(ns, dtype=np.float64)
        rows.append(
            {
                "k": str(k_entry),
                "schedule_prob": round(k_weight, 4),
                "mean_effective_k": round(float(np.mean(eff_ks)), 2),
                "mean_n": round(float(n_arr.mean()), 2),
                "median_n": round(float(np.median(n_arr)), 1),
                "min_n": int(n_arr.min()),
                "max_n": int(n_arr.max()),
                "frac_soft_n_gt_1": round(float((n_arr > 1).mean()), 4),
                "mean_entropy_bits": round(float(np.mean(entropies)), 4),
            }
        )
    return pd.DataFrame(rows).set_index("k")
