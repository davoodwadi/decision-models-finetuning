"""Exact OLS design matrices, Option A normalized part-worths, and Experiment 2 evaluation metrics.

Profile attributes are decoded directly from `PROFILE_ID_TO_TUPLE` in `exp2/data/kreps2021/stimulus.py`
rather than parsing free text.
"""

from __future__ import annotations

from collections.abc import Collection, Sequence
from dataclasses import dataclass
from pathlib import Path
import sys
from typing import Literal

import numpy as np
import pandas as pd

# Ensure `import data.*` resolves to the frozen local snapshot under `exp2/data/`
EXP2_DIR = Path(__file__).resolve().parents[1]
if str(EXP2_DIR) not in sys.path:
    sys.path.insert(0, str(EXP2_DIR))

from data.kreps2021.stimulus import PROFILE_ID_TO_TUPLE as VACCINES_2021_PROFILE_TO_TUPLE
from data.vaccines2020 import (
    VACCINES_2020_AMCE_TERMS,
    vaccines2020_design_row,
)


@dataclass(frozen=True)
class AttributeSpec:
    """One discrete conjoint attribute with its omitted reference level and non-reference level labels."""

    attribute_name: str
    reference_label: str
    non_reference_labels: tuple[str, ...]

    @property
    def num_levels(self) -> int:
        return 1 + len(self.non_reference_labels)

    @property
    def all_labels(self) -> tuple[str, ...]:
        return (self.reference_label, *self.non_reference_labels)


# Vaccines 2021 (binary conjoint): 5 attributes -> 11 OLS slopes -> 16 normalized part-worth levels.
# Tuple order in VACCINES_2021_PROFILE_TO_TUPLE: (efficacy, side_effects, fda, manufacturer, cost), 0-based.
VACCINES_2021_ATTRIBUTES: tuple[AttributeSpec, ...] = (
    AttributeSpec("Efficacy", "Efficacy: 50%", ("Efficacy: 70%", "Efficacy: 90%")),
    AttributeSpec(
        "Mild side effects",
        "Mild side effects: 1 in 10",
        ("Mild side effects: 1 in 4", "Mild side effects: 1 in 2"),
    ),
    AttributeSpec("FDA", "FDA: Full approval", ("FDA: EUA",)),
    AttributeSpec(
        "Manufacturer",
        "Manufacturer: Pfizer",
        ("Manufacturer: Moderna", "Manufacturer: AstraZeneca", "Manufacturer: Johnson & Johnson"),
    ),
    AttributeSpec(
        "Cost / incentive",
        "Cost: Free",
        ("Cost: $20 co-pay", "Cost: $10 incentive", "Cost: $100 incentive"),
    ),
)

# Vaccines 2020 (3-option paired-profile conjoint, Kreps et al. 2020): 7 attributes -> 11 OLS slopes -> 18 normalized levels.
VACCINES_2020_ATTRIBUTES: tuple[AttributeSpec, ...] = (
    AttributeSpec("Efficacy", "Efficacy: 50%", ("Efficacy: 70% vs 50%", "Efficacy: 90% vs 50%")),
    AttributeSpec("Duration", "Duration: 1y", ("Duration: 5y vs 1y",)),
    AttributeSpec(
        "Severe side effects",
        "Severe side effects: 1/10k",
        ("Severe side effects: 1/1M vs 1/10k",),
    ),
    AttributeSpec(
        "Mild side effects",
        "Mild side effects: 1/10",
        ("Mild side effects: 1/30 vs 1/10",),
    ),
    AttributeSpec("FDA approval", "FDA: Full approval", ("FDA: EUA vs Full approval",)),
    AttributeSpec("Origin", "Origin: US", ("Origin: UK vs US", "Origin: China vs US")),
    AttributeSpec(
        "Endorsed by",
        "Endorsed: Trump",
        ("Endorsed: Biden vs Trump", "Endorsed: CDC vs Trump", "Endorsed: WHO vs Trump"),
    ),
)


@dataclass(frozen=True)
class DesignBundle:
    """Precomputed OLS design matrix and aligned human outcome vector for a conjoint study."""

    dataset_name: str
    attributes: tuple[AttributeSpec, ...]
    design_matrix: np.ndarray        # shape (num_ols_rows, 1 + num_slopes); column 0 is intercept
    slope_names: tuple[str, ...]
    level_names: tuple[str, ...]
    row_respondent_ids: np.ndarray   # shape (num_ols_rows,); respondent ID for every OLS row
    row_question_ids: np.ndarray     # shape (num_ols_rows,); question ID (qid) for every OLS row
    human_outcomes: np.ndarray       # shape (num_ols_rows,); human choice outcome per OLS row
    rows_per_task: int = 1
    num_options: int = 2

    def __post_init__(self) -> None:
        if self.rows_per_task not in (1, 2):
            raise ValueError(f"rows_per_task must be 1 or 2, got {self.rows_per_task}")
        if self.num_options < 2:
            raise ValueError(f"num_options must be >= 2, got {self.num_options}")
        if self.rows_per_task == 1 and self.num_options != 2:
            raise ValueError(f"rows_per_task=1 requires num_options=2, got {self.num_options}")
        if self.rows_per_task == 2 and self.num_options != 3:
            raise ValueError(f"rows_per_task=2 requires num_options=3, got {self.num_options}")
        if self.design_matrix.shape[0] % self.rows_per_task != 0:
            raise ValueError(
                f"design_matrix rows ({self.design_matrix.shape[0]}) must be divisible by rows_per_task ({self.rows_per_task})"
            )

    @property
    def num_tasks(self) -> int:
        return int(self.design_matrix.shape[0] // self.rows_per_task)

    def to_dataframe(self) -> pd.DataFrame:
        """Return the design matrix as a readable pandas DataFrame for direct row-by-row inspection."""
        df = pd.DataFrame(self.design_matrix, columns=["intercept", *self.slope_names])
        df.insert(0, "human_outcome", self.human_outcomes)
        df.insert(0, "qid", self.row_question_ids)
        df.insert(0, "CASEID", self.row_respondent_ids)
        return df


@dataclass(frozen=True)
class RespondentSplit:
    """Validated nested `(S_n, U_n)` respondent partition and disjoint internal `K`-fold splits inside `S_n`."""

    recruited_ids: tuple[str, ...]
    unrecruited_ids: tuple[str, ...]
    recruited_mask: np.ndarray       # boolean task mask (len == len(choice_df))
    unrecruited_mask: np.ndarray     # boolean task mask (len == len(choice_df))
    fold_val_id_sets: tuple[frozenset[str], ...]


SamplingStrategy = Literal["random", "stratified_marginal", "stratified_joint"]
VALID_SAMPLING_STRATEGIES: tuple[str, ...] = ("random", "stratified_marginal", "stratified_joint")
_MISSING_PERSONA_TOKEN = "__MISSING__"


def _extract_respondent_persona_frame(
    choice_df: pd.DataFrame,
    stratify_cols: Sequence[str],
) -> pd.DataFrame:
    """Return one sorted row per respondent (`CASEID`) with validated constant `stratify_cols`."""
    cols = [str(col) for col in stratify_cols]
    if not cols:
        raise ValueError("stratify_cols must be non-empty when using stratified sampling")
    if len(set(cols)) != len(cols):
        raise ValueError(f"stratify_cols contains duplicate columns: {cols}")
    missing_cols = [col for col in cols if col not in choice_df.columns]
    if missing_cols:
        raise KeyError(f"stratify_cols missing from choice_df: {missing_cols}")

    work = choice_df[["CASEID", *cols]].copy()
    work["CASEID"] = work["CASEID"].astype(str)
    for col in cols:
        work[col] = work[col].astype("object").where(work[col].notna(), _MISSING_PERSONA_TOKEN).astype(str)

    # Verify every stratification attribute is constant within each respondent (fail-fast)
    per_resp_nunique = work.groupby("CASEID", sort=True)[cols].nunique(dropna=False)
    bad_cols = [col for col in cols if int(per_resp_nunique[col].max()) > 1]
    if bad_cols:
        raise ValueError(
            f"Stratification columns vary within the same CASEID (must be respondent-level): {bad_cols}"
        )

    return work.drop_duplicates(subset=["CASEID"], keep="first").sort_values("CASEID").reset_index(drop=True)


def _build_persona_onehot_matrix(resp_df: pd.DataFrame, stratify_cols: Sequence[str]) -> np.ndarray:
    """One-hot encode respondent-level `stratify_cols` (every respondent has equal L2 norm sqrt(|cols|))."""
    blocks: list[np.ndarray] = []
    for col in stratify_cols:
        values = resp_df[col].to_numpy()
        categories = sorted(set(values.tolist()))
        cat_to_idx = {cat: idx for idx, cat in enumerate(categories)}
        mat = np.zeros((len(resp_df), len(categories)), dtype=np.float64)
        for row_idx, val in enumerate(values):
            mat[row_idx, cat_to_idx[val]] = 1.0
        blocks.append(mat)
    return np.hstack(blocks)


def _select_stratified_marginal(
    resp_df: pd.DataFrame,
    stratify_cols: Sequence[str],
    *,
    n_recruited: int,
    seed: int,
    top_k: int,
) -> tuple[tuple[str, ...], tuple[str, ...]]:
    """Draw a strictly nested, persona-balanced sample via sequential top-k marginal discrepancy minimization.

    Uses only respondent persona attributes (zero choice outcomes). At step `t = 1..n_recruited`,
    scores every remaining respondent by incremental squared L2 marginal discrepancy against the
    full-population marginal vector `target`, and draws uniformly from the `top_k` lowest-discrepancy
    candidates (including ties). Contiguous prefixes `S_n` are strictly nested across `n` for a fixed
    `(seed, stratify_cols, top_k)`, and contiguous slices form persona-balanced K-fold splits.
    """
    if top_k < 1:
        raise ValueError(f"stratify_top_k must be >= 1, got {top_k}")

    onehot = _build_persona_onehot_matrix(resp_df, stratify_cols)
    target = onehot.mean(axis=0)
    num_resp = len(resp_df)
    available = np.ones(num_resp, dtype=bool)
    counts = np.zeros(onehot.shape[1], dtype=np.float64)
    rng = np.random.default_rng(seed)

    chosen_indices: list[int] = []
    for step_t in range(1, n_recruited + 1):
        # Since every respondent has identical ||z_i||^2 = len(stratify_cols), minimizing
        # ||(counts + z_i) - step_t * target||^2 reduces exactly to minimizing z_i @ (counts - step_t * target).
        deficit = counts - float(step_t) * target
        scores = onehot @ deficit
        scores[~available] = np.inf
        k_eff = min(top_k, int(available.sum()))
        threshold = float(np.partition(scores, k_eff - 1)[k_eff - 1])
        candidates = np.flatnonzero(available & (scores <= threshold + 1e-12))
        pick = int(rng.choice(candidates))
        available[pick] = False
        counts += onehot[pick]
        chosen_indices.append(pick)

    caseids = resp_df["CASEID"].to_numpy()
    recruited_ids = tuple(str(caseids[i]) for i in chosen_indices)
    remaining_indices = np.flatnonzero(available)
    unrecruited_ids = tuple(str(caseids[i]) for i in rng.permutation(remaining_indices))
    return recruited_ids, unrecruited_ids


def _select_stratified_joint(
    resp_df: pd.DataFrame,
    stratify_cols: Sequence[str],
    *,
    n_recruited: int,
    seed: int,
) -> tuple[tuple[str, ...], tuple[str, ...]]:
    """Draw a proportional joint-cell stratified sample via largest-remainder (Hamilton) allocation."""
    rng = np.random.default_rng(seed)
    joint_keys = resp_df[list(stratify_cols)].agg("|".join, axis=1)
    groups: dict[str, list[int]] = {}
    for row_idx, key in enumerate(joint_keys):
        groups.setdefault(str(key), []).append(row_idx)

    strata = sorted(groups.keys())
    sizes = np.array([len(groups[k]) for k in strata], dtype=np.float64)
    exact_alloc = sizes / sizes.sum() * float(n_recruited)
    alloc = np.floor(exact_alloc).astype(int)
    remainder = n_recruited - int(alloc.sum())
    if remainder > 0:
        frac = exact_alloc - alloc
        tie_breaker = rng.random(len(strata))
        order = np.lexsort((-tie_breaker, -frac))
        for stratum_idx in order:
            if remainder == 0:
                break
            if alloc[stratum_idx] < len(groups[strata[stratum_idx]]):
                alloc[stratum_idx] += 1
                remainder -= 1
    if int(alloc.sum()) != n_recruited:
        raise AssertionError(f"Proportional allocation sum {int(alloc.sum())} != n_recruited={n_recruited}")

    # Keep recruited respondents grouped by shuffled stratum so round-robin fold assignment balances strata
    chosen_indices: list[int] = []
    chosen_set: set[int] = set()
    stratum_order = rng.permutation(len(strata))
    for stratum_idx in stratum_order:
        count = int(alloc[stratum_idx])
        if count > 0:
            picked = rng.choice(groups[strata[stratum_idx]], size=count, replace=False).tolist()
            chosen_indices.extend(int(i) for i in picked)
            chosen_set.update(int(i) for i in picked)

    caseids = resp_df["CASEID"].to_numpy()
    recruited_ids = tuple(str(caseids[i]) for i in chosen_indices)
    remaining_indices = np.array([i for i in range(len(resp_df)) if i not in chosen_set], dtype=int)
    unrecruited_ids = tuple(str(caseids[i]) for i in rng.permutation(remaining_indices))
    return recruited_ids, unrecruited_ids


def build_respondent_split(
    choice_df: pd.DataFrame,
    *,
    n_recruited: int,
    seed: int,
    n_folds: int,
    sampling: SamplingStrategy = "random",
    stratify_cols: Sequence[str] | None = None,
    stratify_top_k: int = 10,
) -> RespondentSplit:
    """Construct `(S_n, U_n)` respondent sets and disjoint `K`-fold splits strictly inside `S_n`.

    Supports three respondent sampling strategies (all strictly using respondent IDs / persona
    attributes and never choice outcomes):
      - `"random"` (default): shuffle sorted respondents with `np.random.default_rng(seed)` and take
        the first `n_recruited` (`S_n` is nested across `n`).
      - `"stratified_marginal"`: sequential top-`stratify_top_k` marginal-balanced sampling across all
        `stratify_cols` simultaneously (`S_n` is nested across `n`, and contiguous `K`-fold chunks are
        automatically persona-balanced).
      - `"stratified_joint"`: proportional largest-remainder (Hamilton) stratified sampling on the
        joint cross-tabulation of `stratify_cols`, with round-robin fold assignment across strata.
    """
    if sampling not in VALID_SAMPLING_STRATEGIES:
        raise ValueError(f"Unknown sampling strategy {sampling!r}; expected one of {VALID_SAMPLING_STRATEGIES}")
    if sampling == "random" and stratify_cols is not None:
        raise ValueError("stratify_cols must be None when sampling='random'")

    all_respondent_ids = sorted(choice_df["CASEID"].astype(str).unique().tolist())
    total_respondents = len(all_respondent_ids)
    if n_folds < 2:
        raise ValueError(f"n_folds must be >= 2, got {n_folds}")
    if n_recruited < n_folds or n_recruited >= total_respondents:
        raise ValueError(
            f"Expected {n_folds} <= n_recruited < {total_respondents}, got n_recruited={n_recruited}"
        )

    if sampling == "random":
        shuffled_ids = np.random.default_rng(seed).permutation(all_respondent_ids).tolist()
        recruited_ids = tuple(shuffled_ids[:n_recruited])
        unrecruited_ids = tuple(shuffled_ids[n_recruited:])
        fold_val_id_sets = tuple(frozenset(chunk.tolist()) for chunk in np.array_split(recruited_ids, n_folds))
    elif sampling == "stratified_marginal":
        if stratify_cols is None:
            raise ValueError("stratify_cols must be provided when sampling='stratified_marginal'")
        resp_df = _extract_respondent_persona_frame(choice_df, stratify_cols)
        recruited_ids, unrecruited_ids = _select_stratified_marginal(
            resp_df,
            stratify_cols,
            n_recruited=n_recruited,
            seed=seed,
            top_k=stratify_top_k,
        )
        # Sequential balanced prefixes make contiguous chunks naturally balanced across folds
        fold_val_id_sets = tuple(frozenset(chunk.tolist()) for chunk in np.array_split(recruited_ids, n_folds))
    else:
        if stratify_cols is None:
            raise ValueError("stratify_cols must be provided when sampling='stratified_joint'")
        resp_df = _extract_respondent_persona_frame(choice_df, stratify_cols)
        recruited_ids, unrecruited_ids = _select_stratified_joint(
            resp_df,
            stratify_cols,
            n_recruited=n_recruited,
            seed=seed,
        )
        # Round-robin across stratum-ordered recruited_ids distributes every stratum evenly across folds
        fold_val_id_sets = tuple(frozenset(recruited_ids[k::n_folds]) for k in range(n_folds))

    recruited_set = set(recruited_ids)
    unrecruited_set = set(unrecruited_ids)
    if recruited_set & unrecruited_set:
        raise AssertionError("S_n and U_n must be disjoint")
    if len(recruited_set) != n_recruited or len(recruited_set) + len(unrecruited_set) != total_respondents:
        raise AssertionError("S_n and U_n must form an exact partition of all respondents")

    if any(len(fold_ids) == 0 for fold_ids in fold_val_id_sets):
        raise AssertionError("Every CV fold must contain at least 1 respondent")
    union_fold_ids = frozenset().union(*fold_val_id_sets)
    if union_fold_ids != recruited_set or sum(len(s) for s in fold_val_id_sets) != len(recruited_set):
        raise AssertionError("CV folds must form an exact pairwise-disjoint partition of S_n")

    caseid_series = choice_df["CASEID"].astype(str)
    recruited_mask = caseid_series.isin(recruited_set).to_numpy()
    unrecruited_mask = ~recruited_mask
    return RespondentSplit(
        recruited_ids=recruited_ids,
        unrecruited_ids=unrecruited_ids,
        recruited_mask=recruited_mask,
        unrecruited_mask=unrecruited_mask,
        fold_val_id_sets=fold_val_id_sets,
    )


def build_respondent_split_from_config(choice_df: pd.DataFrame, run_cfg: dict) -> RespondentSplit:
    """Reconstruct the exact `RespondentSplit` specified by a saved run's `config.json`."""
    sampling = str(run_cfg.get("sampling", "random"))
    stratify_cols = run_cfg.get("stratify_cols")
    stratify_top_k = int(run_cfg.get("stratify_top_k", 10))
    return build_respondent_split(
        choice_df,
        n_recruited=int(run_cfg["n_recruited"]),
        seed=int(run_cfg["seed"]),
        n_folds=int(run_cfg["n_folds"]),
        sampling=sampling,  # type: ignore[arg-type]
        stratify_cols=stratify_cols if sampling != "random" else None,
        stratify_top_k=stratify_top_k,
    )


def _encode_profile_as_dummy_row(
    profile_codes: tuple[int, ...],
    attributes: tuple[AttributeSpec, ...],
) -> list[float]:
    """Convert one 0-based attribute-code tuple into `[1.0 (intercept), dummy_1, ..., dummy_d]`."""
    if len(profile_codes) != len(attributes):
        raise ValueError(f"Profile tuple length {len(profile_codes)} != {len(attributes)} attributes")

    # Column 0 is always the OLS intercept
    dummy_row = [1.0]
    for raw_code, attr in zip(profile_codes, attributes, strict=True):
        if raw_code < 0 or raw_code >= attr.num_levels:
            raise ValueError(
                f"Attribute {attr.attribute_name!r}: out-of-range code {raw_code} "
                f"(expected 0..{attr.num_levels - 1})"
            )
        # Level 0 is the omitted reference category; create indicators for levels 1..(L_a - 1)
        for non_ref_level in range(1, attr.num_levels):
            dummy_row.append(1.0 if raw_code == non_ref_level else 0.0)
    return dummy_row


def build_vaccines_2021_design(vaccines_2021_df: pd.DataFrame) -> DesignBundle:
    """Build the OLS design bundle for Vaccines 2021 (1 OLS row per task; outcome = chose vaccine)."""
    design_rows: list[list[float]] = []
    human_outcomes: list[float] = []
    row_respondent_ids: list[str] = []
    row_question_ids: list[str] = []

    for question_id, respondent_id, one_hot_vec in zip(
        vaccines_2021_df["qid"], vaccines_2021_df["CASEID"], vaccines_2021_df["one_hot"], strict=True
    ):
        qid_parts = str(question_id).split(":")
        if len(qid_parts) != 3 or qid_parts[0] != "kreps2021" or qid_parts[1] != "vax_bin":
            raise ValueError(f"Unexpected Vaccines 2021 qid format: {question_id!r}")
        profile_id = qid_parts[2]
        if profile_id not in VACCINES_2021_PROFILE_TO_TUPLE:
            raise KeyError(f"Unknown Vaccines 2021 profile id {profile_id!r} in qid {question_id!r}")

        one_hot = np.asarray(one_hot_vec, dtype=np.float64)
        if one_hot.shape != (2,):
            raise ValueError(f"{question_id}: expected length-2 one_hot, got shape {one_hot.shape}")

        design_rows.append(
            _encode_profile_as_dummy_row(
                VACCINES_2021_PROFILE_TO_TUPLE[profile_id],
                VACCINES_2021_ATTRIBUTES,
            )
        )
        # Option 0 is "I would choose to get this vaccine"
        human_outcomes.append(float(one_hot[0]))
        row_respondent_ids.append(str(respondent_id))
        row_question_ids.append(str(question_id))

    design_matrix = np.asarray(design_rows, dtype=np.float64)
    slope_names = tuple(label for attr in VACCINES_2021_ATTRIBUTES for label in attr.non_reference_labels)
    level_names = tuple(label for attr in VACCINES_2021_ATTRIBUTES for label in attr.all_labels)
    if design_matrix.shape != (len(vaccines_2021_df), 1 + len(slope_names)):
        raise AssertionError(f"Unexpected Vaccines 2021 design_matrix shape {design_matrix.shape}")

    return DesignBundle(
        dataset_name="vaccines_2021",
        attributes=VACCINES_2021_ATTRIBUTES,
        design_matrix=design_matrix,
        slope_names=slope_names,
        level_names=level_names,
        row_respondent_ids=np.asarray(row_respondent_ids, dtype=object),
        row_question_ids=np.asarray(row_question_ids, dtype=object),
        human_outcomes=np.asarray(human_outcomes, dtype=np.float64),
        rows_per_task=1,
        num_options=2,
    )


def build_vaccines_2020_design(vaccines_2020_df: pd.DataFrame) -> DesignBundle:
    """Build the 2-profile-rows-per-task OLS design matrix for Vaccines 2020 (`v == 'vax_choice'`).

    Matches Kreps et al. (2020, JAMA Network Open) Table 3 Model 1 and Study 1's `beta_ols/covid.py`:
    each 3-option task (`Vaccine A`, `Vaccine B`, `neither`) contributes two profile rows whose
    outcomes are `one_hot[0]` and `one_hot[1]` (both `0.0` when the respondent chooses neither).
    """
    required_columns = ("CASEID", "qid", "one_hot")
    missing_columns = [col for col in required_columns if col not in vaccines_2020_df.columns]
    if missing_columns:
        raise KeyError(f"Vaccines 2020 DataFrame is missing required columns: {missing_columns}")
    if vaccines_2020_df.empty:
        raise ValueError("Vaccines 2020 DataFrame is empty")

    expected_amce_labels = tuple(label for _, _, label in VACCINES_2020_AMCE_TERMS)
    slope_names = tuple(label for attr in VACCINES_2020_ATTRIBUTES for label in attr.non_reference_labels)
    level_names = tuple(label for attr in VACCINES_2020_ATTRIBUTES for label in attr.all_labels)
    if slope_names != expected_amce_labels:
        raise AssertionError(f"VACCINES_2020_ATTRIBUTES slope mismatch: {slope_names} != {expected_amce_labels}")

    design_rows: list[list[float]] = []
    human_outcomes: list[float] = []
    row_respondent_ids: list[str] = []
    row_question_ids: list[str] = []

    for question_id, respondent_id, one_hot_vec in zip(
        vaccines_2020_df["qid"], vaccines_2020_df["CASEID"], vaccines_2020_df["one_hot"], strict=True
    ):
        qid_str = str(question_id)
        qid_parts = qid_str.split(":")
        if len(qid_parts) != 3 or "_" not in qid_parts[2]:
            raise ValueError(
                f"Unexpected Vaccines 2020 qid format: {question_id!r} (expected 'covid:vax_choice:pXXX_pYYY')"
            )
        pair_parts = qid_parts[2].split("_")
        if len(pair_parts) != 2:
            raise ValueError(f"Expected 2 profile IDs in Vaccines 2020 qid {question_id!r}")
        profile_a, profile_b = pair_parts

        one_hot = np.asarray(one_hot_vec, dtype=np.float64)
        if one_hot.shape != (3,) or sorted(one_hot.tolist()) != [0.0, 0.0, 1.0]:
            raise ValueError(f"{question_id}: expected 3-option one_hot, got {one_hot!r}")

        cid_str = str(respondent_id)
        design_rows.append(vaccines2020_design_row(profile_a))
        design_rows.append(vaccines2020_design_row(profile_b))
        human_outcomes.append(float(one_hot[0]))
        human_outcomes.append(float(one_hot[1]))
        row_respondent_ids.append(cid_str)
        row_respondent_ids.append(cid_str)
        row_question_ids.append(qid_str)
        row_question_ids.append(qid_str)

    design_matrix = np.asarray(design_rows, dtype=np.float64)
    expected_shape = (2 * len(vaccines_2020_df), 1 + len(slope_names))
    if design_matrix.shape != expected_shape:
        raise AssertionError(
            f"Unexpected Vaccines 2020 design_matrix shape {design_matrix.shape}, expected {expected_shape}"
        )

    return DesignBundle(
        dataset_name="vaccines_2020",
        attributes=VACCINES_2020_ATTRIBUTES,
        design_matrix=design_matrix,
        slope_names=slope_names,
        level_names=level_names,
        row_respondent_ids=np.asarray(row_respondent_ids, dtype=object),
        row_question_ids=np.asarray(row_question_ids, dtype=object),
        human_outcomes=np.asarray(human_outcomes, dtype=np.float64),
        rows_per_task=2,
        num_options=3,
    )


def task_probs_to_ols_outcomes(task_probabilities: np.ndarray, design: DesignBundle) -> np.ndarray:
    """Convert per-task choice probabilities `(num_tasks, num_options)` into an OLS outcome vector."""
    probs = np.asarray(task_probabilities, dtype=np.float64)
    expected_num_tasks = design.num_tasks
    if probs.shape != (expected_num_tasks, design.num_options):
        raise ValueError(
            f"{design.dataset_name}: expected task_probabilities shape "
            f"{(expected_num_tasks, design.num_options)}, got {probs.shape}"
        )
    if not np.all(np.isfinite(probs)):
        raise ValueError(f"{design.dataset_name}: non-finite values in task_probabilities")
    if design.rows_per_task == 1:
        return probs[:, 0].copy()
    return probs[:, :2].reshape(-1).copy()


def fit_ols_slopes(design_matrix: np.ndarray, outcomes: np.ndarray) -> np.ndarray:
    """Fit full-rank OLS via `np.linalg.lstsq` and return the non-intercept slope vector."""
    if design_matrix.ndim != 2 or outcomes.ndim != 1 or design_matrix.shape[0] != outcomes.shape[0]:
        raise ValueError(f"Incompatible shapes design_matrix={design_matrix.shape}, outcomes={outcomes.shape}")
    coefficients, _, matrix_rank, _ = np.linalg.lstsq(design_matrix, outcomes, rcond=None)
    if matrix_rank < design_matrix.shape[1]:
        raise np.linalg.LinAlgError(
            f"Rank-deficient design matrix: rank={matrix_rank} < num_columns={design_matrix.shape[1]}"
        )
    # Drop column 0 (the intercept) and return only attribute-level slopes
    return coefficients[1:]


def normalize_partworths(raw_slopes: np.ndarray, attributes: tuple[AttributeSpec, ...]) -> np.ndarray:
    """Option A normalization: restore reference level at 0, zero-center per attribute, scale to unit mean range."""
    slopes = np.asarray(raw_slopes, dtype=np.float64)
    expected_num_slopes = sum(attr.num_levels - 1 for attr in attributes)
    if slopes.shape != (expected_num_slopes,):
        raise ValueError(f"Expected {expected_num_slopes} raw slopes, got shape {slopes.shape}")

    centered_attribute_blocks: list[np.ndarray] = []
    attribute_ranges: list[float] = []
    slope_cursor = 0
    for attr in attributes:
        num_non_ref = attr.num_levels - 1
        # Prepend 0.0 for the omitted reference level, then subtract the attribute mean
        level_utilities = np.concatenate(([0.0], slopes[slope_cursor : slope_cursor + num_non_ref]))
        slope_cursor += num_non_ref
        centered_utilities = level_utilities - level_utilities.mean()
        centered_attribute_blocks.append(centered_utilities)
        attribute_ranges.append(float(centered_utilities.max() - centered_utilities.min()))

    # Divide all centered levels by the mean within-attribute range so average range equals 1
    mean_attribute_range = float(np.mean(attribute_ranges))
    if not np.isfinite(mean_attribute_range) or mean_attribute_range <= 0.0:
        raise ValueError(f"Degenerate part-worths with non-positive mean range: {mean_attribute_range}")

    return np.concatenate([block / mean_attribute_range for block in centered_attribute_blocks])


def normalized_mse(predicted_partworths: np.ndarray, reference_partworths: np.ndarray) -> float:
    """Mean squared error across all `P` Option A normalized part-worth levels."""
    pred = np.asarray(predicted_partworths, dtype=np.float64)
    ref = np.asarray(reference_partworths, dtype=np.float64)
    if pred.shape != ref.shape or pred.ndim != 1:
        raise ValueError(f"Shape mismatch in normalized_mse: {pred.shape} vs {ref.shape}")
    return float(np.mean((pred - ref) ** 2))


def compute_full_sample_mse(design: DesignBundle, task_probabilities: np.ndarray) -> float:
    """Compute model-only full-sample Option A part-worth MSE vs. the full human benchmark."""
    human_full_partworths = normalize_partworths(
        fit_ols_slopes(design.design_matrix, design.human_outcomes), design.attributes
    )
    model_outcomes = task_probs_to_ols_outcomes(task_probabilities, design)
    model_partworths = normalize_partworths(
        fit_ols_slopes(design.design_matrix, model_outcomes), design.attributes
    )
    return normalized_mse(model_partworths, human_full_partworths)


def _subset_normalized_partworths(
    design: DesignBundle,
    row_indices: Sequence[int] | np.ndarray,
    task_probabilities: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """Fit Option A normalized `(model_partworths, human_partworths)` on a validated subset of tasks."""
    idx = np.asarray(row_indices, dtype=np.int64)
    if idx.ndim != 1 or idx.size == 0:
        raise ValueError(f"row_indices must be a non-empty 1D sequence, got shape {idx.shape}")
    num_total_tasks = design.num_tasks
    if int(idx.min()) < 0 or int(idx.max()) >= num_total_tasks:
        raise ValueError(f"row_indices out of bounds for design with {num_total_tasks} tasks")
    if len(np.unique(idx)) != idx.size:
        raise ValueError("row_indices contains duplicate task indices")

    probs = np.asarray(task_probabilities, dtype=np.float64)
    if probs.shape != (idx.size, design.num_options) or not np.all(np.isfinite(probs)):
        raise ValueError(
            f"{design.dataset_name}: expected finite task_probabilities shape "
            f"{(idx.size, design.num_options)}, got {probs.shape}"
        )

    if design.rows_per_task == 1:
        ols_indices = idx
        model_outcomes = probs[:, 0]
    else:
        ols_indices = np.column_stack((2 * idx, 2 * idx + 1)).reshape(-1)
        model_outcomes = probs[:, :2].reshape(-1)

    sub_matrix = design.design_matrix[ols_indices]
    human_outcomes = design.human_outcomes[ols_indices]
    human_partworths = normalize_partworths(fit_ols_slopes(sub_matrix, human_outcomes), design.attributes)
    model_partworths = normalize_partworths(fit_ols_slopes(sub_matrix, model_outcomes), design.attributes)
    return model_partworths, human_partworths


def partworth_cosine_similarity(
    predicted_partworths: np.ndarray,
    reference_partworths: np.ndarray,
) -> float:
    """Scale-invariant cosine similarity between two `P`-dimensional part-worth vectors."""
    pred = np.asarray(predicted_partworths, dtype=np.float64)
    ref = np.asarray(reference_partworths, dtype=np.float64)
    if pred.shape != ref.shape or pred.ndim != 1:
        raise ValueError(f"Shape mismatch in partworth_cosine_similarity: {pred.shape} vs {ref.shape}")
    pred_norm = float(np.linalg.norm(pred))
    ref_norm = float(np.linalg.norm(ref))
    if not np.isfinite(pred_norm) or pred_norm <= 0.0:
        raise ValueError(f"Degenerate predicted_partworths with non-positive norm: {pred_norm}")
    if not np.isfinite(ref_norm) or ref_norm <= 0.0:
        raise ValueError(f"Degenerate reference_partworths with non-positive norm: {ref_norm}")
    cosine = float(np.dot(pred, ref) / (pred_norm * ref_norm))
    if not np.isfinite(cosine) or abs(cosine) > 1.0 + 1e-9:
        raise ValueError(f"Unexpected cosine similarity out of bounds: {cosine}")
    return float(np.clip(cosine, -1.0, 1.0))


def compute_subset_partworth_metrics(
    design: DesignBundle,
    row_indices: Sequence[int] | np.ndarray,
    task_probabilities: np.ndarray,
) -> tuple[float, float]:
    """Compute `(normalized_mse, cosine_similarity)` between `task_probabilities` and human choices on `row_indices`."""
    model_partworths, human_partworths = _subset_normalized_partworths(
        design, row_indices, task_probabilities
    )
    return (
        normalized_mse(model_partworths, human_partworths),
        partworth_cosine_similarity(model_partworths, human_partworths),
    )


def compute_subset_partworth_mse(
    design: DesignBundle,
    row_indices: Sequence[int] | np.ndarray,
    task_probabilities: np.ndarray,
) -> float:
    """Compute Option A normalized part-worth MSE between `task_probabilities` and human choices on `row_indices`.

    Designed for out-of-fold CV evaluation inside `S_n`. Raises `ValueError` on shape/index
    mismatches and `np.linalg.LinAlgError` if `design.design_matrix[row_indices]` is rank-deficient.
    """
    model_partworths, human_partworths = _subset_normalized_partworths(
        design, row_indices, task_probabilities
    )
    return normalized_mse(model_partworths, human_partworths)


def compute_subset_partworth_cosine(
    design: DesignBundle,
    row_indices: Sequence[int] | np.ndarray,
    task_probabilities: np.ndarray,
) -> float:
    """Compute scale-invariant cosine similarity between model and human Option A part-worths on `row_indices`."""
    model_partworths, human_partworths = _subset_normalized_partworths(
        design, row_indices, task_probabilities
    )
    return partworth_cosine_similarity(model_partworths, human_partworths)


def mean_attribute_range(raw_slopes: np.ndarray, attributes: tuple[AttributeSpec, ...]) -> float:
    """Compute the average within-attribute utility range (the Option A scaling denominator)."""
    slopes = np.asarray(raw_slopes, dtype=np.float64)
    expected_num_slopes = sum(attr.num_levels - 1 for attr in attributes)
    if slopes.shape != (expected_num_slopes,):
        raise ValueError(f"Expected {expected_num_slopes} raw slopes, got shape {slopes.shape}")

    attribute_ranges: list[float] = []
    slope_cursor = 0
    for attr in attributes:
        num_non_ref = attr.num_levels - 1
        level_utilities = np.concatenate(([0.0], slopes[slope_cursor : slope_cursor + num_non_ref]))
        slope_cursor += num_non_ref
        attribute_ranges.append(float(level_utilities.max() - level_utilities.min()))
    return float(np.mean(attribute_ranges))


def raw_slope_table(
    design: DesignBundle,
    human_outcomes: np.ndarray,
    model_outcomes: np.ndarray | None = None,
) -> pd.DataFrame:
    """Return unnormalized raw OLS slopes (probability-point effects, reference level = 0.0) per attribute level."""
    def _expand_with_reference_zeros(raw_slopes: np.ndarray) -> np.ndarray:
        blocks = []
        cursor = 0
        for attr in design.attributes:
            num_non_ref = attr.num_levels - 1
            blocks.append(np.concatenate(([0.0], raw_slopes[cursor : cursor + num_non_ref])))
            cursor += num_non_ref
        return np.concatenate(blocks)

    human_raw = _expand_with_reference_zeros(fit_ols_slopes(design.design_matrix, human_outcomes))
    attribute_labels = [attr.attribute_name for attr in design.attributes for _ in attr.all_labels]

    columns: dict[str, object] = {
        "attribute": attribute_labels,
        "level": list(design.level_names),
        "human_raw_slope": human_raw,
    }
    if model_outcomes is not None:
        model_raw = _expand_with_reference_zeros(fit_ols_slopes(design.design_matrix, model_outcomes))
        columns["model_raw_slope"] = model_raw
        columns["model_minus_human"] = model_raw - human_raw
    return pd.DataFrame(columns)


def partworth_table(
    design: DesignBundle,
    human_outcomes: np.ndarray,
    model_outcomes: np.ndarray | None = None,
) -> pd.DataFrame:
    """Return a readable per-level DataFrame comparing human (and optionally model) normalized part-worths."""
    human_slopes = fit_ols_slopes(design.design_matrix, human_outcomes)
    human_partworths = normalize_partworths(human_slopes, design.attributes)

    attribute_labels = [attr.attribute_name for attr in design.attributes for _ in attr.all_labels]

    columns: dict[str, object] = {
        "attribute": attribute_labels,
        "level": list(design.level_names),
        "human_partworth": human_partworths,
    }
    if model_outcomes is not None:
        model_slopes = fit_ols_slopes(design.design_matrix, model_outcomes)
        model_partworths = normalize_partworths(model_slopes, design.attributes)
        columns["model_partworth"] = model_partworths
        columns["model_minus_human"] = model_partworths - human_partworths
    return pd.DataFrame(columns)


def attach_predictions_df(
    choice_df: pd.DataFrame,
    task_probabilities: np.ndarray,
) -> pd.DataFrame:
    """Attach predicted option probabilities and per-task cross-entropy (nats) to `choice_df` for inspection.

    Args:
        choice_df: Task-level DataFrame containing `CASEID`, `qid`, `answer_code`, `option_texts`, and `one_hot`.
        task_probabilities: Array of shape `(len(choice_df), num_options)` with predicted choice probabilities.

    Returns:
        A readable DataFrame aligning ground-truth choices with `prob_opt_*`, `true_choice_idx`,
        `pred_choice_idx`, and `task_ce_nats` (`-ln p_chosen`).
    """
    required_columns = ("CASEID", "qid", "answer_code", "option_texts", "one_hot")
    missing_columns = [col for col in required_columns if col not in choice_df.columns]
    if missing_columns:
        raise KeyError(f"choice_df is missing required columns: {missing_columns}")

    probabilities = np.asarray(task_probabilities, dtype=np.float64)
    if probabilities.ndim != 2 or probabilities.shape[0] != len(choice_df):
        raise ValueError(
            f"Expected task_probabilities shape ({len(choice_df)}, num_options), got {probabilities.shape}"
        )
    if not np.all(np.isfinite(probabilities)):
        raise ValueError("task_probabilities contains non-finite values")

    one_hot_matrix = np.stack(choice_df["one_hot"].to_numpy())
    if one_hot_matrix.shape != probabilities.shape:
        raise ValueError(
            f"one_hot shape {one_hot_matrix.shape} does not match task_probabilities shape {probabilities.shape}"
        )

    # Exact per-task cross-entropy in nats (-ln p of the option chosen by the human respondent)
    chosen_option_probs = (one_hot_matrix * probabilities).sum(axis=1)
    task_ce_nats = -np.log(np.clip(chosen_option_probs, 1e-12, 1.0))

    result_df = choice_df[list(required_columns)].copy().reset_index(drop=True)
    for option_idx in range(probabilities.shape[1]):
        result_df[f"prob_opt_{option_idx}"] = probabilities[:, option_idx]
    result_df["true_choice_idx"] = np.argmax(one_hot_matrix, axis=1)
    result_df["pred_choice_idx"] = np.argmax(probabilities, axis=1)
    result_df["task_ce_nats"] = task_ce_nats
    return result_df


def evaluate_replacement(
    design: DesignBundle,
    recruited_ids: Collection[str],
    model_outcomes_full: np.ndarray,
) -> dict[str, float]:
    """Evaluate all four Experiment 2 OLS metrics for one set of recruited human respondents `S_n`.

    Args:
        design: Precomputed `DesignBundle` for the full study (`N` respondents).
        recruited_ids: Collection of recruited respondent `CASEID`s (`S_n`, size `0 <= n < N`).
        model_outcomes_full: Model expected OLS outcomes aligned 1-to-1 with `design.human_outcomes`.

    Returns:
        Dictionary with `num_recruited`, `num_unrecruited`, and all four normalized part-worth MSEs:
        1. `hybrid_mse`: real humans on `S_n` + synthetic model outcomes on `U_n` vs. full human benchmark.
        2. `human_only_mse`: OLS on the `n` recruited humans alone (`NaN` at `n = 0`) vs. full human benchmark.
        3. `heldout_model_mse`: model-only OLS on unseen `U_n` vs. human-only OLS on unseen `U_n`.
        4. `full_model_mse`: model-only OLS on all `N` respondents vs. full human benchmark.
    """
    model_outcomes = np.asarray(model_outcomes_full, dtype=np.float64)
    if model_outcomes.shape != design.human_outcomes.shape:
        raise ValueError(
            f"model_outcomes_full shape {model_outcomes.shape} != "
            f"design.human_outcomes shape {design.human_outcomes.shape}"
        )
    if not np.all(np.isfinite(model_outcomes)):
        raise ValueError("model_outcomes_full contains non-finite values")

    all_respondent_ids = set(pd.unique(design.row_respondent_ids).tolist())
    recruited_id_set = {str(respondent_id) for respondent_id in recruited_ids}
    unknown_ids = recruited_id_set - all_respondent_ids
    if unknown_ids:
        raise ValueError(
            f"{len(unknown_ids)} recruited_ids do not exist in design.row_respondent_ids "
            f"(e.g. {sorted(unknown_ids)[:3]})"
        )
    if len(recruited_id_set) >= len(all_respondent_ids):
        raise ValueError(
            f"num_recruited ({len(recruited_id_set)}) must be strictly less than total respondents "
            f"({len(all_respondent_ids)}) so the unrecruited replacement pool U_n is non-empty"
        )

    num_recruited = len(recruited_id_set)
    num_unrecruited = len(all_respondent_ids) - num_recruited

    # Ground-truth benchmark: full-sample human normalized part-worths across all N respondents
    human_full_partworths = normalize_partworths(
        fit_ols_slopes(design.design_matrix, design.human_outcomes), design.attributes
    )

    recruited_row_mask = np.isin(design.row_respondent_ids, list(recruited_id_set))
    unrecruited_row_mask = ~recruited_row_mask
    if not unrecruited_row_mask.any():
        raise AssertionError("Unrecruited replacement pool mask is empty")

    # 1. Hybrid estimator: real humans on S_n + synthetic model expected outcomes on U_n
    hybrid_outcomes = np.where(recruited_row_mask, design.human_outcomes, model_outcomes)
    hybrid_partworths = normalize_partworths(
        fit_ols_slopes(design.design_matrix, hybrid_outcomes), design.attributes
    )
    hybrid_mse = normalized_mse(hybrid_partworths, human_full_partworths)

    # 2. Human-only baseline using only the n recruited humans (undefined when n == 0)
    if num_recruited == 0:
        human_only_mse = float("nan")
    else:
        human_recruited_partworths = normalize_partworths(
            fit_ols_slopes(design.design_matrix[recruited_row_mask], design.human_outcomes[recruited_row_mask]),
            design.attributes,
        )
        human_only_mse = normalized_mse(human_recruited_partworths, human_full_partworths)

    # 3. Held-out accuracy on the unseen unrecruited pool U_n
    model_unrecruited_partworths = normalize_partworths(
        fit_ols_slopes(design.design_matrix[unrecruited_row_mask], model_outcomes[unrecruited_row_mask]),
        design.attributes,
    )
    human_unrecruited_partworths = normalize_partworths(
        fit_ols_slopes(design.design_matrix[unrecruited_row_mask], design.human_outcomes[unrecruited_row_mask]),
        design.attributes,
    )
    heldout_model_mse = normalized_mse(model_unrecruited_partworths, human_unrecruited_partworths)
    human_vs_unrecruited_mse = (
        float("nan")
        if num_recruited == 0
        else normalized_mse(human_recruited_partworths, human_unrecruited_partworths)
    )

    # 4. Full-sample model accuracy across all N respondents
    model_full_partworths = normalize_partworths(
        fit_ols_slopes(design.design_matrix, model_outcomes), design.attributes
    )
    full_model_mse = normalized_mse(model_full_partworths, human_full_partworths)

    return {
        "num_recruited": float(num_recruited),
        "num_unrecruited": float(num_unrecruited),
        "hybrid_mse": hybrid_mse,
        "human_only_mse": human_only_mse,
        "human_vs_unrecruited_mse": human_vs_unrecruited_mse,
        "heldout_model_mse": heldout_model_mse,
        "full_model_mse": full_model_mse,
    }


def evaluate_split_metrics(
    design: DesignBundle,
    choice_df: pd.DataFrame,
    recruited_ids: Collection[str],
    task_probabilities: np.ndarray,
) -> dict[str, float]:
    """Compute strictly paired part-worth MSE, cross-entropy, and calibration diagnostics for one fixed split.

    Every metric is evaluated on the exact same recruited (`S_n`) and unseen (`U_n`) respondent partition.

    Args:
        design: Precomputed `DesignBundle` for Vaccines 2021 (`N` respondents, 1 OLS row per task).
        choice_df: Task-level DataFrame aligned 1-to-1 with `task_probabilities`.
        recruited_ids: Fixed set of recruited respondent `CASEID`s (`S_n`, `0 <= n < N`).
        task_probabilities: Array of shape `(len(choice_df), 2)` with predicted choice probabilities.

    Returns:
        Dictionary of paired metrics: `num_recruited`, `num_unrecruited`, `human_only_mse`,
        `human_vs_unrecruited_mse`, `hybrid_mse`, `heldout_model_mse`, `recruited_model_mse`,
        `full_model_mse`, `heldout_model_ce_nats`, `recruited_model_ce_nats`,
        `mean_predicted_prob` (on `U_n`), `std_predicted_prob` (on `U_n`),
        `human_positive_rate` (on `U_n`), and `mean_raw_attribute_range` (full-sample `N`).
    """
    model_outcomes = task_probs_to_ols_outcomes(task_probabilities, design)

    expected_caseids = np.repeat(choice_df["CASEID"].astype(str).to_numpy(), design.rows_per_task)
    expected_qids = np.repeat(choice_df["qid"].astype(str).to_numpy(), design.rows_per_task)
    if not (
        np.array_equal(expected_caseids, design.row_respondent_ids)
        and np.array_equal(expected_qids, design.row_question_ids)
    ):
        raise ValueError("choice_df row order does not match design (CASEID/qid alignment mismatch)")

    paired_ols = evaluate_replacement(design, recruited_ids, model_outcomes)

    recruited_id_set = {str(rid) for rid in recruited_ids}
    recruited_task_mask = choice_df["CASEID"].astype(str).isin(recruited_id_set).to_numpy()
    unrecruited_task_mask = ~recruited_task_mask
    if not unrecruited_task_mask.any():
        raise ValueError("Unrecruited task mask is empty; expected 0 <= num_recruited < total_respondents")

    recruited_ols_mask = np.repeat(recruited_task_mask, design.rows_per_task)
    unrecruited_ols_mask = ~recruited_ols_mask

    preds_df = attach_predictions_df(choice_df, task_probabilities)
    heldout_model_ce_nats = float(preds_df.loc[unrecruited_task_mask, "task_ce_nats"].mean())

    if len(recruited_id_set) == 0:
        recruited_model_mse = float("nan")
        recruited_model_ce_nats = float("nan")
    else:
        human_recruited_pw = normalize_partworths(
            fit_ols_slopes(design.design_matrix[recruited_ols_mask], design.human_outcomes[recruited_ols_mask]),
            design.attributes,
        )
        model_recruited_pw = normalize_partworths(
            fit_ols_slopes(design.design_matrix[recruited_ols_mask], model_outcomes[recruited_ols_mask]),
            design.attributes,
        )
        recruited_model_mse = normalized_mse(model_recruited_pw, human_recruited_pw)
        recruited_model_ce_nats = float(preds_df.loc[recruited_task_mask, "task_ce_nats"].mean())

    full_model_raw_slopes = fit_ols_slopes(design.design_matrix, model_outcomes)

    return {
        "num_recruited": paired_ols["num_recruited"],
        "num_unrecruited": paired_ols["num_unrecruited"],
        "human_only_mse": paired_ols["human_only_mse"],
        "human_vs_unrecruited_mse": paired_ols["human_vs_unrecruited_mse"],
        "hybrid_mse": paired_ols["hybrid_mse"],
        "heldout_model_mse": paired_ols["heldout_model_mse"],
        "recruited_model_mse": recruited_model_mse,
        "full_model_mse": paired_ols["full_model_mse"],
        "heldout_model_ce_nats": heldout_model_ce_nats,
        "recruited_model_ce_nats": recruited_model_ce_nats,
        "mean_predicted_prob": float(model_outcomes[unrecruited_ols_mask].mean()),
        "std_predicted_prob": float(model_outcomes[unrecruited_ols_mask].std()),
        "human_positive_rate": float(design.human_outcomes[unrecruited_ols_mask].mean()),
        "mean_raw_attribute_range": mean_attribute_range(full_model_raw_slopes, design.attributes),
    }

