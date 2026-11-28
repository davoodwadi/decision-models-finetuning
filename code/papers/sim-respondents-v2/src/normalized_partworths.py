"""Normalized part-worth standardization and MSE for sim-respondents-v2.

Within each regression g containing A_g discrete attributes, restore each attribute's
omitted reference level at 0.0, zero-center within each attribute, and rescale all
attributes jointly so the average attribute range equals 1.0 (sum of ranges = A_g).
Human and synthetic part-worths are normalized independently before computing MSE
across all normalized part-worths in the dataset.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd


@dataclass(frozen=True)
class AttributeSpec:
    """One discrete attribute inside a regression: reference display label and (raw_term, display_label) pairs."""

    ref_label: str
    non_ref_levels: tuple[tuple[str, str], ...]


# dataset_key -> regression_name -> attribute_name -> AttributeSpec
DATASET_SPECS: dict[str, dict[str, dict[str, AttributeSpec]]] = {
    "kriner": {
        "kriner2026": {
            "Airline": AttributeSpec(
                ref_label="Airline: Delta",
                non_ref_levels=(
                    ("Airline: Frontier", "Airline: Frontier"),
                    ("Airline: Southwest", "Airline: Southwest"),
                    ("Airline: United", "Airline: United"),
                ),
            ),
            "Fuel": AttributeSpec(
                ref_label="Fuel: Conventional jet fuel",
                non_ref_levels=(("Fuel: Sustainable aviation fuel", "Fuel: Sustainable aviation fuel"),),
            ),
            "Baggage": AttributeSpec(
                ref_label="Baggage: Carry-on+personal item",
                non_ref_levels=(
                    ("Baggage: Checked bag+carry-on", "Baggage: Checked bag+carry-on"),
                    ("Baggage: Personal item only", "Baggage: Personal item only"),
                ),
            ),
            "Space": AttributeSpec(
                ref_label="Space: Standard legroom",
                non_ref_levels=(("Space: Extra legroom", "Space: Extra legroom"),),
            ),
            "Seat": AttributeSpec(
                ref_label="Seat: Aisle",
                non_ref_levels=(
                    ("Seat: Middle", "Seat: Middle"),
                    ("Seat: Window", "Seat: Window"),
                ),
            ),
            "Price": AttributeSpec(
                ref_label="Price: $250",
                non_ref_levels=(
                    ("Price: $275", "Price: $275"),
                    ("Price: $300", "Price: $300"),
                    ("Price: $325", "Price: $325"),
                ),
            ),
        },
    },
    "kantorowicz": {
        "kantorowicz2026/computers": {
            "Price": AttributeSpec(
                ref_label="Computers | Price: $2000",
                non_ref_levels=(
                    ("Computers | Price: $1250 vs $2000", "Computers | Price: $1250"),
                    ("Computers | Price: $500 vs $2000", "Computers | Price: $500"),
                ),
            ),
            "Brand": AttributeSpec(
                ref_label="Computers | Brand: Medion",
                non_ref_levels=(
                    ("Computers | Brand: Apple MacBook vs Medion", "Computers | Brand: Apple MacBook"),
                    ("Computers | Brand: Lenovo vs Medion", "Computers | Brand: Lenovo"),
                    ("Computers | Brand: HP vs Medion", "Computers | Brand: HP"),
                ),
            ),
            "RAM": AttributeSpec(
                ref_label="Computers | RAM: 4 GB",
                non_ref_levels=(
                    ("Computers | RAM: 10 GB vs 4 GB", "Computers | RAM: 10 GB"),
                    ("Computers | RAM: 16 GB vs 4 GB", "Computers | RAM: 16 GB"),
                ),
            ),
            "Storage": AttributeSpec(
                ref_label="Computers | Storage: 128 GB",
                non_ref_levels=(
                    ("Computers | Storage: 256 GB vs 128 GB", "Computers | Storage: 256 GB"),
                    ("Computers | Storage: 512 GB vs 128 GB", "Computers | Storage: 512 GB"),
                ),
            ),
            "Processor": AttributeSpec(
                ref_label="Computers | Processor: Qualcomm snapdragon",
                non_ref_levels=(
                    ("Computers | Processor: AMD vs Qualcomm snapdragon", "Computers | Processor: AMD"),
                    ("Computers | Processor: Intel vs Qualcomm snapdragon", "Computers | Processor: Intel"),
                ),
            ),
            "Warranty": AttributeSpec(
                ref_label="Computers | Warranty: No warranty",
                non_ref_levels=(
                    ("Computers | Warranty: 1 year vs No warranty", "Computers | Warranty: 1 year"),
                    ("Computers | Warranty: 10 years vs No warranty", "Computers | Warranty: 10 years"),
                ),
            ),
            "Privacy": AttributeSpec(
                ref_label="Computers | Privacy: No privacy",
                non_ref_levels=(
                    ("Computers | Privacy: No privacy (marketing) vs No privacy", "Computers | Privacy: No privacy (marketing)"),
                    (
                        "Computers | Privacy: No privacy (sustainability) vs No privacy",
                        "Computers | Privacy: No privacy (sustainability)",
                    ),
                    ("Computers | Privacy: Full privacy vs No privacy", "Computers | Privacy: Full privacy"),
                ),
            ),
            "Liability": AttributeSpec(
                ref_label="Computers | Liability: The consumer",
                non_ref_levels=(
                    ("Computers | Liability: Seller and consumer vs The consumer", "Computers | Liability: Seller and consumer"),
                    ("Computers | Liability: The seller vs The consumer", "Computers | Liability: The seller"),
                ),
            ),
            "Conflict resolution": AttributeSpec(
                ref_label="Computers | Conflict resolution: The seller",
                non_ref_levels=(
                    ("Computers | Conflict resolution: The consumer vs The seller", "Computers | Conflict resolution: The consumer"),
                ),
            ),
        },
        "kantorowicz2026/laundry": {
            "Price": AttributeSpec(
                ref_label="Laundry | Price: $1400",
                non_ref_levels=(
                    ("Laundry | Price: $900 vs $1400", "Laundry | Price: $900"),
                    ("Laundry | Price: $400 vs $1400", "Laundry | Price: $400"),
                ),
            ),
            "Brand": AttributeSpec(
                ref_label="Laundry | Brand: Haier",
                non_ref_levels=(
                    ("Laundry | Brand: Hoover vs Haier", "Laundry | Brand: Hoover"),
                    ("Laundry | Brand: General Electric vs Haier", "Laundry | Brand: General Electric"),
                    ("Laundry | Brand: Whirlpool vs Haier", "Laundry | Brand: Whirlpool"),
                ),
            ),
            "Depth": AttributeSpec(
                ref_label="Laundry | Depth: 28 inches",
                non_ref_levels=(
                    ("Laundry | Depth: 32 inches vs 28 inches", "Laundry | Depth: 32 inches"),
                    ("Laundry | Depth: 36 inches vs 28 inches", "Laundry | Depth: 36 inches"),
                ),
            ),
            "Noise": AttributeSpec(
                ref_label="Laundry | Noise: 78 dB",
                non_ref_levels=(
                    ("Laundry | Noise: 75 dB vs 78 dB", "Laundry | Noise: 75 dB"),
                    ("Laundry | Noise: 70 dB vs 78 dB", "Laundry | Noise: 70 dB"),
                ),
            ),
            "Load capacity": AttributeSpec(
                ref_label="Laundry | Load capacity: 6 pounds",
                non_ref_levels=(
                    ("Laundry | Load capacity: 12 pounds vs 6 pounds", "Laundry | Load capacity: 12 pounds"),
                    ("Laundry | Load capacity: 20 pounds vs 6 pounds", "Laundry | Load capacity: 20 pounds"),
                ),
            ),
            "Warranty": AttributeSpec(
                ref_label="Laundry | Warranty: No warranty",
                non_ref_levels=(
                    ("Laundry | Warranty: 1 year vs No warranty", "Laundry | Warranty: 1 year"),
                    ("Laundry | Warranty: 10 years vs No warranty", "Laundry | Warranty: 10 years"),
                ),
            ),
            "Privacy": AttributeSpec(
                ref_label="Laundry | Privacy: No privacy",
                non_ref_levels=(
                    ("Laundry | Privacy: No privacy (marketing) vs No privacy", "Laundry | Privacy: No privacy (marketing)"),
                    (
                        "Laundry | Privacy: No privacy (sustainability) vs No privacy",
                        "Laundry | Privacy: No privacy (sustainability)",
                    ),
                    ("Laundry | Privacy: Full privacy vs No privacy", "Laundry | Privacy: Full privacy"),
                ),
            ),
            "Liability": AttributeSpec(
                ref_label="Laundry | Liability: The consumer",
                non_ref_levels=(
                    ("Laundry | Liability: Seller and consumer vs The consumer", "Laundry | Liability: Seller and consumer"),
                    ("Laundry | Liability: The seller vs The consumer", "Laundry | Liability: The seller"),
                ),
            ),
            "Conflict resolution": AttributeSpec(
                ref_label="Laundry | Conflict resolution: The seller",
                non_ref_levels=(
                    ("Laundry | Conflict resolution: The consumer vs The seller", "Laundry | Conflict resolution: The consumer"),
                ),
            ),
        },
    },
    "magistro": {
        f"magistro2025/{code}": {
            "Price": AttributeSpec(
                ref_label=f"{prefix} | Price: $600",
                non_ref_levels=(
                    (f"{prefix} | Price: $450 vs $600", f"{prefix} | Price: $450"),
                    (f"{prefix} | Price: $300 vs $600", f"{prefix} | Price: $300"),
                ),
            ),
            "Customer service jobs": AttributeSpec(
                ref_label=f"{prefix} | Customer service jobs: 100",
                non_ref_levels=(
                    (f"{prefix} | Customer service jobs: 75 vs 100", f"{prefix} | Customer service jobs: 75"),
                    (f"{prefix} | Customer service jobs: 125 vs 100", f"{prefix} | Customer service jobs: 125"),
                ),
            ),
            "Factory jobs": AttributeSpec(
                ref_label=f"{prefix} | Factory jobs: 400",
                non_ref_levels=(
                    (f"{prefix} | Factory jobs: 300 vs 400", f"{prefix} | Factory jobs: 300"),
                    (f"{prefix} | Factory jobs: 500 vs 400", f"{prefix} | Factory jobs: 500"),
                ),
            ),
            "Data science jobs": AttributeSpec(
                ref_label=f"{prefix} | Data science jobs: 200",
                non_ref_levels=(
                    (f"{prefix} | Data science jobs: 150 vs 200", f"{prefix} | Data science jobs: 150"),
                    (f"{prefix} | Data science jobs: 250 vs 200", f"{prefix} | Data science jobs: 250"),
                ),
            ),
        }
        for code, prefix in (
            ("us_ai", "US AI"),
            ("us_offshoring", "US Offshoring"),
            ("ca_ai", "Canada AI"),
            ("ca_offshoring", "Canada Offshoring"),
        )
    },
    "grummon": {
        "grummon2025": {
            "Label": AttributeSpec(
                ref_label="Positive",
                non_ref_levels=(
                    ("NutritionInfo vs Positive", "NutritionInfo"),
                    ("HighIn vs Positive", "HighIn"),
                    ("Positive+NutritionInfo vs Positive", "Positive+NutritionInfo"),
                    ("Positive+HighIn vs Positive", "Positive+HighIn"),
                    ("Spectrum vs Positive", "Spectrum"),
                ),
            ),
        },
    },
    "covid": {
        "covid": {
            "Efficacy": AttributeSpec(
                ref_label="Efficacy: 50%",
                non_ref_levels=(
                    ("Efficacy: 70% vs 50%", "Efficacy: 70%"),
                    ("Efficacy: 90% vs 50%", "Efficacy: 90%"),
                ),
            ),
            "Duration": AttributeSpec(
                ref_label="Duration: 1y",
                non_ref_levels=(("Duration: 5y vs 1y", "Duration: 5y"),),
            ),
            "Severe side effects": AttributeSpec(
                ref_label="Severe side effects: 1/10k",
                non_ref_levels=(("Severe side effects: 1/1M vs 1/10k", "Severe side effects: 1/1M"),),
            ),
            "Mild side effects": AttributeSpec(
                ref_label="Mild side effects: 1/10",
                non_ref_levels=(("Mild side effects: 1/30 vs 1/10", "Mild side effects: 1/30"),),
            ),
            "FDA": AttributeSpec(
                ref_label="FDA: Full approval",
                non_ref_levels=(("FDA: EUA vs Full approval", "FDA: EUA"),),
            ),
            "Origin": AttributeSpec(
                ref_label="Origin: US",
                non_ref_levels=(
                    ("Origin: UK vs US", "Origin: UK"),
                    ("Origin: China vs US", "Origin: China"),
                ),
            ),
            "Endorsed": AttributeSpec(
                ref_label="Endorsed: Trump",
                non_ref_levels=(
                    ("Endorsed: Biden vs Trump", "Endorsed: Biden"),
                    ("Endorsed: CDC vs Trump", "Endorsed: CDC"),
                    ("Endorsed: WHO vs Trump", "Endorsed: WHO"),
                ),
            ),
        },
    },
}


def _normalize_regression_partworths(
    betas_df: pd.DataFrame,
    column: str,
    attr_map: dict[str, AttributeSpec],
    context_label: str,
) -> np.ndarray:
    centered_parts = []
    ranges = []
    for attr_name, spec in attr_map.items():
        raw_vals = np.array(
            [0.0] + [float(betas_df.loc[raw_term, column]) for raw_term, _ in spec.non_ref_levels],
            dtype=float,
        )
        if not np.all(np.isfinite(raw_vals)):
            raise ValueError(f"{context_label}/{attr_name} ({column}): non-finite beta values {raw_vals}")
        centered = raw_vals - raw_vals.mean()
        centered_parts.append(centered)
        ranges.append(float(centered.max() - centered.min()))

    total_range = sum(ranges)
    if total_range <= 0.0:
        raise ValueError(f"{context_label} ({column}): non-positive total attribute range {total_range}")

    scale = float(len(attr_map)) / total_range
    return np.concatenate([part * scale for part in centered_parts])


def normalized_partworths_df(betas_df: pd.DataFrame, dataset_key: str) -> pd.DataFrame:
    """Return full-level normalized part-worths (average attribute range = 1.0) for a dataset.

    Indexed by clean level label with columns:
      model, attribute, is_reference, human_pop_beta, model_pop_beta
    """
    reg_specs = DATASET_SPECS[dataset_key]
    for col in ("human_pop_beta", "model_pop_beta"):
        if col not in betas_df.columns:
            raise KeyError(f"{dataset_key}: required column {col!r} missing from betas_df")

    expected_terms = [
        raw_term
        for attrs in reg_specs.values()
        for spec in attrs.values()
        for raw_term, _ in spec.non_ref_levels
    ]
    actual_terms = list(betas_df.index)
    if len(actual_terms) != len(expected_terms) or set(actual_terms) != set(expected_terms):
        missing = sorted(set(expected_terms) - set(actual_terms))
        extra = sorted(set(actual_terms) - set(expected_terms))
        raise ValueError(f"{dataset_key}: betas_df term mismatch (missing={missing}, extra={extra})")

    records = []
    for reg_name, attr_map in reg_specs.items():
        if "model" in betas_df.columns:
            reg_terms = [raw_term for spec in attr_map.values() for raw_term, _ in spec.non_ref_levels]
            observed_models = set(betas_df.loc[reg_terms, "model"].astype(str))
            if observed_models != {reg_name}:
                raise ValueError(
                    f"{dataset_key}/{reg_name}: expected model label {reg_name!r}, got {observed_models}"
                )

        human_norm = _normalize_regression_partworths(betas_df, "human_pop_beta", attr_map, f"{dataset_key}/{reg_name}")
        model_norm = _normalize_regression_partworths(betas_df, "model_pop_beta", attr_map, f"{dataset_key}/{reg_name}")

        offset = 0
        for attr_name, spec in attr_map.items():
            level_labels = [spec.ref_label, *(display for _, display in spec.non_ref_levels)]
            for idx, label in enumerate(level_labels):
                records.append(
                    {
                        "term": label,
                        "model": reg_name,
                        "attribute": attr_name,
                        "is_reference": idx == 0,
                        "human_pop_beta": float(human_norm[offset + idx]),
                        "model_pop_beta": float(model_norm[offset + idx]),
                    }
                )
            offset += len(level_labels)

    out = pd.DataFrame.from_records(records).set_index("term")
    if not out.index.is_unique:
        raise ValueError(f"{dataset_key}: duplicate normalized level labels in {list(out.index)}")
    return out


def normalized_mse_for_dataset(betas_df: pd.DataFrame, dataset_key: str) -> float:
    """Compute normalized part-worth MSE (average attribute range = 1.0) across all levels of a dataset."""
    pw = normalized_partworths_df(betas_df, dataset_key)
    return float(((pw["model_pop_beta"] - pw["human_pop_beta"]) ** 2).mean())


def build_normalized_betas_by_model(
    betas_by_model: dict[str, dict[str, pd.DataFrame]],
    dataset_key: str,
    models: tuple[str, ...],
    regime_slugs: tuple[str, ...],
) -> dict[str, dict[str, pd.DataFrame]]:
    """Return mirror dict of full-level normalized part-worth DataFrames for every (model, regime)."""
    result: dict[str, dict[str, pd.DataFrame]] = {}
    for model_slug in models:
        model_store = betas_by_model[model_slug]
        result[model_slug] = {
            regime_slug: normalized_partworths_df(model_store[regime_slug], dataset_key)
            for regime_slug in regime_slugs
        }
    return result


def build_normalized_regimes_by_model(
    ctx,
    models: tuple[str, ...],
    regime_slugs: tuple[str, ...],
    dataset_keys: tuple[str, ...],
) -> dict[str, pd.DataFrame]:
    """Return copies of ctx.regimes_by_model with `<dataset>_mse` replaced by normalized part-worth MSE."""
    betas_store_by_key = {
        "kriner": ctx.kriner_betas_by_model,
        "kantorowicz": ctx.kantorowicz_betas_by_model,
        "magistro": ctx.magistro_betas_by_model,
        "grummon": ctx.grummon_betas_by_model,
        "covid": ctx.covid_betas_by_model,
    }
    updated: dict[str, pd.DataFrame] = {}
    for model_slug in models:
        df = ctx.regimes_by_model[model_slug].copy()
        for dataset_key in dataset_keys:
            mse_col = f"{dataset_key}_mse"
            if mse_col not in df.columns:
                raise KeyError(f"{model_slug}: expected column {mse_col!r} in regimes_by_model")
            store = betas_store_by_key[dataset_key][model_slug]
            for regime_slug in regime_slugs:
                df.loc[regime_slug, mse_col] = normalized_mse_for_dataset(store[regime_slug], dataset_key)
        updated[model_slug] = df
    return updated
