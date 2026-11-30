"""Fail-fast loader and standardizer for canonical respondent covariates (`persona_spec.yaml`)."""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

import pandas as pd
import yaml

DEFAULT_SPEC_PATH = Path(__file__).with_name("persona_spec.yaml")
ALLOWED_SPEC_KEYS = frozenset({"prompt", "levels", "numeric_bins", "aliases", "missing", "overrides", "multi_select"})

CORE_PERSONA_ATTRS: tuple[str, ...] = (
    "country",
    "gender",
    "age",
    "region",
    "state",
    "education",
    "family_income",
    "income",
    "race",
    "hispanic",
    "religion",
    "political_party",
    "political_ideology",
    "marital_status",
    "employment_status",
    "household_size",
    "children_in_household",
    "urban_rural",
    "voted_last_election",
)


@dataclass(frozen=True)
class NumericBin:
    """Inclusive numeric range mapped to a canonical string level."""

    min: float
    max: float
    label: str

    def __post_init__(self) -> None:
        if isinstance(self.min, bool) or isinstance(self.max, bool):
            raise TypeError(f"NumericBin bounds must be numbers, not bool: ({self.min!r}, {self.max!r})")
        if self.min > self.max:
            raise ValueError(f"NumericBin min ({self.min}) > max ({self.max}) for label {self.label!r}")
        if not isinstance(self.label, str):
            raise TypeError(f"NumericBin label must be a string, got {self.label!r}")


@dataclass(frozen=True)
class PersonaAttribute:
    """Validated specification for one canonical respondent covariate."""

    name: str
    prompt: str
    levels: tuple[str, ...]
    numeric_bins: tuple[NumericBin, ...] = ()
    aliases: dict[object, str] = field(default_factory=dict)
    missing: tuple[object, ...] = ()
    overrides: dict[str, dict[object, str | None]] = field(default_factory=dict)
    multi_select: bool = False

    def __post_init__(self) -> None:
        if not isinstance(self.multi_select, bool):
            raise TypeError(f"{self.name}: multi_select must be bool, got {self.multi_select!r}")
        if not isinstance(self.prompt, str) or not self.prompt.strip():
            raise TypeError(f"{self.name}: prompt must be a non-empty string, got {self.prompt!r}")

        for level in self.levels:
            if not isinstance(level, str):
                raise TypeError(f"{self.name}: level {level!r} must be a string (quote values like 'Yes'/'No' in YAML)")

        if len(set(self.levels)) != len(self.levels):
            raise ValueError(f"{self.name}: duplicate entries in levels")

        allowed_levels = set(self.levels)
        missing_values = set(self.missing)

        # Ensure numeric bin labels are valid and ranges never overlap.
        for numeric_bin in self.numeric_bins:
            if numeric_bin.label not in allowed_levels:
                raise ValueError(f"{self.name}: numeric_bins label {numeric_bin.label!r} not in levels")
        sorted_bins = sorted(self.numeric_bins, key=lambda item: (item.min, item.max))
        for previous_bin, current_bin in zip(sorted_bins, sorted_bins[1:]):
            if current_bin.min <= previous_bin.max:
                raise ValueError(f"{self.name}: overlapping numeric_bins {previous_bin} and {current_bin}")

        overlap_levels = allowed_levels & missing_values
        if overlap_levels:
            raise ValueError(f"{self.name}: values in both levels and missing: {sorted(overlap_levels)}")

        overlap_aliases = set(self.aliases) & missing_values
        if overlap_aliases:
            raise ValueError(f"{self.name}: values in both aliases and missing: {sorted(overlap_aliases)}")

        bad_alias_targets = set(self.aliases.values()) - allowed_levels
        if bad_alias_targets:
            raise ValueError(f"{self.name}: alias targets not in levels: {sorted(bad_alias_targets)}")

        for dataset_key, mapping in self.overrides.items():
            bad_override_targets = {val for val in mapping.values() if val is not None} - allowed_levels
            if bad_override_targets:
                raise ValueError(
                    f"{self.name}: override targets for {dataset_key!r} not in levels: {sorted(bad_override_targets)}"
                )


def load_persona_spec(spec_path: Path = DEFAULT_SPEC_PATH) -> dict[str, PersonaAttribute]:
    """Load and validate all canonical respondent covariate definitions from `spec_path`."""
    with open(spec_path, encoding="utf-8") as handle:
        raw_spec = yaml.safe_load(handle)

    if not isinstance(raw_spec, dict):
        raise ValueError(f"{spec_path}: expected top-level mapping of attribute names")

    specs: dict[str, PersonaAttribute] = {}
    for attr_name, cfg in raw_spec.items():
        if not isinstance(cfg, dict):
            raise ValueError(f"{spec_path}: attribute {attr_name!r} must be a mapping")
        unknown_keys = set(cfg) - ALLOWED_SPEC_KEYS
        if unknown_keys:
            raise ValueError(f"{attr_name}: unknown spec keys {sorted(unknown_keys)}")

        numeric_bins = tuple(
            NumericBin(min=entry["min"], max=entry["max"], label=entry["label"])
            for entry in (cfg["numeric_bins"] if "numeric_bins" in cfg else ())
        )
        specs[attr_name] = PersonaAttribute(
            name=attr_name,
            prompt=cfg["prompt"],
            levels=tuple(cfg["levels"]),
            numeric_bins=numeric_bins,
            aliases=dict(cfg["aliases"]) if "aliases" in cfg else {},
            missing=tuple(cfg["missing"]) if "missing" in cfg else (),
            overrides={ds: dict(mapping) for ds, mapping in cfg["overrides"].items()} if "overrides" in cfg else {},
            multi_select=cfg["multi_select"] if "multi_select" in cfg else False,
        )

    return specs


def standardize_column(
    raw_series: pd.Series,
    attr: str,
    dataset_key: str,
    specs: dict[str, PersonaAttribute] | None = None,
) -> pd.Series:
    """Standardize one raw covariate column into the canonical levels defined for `attr`."""
    all_specs = specs if specs is not None else load_persona_spec()
    spec = all_specs[attr]
    allowed_levels = set(spec.levels)
    missing_values = set(spec.missing)
    overrides = spec.overrides[dataset_key] if dataset_key in spec.overrides else {}

    standardized_values: list[object] = []
    for raw_val in raw_series:
        if pd.isna(raw_val):
            standardized_values.append(float("nan"))
        elif raw_val in overrides:
            target = overrides[raw_val]
            standardized_values.append(float("nan") if target is None else target)
        elif raw_val in missing_values:
            standardized_values.append(float("nan"))
        elif raw_val in spec.aliases:
            standardized_values.append(spec.aliases[raw_val])
        elif raw_val in allowed_levels:
            standardized_values.append(raw_val)
        elif spec.numeric_bins and isinstance(raw_val, (int, float)) and not isinstance(raw_val, bool):
            matched_labels = [b.label for b in spec.numeric_bins if b.min <= raw_val <= b.max]
            if len(matched_labels) != 1:
                raise ValueError(f"{dataset_key}.{attr}: numeric value {raw_val!r} outside numeric_bins")
            standardized_values.append(matched_labels[0])
        elif spec.multi_select and isinstance(raw_val, str) and "; " in raw_val:
            canonical_tokens: set[str] = set()
            for token in raw_val.split("; "):
                if token in overrides:
                    target = overrides[token]
                    if target is not None:
                        canonical_tokens.add(target)
                elif token in missing_values:
                    continue
                elif token in spec.aliases:
                    canonical_tokens.add(spec.aliases[token])
                elif token in allowed_levels:
                    canonical_tokens.add(token)
                else:
                    raise ValueError(f"{dataset_key}.{attr}: unmapped multi-select token {token!r} in {raw_val!r}")
            standardized_values.append("; ".join(sorted(canonical_tokens)) if canonical_tokens else float("nan"))
        else:
            raise ValueError(f"{dataset_key}.{attr}: unmapped raw value {raw_val!r}")

    return pd.Series(standardized_values, index=raw_series.index, name=attr, dtype=object)


def standardize_dataframe(
    raw_persona_dataframe: pd.DataFrame,
    dataset_key: str,
    attrs: list[str] | None = None,
    specs: dict[str, PersonaAttribute] | None = None,
) -> pd.DataFrame:
    """Standardize all configured respondent covariate columns present in `raw_persona_dataframe`."""
    all_specs = specs if specs is not None else load_persona_spec()
    target_attrs = attrs if attrs is not None else [col for col in raw_persona_dataframe.columns if col in all_specs]
    standardized_df = raw_persona_dataframe.copy()
    for attr in target_attrs:
        if attr not in standardized_df.columns:
            raise KeyError(f"{dataset_key}: missing expected persona column {attr!r}")
        standardized_df[attr] = standardize_column(
            standardized_df[attr],
            attr=attr,
            dataset_key=dataset_key,
            specs=all_specs,
        )
    return standardized_df
