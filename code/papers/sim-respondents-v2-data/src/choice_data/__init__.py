"""Public Python API for the sim-respondents-v2 choice-data standardization pipeline."""

from choice_data.adapters import to_choice_records, to_json_records, to_kev_prompt_view, to_kev_prompt_views
from choice_data.datasets import DATASET_KEYS
from choice_data.persona_loaders import load_raw_personas, load_standardized_personas
from choice_data.persona_spec import CORE_PERSONA_ATTRS, load_persona_spec, standardize_column, standardize_dataframe
from choice_data.schema import (
    REQUIRED_COLUMNS,
    add_one_hot,
    load_sources_manifest,
    validate_choice_table,
    verify_raw_archive,
)

__version__ = "0.1.0"

__all__ = [
    "CORE_PERSONA_ATTRS",
    "DATASET_KEYS",
    "REQUIRED_COLUMNS",
    "__version__",
    "add_one_hot",
    "load_persona_spec",
    "load_raw_personas",
    "load_sources_manifest",
    "load_standardized_personas",
    "standardize_column",
    "standardize_dataframe",
    "to_choice_records",
    "to_json_records",
    "to_kev_prompt_view",
    "to_kev_prompt_views",
    "validate_choice_table",
    "verify_raw_archive",
]
