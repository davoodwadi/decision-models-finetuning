"""Tokenization of choice rows into training items, with cache keys that include the attribute specification."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from pathlib import Path
import sys

import pandas as pd
import torch
from tqdm.auto import tqdm

import data.base
import data.persona_spec
from data.base import build_long_records, make_grouped_view
from data.persona_spec import DEFAULT_SPEC_PATH

# Append the package root after exp1/, so that the shared encoding modules can be imported without shadowing exp1/data/
if str(data.base.CODE_DIR) not in sys.path:
    sys.path.append(str(data.base.CODE_DIR))
import kev.api
import kev.model
import models.base
import models.kev_pointer

import src.ols
import src.studies
from src.cache import dataframe_fingerprint, file_sha256, load_or_compute, source_fingerprint
from src.ols import iter_respondents
from src.studies import Study

THIS_MODULE = sys.modules[__name__]
# Every module whose source affects the rendering of inputs or the tokenization enters the cache key
ENCODING_MODULES = (data.base, data.persona_spec, models.base, kev.api, kev.model, models.kev_pointer)


def encoding_modules() -> tuple:
    """Return the modules whose source affects the rendering of inputs and the tokenization."""
    return ENCODING_MODULES


def make_item(
    prepare_fn,
    dataset_name: str,
    study: Study,
    caseid: str,
    respondent_row_df: pd.DataFrame,
    *,
    persona_cols: Sequence[str],
    include_country: bool = False,
) -> dict:
    """Convert one choice row of a respondent into a validated training item."""
    # 1. Obtain the number of options and the one-hot choice vector from the OLS coding of the study
    beta_part = study.respondent_beta_part(respondent_row_df)

    # 2. Render the choice task as a model input and tokenize it with strict=True
    long_records = build_long_records(
        respondent_row_df,
        persona_cols=list(persona_cols),
        include_country=include_country,
        year=study.name,
    )
    encoded_item, prepared_targets_list = prepare_fn(make_grouped_view(long_records))

    # 3. Raise an error if the number of options or the order of the one-hot target differs from the OLS coding
    prepared_option_counts = [int(question["target"].shape[0]) for question in prepared_targets_list]
    prepared_targets_flat = torch.cat(
        [question["target"].to(dtype=torch.float64) for question in prepared_targets_list]
    )
    if prepared_option_counts != beta_part.num_options or not torch.equal(
        prepared_targets_flat, beta_part.y_flat
    ):
        raise AssertionError(
            f"{dataset_name}/{caseid}: KEV prepared targets do not match study one-hot choices"
        )

    return {
        "dataset": dataset_name,
        "caseid": caseid,
        "qids": [str(qid) for qid in respondent_row_df["qid"]],
        "enc": encoded_item,
        "num_options": beta_part.num_options,
        "y_flat": beta_part.y_flat,
    }


def build_items(
    prepare_fn,
    studies_by_dataset: Mapping[str, Study],
    choice_dfs: Mapping[str, pd.DataFrame],
    persona_cols_by_dataset: Mapping[str, Sequence[str]],
    *,
    include_country: bool = False,
    show_progress: bool = True,
) -> dict[str, list[dict]]:
    """Tokenize every row of each training piece, in the order of respondents and rows."""
    items_by_dataset: dict[str, list[dict]] = {}
    for dataset_name, study in studies_by_dataset.items():
        choice_df = choice_dfs[dataset_name]
        persona_columns = tuple(persona_cols_by_dataset[dataset_name])
        dataset_items: list[dict] = []
        progress = tqdm(total=len(choice_df), desc=f"items: {dataset_name}", disable=not show_progress)

        # Each choice task is encoded as a separate item consisting of a single row
        for caseid, respondent_df in iter_respondents(choice_df):
            for row_idx in range(len(respondent_df)):
                single_row_df = respondent_df.iloc[[row_idx]].reset_index(drop=True)
                dataset_items.append(
                    make_item(
                        prepare_fn,
                        dataset_name,
                        study,
                        caseid,
                        single_row_df,
                        persona_cols=persona_columns,
                        include_country=include_country,
                    )
                )
                progress.update(1)
        progress.close()
        items_by_dataset[dataset_name] = dataset_items
    return items_by_dataset


def build_items_cached(
    model,
    studies_by_dataset: Mapping[str, Study],
    choice_dfs: Mapping[str, pd.DataFrame],
    persona_cols_by_dataset: Mapping[str, Sequence[str]],
    cache_dir: Path,
    *,
    include_country: bool = False,
    show_progress: bool = True,
) -> tuple[dict[str, list[dict]], pd.DataFrame]:
    """Equivalent to `build_items(model.prepare, ...)`, with an atomic disk cache keyed by the data, the attribute specification, and the code."""
    items_by_dataset: dict[str, list[dict]] = {}
    report_rows = []
    persona_spec_sha256 = file_sha256(DEFAULT_SPEC_PATH)
    code_fingerprint = source_fingerprint(src.studies, src.ols, THIS_MODULE, *encoding_modules())

    for dataset_name, study in studies_by_dataset.items():
        persona_columns = list(persona_cols_by_dataset[dataset_name])
        # The cache key covers the tokenizer, the attribute specification, the exact rows of the table, and all encoding source files
        cache_key = {
            "kind": "exp1_training_items_per_row",
            "dataset": dataset_name,
            "study": study.name,
            "tokenizer": str(model.tok.name_or_path),
            "option_isolation": bool(model.encoder.option_isolation),
            "persona_cols": persona_columns,
            "include_country": bool(include_country),
            "persona_spec_sha256": persona_spec_sha256,
            "choice_rows": dataframe_fingerprint(choice_dfs[dataset_name]),
            "code": code_fingerprint,
        }

        def _build_one(target_dataset=dataset_name, target_study=study):
            return build_items(
                model.prepare,
                {target_dataset: target_study},
                choice_dfs,
                persona_cols_by_dataset,
                include_country=include_country,
                show_progress=show_progress,
            )[target_dataset]

        dataset_items, loaded_from_cache = load_or_compute(
            cache_dir, f"items_{dataset_name}", cache_key, _build_one
        )
        items_by_dataset[dataset_name] = dataset_items
        report_rows.append(
            {
                "dataset": dataset_name,
                "items (rows)": len(dataset_items),
                "persona_cols": len(persona_columns),
                "source": "cache" if loaded_from_cache else "built",
            }
        )
    return items_by_dataset, pd.DataFrame(report_rows).set_index("dataset")


def items_summary(
    items_by_dataset: Mapping[str, list[dict]],
    specs_by_dataset: Mapping[str, Mapping],
    persona_cols_by_dataset: Mapping[str, Sequence[str]],
) -> pd.DataFrame:
    """Return a summary table of the tokenized training items of each training piece."""
    summary_rows = []
    for dataset_name, dataset_items in items_by_dataset.items():
        respondent_caseids = {item["caseid"] for item in dataset_items}
        summary_rows.append(
            {
                "dataset": dataset_name,
                "items (rows)": len(dataset_items),
                "respondents": len(respondent_caseids),
                "persona_cols": len(persona_cols_by_dataset[dataset_name]),
                "regression_groups": ", ".join(specs_by_dataset[dataset_name]),
            }
        )
    return pd.DataFrame(summary_rows).set_index("dataset")
