"""Turn dataset rows into per-row training items: one (respondent, question) record with its one-hot target.

Copied in shape from `sim-respondents-v2/exp1/src/items.py`. Difference: items are not tokenized here. Training shuffles
the order of persona attributes in every view it builds (`make_view(record, rng=...)`), so each item is tokenized at
the step that uses it (`src.trainer.ce_one_pass_step`).
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence

import numpy as np
import pandas as pd
import torch
from tqdm.auto import tqdm

from data.base import _record_chars, build_long_records
from src.studies import Study


def item_chars(record: dict) -> int:
    """Estimated formatted length of one item (persona lines + question + options), used to find the longest items."""
    persona_chars = sum(len(str(name)) + len(str(value)) + 3 for name, value in record["personas"].items())
    return 16 + persona_chars + _record_chars(record)


def make_item(dataset_name: str, record: dict) -> dict:
    """Convert one respondent-question record into a validated training item.

    Returns `{"dataset", "caseid", "qids", "record", "num_options", "y_flat", "chars"}`, where `y_flat` is the
    one-hot human answer (float64, length = number of options).
    """
    human_dist = np.asarray(record["human_dist"], dtype=np.float64)
    if len(human_dist) != len(record["option_texts"]):
        raise ValueError(
            f"{dataset_name}/{record['CASEID']}/{record['qid']}: {len(human_dist)} targets for "
            f"{len(record['option_texts'])} options"
        )
    if sorted(human_dist.tolist()) != [0.0] * (len(human_dist) - 1) + [1.0]:
        raise ValueError(f"{dataset_name}/{record['CASEID']}/{record['qid']}: expected a one-hot answer, got {human_dist}")
    return {
        "dataset": dataset_name,
        "caseid": record["CASEID"],
        "qids": [str(record["qid"])],
        "record": record,
        "num_options": [len(human_dist)],
        "y_flat": torch.from_numpy(human_dist),
        "chars": item_chars(record),
    }


def build_items(
    studies_by_dataset: Mapping[str, Study],
    dfs_by_dataset: Mapping[str, pd.DataFrame],
    persona_cols_by_dataset: Mapping[str, Sequence[str]],
    *,
    include_country: bool,
    show_progress: bool = True,
) -> dict[str, list[dict]]:
    """Build one item per row of each training dataset, in the DataFrame's row order."""
    items_by_dataset: dict[str, list[dict]] = {}
    for dataset_name, study in studies_by_dataset.items():
        if study.human_dist_col != "one_hot":
            raise ValueError(f"{dataset_name}: training items need respondent rows (one_hot), got {study.human_dist_col!r}")
        records = build_long_records(
            dfs_by_dataset[dataset_name],
            persona_cols=list(persona_cols_by_dataset[dataset_name]),
            include_country=include_country,
            year=dataset_name,
            human_dist_col=study.human_dist_col,
        )
        record_iter = tqdm(records, desc=f"items: {dataset_name}", disable=not show_progress)
        items_by_dataset[dataset_name] = [make_item(dataset_name, record) for record in record_iter]
    return items_by_dataset


def items_summary(
    items_by_dataset: Mapping[str, list[dict]],
    persona_cols_by_dataset: Mapping[str, Sequence[str]],
) -> pd.DataFrame:
    """Return a concise inventory table of training items per dataset."""
    summary_rows = []
    for dataset_name, dataset_items in items_by_dataset.items():
        respondent_caseids = {item["caseid"] for item in dataset_items}
        question_ids = {item["qids"][0] for item in dataset_items}
        empty_personas = sum(1 for item in dataset_items if not item["record"]["personas"])
        summary_rows.append(
            {
                "dataset": dataset_name,
                "items (rows)": len(dataset_items),
                "respondents": len(respondent_caseids),
                "questions": len(question_ids),
                "persona_cols": len(persona_cols_by_dataset[dataset_name]),
                "items with empty persona": empty_personas,
            }
        )
    return pd.DataFrame(summary_rows).set_index("dataset")
