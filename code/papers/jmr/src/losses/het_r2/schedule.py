"""Stream B (`R2_het` block) schedule DataFrames: builders and compilation against `HetR2Table`s.

A Stream B DataFrame lists, for every optimizer step, the `(question, attribute)` blocks whose `R2_het` loss (and
optional 1-trait CE) enters that step. See `src.datasets.schedule` for the shared contract and Stream A.

A step with `s` blocks out of its dataset's `M` weights each block by `M / (s * A * D_d)` (`het_r2_loss_step`).
Under `build_uniform_stream_b_df` (uniform sampling without replacement from all `M` blocks) every step is then an
unbiased estimate of the full objective; any other block choice (e.g. `build_coupled_stream_b_df`) is a deliberate,
biased re-weighting of the same objective.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
import random

import pandas as pd

from src.datasets.schedule import (
    STREAM_B_COLUMNS,
    canonical_stream_b_frame,
    qualified_qid,
    question_short_name,
    stream_a_datasets_by_step,
)
from src.losses.het_r2.table import HetR2Block, HetR2Table


def _blocks_by_key(table: HetR2Table) -> dict[tuple[str, str], HetR2Block]:
    """Map `(qid, attribute)` to its block for one table."""
    return {(block.qid, block.attribute): block for blocks in table.blocks_by_qid.values() for block in blocks}


def compile_stream_b(
    stream_b_df: pd.DataFrame,
    het_r2_tables: Mapping[str, HetR2Table],
    stream_a_df: pd.DataFrame,
) -> tuple[tuple[HetR2Block, ...], ...]:
    """Validate `stream_b_df` against Stream A and the tables, and return each step's blocks (index = step - 1).

    On top of `canonical_stream_b_frame`'s structural checks, every `(f"{dataset}:{question}", attribute)` must be a
    block of `het_r2_tables[dataset]` (a `KeyError` names the first missing one).
    """
    frame = canonical_stream_b_frame(stream_b_df, stream_a_datasets_by_step(stream_a_df))
    lookups = {dataset_name: _blocks_by_key(table) for dataset_name, table in het_r2_tables.items()}
    blocks_by_step: list[list[HetR2Block]] = [[] for _ in range(int(frame["step"].iloc[-1]))]
    for step, dataset_name, question, attribute in frame.itertuples(index=False, name=None):
        if dataset_name not in lookups:
            raise KeyError(f"stream_b_df step {step}: dataset {dataset_name!r} has no HetR2Table ({sorted(lookups)})")
        key = (qualified_qid(dataset_name, question), attribute)
        if key not in lookups[dataset_name]:
            raise KeyError(f"stream_b_df step {step}: block {key!r} is not in the {dataset_name!r} HetR2Table")
        blocks_by_step[int(step) - 1].append(lookups[dataset_name][key])
    return tuple(tuple(blocks) for blocks in blocks_by_step)


def _validated_blocks_per_step(blocks_per_step: int | None) -> int | None:
    if blocks_per_step is not None and (
        not isinstance(blocks_per_step, int) or isinstance(blocks_per_step, bool) or blocks_per_step < 1
    ):
        raise ValueError(f"blocks_per_step must be an int >= 1 or None (all blocks), got {blocks_per_step!r}")
    return blocks_per_step


def _stream_b_rows(
    stream_a_df: pd.DataFrame,
    het_r2_tables: Mapping[str, HetR2Table],
    blocks_per_step: int | None,
    seed: int,
    candidate_blocks,
) -> pd.DataFrame:
    """Draw `min(blocks_per_step, len(candidates))` blocks per step without replacement from `candidate_blocks(...)`.

    `candidate_blocks(all_blocks, blocks_by_question, step_questions)` returns the step's candidate blocks as a tuple.
    """
    blocks_per_step = _validated_blocks_per_step(blocks_per_step)
    datasets_by_step = stream_a_datasets_by_step(stream_a_df)
    questions_by_step = stream_a_df.groupby("step", sort=True)["question"].agg(lambda q: frozenset(q)).tolist()
    all_blocks_by_dataset = {
        dataset_name: tuple(block for blocks in table.blocks_by_qid.values() for block in blocks)
        for dataset_name, table in het_r2_tables.items()
    }
    blocks_by_question = {
        dataset_name: {question_short_name(dataset_name, qid): blocks for qid, blocks in table.blocks_by_qid.items()}
        for dataset_name, table in het_r2_tables.items()
    }
    rng = random.Random(seed)
    rows: list[tuple[int, str, str, str]] = []
    for step_idx, dataset_name in enumerate(datasets_by_step):
        if dataset_name not in all_blocks_by_dataset:
            raise KeyError(f"Step {step_idx + 1}: dataset {dataset_name!r} has no HetR2Table ({sorted(het_r2_tables)})")
        candidates = candidate_blocks(
            all_blocks_by_dataset[dataset_name], blocks_by_question[dataset_name], questions_by_step[step_idx]
        )
        if not candidates:
            raise ValueError(f"Step {step_idx + 1}: no candidate R2_het blocks for dataset {dataset_name!r}")
        num_drawn = len(candidates) if blocks_per_step is None else min(blocks_per_step, len(candidates))
        drawn = candidates if num_drawn == len(candidates) else rng.sample(candidates, k=num_drawn)
        rows.extend(
            (step_idx + 1, dataset_name, question_short_name(dataset_name, block.qid), block.attribute) for block in drawn
        )
    return pd.DataFrame(rows, columns=list(STREAM_B_COLUMNS))


def build_uniform_stream_b_df(
    stream_a_df: pd.DataFrame,
    het_r2_tables: Mapping[str, HetR2Table],
    *,
    blocks_per_step: int | None,
    seed: int,
) -> pd.DataFrame:
    """Each step draws `blocks_per_step` of its dataset's `M` blocks uniformly without replacement (None = all `M`).

    This is the unbiased estimator: each block is included with probability `s / M` and weighted `M / (s * A * D_d)`.
    """
    return _stream_b_rows(
        stream_a_df,
        het_r2_tables,
        blocks_per_step,
        seed,
        candidate_blocks=lambda all_blocks, blocks_by_question, step_questions: all_blocks,
    )


def build_coupled_stream_b_df(
    stream_a_df: pd.DataFrame,
    het_r2_tables: Mapping[str, HetR2Table],
    *,
    blocks_per_step: int | None,
    seed: int,
) -> pd.DataFrame:
    """Each step draws `blocks_per_step` blocks only from the questions in that step's Stream A batch.

    Couples Stream B to Stream A (e.g. same-question batches train `R2_het` on the same question). The weight stays
    `M / (s * A * D_d)`, so this re-weights questions by how often they appear in Stream A: it is not the unbiased
    uniform estimator.
    """
    return _stream_b_rows(
        stream_a_df,
        het_r2_tables,
        blocks_per_step,
        seed,
        candidate_blocks=lambda all_blocks, blocks_by_question, step_questions: tuple(
            block
            for question in sorted(step_questions)
            if question in blocks_by_question
            for block in blocks_by_question[question]
        ),
    )


def stream_b_summary(stream_b_blocks: Sequence[Sequence[HetR2Block]]) -> dict[str, int]:
    """Counts for logging: steps, total block slots, distinct blocks used, and min / max blocks per step."""
    sizes = [len(blocks) for blocks in stream_b_blocks]
    distinct = {(block.qid, block.attribute) for blocks in stream_b_blocks for block in blocks}
    return {
        "steps": len(sizes),
        "block_slots": sum(sizes),
        "distinct_blocks": len(distinct),
        "min_blocks_per_step": min(sizes),
        "max_blocks_per_step": max(sizes),
    }
