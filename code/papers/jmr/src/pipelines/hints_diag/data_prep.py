"""Split construction, per-dataset lookup/table building, and batch preview for the HINTS 7 (+ ISSP) diagnostic pipeline."""

from __future__ import annotations

from collections import Counter
import dataclasses
import json
from pathlib import Path
import random
import time

from IPython.display import display
import numpy as np
import pandas as pd

from data.base import (
    DATA_DIR,
    DEFAULT_CACHE_DIR,
    add_one_hot,
    build_long_records,
    group_records_by_state,
    make_view,
    validate_persona_columns,
)
from data.issp import load_issp_df
from data.benchmarks import (
    REQUIRED_RAW_COLS,
    build_benchmark_marginals_df,
    get_benchmark_spec,
    load_benchmark_raw_df,
)
from data.persona_spec import DEFAULT_SPEC_PATH
from src.core import runs
from src.core.cache import dataframe_fingerprint, file_sha256
from src.core.config import TrainConfig
from src.datasets.batching import (
    build_mixed_question_balanced_epoch_samples,
    build_question_grouped_epoch_samples,
    group_dataset_items_by_qid,
    mixed_question_balanced_steps_per_epoch,
    question_grouped_steps_per_epoch,
)
from src.datasets.items import build_items, items_summary
from src.datasets.marginals import (
    augment_item_with_marginal,
    build_marginal_lookups,
    summarize_marginal_lookup,
)
from src.datasets.studies import Study
from src.evaluation.het_metrics import compute_human_split_half
from src.evaluation.validation import PopulationValidator
from src.losses.contrast import ContrastLossConfig, verify_contrast_two_pass_exact
from src.losses.het_r2 import HetR2Table, build_het_r2_table, verify_het_r2_loss_exact
from src.pipelines.hints_diag.spec import (
    EVAL_CROSS_DOMAIN,
    EVAL_DISPLAY_NAMES,
    HEAD_TEMPERATURE,
    HET_EVAL_BENCHMARKS,
    HINTS_TRAIN_PERSONAS,
    INCLUDE_COUNTRY,
    ISSP_OPTIONAL_TRAIN_PERSONAS,
    ISSP_TRAIN_DATASETS,
    ISSP_TRAIN_PERSONAS,
    KEV_BASE_CHECKPOINT,
    LIVE_VALIDATORS,
    LORA_ALPHA,
    LORA_RANK,
    SHIPPED_LORA_ALPHA,
    SHIPPED_LORA_RANK,
    TRAIN_DATASET,
    VAL_CROSS_SURVEY,
    VAL_IN_SURVEY,
    WEIGHTS_DTYPE,
    DiagData,
    DiagExperiment,
    resolve_paper_dir,
)
from src.training.marginal_trainer import MarginalConfig


def build_stem_grouped_80_20_split(df: pd.DataFrame, *, seed: int) -> tuple[list[str], list[str], dict[str, object]]:
    """Split eligible HINTS 7 questions 80/20 by prefix stem, stratified across binary vs. ordinal stems."""
    q_meta = (
        df.groupby("v", sort=False)
        .agg(q_type=("type", "first"), num_options=("num_options", "first"))
        .reset_index()
    )
    q_meta["is_binary"] = q_meta["num_options"] == 2
    q_meta["stem"] = q_meta["v"].astype(str).str.split("_").str[0]

    stem_counts = q_meta.groupby("stem").agg(
        n_q=("v", "count"),
        n_bin=("is_binary", "sum"),
        n_ord=("is_binary", lambda s: (~s).sum()),
    )
    rng = np.random.RandomState(seed)
    bin_stems = sorted(stem_counts[stem_counts["n_bin"] > stem_counts["n_ord"]].index.tolist())
    ord_stems = sorted(stem_counts[stem_counts["n_bin"] <= stem_counts["n_ord"]].index.tolist())
    rng.shuffle(bin_stems)
    rng.shuffle(ord_stems)

    def _pick_val_stems(stems: list[str], target_q: int) -> list[str]:
        picked: list[str] = []
        total = 0
        for stem in stems:
            count = int(stem_counts.loc[stem, "n_q"])
            if total + count <= target_q + 2:
                picked.append(stem)
                total += count
            if total >= target_q:
                break
        return picked

    val_stems = set(
        _pick_val_stems(bin_stems, round(0.2 * int(q_meta["is_binary"].sum())))
        + _pick_val_stems(ord_stems, round(0.2 * int((~q_meta["is_binary"]).sum())))
    )
    train_vs = sorted(q_meta.loc[~q_meta["stem"].isin(val_stems), "v"].astype(str).tolist())
    val_vs = sorted(q_meta.loc[q_meta["stem"].isin(val_stems), "v"].astype(str).tolist())

    train_stems = {v.split("_")[0] for v in train_vs}
    heldout_stems = {v.split("_")[0] for v in val_vs}
    if set(train_vs) & set(val_vs):
        raise AssertionError("Question leakage detected between HINTS 7 train and val splits")
    if train_stems & heldout_stems:
        raise AssertionError(f"Stem leakage detected between HINTS 7 train and val: {sorted(train_stems & heldout_stems)}")
    if len(train_vs) + len(val_vs) != len(q_meta):
        raise AssertionError("Split does not partition all eligible HINTS 7 questions")

    q_train = q_meta[q_meta["v"].isin(train_vs)]
    q_val = q_meta[q_meta["v"].isin(val_vs)]
    split_info = {
        "seed": int(seed),
        "n_total_q": int(len(q_meta)),
        "n_train_q": int(len(train_vs)),
        "n_train_binary": int(q_train["is_binary"].sum()),
        "n_train_ordinal": int((~q_train["is_binary"]).sum()),
        "n_train_stems": int(len(train_stems)),
        "n_val_q": int(len(val_vs)),
        "n_val_binary": int(q_val["is_binary"].sum()),
        "n_val_ordinal": int((~q_val["is_binary"]).sum()),
        "n_val_stems": int(len(heldout_stems)),
        "train_vs": train_vs,
        "val_vs": val_vs,
        "val_stems": sorted(heldout_stems),
    }
    return train_vs, val_vs, split_info


def _eligible_score_or_binary_vs(df: pd.DataFrame, *, source: str) -> tuple[set[str], pd.Series]:
    """Return `(eligible v set, option count per v)` for ordinal (`type == "score"`) or binary questions.

    Fails fast on NaN `answer_code` and on a variable `v` with inconsistent `question` text or `type`.
    """
    if df["answer_code"].isna().any():
        raise ValueError(f"{source} contains {int(df['answer_code'].isna().sum())} NaN answer_code rows")
    q_first = df.groupby("v", sort=False).agg(
        q_type=("type", "first"),
        option_codes=("option_codes", "first"),
        n_q_texts=("question", "nunique"),
        n_q_types=("type", "nunique"),
    )
    if (q_first["n_q_texts"] > 1).any() or (q_first["n_q_types"] > 1).any():
        raise ValueError(f"{source} has inconsistent question texts or types within a variable v")
    q_num_options = q_first["option_codes"].map(len)
    eligible_vs = set(q_first.index[(q_first["q_type"] == "score") | (q_num_options == 2)].astype(str).tolist())
    return eligible_vs, q_num_options


def load_train_dataset_df(
    dataset_name: str,
    *,
    hints_all_raw: pd.DataFrame,
    hints_train_vs: list[str],
) -> tuple[pd.DataFrame, tuple[str, ...]]:
    """Load one training survey as `(long respondent df with qid + one_hot, training persona columns)`.

    `hints7_train80` is the training 80% of the stem-grouped HINTS 7 split (`HINTS_TRAIN_PERSONAS`). `issp<year>`
    is that ISSP wave restricted to ordinal or binary questions, with the wave's subset of `ISSP_TRAIN_PERSONAS`
    plus `political_ideology` where the wave carries it.
    """
    if dataset_name == TRAIN_DATASET:
        df = hints_all_raw[hints_all_raw["v"].isin(hints_train_vs)].copy().reset_index(drop=True)
        df["qid"] = f"{TRAIN_DATASET}:" + df["v"].astype(str)
        add_one_hot(df)
        return df, HINTS_TRAIN_PERSONAS

    if dataset_name not in ISSP_TRAIN_DATASETS:
        raise KeyError(f"Unsupported training dataset {dataset_name!r}; expected {TRAIN_DATASET!r} or {ISSP_TRAIN_DATASETS}")
    issp_df = load_issp_df(dataset_name.removeprefix("issp"))
    eligible_vs, _ = _eligible_score_or_binary_vs(issp_df, source=dataset_name)
    wave_persona_cols = issp_df.columns[1 : issp_df.columns.get_loc("v")]
    personas = tuple(
        col for col in (*ISSP_TRAIN_PERSONAS, *ISSP_OPTIONAL_TRAIN_PERSONAS) if col in wave_persona_cols
    )
    keep_cols = ["CASEID", *personas, *issp_df.columns[issp_df.columns.get_loc("v") :]]
    df = issp_df.loc[issp_df["v"].astype(str).isin(eligible_vs), keep_cols].reset_index(drop=True)
    expected_qids = f"{dataset_name}:" + df["v"].astype(str)
    if not df["qid"].equals(expected_qids):
        raise ValueError(f"{dataset_name}: qid column does not match '{dataset_name}:<v>'")
    return df, personas


def train_epoch_steps(
    train_items_by_dataset: dict[str, list[dict]],
    config: TrainConfig,
    *,
    rows_per_question: int | None,
) -> int:
    """Optimizer steps per epoch over `config.train_datasets` for the configured sampler.

    `rows_per_question=None` is the full-pass question-grouped sampler (same-question batches, every row once);
    an int `n` is the mixed-question balanced sampler (`n` rows per question, pooled and shuffled within a dataset).
    """
    if rows_per_question is None:
        return question_grouped_steps_per_epoch(train_items_by_dataset, config)
    return mixed_question_balanced_steps_per_epoch(train_items_by_dataset, config, rows_per_question=rows_per_question)


def build_train_epoch_samples(
    exp: DiagExperiment,
    rng: random.Random,
    train_items_by_dataset: dict[str, list[dict]],
    config: TrainConfig,
) -> list[tuple[str, list[dict]]]:
    """Build one epoch with the sampler selected by `exp.rows_per_question` (same builders the trainer uses)."""
    if exp.rows_per_question is None:
        return build_question_grouped_epoch_samples(rng, train_items_by_dataset, config)
    return build_mixed_question_balanced_epoch_samples(
        rng, train_items_by_dataset, config, rows_per_question=exp.rows_per_question
    )


def prepare_hints_diag_data(exp: DiagExperiment, *, paper_dir: Path | None = None) -> DiagData:
    """Prepare the HINTS 7 80/20 split, per-training-dataset lookups / R2_het tables / B_q, validators, and ceilings."""
    resolved_paper = resolve_paper_dir() if paper_dir is None else Path(paper_dir).resolve()
    assert DATA_DIR == resolved_paper / "data", f"Expected DATA_DIR under {resolved_paper / 'data'}, got {DATA_DIR}"
    assert DEFAULT_SPEC_PATH.resolve() == resolved_paper / "data" / "persona_spec.yaml"
    assert DEFAULT_CACHE_DIR == resolved_paper / ".cache"

    paths = exp.paths(resolved_paper)
    paths["run_root"].mkdir(parents=True, exist_ok=True)
    paths["het_eval_dir"].mkdir(parents=True, exist_ok=True)

    hints_spec = get_benchmark_spec("hints7")
    shed_spec = get_benchmark_spec("shed2025")
    wvs_spec = get_benchmark_spec("wvs7_val50")

    eval_attrs_by_bench: dict[str, tuple[str, ...]] = {
        VAL_IN_SURVEY: hints_spec.attributes,
        VAL_CROSS_SURVEY: shed_spec.attributes,
        EVAL_CROSS_DOMAIN: wvs_spec.attributes,
    }
    eval_core_attrs_by_bench: dict[str, tuple[str, ...]] = {
        VAL_IN_SURVEY: hints_spec.core_attributes,
        VAL_CROSS_SURVEY: shed_spec.core_attributes,
        EVAL_CROSS_DOMAIN: wvs_spec.core_attributes,
    }

    # 1. Load full HINTS 7 respondent microdata and build the stem-grouped 80/20 split (hints7_val20 is always a
    #    live validator, so the split is built whether or not `hints7_train80` is a training dataset)
    hints_cols = list(dict.fromkeys((*REQUIRED_RAW_COLS, *HINTS_TRAIN_PERSONAS)))
    hints_all_raw = pd.read_parquet(hints_spec.parquet_path, columns=hints_cols)
    validate_persona_columns(hints_all_raw, HINTS_TRAIN_PERSONAS)
    hints_eligible_vs, hints_num_options = _eligible_score_or_binary_vs(hints_all_raw, source="HINTS 7")
    hints_all_raw = hints_all_raw[hints_all_raw["v"].isin(hints_eligible_vs)].copy()
    hints_all_raw["num_options"] = hints_all_raw["v"].map(hints_num_options).astype(int)

    train_vs, val_vs, split_info = build_stem_grouped_80_20_split(hints_all_raw, seed=exp.split_seed)
    runs.write_text_atomic(paths["split_manifest"], json.dumps(split_info, indent=2) + "\n")
    split_sha256 = file_sha256(paths["split_manifest"])

    # 2. Load every training survey as its own dataset
    train_dfs: dict[str, pd.DataFrame] = {}
    persona_cols: dict[str, tuple[str, ...]] = {}
    for dataset_name in exp.train_datasets:
        train_dfs[dataset_name], persona_cols[dataset_name] = load_train_dataset_df(
            dataset_name, hints_all_raw=hints_all_raw, hints_train_vs=train_vs
        )

    base_train_config = TrainConfig(
        regime_name=f"{exp.notebook_name}_{exp.run_tag}",
        train_datasets=exp.train_datasets,
        sample_size_by_dataset={dataset_name: exp.sample_size for dataset_name in exp.train_datasets},
        val_datasets=LIVE_VALIDATORS,
        eval_every_by_validator={VAL_IN_SURVEY: exp.eval_every_steps, VAL_CROSS_SURVEY: exp.eval_every_steps},
        best_metric=exp.best_metric,
        best_mode=exp.best_mode,
        persona_cols={
            **persona_cols,
            VAL_IN_SURVEY: eval_attrs_by_bench[VAL_IN_SURVEY],
            VAL_CROSS_SURVEY: eval_attrs_by_bench[VAL_CROSS_SURVEY],
        },
        include_country=INCLUDE_COUNTRY,
        epochs=exp.epochs,
        lr=exp.lr,
        lr_schedule=exp.lr_schedule,
        weight_decay=exp.weight_decay,
        grad_clip=exp.grad_clip,
        micro_chunk=exp.micro_chunk,
        gradient_checkpointing=exp.gradient_checkpointing,
        seed=exp.seed,
        lora_rank=LORA_RANK,
        lora_alpha=LORA_ALPHA,
    )
    marginal_config = MarginalConfig(k_schedule=exp.k_schedule)
    shipped_config = dataclasses.replace(base_train_config, lora_rank=SHIPPED_LORA_RANK, lora_alpha=SHIPPED_LORA_ALPHA)

    model_key = {
        "base": KEV_BASE_CHECKPOINT,
        "lora_rank": LORA_RANK,
        "lora_alpha": LORA_ALPHA,
        "weights_dtype": WEIGHTS_DTYPE,
        "head_temperature": HEAD_TEMPERATURE,
    }
    shipped_model_key = {**model_key, "lora_rank": SHIPPED_LORA_RANK, "lora_alpha": SHIPPED_LORA_ALPHA}
    base_run_metadata = {
        "notebook": exp.notebook_name,
        "model": model_key,
        "train_datasets": list(exp.train_datasets),
        "train_personas": {dataset_name: list(cols) for dataset_name, cols in persona_cols.items()},
        "respondent_subsampling": None,
        "split_seed": exp.split_seed,
        "include_country": INCLUDE_COUNTRY,
        "validation_max_questions": exp.validation_max_questions,
        "validation_max_chars": exp.validation_max_chars,
    }

    print(f"RUN_ROOT    : {paths['run_root']}")
    print(f"K_SCHEDULE  : {marginal_config.k_schedule}")
    sampling_desc = (
        "full pass, same-question batches"
        if exp.rows_per_question is None
        else f"mixed-question balanced, {exp.rows_per_question} rows/question"
    )
    print(f"Hyperparams : lr={exp.lr:g}, epochs={exp.epochs} ({sampling_desc}), eval_every={exp.eval_every_steps}")
    display(
        pd.DataFrame(
            [
                {"regime": r.name, "kind": r.kind, "label": r.label, **r.loss_config.as_dict()}
                for r in exp.regimes
            ]
        ).set_index("regime")
    )

    print(
        f"HINTS 7 80/20 split (seed={exp.split_seed}): "
        f"TRAIN={split_info['n_train_q']} Q ({split_info['n_train_binary']} bin / {split_info['n_train_ordinal']} ord) | "
        f"VAL20={split_info['n_val_q']} Q ({split_info['n_val_binary']} bin / {split_info['n_val_ordinal']} ord)"
    )

    # 3. Build full-N MarginalLookup, optional HetR2Table, and unsampled train_items per training dataset
    has_r2_regime = any(r.kind == "het_r2" for r in exp.regimes)
    marginal_lookups_by_dataset: dict[str, object] = {}
    het_r2_tables: dict[str, HetR2Table] = {}
    train_items_by_dataset: dict[str, list[dict]] = {}
    for dataset_name in exp.train_datasets:
        ds_df = train_dfs[dataset_name]
        ds_personas = persona_cols[dataset_name]
        t_lookup = time.perf_counter()
        marginal_lookups_by_dataset.update(
            build_marginal_lookups({dataset_name: ds_df}, {dataset_name: ds_personas}, include_country=INCLUDE_COUNTRY)
        )
        print(
            f"[{dataset_name}] {ds_df['qid'].nunique()} Q, {ds_df['CASEID'].nunique():,} respondents, "
            f"{len(ds_df):,} rows | {len(ds_personas)} personas | "
            f"MarginalLookup built in {time.perf_counter() - t_lookup:.2f}s"
        )

        if has_r2_regime:
            t_r2 = time.perf_counter()
            table = build_het_r2_table(
                ds_df,
                dataset_name=dataset_name,
                attributes=ds_personas,
                include_country=INCLUDE_COUNTRY,
                min_level_n=exp.het_r2_min_level_n,
            )
            het_r2_tables[dataset_name] = table
            all_blocks = [b for qb in table.blocks_by_qid.values() for b in qb]
            print(
                f"[{dataset_name}] HetR2Table (min_level_n={exp.het_r2_min_level_n}) built in "
                f"{time.perf_counter() - t_r2:.2f}s: {len(all_blocks)} blocks, "
                f"{sum(len(b.items) for b in all_blocks):,} cells, "
                f"max_block_len={max(len(b.items) for b in all_blocks)}, "
                f"rms_human_shift={table.rms_human_shift():.4f}"
            )

        train_study = Study(name=dataset_name, role="train", load_df=lambda d=ds_df: d, human_dist_col="one_hot")
        train_items_by_dataset.update(
            build_items(
                {dataset_name: train_study},
                {dataset_name: ds_df},
                {dataset_name: ds_personas},
                include_country=INCLUDE_COUNTRY,
            )
        )
    del train_dfs, ds_df

    base_run_metadata["rms_human_shift"] = {
        dataset_name: float(table.rms_human_shift()) for dataset_name, table in het_r2_tables.items()
    }

    display(items_summary(train_items_by_dataset, persona_cols))
    for dataset_name in exp.train_datasets:
        display(
            summarize_marginal_lookup(
                train_items_by_dataset[dataset_name],
                marginal_lookups_by_dataset[dataset_name],
                marginal_config.k_schedule,
                seed=exp.seed,
            )
        )

    # 4. Build 1-trait marginal validators, eval bundles, and cached 20-split human split-half
    hints_val20_raw = hints_all_raw[hints_all_raw["v"].isin(val_vs)].copy()
    hints_val20_raw["qid"] = f"{VAL_IN_SURVEY}:" + hints_val20_raw["v"].astype(str)
    del hints_all_raw

    raw_eval_dfs: dict[str, pd.DataFrame] = {
        VAL_IN_SURVEY: hints_val20_raw,
        VAL_CROSS_SURVEY: load_benchmark_raw_df("shed2025"),
        EVAL_CROSS_DOMAIN: load_benchmark_raw_df("wvs7_val50"),
    }
    eval_marginals: dict[str, pd.DataFrame] = {
        VAL_IN_SURVEY: build_benchmark_marginals_df("hints7", raw_df=raw_eval_dfs[VAL_IN_SURVEY]),
        VAL_CROSS_SURVEY: build_benchmark_marginals_df("shed2025", raw_df=raw_eval_dfs[VAL_CROSS_SURVEY]),
        EVAL_CROSS_DOMAIN: build_benchmark_marginals_df("wvs7_val50", raw_df=raw_eval_dfs[EVAL_CROSS_DOMAIN]),
    }

    validators: dict[str, PopulationValidator] = {}
    eval_bundles: dict[str, dict] = {}
    for bench_name in HET_EVAL_BENCHMARKS:
        marg_df = eval_marginals[bench_name]
        attrs = eval_attrs_by_bench[bench_name]
        if bench_name in LIVE_VALIDATORS:
            val_study = Study(name=bench_name, role="val", load_df=lambda m=marg_df: m, human_dist_col="target_probs")
            validator = PopulationValidator(
                val_study,
                marg_df,
                persona_cols=attrs,
                include_country=INCLUDE_COUNTRY,
                max_questions=exp.validation_max_questions,
                max_chars=exp.validation_max_chars,
            )
            validators[bench_name] = validator
            eval_bundles[bench_name] = validator.bundle
        else:
            records = build_long_records(
                marg_df,
                persona_cols=list(attrs),
                include_country=INCLUDE_COUNTRY,
                year=bench_name,
                human_dist_col="target_probs",
            )
            eval_bundles[bench_name] = group_records_by_state(records, view_fn=make_view, name=f"{bench_name}_1trait", valid=True)

    eval_manifest = {
        "include_country": INCLUDE_COUNTRY,
        "persona_spec_sha256": file_sha256(DEFAULT_SPEC_PATH),
        "split_sha256": split_sha256,
        "benchmarks": {
            b: {
                "display_name": EVAL_DISPLAY_NAMES[b],
                "attributes": list(eval_attrs_by_bench[b]),
                "core_attributes": list(eval_core_attrs_by_bench[b]),
                "n_questions": int(eval_marginals[b]["qid"].nunique()),
                "n_cells": int(len(eval_marginals[b])),
                "dataframe_fingerprint": dataframe_fingerprint(eval_marginals[b]),
            }
            for b in HET_EVAL_BENCHMARKS
        },
    }
    eval_manifest_path = paths["het_eval_dir"] / "manifest.json"
    runs.write_text_atomic(eval_manifest_path, json.dumps(eval_manifest, indent=2) + "\n")
    eval_manifest_sha256 = file_sha256(eval_manifest_path)

    split_half_path = paths["het_eval_dir"] / "human_split_half.json"
    human_split_half: dict[str, dict[str, object]] = {}
    if split_half_path.is_file():
        cached_sh = json.loads(split_half_path.read_text(encoding="utf-8"))
        if (
            cached_sh["manifest_sha256"] == eval_manifest_sha256
            and cached_sh["n_splits"] == exp.split_half_n
            and cached_sh["seed"] == exp.split_half_seed
        ):
            human_split_half = cached_sh["benchmarks"]

    if not human_split_half:
        for bench_name in HET_EVAL_BENCHMARKS:
            sh_sum, sh_by_attr = compute_human_split_half(
                raw_eval_dfs[bench_name],
                attributes=eval_attrs_by_bench[bench_name],
                n_splits=exp.split_half_n,
                seed=exp.split_half_seed,
            )
            core_avg = float(sh_by_attr.loc[list(eval_core_attrs_by_bench[bench_name]), "R2_het_split_half"].mean())
            human_split_half[bench_name] = {
                "R2_het_split_half_avg": float(sh_sum["R2_het_split_half_avg"]),
                "R2_het_split_half_core_avg": core_avg,
                "by_attr": {
                    attr: {
                        "R2_het_split_half": float(sh_by_attr.loc[attr, "R2_het_split_half"]),
                        "R2_het_split_half_sd": float(sh_by_attr.loc[attr, "R2_het_split_half_sd"]),
                    }
                    for attr in eval_attrs_by_bench[bench_name]
                },
            }
        runs.write_text_atomic(
            split_half_path,
            json.dumps(
                {
                    "manifest_sha256": eval_manifest_sha256,
                    "n_splits": exp.split_half_n,
                    "seed": exp.split_half_seed,
                    "benchmarks": human_split_half,
                },
                indent=2,
            )
            + "\n",
        )
    del raw_eval_dfs

    # 5. Verify step budget, per-question row counts, and CPU autograd exactness
    epoch_steps = train_epoch_steps(
        train_items_by_dataset, base_train_config, rows_per_question=exp.rows_per_question
    )
    total_steps = epoch_steps * exp.epochs
    for dataset_name in base_train_config.train_datasets:
        rows_by_qid = {
            qid: len(q_items)
            for qid, q_items in group_dataset_items_by_qid(dataset_name, train_items_by_dataset[dataset_name]).items()
        }
        if exp.rows_per_question is None:
            sampler_desc = (
                f"full pass, same-question batches | rows/Q min={min(rows_by_qid.values())}, max={max(rows_by_qid.values())}"
            )
        else:
            sampler_desc = (
                f"mixed-question balanced | {exp.rows_per_question} rows/Q -> "
                f"{len(rows_by_qid) * exp.rows_per_question:,} pooled rows/epoch"
            )
        print(f"[{dataset_name}] {len(rows_by_qid)} Q | {sampler_desc}")
    print(f"Schedule: {epoch_steps} steps/epoch x {exp.epochs} epoch(s) = {total_steps} steps")

    checked_w: set[float] = set()
    for r in exp.regimes:
        if isinstance(r.loss_config, ContrastLossConfig) and r.loss_config.w_contrast not in checked_w:
            checked_w.add(r.loss_config.w_contrast)
            diffs = verify_contrast_two_pass_exact(w_ce=r.loss_config.w_ce, w_contrast=r.loss_config.w_contrast)
            print(f"CPU contrast autograd check (w_contrast={r.loss_config.w_contrast:g}): {diffs}")
    if has_r2_regime:
        print(f"CPU direct R2_het autograd & epoch-parity check: {verify_het_r2_loss_exact()}")

    return DiagData(
        paths=paths,
        base_train_config=base_train_config,
        shipped_config=shipped_config,
        marginal_config=marginal_config,
        model_key=model_key,
        shipped_model_key=shipped_model_key,
        base_run_metadata=base_run_metadata,
        eval_attrs_by_bench=eval_attrs_by_bench,
        eval_core_attrs_by_bench=eval_core_attrs_by_bench,
        train_vs=train_vs,
        val_vs=val_vs,
        split_info=split_info,
        split_sha256=split_sha256,
        marginal_lookups_by_dataset=marginal_lookups_by_dataset,
        het_r2_tables=het_r2_tables,
        train_items_by_dataset=train_items_by_dataset,
        epoch_steps=epoch_steps,
        total_steps=total_steps,
        eval_marginals=eval_marginals,
        validators=validators,
        eval_bundles=eval_bundles,
        eval_manifest_sha256=eval_manifest_sha256,
        human_split_half=human_split_half,
    )


def preview_training_batch(
    exp: DiagExperiment,
    data: DiagData,
    *,
    n_rows: int = 10,
) -> pd.DataFrame:
    """Display the first `n_rows` observations of Batch 0 (which may mix questions) after marginal augmentation."""
    rng = random.Random(exp.seed)
    epoch_samples = build_train_epoch_samples(exp, rng, data.train_items_by_dataset, data.base_train_config)
    dataset_name, batch = epoch_samples[0]
    lookup = data.marginal_lookups_by_dataset[dataset_name]
    aug_batch = [
        augment_item_with_marginal(item, lookup, data.marginal_config.k_schedule, rng=rng)
        for item in batch
    ]

    k_counts = {
        k_val: sum(1 for a in aug_batch if a["marginal_k"] == k_val)
        for k_val in dict.fromkeys(data.marginal_config.k_schedule)
    }
    unique_subpersonas = len({a["record"]["persona"] for a in aug_batch})
    question_counts = Counter(str(item["qids"][0]) for item in batch)
    print(f"Batch 0 preview [{dataset_name}] — {len(question_counts)} distinct question(s)")
    print(
        f"Batch size: {len(batch)} (question, respondent) rows | "
        f"rows per question in this batch: min={min(question_counts.values())}, max={max(question_counts.values())} | "
        f"k counts: {k_counts} | unique sub-personas in batch: {unique_subpersonas}"
    )

    rows = [
        {
            "obs": idx,
            "qid": str(raw_it["qids"][0]),
            "caseid": raw_it["caseid"],
            "k": aug_it["marginal_k"],
            "shown_persona": aug_it["record"]["persona"],
            "n_pooled": aug_it["marginal_n"],
            "raw_1hot": [int(round(v)) for v in raw_it["y_flat"].tolist()],
            "soft_target": [round(float(v), 3) for v in aug_it["y_flat"].tolist()],
        }
        for idx, (raw_it, aug_it) in enumerate(zip(batch[:n_rows], aug_batch[:n_rows], strict=True))
    ]
    preview_df = pd.DataFrame(rows).set_index("obs")
    with pd.option_context("display.max_colwidth", None):
        display(preview_df)
    return preview_df
