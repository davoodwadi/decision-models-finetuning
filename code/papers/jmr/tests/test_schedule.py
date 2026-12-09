"""CPU-only tests for explicit DataFrame training schedules (`src.datasets.schedule`, `src.losses.het_r2.schedule`)."""

from __future__ import annotations

from collections import Counter
import hashlib
import math
from pathlib import Path
import random
import sys
import tempfile
from types import SimpleNamespace
import unittest

import numpy as np
import pandas as pd
import torch

PAPER_DIR = Path(__file__).resolve().parents[1]
TESTS_DIR = Path(__file__).resolve().parent
for path in (PAPER_DIR, TESTS_DIR):
    if str(path) not in sys.path:
        sys.path.insert(0, str(path))

from data.base import build_long_records  # noqa: E402
from src.core import runs  # noqa: E402
from src.core.config import TrainConfig  # noqa: E402
from src.datasets.batching import (  # noqa: E402
    balanced_chunk_sizes,
    build_mixed_question_balanced_epoch_samples,
    build_question_grouped_epoch_samples,
)
from src.datasets.marginals import build_marginal_lookup  # noqa: E402
from src.datasets.schedule import (  # noqa: E402
    STREAM_A_COLUMNS,
    ScheduleIndex,
    assign_k,
    assign_steps,
    base_rows_df,
    build_balanced_stream_a_df,
    build_iid_stream_a_df,
    build_question_grouped_stream_a_df,
    canonical_stream_b_frame,
    collate_stream_a_step,
    schedule_sha256,
    stream_a_datasets_by_step,
    stream_a_frame_from_canonical,
    validate_and_compile_stream_a,
)
from src.losses.het_r2 import (  # noqa: E402
    HetR2LossConfig,
    build_coupled_stream_b_df,
    build_het_r2_table,
    build_uniform_stream_b_df,
    compile_stream_b,
    het_r2_loss_step,
    make_het_r2_step_fn,
)
from src.losses.het_r2.verify import _FixedSubsetRng, _toy_survey_df  # noqa: E402
from src.training.marginal_trainer import (  # noqa: E402
    STREAM_A_PARQUET,
    STREAM_B_PARQUET,
    MarginalConfig,
    run_marginal_training,
)

ATTRIBUTES = ("gender", "region", "age")
K_SCHEDULE = (1, 2, 3, "full")
VALIDATOR_NAME = "hints7_val20"


def _toy_df_with_one_hot() -> pd.DataFrame:
    """The 4-question toy survey (three 4-option, one 3-option questions) with one-hot answers and targets."""
    df = _toy_survey_df()
    one_hots = []
    for codes, answer in zip(df["option_codes"], df["answer_code"], strict=True):
        vec = np.zeros(len(codes), dtype=np.float64)
        vec[list(codes).index(answer)] = 1.0
        one_hots.append(vec)
    df["one_hot"] = one_hots
    return df


def _toy_items(df: pd.DataFrame) -> list[dict]:
    """Single-question training items (one per row) with real records and one-hot targets."""
    items = []
    for qid, q_df in df.groupby("qid", sort=True):
        num_options = len(q_df["option_codes"].iloc[0])
        recs = build_long_records(
            q_df, persona_cols=list(ATTRIBUTES), include_country=False, year="toy", human_dist_col="one_hot"
        )
        for rec in recs:
            items.append(
                {
                    "dataset": "toy",
                    "caseid": str(rec["CASEID"]),
                    "qids": [str(qid)],
                    "num_options": [num_options],
                    "record": rec,
                    "y_flat": torch.tensor(np.asarray(rec["human_dist"], dtype=np.float64), dtype=torch.float64),
                }
            )
    return items


def _make_config(*, sample_size: int = 16, epochs: int = 1, eval_every: int = 2) -> TrainConfig:
    return TrainConfig(
        regime_name="test_schedule",
        train_datasets=("toy",),
        sample_size_by_dataset={"toy": sample_size},
        val_datasets=(VALIDATOR_NAME,),
        eval_every_by_validator={VALIDATOR_NAME: eval_every},
        best_metric=f"{VALIDATOR_NAME}/dist_kl",
        best_mode="min",
        persona_cols={"toy": ATTRIBUTES, VALIDATOR_NAME: ("gender",)},
        include_country=False,
        epochs=epochs,
        lr=1e-2,
        lr_schedule="onecycle",
        weight_decay=0.01,
        grad_clip=2.0,
        micro_chunk=5,
        gradient_checkpointing=False,
        seed=0,
        lora_rank=128,
        lora_alpha=256,
    )


class _Fixture:
    """Shared toy data: items, index, marginal lookup, and R2_het table (built once per test class)."""

    def __init__(self) -> None:
        self.df = _toy_df_with_one_hot()
        self.items = _toy_items(self.df)
        self.items_by_dataset = {"toy": self.items}
        self.index = ScheduleIndex.from_items(self.items_by_dataset)
        self.lookup = build_marginal_lookup(self.df, list(ATTRIBUTES), dataset_name="toy", include_country=False)
        self.table = build_het_r2_table(
            self.df, dataset_name="toy", attributes=ATTRIBUTES, include_country=False, min_level_n=1
        )
        self.config = _make_config()


FIXTURE: _Fixture | None = None


def _fixture() -> _Fixture:
    global FIXTURE
    if FIXTURE is None:
        FIXTURE = _Fixture()
    return FIXTURE


def _small_stream_a(index: ScheduleIndex) -> pd.DataFrame:
    """Three steps: two mixed-question steps and one single-question step."""
    keys = sorted(index.items_by_key)
    rows = []
    for step, step_keys in ((1, keys[0:4] + keys[60:62]), (2, keys[100:105]), (3, keys[150:153])):
        for idx, (dataset_name, question, respondent_id) in enumerate(step_keys):
            rows.append((step, dataset_name, question, respondent_id, (1, 2, "full")[idx % 3]))
    return pd.DataFrame(rows, columns=["step", "dataset", "question", "respondent_id", "k"])


class TestScheduleIndex(unittest.TestCase):
    def test_index_keys_and_base_rows(self) -> None:
        fx = _fixture()
        self.assertEqual(len(fx.index.items_by_key), len(fx.items))
        rows = base_rows_df(fx.items_by_dataset)
        self.assertEqual(list(rows.columns), ["dataset", "question", "respondent_id"])
        self.assertEqual(len(rows), len(fx.items))
        self.assertEqual(set(rows["question"]), {"q0", "q1", "q2", "q3"})
        first = rows.iloc[0]
        self.assertIs(fx.index.item(first["dataset"], first["question"], first["respondent_id"]), fx.items[0])
        with self.assertRaises(KeyError):
            fx.index.item("toy", "q0", "no-such-respondent")

    def test_duplicate_and_mislabelled_items_rejected(self) -> None:
        fx = _fixture()
        with self.assertRaises(ValueError):
            ScheduleIndex.from_items({"toy": [fx.items[0], dict(fx.items[0])]})
        with self.assertRaises(ValueError):
            ScheduleIndex.from_items({"other": [fx.items[0]]})
        with self.assertRaises(KeyError):
            ScheduleIndex.from_items({"toy": [{k: v for k, v in fx.items[0].items() if k != "caseid"}]})


class TestStreamAValidation(unittest.TestCase):
    def test_compile_resolves_original_items_and_defaults_epoch(self) -> None:
        fx = _fixture()
        stream_a = _small_stream_a(fx.index)
        compiled = validate_and_compile_stream_a(stream_a, fx.index)
        self.assertEqual(compiled.total_steps, 3)
        self.assertEqual(compiled.total_rows, len(stream_a))
        self.assertEqual(compiled.num_epochs, 1)
        self.assertEqual([len(s.items) for s in compiled.steps], [6, 5, 3])
        for row, item in zip(stream_a.itertuples(index=False), [i for s in compiled.steps for i in s.items], strict=True):
            self.assertIs(item, fx.index.item(row.dataset, row.question, row.respondent_id))
        self.assertEqual([k for s in compiled.steps for k in s.ks], list(stream_a["k"]))
        self.assertEqual(list(compiled.canonical_frame.columns), list(STREAM_A_COLUMNS))

    def test_invalid_frames_rejected(self) -> None:
        fx = _fixture()
        good = _small_stream_a(fx.index)
        cases: dict[str, tuple[pd.DataFrame, type]] = {
            "missing column": (good.drop(columns="k"), KeyError),
            "unexpected column": (good.assign(extra=1), KeyError),
            "missing value": (good.assign(k=[None, *good["k"].iloc[1:]]), ValueError),
            "starts at 2": (good.assign(step=good["step"] + 1), ValueError),
            "gap": (good.assign(step=good["step"].replace(3, 4)), ValueError),
            "unsorted": (good.iloc[::-1].reset_index(drop=True), ValueError),
            "float step": (good.assign(step=good["step"].astype(float)), TypeError),
            "mixed datasets": (good.assign(dataset=["other", *good["dataset"].iloc[1:]]), ValueError),
            "unknown respondent": (good.assign(respondent_id=["nobody", *good["respondent_id"].iloc[1:]]), KeyError),
            "mixed epochs in step": (good.assign(epoch=[1, 2, *[1] * (len(good) - 2)]), ValueError),
            "epoch starts at 2": (good.assign(epoch=2), ValueError),
            "empty": (good.iloc[0:0], ValueError),
        }
        for bad_k in (0, -1, True, 2.5, "three"):
            cases[f"k={bad_k!r}"] = (good.assign(k=[bad_k, *good["k"].iloc[1:]]), ValueError)
        for label, (frame, exc) in cases.items():
            with self.subTest(case=label):
                with self.assertRaises(exc):
                    validate_and_compile_stream_a(frame, fx.index)

    def test_hash_is_deterministic_and_sensitive(self) -> None:
        fx = _fixture()
        stream_a = _small_stream_a(fx.index)
        sha = validate_and_compile_stream_a(stream_a, fx.index).sha256
        self.assertEqual(sha, validate_and_compile_stream_a(stream_a.copy(), fx.index).sha256)
        # An explicit epoch=1 column is the same schedule as omitting it
        self.assertEqual(sha, validate_and_compile_stream_a(stream_a.assign(epoch=1), fx.index).sha256)
        changed = stream_a.assign(k=[3, *stream_a["k"].iloc[1:]])
        self.assertNotEqual(sha, validate_and_compile_stream_a(changed, fx.index).sha256)
        swapped = stream_a.copy()
        swapped.iloc[[0, 1]] = swapped.iloc[[1, 0]].to_numpy()
        self.assertNotEqual(sha, validate_and_compile_stream_a(swapped, fx.index).sha256)

    def test_parquet_round_trip_preserves_schedule(self) -> None:
        fx = _fixture()
        compiled = validate_and_compile_stream_a(_small_stream_a(fx.index), fx.index)
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / STREAM_A_PARQUET
            runs.write_parquet_atomic(path, compiled.canonical_frame)
            loaded = pd.read_parquet(path)
        self.assertEqual(schedule_sha256(loaded, STREAM_A_COLUMNS), compiled.sha256)
        user_frame = stream_a_frame_from_canonical(loaded)
        self.assertEqual(sorted(map(str, set(user_frame["k"]))), ["1", "2", "full"])
        self.assertEqual(validate_and_compile_stream_a(user_frame, fx.index).sha256, compiled.sha256)


class TestStreamABuilders(unittest.TestCase):
    def test_iid_builder_uses_every_row_once_per_epoch(self) -> None:
        fx = _fixture()
        config = _make_config(sample_size=16, epochs=2)
        stream_a = build_iid_stream_a_df(fx.items_by_dataset, config, k_schedule=K_SCHEDULE, seed=3)
        compiled = validate_and_compile_stream_a(stream_a, fx.index)
        self.assertEqual(compiled.num_epochs, 2)
        per_epoch_steps = len(balanced_chunk_sizes(len(fx.items), 16))
        self.assertEqual(compiled.total_steps, 2 * per_epoch_steps)
        for epoch in (1, 2):
            epoch_rows = stream_a.loc[stream_a["epoch"] == epoch]
            pair_counts = Counter(zip(epoch_rows["question"], epoch_rows["respondent_id"], strict=True))
            self.assertEqual(len(pair_counts), len(fx.items))
            self.assertEqual(max(pair_counts.values()), 1)
        # Batches mix questions and every k comes from k_schedule
        self.assertGreater(stream_a.groupby("step")["question"].nunique().mean(), 1.5)
        self.assertLessEqual(set(map(str, stream_a["k"])), set(map(str, K_SCHEDULE)))
        # Deterministic per seed
        again = build_iid_stream_a_df(fx.items_by_dataset, config, k_schedule=K_SCHEDULE, seed=3)
        self.assertTrue(stream_a.equals(again))
        other = build_iid_stream_a_df(fx.items_by_dataset, config, k_schedule=K_SCHEDULE, seed=4)
        self.assertFalse(stream_a.equals(other))

    def test_grouped_and_balanced_builders_match_existing_samplers(self) -> None:
        fx = _fixture()
        config = fx.config
        cases = (
            (
                build_question_grouped_stream_a_df(fx.items_by_dataset, config, k_schedule=K_SCHEDULE, seed=5),
                build_question_grouped_epoch_samples(random.Random(5), fx.items_by_dataset, config),
            ),
            (
                build_balanced_stream_a_df(
                    fx.items_by_dataset, config, rows_per_question=20, k_schedule=K_SCHEDULE, seed=5
                ),
                build_mixed_question_balanced_epoch_samples(
                    random.Random(5), fx.items_by_dataset, config, rows_per_question=20
                ),
            ),
        )
        for stream_a, epoch_samples in cases:
            compiled = validate_and_compile_stream_a(stream_a, fx.index)
            self.assertEqual(
                [[id(item) for item in step.items] for step in compiled.steps],
                [[id(item) for item in batch] for _, batch in epoch_samples],
            )

    def test_assign_k_and_assign_steps_preserve_row_order_and_validate(self) -> None:
        fx = _fixture()
        raw_df = base_rows_df(fx.items_by_dataset)
        base_df = assign_k(raw_df, k_schedule=K_SCHEDULE, seed=7)
        self.assertEqual(list(base_df.columns), ["dataset", "question", "respondent_id", "k"])
        self.assertEqual(len(base_df), len(fx.items))
        self.assertLessEqual(set(map(str, base_df["k"])), set(map(str, K_SCHEDULE)))
        # Deterministic per seed
        self.assertTrue(base_df.equals(assign_k(raw_df, k_schedule=K_SCHEDULE, seed=7)))

        # Shuffling in pandas then calling assign_steps preserves exact row order and compiles cleanly
        ordered_df = base_df.sample(frac=1.0, random_state=11).reset_index(drop=True)
        stream_a = assign_steps(ordered_df, sample_size=16, epoch=1)
        self.assertEqual(list(stream_a.columns), list(STREAM_A_COLUMNS))
        self.assertTrue(stream_a[["dataset", "question", "respondent_id", "k"]].equals(ordered_df))
        compiled = validate_and_compile_stream_a(stream_a, fx.index)
        self.assertEqual(compiled.total_steps, len(balanced_chunk_sizes(len(fx.items), 16)))

        # Multi-dataset input stays pure-dataset per step and supports interleaving
        ds2 = ordered_df.copy()
        ds2["dataset"] = "toy2"
        combined = pd.concat([ordered_df, ds2], ignore_index=True)
        multi = assign_steps(combined, sample_size={"toy": 16, "toy2": 10}, interleave_datasets_seed=3)
        self.assertTrue(all(multi.groupby("step")["dataset"].nunique() == 1))
        self.assertEqual(len(multi), len(combined))

        # Invalid arguments fail fast
        with self.assertRaises(ValueError):
            assign_steps(ordered_df, sample_size=0)
        with self.assertRaises(ValueError):
            assign_steps(ordered_df, sample_size=16, epoch=0)
        with self.assertRaises(KeyError):
            assign_steps(ordered_df, sample_size={"other": 16})


class TestCollation(unittest.TestCase):
    def test_collation_uses_the_scheduled_k(self) -> None:
        fx = _fixture()
        compiled = validate_and_compile_stream_a(_small_stream_a(fx.index), fx.index)
        for scheduled in compiled.steps:
            augmented = collate_stream_a_step(scheduled.items, scheduled.ks, fx.lookup, random.Random(scheduled.step))
            self.assertEqual([item["marginal_k"] for item in augmented], list(scheduled.ks))
            for base_item, item, k in zip(scheduled.items, augmented, scheduled.ks, strict=True):
                num_traits = len(base_item["record"]["personas"])
                # The shown sub-persona has exactly k traits (all of them for "full" or when k exceeds the persona)
                expected_shown = num_traits if k == "full" else min(k, num_traits)
                self.assertEqual(item["marginal_effective_k"], expected_shown)
                self.assertEqual(len(item["record"]["personas"]), expected_shown)
                self.assertEqual(item["marginal_is_full"], k == "full" or k >= num_traits)
                self.assertAlmostEqual(float(item["y_flat"].sum()), 1.0, places=12)


class TestStreamB(unittest.TestCase):
    def _stream_a(self) -> pd.DataFrame:
        fx = _fixture()
        return build_question_grouped_stream_a_df(fx.items_by_dataset, fx.config, k_schedule=K_SCHEDULE, seed=1)

    def test_uniform_and_coupled_builders(self) -> None:
        fx = _fixture()
        stream_a = self._stream_a()
        uniform = build_uniform_stream_b_df(stream_a, {"toy": fx.table}, blocks_per_step=3, seed=2)
        blocks = compile_stream_b(uniform, {"toy": fx.table}, stream_a)
        self.assertEqual(len(blocks), stream_a["step"].max())
        self.assertTrue(all(len(step_blocks) == 3 for step_blocks in blocks))
        self.assertTrue(all(len({(b.qid, b.attribute) for b in step_blocks}) == 3 for step_blocks in blocks))
        all_blocks = build_uniform_stream_b_df(stream_a, {"toy": fx.table}, blocks_per_step=None, seed=2)
        num_blocks = sum(len(b) for b in fx.table.blocks_by_qid.values())
        self.assertEqual(set(all_blocks.groupby("step").size()), {num_blocks})

        coupled = build_coupled_stream_b_df(stream_a, {"toy": fx.table}, blocks_per_step=2, seed=2)
        questions_by_step = stream_a.groupby("step")["question"].agg(set)
        for step, step_rows in coupled.groupby("step"):
            self.assertLessEqual(set(step_rows["question"]), questions_by_step[step])

    def test_invalid_stream_b_rejected(self) -> None:
        fx = _fixture()
        stream_a = self._stream_a()
        good = build_uniform_stream_b_df(stream_a, {"toy": fx.table}, blocks_per_step=2, seed=2)
        datasets = stream_a_datasets_by_step(stream_a)
        cases: dict[str, tuple[pd.DataFrame, type]] = {
            "missing column": (good.drop(columns="attribute"), KeyError),
            "extra column": (good.assign(weight=1.0), KeyError),
            "too few steps": (good.loc[good["step"] < good["step"].max()], ValueError),
            "gap": (good.loc[good["step"] != 2], ValueError),
            "dataset mismatch": (good.assign(dataset="other"), ValueError),
            "duplicate block": (pd.concat([good.iloc[[0]], good]).reset_index(drop=True), ValueError),
        }
        for label, (frame, exc) in cases.items():
            with self.subTest(case=label):
                with self.assertRaises(exc):
                    canonical_stream_b_frame(frame, datasets)
        missing_block = good.assign(attribute=["no_such_attr", *good["attribute"].iloc[1:]])
        with self.assertRaises(KeyError):
            compile_stream_b(missing_block, {"toy": fx.table}, stream_a)

    def test_explicit_blocks_match_the_uniform_estimator_exactly(self) -> None:
        from src.losses.het_r2.verify import _ToyLinearKevModel

        fx = _fixture()
        all_blocks = [block for blocks in fx.table.blocks_by_qid.values() for block in blocks]
        chosen = (1, 4, 6)
        stream_b_blocks = ((all_blocks[1], all_blocks[4], all_blocks[6]),)
        batch = [fx.items[0], fx.items[60], fx.items[100]]
        augmented = collate_stream_a_step(batch, (1, 2, "full"), fx.lookup, random.Random(0))
        cfg = HetR2LossConfig(w_ce=1.0, w_r2=1.5, w_marginal_ce=0.3, den_mode="exact", attrs_per_step=len(chosen))

        model = _ToyLinearKevModel(hidden_dim=5, num_options=4, seed=7)
        step_fn = make_het_r2_step_fn(cfg, {"toy": fx.table}, stream_b_blocks_by_step=stream_b_blocks)
        _, info_scheduled = step_fn(model, augmented, 3, "cpu", random.Random(9), step=1)
        grads_scheduled = [p.grad.detach().clone() for p in model.trainable_parameters()]

        # Reference: the uniform path when its rng draws exactly the same blocks
        model.zero_grad()
        _, info_uniform = het_r2_loss_step(
            model, augmented, 3, "cpu", _FixedSubsetRng(chosen, 9), loss_config=cfg, het_r2_table=fx.table
        )
        for g_sched, param in zip(grads_scheduled, model.trainable_parameters(), strict=True):
            self.assertLess(float((g_sched - param.grad).abs().max()), 1e-12)
        for key in ("r2_loss", "marginal_ce_loss", "n_r2_blocks", "grad_norm_stream_a"):
            self.assertAlmostEqual(info_scheduled[key], info_uniform[key], places=12)

        with self.assertRaises(ValueError):
            step_fn(model, augmented, 3, "cpu", random.Random(9), step=2)
        with self.assertRaises(ValueError):
            make_het_r2_step_fn(
                HetR2LossConfig(w_ce=1.0, w_r2=0.0, w_marginal_ce=0.0), {"toy": fx.table}, stream_b_blocks_by_step=stream_b_blocks
            )
        dup_fn = make_het_r2_step_fn(cfg, {"toy": fx.table}, stream_b_blocks_by_step=((all_blocks[1], all_blocks[1]),))
        with self.assertRaises(ValueError):
            dup_fn(model, augmented, 3, "cpu", random.Random(9), step=1)
        other_table = build_het_r2_table(
            fx.df, dataset_name="toy", attributes=ATTRIBUTES, include_country=False, min_level_n=1
        )
        foreign_fn = make_het_r2_step_fn(
            cfg, {"toy": fx.table}, stream_b_blocks_by_step=((next(iter(other_table.blocks_by_qid.values()))[0],),)
        )
        with self.assertRaises(KeyError):
            foreign_fn(model, augmented, 3, "cpu", random.Random(9), step=1)


# ---------------------------------------------------------------- end-to-end trainer resume on a CPU toy model


class _ToyTrainModel(torch.nn.Module):
    """`nn.Module` version of the het_r2 toy linear model with the attributes `run_marginal_training` touches."""

    def __init__(self, hidden_dim: int = 5, num_options: int = 4, seed: int = 0) -> None:
        super().__init__()
        gen = torch.Generator().manual_seed(seed)
        self.weight = torch.nn.Parameter(torch.randn((hidden_dim, num_options), generator=gen, dtype=torch.float64))
        self.bias = torch.nn.Parameter(torch.randn((num_options,), generator=gen, dtype=torch.float64))
        self._feature_gen = torch.Generator().manual_seed(seed + 1)
        self._features: dict[tuple[str, tuple[str, ...]], torch.Tensor] = {}
        self.hidden_dim = hidden_dim
        self.net = SimpleNamespace(lm=SimpleNamespace(gradient_checkpointing_disable=lambda: None))

    def trainable_parameters(self) -> list[torch.nn.Parameter]:
        return [self.weight, self.bias]

    def _feature_for(self, qid: str, state: str) -> torch.Tensor:
        key = (qid, tuple(sorted(state.splitlines())))
        if key not in self._features:
            # Features depend only on (question, shown traits) via a stable hash, so they are identical across runs
            seed = int(hashlib.sha256(repr(key).encode()).hexdigest()[:8], 16)
            self._features[key] = torch.randn((self.hidden_dim,), generator=torch.Generator().manual_seed(seed), dtype=torch.float64)
        return self._features[key]

    def prepare(self, view: dict):
        (qid,) = list(view["questions"])
        q_spec = view["questions"][qid]
        n_opts = len(q_spec["criteria"])
        target = torch.tensor([float(q_spec["target"][str(i)]) for i in range(n_opts)], dtype=torch.float64)
        return (self._feature_for(qid, str(view["state"])), n_opts), [{"target": target}]

    def forward(self, encoded_chunk, *, shared_prefix: bool = False):
        del shared_prefix
        return [[feat @ self.weight[:, :n_opts] + self.bias[:n_opts]] for feat, n_opts in encoded_chunk]


class _FakeValidator:
    """Deterministic stand-in validator: metrics are smooth functions of the current weights."""

    KIND = "fake"
    rows_fingerprint = "fake-rows"
    null_ce = 1.0
    persona_cols = ("gender",)
    include_country = False
    single_question_option_texts = None
    single_question_text = None

    def validate(self, model, progress_bar=None):
        del progress_bar
        with torch.no_grad():
            norm = float(model.weight.pow(2).sum() + model.bias.pow(2).sum())
        segments = pd.DataFrame(index=pd.Index([], name="segment"))
        return {"ce": 1.0 + 0.01 * norm, "dist_kl": 0.1 + 0.001 * norm, "eval_wall_sec": 0.0}, segments


class _InterruptAt:
    """Wrap a step_fn and raise KeyboardInterrupt at a given step (once)."""

    def __init__(self, step_fn, interrupt_step: int) -> None:
        self.step_fn = step_fn
        self.interrupt_step = interrupt_step

    def __call__(self, *args, step: int, **kwargs):
        if step == self.interrupt_step:
            raise KeyboardInterrupt
        return self.step_fn(*args, step=step, **kwargs)


class TestTrainerResume(unittest.TestCase):
    """`run_marginal_training` on explicit schedules: Parquet audit trail and bit-exact resume."""

    def _run(self, run_dir: Path, step_fn, stream_a_df, stream_b_df):
        fx = _fixture()
        model = _ToyTrainModel(seed=11)
        init_snapshot = {name: p.detach().clone() for name, p in model.named_parameters()}
        validator = _FakeValidator()
        step0 = {VALIDATOR_NAME: validator.validate(model)}
        return run_marginal_training(
            model,
            init_snapshot,
            fx.items_by_dataset,
            {"toy": fx.lookup},
            {VALIDATOR_NAME: validator},
            step0,
            fx.config,
            MarginalConfig(k_schedule=K_SCHEDULE),
            run_dir,
            {"test": "schedule"},
            stream_a_df=stream_a_df,
            stream_b_df=stream_b_df,
            from_scratch=False,
            live_display=False,
            step_fn=step_fn,
        ), model

    def test_parquet_trail_and_exact_resume(self) -> None:
        fx = _fixture()
        stream_a = build_iid_stream_a_df(fx.items_by_dataset, fx.config, k_schedule=K_SCHEDULE, seed=0)
        stream_b = build_uniform_stream_b_df(stream_a, {"toy": fx.table}, blocks_per_step=3, seed=1)
        cfg = HetR2LossConfig(w_ce=1.0, w_r2=2.0, w_marginal_ce=0.2, den_mode="exact", attrs_per_step=3)
        step_fn = make_het_r2_step_fn(
            cfg, {"toy": fx.table}, stream_b_blocks_by_step=compile_stream_b(stream_b, {"toy": fx.table}, stream_a)
        )
        total_steps = int(stream_a["step"].max())
        self.assertGreaterEqual(total_steps, 8)

        with tempfile.TemporaryDirectory() as tmp:
            straight_dir = Path(tmp) / "straight"
            straight, straight_model = self._run(straight_dir, step_fn, stream_a, stream_b)
            self.assertEqual(len(straight.step_df), total_steps)

            # Audit trail: both schedules stored, hashes recorded in run.json identity
            identity = runs.read_run_json(straight_dir)["identity"]
            stored_a = pd.read_parquet(straight_dir / STREAM_A_PARQUET)
            stored_b = pd.read_parquet(straight_dir / STREAM_B_PARQUET)
            self.assertEqual(identity["schedule"]["stream_a_sha256"], schedule_sha256(stored_a, STREAM_A_COLUMNS))
            self.assertEqual(identity["schedule"]["stream_b_sha256"], schedule_sha256(stored_b, list(stored_b.columns)))
            self.assertEqual(identity["schedule"]["total_steps"], total_steps)
            self.assertEqual(identity["schedule"]["total_rows"], len(stream_a))
            self.assertTrue(stream_a_frame_from_canonical(stored_a).astype(str).equals(stream_a.astype(str)))

            # Interrupt at step 5 (last checkpoint at step 4, eval_every=2), then resume to the end
            resumed_dir = Path(tmp) / "resumed"
            with self.assertRaises(KeyboardInterrupt):
                self._run(resumed_dir, _InterruptAt(step_fn, 5), stream_a, stream_b)
            self.assertEqual(runs.read_run_json(resumed_dir)["status"], runs.STATUS_INTERRUPTED)
            resumed, resumed_model = self._run(resumed_dir, step_fn, stream_a, stream_b)
            self.assertEqual(len(runs.read_run_json(resumed_dir)["resumes"]), 1)

            compare_cols = ["step", "epoch", "dataset", "sample_items", "ce_loss", "grad_norm", "mean_k", "r2_loss"]
            pd.testing.assert_frame_equal(
                straight.step_df[compare_cols].reset_index(drop=True),
                resumed.step_df[compare_cols].reset_index(drop=True),
                check_exact=True,
            )
            for p_straight, p_resumed in zip(straight_model.parameters(), resumed_model.parameters(), strict=True):
                self.assertTrue(torch.equal(p_straight, p_resumed))

            # A changed schedule is a different run: resuming the finished folder with it is refused
            edited = stream_a.copy()
            edited.loc[0, "k"] = 3 if edited.loc[0, "k"] != 3 else 1
            with self.assertRaises(ValueError):
                self._run(straight_dir, step_fn, edited, stream_b)
            # Reloading the finished run with the same schedule returns the stored history
            reloaded, _ = self._run(straight_dir, step_fn, stream_a, stream_b)
            self.assertTrue(math.isclose(float(reloaded.step_df["grad_norm"].sum()), float(straight.step_df["grad_norm"].sum())))

    def test_schedule_must_agree_with_config(self) -> None:
        fx = _fixture()
        stream_a = build_iid_stream_a_df(fx.items_by_dataset, fx.config, k_schedule=(1, 2), seed=0)
        with tempfile.TemporaryDirectory() as tmp:
            # k=5 is outside MarginalConfig.k_schedule
            edited = stream_a.assign(k=5)
            with self.assertRaises(ValueError):
                self._run(Path(tmp) / "bad_k", make_het_r2_step_fn(HetR2LossConfig(w_ce=1.0, w_r2=0.0), {"toy": fx.table}), edited, None)
            # Two epochs in the schedule but config.epochs == 1
            two_epochs = build_iid_stream_a_df(
                fx.items_by_dataset, _make_config(epochs=2), k_schedule=(1, 2), seed=0
            )
            with self.assertRaises(ValueError):
                self._run(Path(tmp) / "bad_epochs", make_het_r2_step_fn(HetR2LossConfig(w_ce=1.0, w_r2=0.0), {"toy": fx.table}), two_epochs, None)


if __name__ == "__main__":
    unittest.main()
