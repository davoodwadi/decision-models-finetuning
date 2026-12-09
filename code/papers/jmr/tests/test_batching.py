"""CPU-only unit tests for mixed-question balanced batching in `src.datasets.batching`."""

from __future__ import annotations

from collections import Counter
import math
from pathlib import Path
import random
import sys
import unittest

PAPER_DIR = Path(__file__).resolve().parents[1]
TESTS_DIR = Path(__file__).resolve().parent
for path in (PAPER_DIR, TESTS_DIR):
    if str(path) not in sys.path:
        sys.path.insert(0, str(path))

from src.core import runs  # noqa: E402
from src.core.config import TrainConfig  # noqa: E402
from src.datasets.batching import (  # noqa: E402
    balanced_chunk_sizes,
    build_mixed_question_balanced_epoch_samples,
    build_question_grouped_epoch_samples,
    mixed_question_balanced_steps_per_epoch,
    stratified_question_rows,
    validate_rows_per_question,
)
from src.losses.het_r2 import HetR2LossConfig, build_het_r2_table, make_het_r2_step_fn  # noqa: E402
from src.losses.het_r2.verify import _ToyLinearKevModel  # noqa: E402
from test_het_r2_loss import _make_synthetic_survey_df  # noqa: E402

INVALID_ROWS_PER_QUESTION = (0, -1, True, False, 1.5, "8", None)


def _make_config(sample_size_by_dataset: dict[str, int]) -> TrainConfig:
    """Minimal valid `TrainConfig` whose train datasets are the keys of `sample_size_by_dataset`."""
    datasets = tuple(sample_size_by_dataset)
    return TrainConfig(
        regime_name="test_mixed_question_balanced",
        train_datasets=datasets,
        sample_size_by_dataset=dict(sample_size_by_dataset),
        val_datasets=("hints7_val20",),
        eval_every_by_validator={"hints7_val20": 200},
        best_metric="hints7_val20/R2_het_avg",
        best_mode="max",
        persona_cols={**{name: ("gender",) for name in datasets}, "hints7_val20": ("gender",)},
        include_country=False,
        epochs=1,
        lr=1e-5,
        lr_schedule="onecycle",
        weight_decay=0.01,
        grad_clip=2.0,
        micro_chunk=16,
        gradient_checkpointing=False,
        seed=0,
        lora_rank=128,
        lora_alpha=256,
    )


def _make_items(dataset_name: str, respondents_by_qid: dict[str, int]) -> list[dict]:
    """Build single-question item dicts, interleaving questions so items of one qid are not contiguous."""
    items: list[dict] = []
    max_n = max(respondents_by_qid.values())
    for respondent_idx in range(max_n):
        for qid, num_respondents in respondents_by_qid.items():
            if respondent_idx < num_respondents:
                items.append(
                    {
                        "dataset": dataset_name,
                        "qids": [qid],
                        "num_options": [4],
                        "caseid": f"{qid}-R{respondent_idx}",
                    }
                )
    return items


class TestRowsPerQuestionValidation(unittest.TestCase):
    """Fail-fast validation of `rows_per_question` and per-dataset target batch sizes."""

    def setUp(self) -> None:
        self.config = _make_config({"syn": 4})
        self.items_by_dataset = {"syn": _make_items("syn", {"syn:Q1": 6, "syn:Q2": 5})}

    def test_invalid_rows_per_question_rejected_everywhere(self) -> None:
        for bad in INVALID_ROWS_PER_QUESTION:
            with self.subTest(bad=bad):
                with self.assertRaises(ValueError):
                    validate_rows_per_question(bad)  # type: ignore[arg-type]
                with self.assertRaises(ValueError):
                    build_mixed_question_balanced_epoch_samples(
                        random.Random(0), self.items_by_dataset, self.config, rows_per_question=bad  # type: ignore[arg-type]
                    )
                with self.assertRaises(ValueError):
                    mixed_question_balanced_steps_per_epoch(
                        self.items_by_dataset, self.config, rows_per_question=bad  # type: ignore[arg-type]
                    )

    def test_invalid_target_batch_size_rejected(self) -> None:
        config = _make_config({"syn": 1})
        with self.assertRaises(ValueError):
            build_mixed_question_balanced_epoch_samples(random.Random(0), self.items_by_dataset, config, rows_per_question=3)
        with self.assertRaises(ValueError):
            mixed_question_balanced_steps_per_epoch(self.items_by_dataset, config, rows_per_question=3)

    def test_question_with_single_respondent_rejected(self) -> None:
        items_by_dataset = {"syn": _make_items("syn", {"syn:Q1": 6, "syn:Q2": 1})}
        with self.assertRaises(ValueError):
            build_mixed_question_balanced_epoch_samples(random.Random(0), items_by_dataset, self.config, rows_per_question=3)


class TestStratifiedQuestionRows(unittest.TestCase):
    """`stratified_question_rows` draws exactly n rows with respondent use counts differing by at most 1."""

    def test_exact_count_even_coverage_and_original_objects(self) -> None:
        q_items = [{"caseid": f"R{i}"} for i in range(7)]
        ids = {id(item) for item in q_items}
        for n in (1, 3, 7, 10, 20, 50):
            with self.subTest(n=n):
                rows = stratified_question_rows(random.Random(n), q_items, n)
                self.assertEqual(len(rows), n)
                self.assertTrue(all(id(row) in ids for row in rows))
                uses = Counter(id(row) for row in rows)
                counts = [uses[id(item)] for item in q_items]
                self.assertLessEqual(max(counts) - min(counts), 1)
                self.assertEqual(min(counts), n // 7)
                if n % 7 == 0:
                    self.assertEqual(set(counts), {n // 7})

    def test_no_repeats_when_n_at_most_question_size(self) -> None:
        q_items = [{"caseid": f"R{i}"} for i in range(9)]
        rows = stratified_question_rows(random.Random(0), q_items, 9)
        self.assertEqual(len({id(row) for row in rows}), 9)

    def test_rejects_empty_question(self) -> None:
        with self.assertRaises(ValueError):
            stratified_question_rows(random.Random(0), [], 3)


class TestMixedQuestionBalancedEpoch(unittest.TestCase):
    """Epoch structure: exact rows per question, mixed-question pure-dataset batches, resume, determinism."""

    def setUp(self) -> None:
        self.config = _make_config({"syn": 16, "alt": 10})
        self.items_by_dataset = {
            "syn": _make_items("syn", {"syn:Q1": 30, "syn:Q2": 7, "syn:Q3": 12}),
            "alt": _make_items("alt", {"alt:Q1": 25, "alt:Q2": 9}),
        }
        self.n = 20

    def _epoch(self, seed: int = 0) -> list[tuple[str, list[dict]]]:
        return build_mixed_question_balanced_epoch_samples(
            random.Random(seed), self.items_by_dataset, self.config, rows_per_question=self.n
        )

    def test_every_question_appears_exactly_n_times(self) -> None:
        epoch_samples = self._epoch()
        realized = Counter(str(item["qids"][0]) for _, batch in epoch_samples for item in batch)
        expected = {qid: self.n for items in self.items_by_dataset.values() for qid in {it["qids"][0] for it in items}}
        self.assertEqual(dict(realized), expected)

    def test_batches_are_pure_dataset_mixed_question_and_balanced(self) -> None:
        epoch_samples = self._epoch()
        for dataset_name, batch in epoch_samples:
            self.assertEqual({item["dataset"] for item in batch}, {dataset_name})
        # Batches mix questions (several distinct qids per batch on average)
        distinct = [len({str(item["qids"][0]) for item in batch}) for _, batch in epoch_samples]
        self.assertGreater(sum(distinct) / len(distinct), 1.5)
        # Per dataset, batch sizes are exactly balanced_chunk_sizes(Q_ds * n, target)
        for dataset_name, target in self.config.sample_size_by_dataset.items():
            num_q = len({it["qids"][0] for it in self.items_by_dataset[dataset_name]})
            sizes = sorted(len(batch) for ds, batch in epoch_samples if ds == dataset_name)
            self.assertEqual(sizes, sorted(balanced_chunk_sizes(num_q * self.n, target)))

    def test_steps_per_epoch_matches_sampler(self) -> None:
        epoch_samples = self._epoch()
        steps = mixed_question_balanced_steps_per_epoch(self.items_by_dataset, self.config, rows_per_question=self.n)
        self.assertEqual(len(epoch_samples), steps)
        # syn: 3 Q x 20 = 60 rows / 16 -> 4 batches; alt: 2 Q x 20 = 40 rows / 10 -> 4 batches
        self.assertEqual(steps, 8)

    def test_items_are_original_objects_and_resume_round_trip(self) -> None:
        epoch_samples = self._epoch()
        positions = runs.epoch_plan_positions(epoch_samples, self.items_by_dataset)
        rebuilt = runs.epoch_plan_from_positions(positions, self.items_by_dataset)
        self.assertEqual(len(rebuilt), len(epoch_samples))
        for (ds_a, batch_a), (ds_b, batch_b) in zip(epoch_samples, rebuilt, strict=True):
            self.assertEqual(ds_a, ds_b)
            self.assertEqual([id(item) for item in batch_a], [id(item) for item in batch_b])

    def test_deterministic_for_seed_and_interleaves_datasets(self) -> None:
        plan = lambda samples: [(ds, [id(it) for it in batch]) for ds, batch in samples]  # noqa: E731
        self.assertEqual(plan(self._epoch(3)), plan(self._epoch(3)))
        self.assertNotEqual(plan(self._epoch(3)), plan(self._epoch(4)))
        datasets_in_order = [ds for ds, _ in self._epoch(5)]
        self.assertEqual(set(datasets_in_order), {"syn", "alt"})

    def test_full_pass_sampler_unchanged(self) -> None:
        # The legacy sampler still covers every row exactly once in same-question batches
        epoch_samples = build_question_grouped_epoch_samples(random.Random(0), self.items_by_dataset, self.config)
        covered = Counter(id(item) for _, batch in epoch_samples for item in batch)
        all_items = [item for items in self.items_by_dataset.values() for item in items]
        self.assertEqual(len(covered), len(all_items))
        self.assertTrue(all(count == 1 for count in covered.values()))
        self.assertTrue(all(len({str(it["qids"][0]) for it in batch}) == 1 for _, batch in epoch_samples))

    def test_het_r2_step_runs_on_mixed_question_batches(self) -> None:
        df = _make_synthetic_survey_df()
        table = build_het_r2_table(df, dataset_name="syn", attributes=("gender", "age"), include_country=False, min_level_n=5)
        config = _make_config({"syn": 16})
        items_by_dataset = {"syn": _make_items("syn", {"syn:Q1": 90, "syn:Q2": 90})}
        epoch_samples = build_mixed_question_balanced_epoch_samples(
            random.Random(0), items_by_dataset, config, rows_per_question=24
        )
        self.assertTrue(any(len({str(it["qids"][0]) for it in batch}) == 2 for _, batch in epoch_samples))
        step_fn = make_het_r2_step_fn(HetR2LossConfig(w_ce=0.0, w_r2=1.0, attrs_per_step=2), {"syn": table})
        model = _ToyLinearKevModel(hidden_dim=6, num_options=4, seed=3)
        for _, batch in epoch_samples[:3]:
            model.zero_grad()
            loss_value, outputs = step_fn(model, batch, 4, "cpu", random.Random(0), step=1)
            self.assertTrue(math.isfinite(loss_value))
            self.assertTrue(math.isfinite(outputs["r2_loss"]))
            self.assertEqual(int(outputs["n_r2_blocks"]), 2)


class TestDiagExperimentRowsPerQuestion(unittest.TestCase):
    """`DiagExperiment.rows_per_question` keeps legacy run tags, tags `_rq{n}_`, and validates values."""

    def setUp(self) -> None:
        from src.pipelines.hints_diag import RegimeSpec

        self.regime = RegimeSpec(
            name="r2",
            label="R2",
            short="R2",
            color="#257de0",
            loss_config=HetR2LossConfig(w_ce=1.0, w_r2=1.0),
        )

    def test_run_tag_full_pass_and_mixed(self) -> None:
        from src.pipelines.hints_diag import DiagExperiment

        legacy = DiagExperiment(
            notebook_name="nb",
            regime_group_tag="het_r2_ablation_v1",
            k_schedule=(1, 2, 3, 4),
            regimes=(self.regime,),
        )
        self.assertIsNone(legacy.rows_per_question)
        self.assertEqual(legacy.run_tag, "lr1e-05_ep1_full_k1-2-3-4_het_r2_ablation_v1")

        mixed = DiagExperiment(
            notebook_name="nb",
            regime_group_tag="het_r2_ablation_v1",
            k_schedule=(1, 2, 3, 4),
            regimes=(self.regime,),
            rows_per_question=1280,
        )
        self.assertEqual(mixed.run_tag, "lr1e-05_ep1_rq1280_k1-2-3-4_het_r2_ablation_v1")

    def test_invalid_rows_per_question_rejected(self) -> None:
        from src.pipelines.hints_diag import DiagExperiment

        for bad in (0, -1, True, False, 1.5, "8"):
            with self.subTest(bad=bad):
                with self.assertRaises(ValueError):
                    DiagExperiment(
                        notebook_name="nb",
                        k_schedule=(1, 2, 3, 4),
                        regimes=(self.regime,),
                        rows_per_question=bad,  # type: ignore[arg-type]
                    )

    def test_contrast_regimes_rejected_with_mixed_batches(self) -> None:
        from src.losses.contrast import ContrastLossConfig
        from src.pipelines.hints_diag import DiagExperiment, RegimeSpec

        contrast = RegimeSpec(
            name="contrast", label="C", short="C", color="#111111", loss_config=ContrastLossConfig(w_ce=1.0, w_contrast=1.0)
        )
        with self.assertRaises(ValueError):
            DiagExperiment(notebook_name="nb", k_schedule=(1, 2, 3, 4), regimes=(contrast,), rows_per_question=10)


if __name__ == "__main__":
    unittest.main()
