"""CPU-only unit tests for `src.losses.het_r2`."""

from __future__ import annotations

from pathlib import Path
import random
import sys
import unittest

import numpy as np
import pandas as pd
import torch

PAPER_DIR = Path(__file__).resolve().parents[1]
if str(PAPER_DIR) not in sys.path:
    sys.path.insert(0, str(PAPER_DIR))

from src.losses.het_r2 import (  # noqa: E402
    HetR2LossConfig,
    build_het_r2_table,
    het_r2_loss_step,
    make_het_r2_step_fn,
    verify_het_r2_loss_exact,
)
from src.losses.het_r2.step import _prepare_het_r2_step  # noqa: E402
from src.losses.het_r2.verify import _ToyLinearKevModel  # noqa: E402


def _make_synthetic_survey_df(*, include_country: bool = False, q_type: str = "score", num_options: int = 4) -> pd.DataFrame:
    rng = np.random.RandomState(7)
    rows: list[dict[str, object]] = []
    option_codes = list(range(1, num_options + 1))
    option_texts = [f"Option {c}" for c in option_codes]
    genders = ["Female", "Male"]
    ages = ["18-29", "30-44", "45-64"]

    for q_idx, v in enumerate(("Q1", "Q2")):
        qid = f"syn:{v}"
        for r_idx in range(90):
            gender = genders[r_idx % 2]
            age = ages[r_idx % 3]
            bias = 0.0 if gender == "Female" else 1.0
            if num_options == 2:
                ans_idx = int(((r_idx // 2) + q_idx + (1 if gender == "Male" else 0)) % 2)
            else:
                ans_idx = int(np.clip(round(1 + bias + rng.normal(0.0, 0.7)), 0, num_options - 1))
            row: dict[str, object] = {
                "CASEID": f"R{r_idx}",
                "v": v,
                "qid": qid,
                "label": v,
                "question": f"Synthetic question {v}?",
                "type": q_type,
                "option_codes": option_codes,
                "option_texts": option_texts,
                "answer_code": option_codes[ans_idx],
                "answer_text": option_texts[ans_idx],
                "gender": gender,
                "age": age,
            }
            if include_country:
                row["country"] = "United States"
            rows.append(row)
    return pd.DataFrame(rows)



def _make_alt_survey_df() -> pd.DataFrame:
    """Second synthetic survey (`alt:` qids, gender x region) with its own answer pattern and `rms_human_shift`."""
    rng = np.random.RandomState(23)
    rows: list[dict[str, object]] = []
    option_codes = [1, 2, 3, 4, 5]
    option_texts = [f"Level {c}" for c in option_codes]
    genders = ["Female", "Male"]
    regions = ["Northeast", "Midwest", "South", "West"]
    for q_idx, v in enumerate(("Q1", "Q2", "Q3")):
        for r_idx in range(120):
            gender = genders[r_idx % 2]
            region = regions[(r_idx // 2) % 4]
            shift = 2.0 * (region in ("South", "West")) + 0.5 * (gender == "Male") + 0.3 * q_idx
            ans_idx = int(np.clip(round(shift + rng.normal(0.0, 1.1)), 0, len(option_codes) - 1))
            rows.append(
                {
                    "CASEID": f"A{r_idx}",
                    "v": v,
                    "qid": f"alt:{v}",
                    "label": v,
                    "question": f"Alternate synthetic question {v}?",
                    "type": "score",
                    "option_codes": option_codes,
                    "option_texts": option_texts,
                    "answer_code": option_codes[ans_idx],
                    "answer_text": option_texts[ans_idx],
                    "gender": gender,
                    "region": region,
                }
            )
    return pd.DataFrame(rows)


def _stub_batch(dataset_name: str, qid: str, num_options: int) -> list[dict]:
    return [{"dataset": dataset_name, "qids": [qid], "num_options": [num_options]}]


class TestHetR2Loss(unittest.TestCase):
    """Verify exactness, fail-fast invariants, and scaling of `src.losses.het_r2`."""

    def test_exact_autograd_and_end_to_end_step(self) -> None:
        res = verify_het_r2_loss_exact()
        self.assertLess(res["loss_parity_diff"], 1e-12)
        self.assertLess(res["ce_parity_diff"], 1e-12)
        self.assertLess(res["max_weight_grad_diff"], 1e-12)
        self.assertLess(res["max_bias_grad_diff"], 1e-12)
        self.assertLess(res["end_to_end_max_grad_diff"], 1e-12)
        self.assertLess(res["end_to_end_r2_parity_diff"], 1e-12)
        self.assertLess(res["subset_expectation_max_diff"], 1e-12)

    def test_country_alignment_and_exclusion(self) -> None:
        df = _make_synthetic_survey_df(include_country=True)
        table = build_het_r2_table(
            df,
            dataset_name="syn",
            attributes=("gender", "age"),
            include_country=True,
            min_level_n=5,
        )
        self.assertGreater(table.rms_human_shift(), 0.0)
        for blocks in table.blocks_by_qid.values():
            for blk in blocks:
                for it in blk.items:
                    self.assertEqual(it["record"]["personas"]["country"], "United States")

        with self.assertRaises(ValueError):
            build_het_r2_table(
                df,
                dataset_name="syn",
                attributes=("country", "gender"),
                include_country=True,
                min_level_n=5,
            )

        # Partial NaN country values must fail fast rather than being silently dropped
        df_partial_na = df.copy()
        df_partial_na.loc[df_partial_na.index[0], "country"] = None
        with self.assertRaises(ValueError):
            build_het_r2_table(
                df_partial_na,
                dataset_name="syn",
                attributes=("gender", "age"),
                include_country=True,
                min_level_n=5,
            )

        # Multiple countries within one qid must fail fast
        df_multi_country = df.copy()
        df_multi_country.loc[df_multi_country.index[0], "country"] = "Canada"
        with self.assertRaises(ValueError):
            build_het_r2_table(
                df_multi_country,
                dataset_name="syn",
                attributes=("gender", "age"),
                include_country=True,
                min_level_n=5,
            )

    def test_config_and_effective_denominators_validation(self) -> None:
        with self.assertRaises(ValueError):
            HetR2LossConfig(w_ce=0.0, w_r2=0.0, w_marginal_ce=0.0)
        with self.assertRaises(ValueError):
            HetR2LossConfig(w_ce=-0.1, w_r2=1.0)
        with self.assertRaises(ValueError):
            HetR2LossConfig(w_ce=1.0, w_r2=1.0, den_mode="invalid")  # type: ignore[arg-type]
        for bad_ratio in (0.0, -0.5, 1.5, float("nan"), True):
            with self.assertRaises(ValueError):
                HetR2LossConfig(w_ce=1.0, w_r2=1.0, min_attr_den_ratio=bad_ratio)  # type: ignore[arg-type]
        for bad_attrs in (0, -1, True):
            with self.assertRaises(ValueError):
                HetR2LossConfig(w_ce=1.0, w_r2=1.0, attrs_per_step=bad_attrs)  # type: ignore[arg-type]
        with self.assertRaises(TypeError):
            HetR2LossConfig(w_ce=1.0, w_r2=1.0, normalize_r2_by_rms_shift=1)  # type: ignore[arg-type]

        table = build_het_r2_table(
            _make_synthetic_survey_df(),
            dataset_name="syn",
            attributes=("gender", "age"),
            include_country=False,
            min_level_n=5,
        )
        with self.assertRaises(ValueError):
            table.effective_denominators(den_mode="invalid")  # type: ignore[arg-type]
        for bad_ratio in (0.0, -0.5, 1.5, float("nan"), True):
            with self.assertRaises(ValueError):
                table.effective_denominators(den_mode="floored", min_attr_den_ratio=bad_ratio)  # type: ignore[arg-type]

    def test_nominal_multi_option_rejected_binary_choice_allowed(self) -> None:
        df_nom = _make_synthetic_survey_df(q_type="choice", num_options=4)
        with self.assertRaises(ValueError):
            build_het_r2_table(
                df_nom,
                dataset_name="syn",
                attributes=("gender", "age"),
                include_country=False,
                min_level_n=5,
            )

        df_bin = _make_synthetic_survey_df(q_type="choice", num_options=2)
        table = build_het_r2_table(
            df_bin,
            dataset_name="syn",
            attributes=("gender", "age"),
            include_country=False,
            min_level_n=5,
        )
        self.assertEqual(len(table.blocks_by_qid), 2)

    def test_uniform_block_weight_matches_m_over_s_times_a(self) -> None:
        df = _make_synthetic_survey_df()
        table = build_het_r2_table(
            df,
            dataset_name="syn",
            attributes=("gender", "age"),
            include_country=False,
            min_level_n=5,
        )
        num_blocks = sum(len(blocks) for blocks in table.blocks_by_qid.values())
        num_attrs = len(table.attributes)
        for attrs_per_step, expected_s in ((1, 1), (3, 3), (None, num_blocks), (99, num_blocks)):
            with self.subTest(attrs_per_step=attrs_per_step):
                prepared = _prepare_het_r2_step(HetR2LossConfig(w_ce=0.0, w_r2=1.0, attrs_per_step=attrs_per_step), table)
                self.assertEqual(len(prepared.all_blocks), num_blocks)
                self.assertEqual(prepared.blocks_per_step, expected_s)
                self.assertAlmostEqual(prepared.block_weight, num_blocks / (expected_s * num_attrs), places=15)
        # A mixed-question batch draws exactly attrs_per_step blocks from any question of the dataset
        step_fn = make_het_r2_step_fn(HetR2LossConfig(w_ce=0.0, w_r2=1.0, attrs_per_step=2), {"syn": table})
        model = _ToyLinearKevModel(hidden_dim=6, num_options=4, seed=2)
        _, info = step_fn(model, [*_stub_batch("syn", "syn:Q1", 4), *_stub_batch("syn", "syn:Q2", 4)], 3, "cpu", random.Random(0), step=1)
        self.assertEqual(int(info["n_r2_blocks"]), 2)

    def test_stub_stream_a_isolation_and_rms_scaling(self) -> None:
        df = _make_synthetic_survey_df()
        table = build_het_r2_table(
            df,
            dataset_name="syn",
            attributes=("gender", "age"),
            include_country=False,
            min_level_n=5,
        )
        stubs = [{"dataset": "syn", "qids": ["syn:Q1"], "num_options": [4]}]

        # w_ce == 0.0 works on stripped stubs and scales gradient by rms_human_shift
        m_scaled = _ToyLinearKevModel(hidden_dim=6, num_options=4, seed=11)
        m_unscaled = _ToyLinearKevModel(hidden_dim=6, num_options=4, seed=11)
        step_scaled = make_het_r2_step_fn(
            HetR2LossConfig(w_ce=0.0, w_r2=1.0, normalize_r2_by_rms_shift=True),
            {"syn": table},
        )
        step_unscaled = make_het_r2_step_fn(
            HetR2LossConfig(w_ce=0.0, w_r2=1.0, normalize_r2_by_rms_shift=False),
            {"syn": table},
        )
        m_scaled.zero_grad()
        _, out_scaled = step_scaled(m_scaled, stubs, 4, "cpu", random.Random(0), step=1)
        m_unscaled.zero_grad()
        _, out_unscaled = step_unscaled(m_unscaled, stubs, 4, "cpu", random.Random(0), step=1)

        self.assertAlmostEqual(out_scaled["r2_loss"], out_unscaled["r2_loss"], places=12)
        rms = table.rms_human_shift()
        self.assertAlmostEqual(out_scaled["r2_backward_scale"], rms, places=12)
        self.assertAlmostEqual(out_unscaled["r2_backward_scale"], 1.0, places=12)
        self.assertLess(
            float((m_scaled.weight.grad - rms * m_unscaled.weight.grad).abs().max().item()),
            1e-12,
        )

        # w_ce > 0.0 fails fast with KeyError on stripped stubs
        step_with_ce = make_het_r2_step_fn(
            HetR2LossConfig(w_ce=1.0, w_r2=1.0),
            {"syn": table},
        )
        with self.assertRaises(KeyError):
            step_with_ce(m_scaled, stubs, 4, "cpu", random.Random(0), step=1)


    def _two_survey_tables(self):
        table_syn = build_het_r2_table(
            _make_synthetic_survey_df(),
            dataset_name="syn",
            attributes=("gender", "age"),
            include_country=False,
            min_level_n=5,
        )
        table_alt = build_het_r2_table(
            _make_alt_survey_df(),
            dataset_name="alt",
            attributes=("gender", "region"),
            include_country=False,
            min_level_n=5,
        )
        return table_syn, table_alt

    def test_multi_dataset_step_matches_standalone_bit_for_bit(self) -> None:
        table_syn, table_alt = self._two_survey_tables()
        # Each survey keeps its own rms_human_shift, block set, and attribute set
        self.assertNotAlmostEqual(table_syn.rms_human_shift(), table_alt.rms_human_shift(), places=4)
        self.assertNotEqual(table_syn.attributes, table_alt.attributes)

        timing_keys = {"fwd_ms", "bwd_ms", "total_ms"}
        for cfg in (
            HetR2LossConfig(w_ce=0.0, w_r2=20.0, w_marginal_ce=0.3, den_mode="exact", attrs_per_step=None),
            HetR2LossConfig(w_ce=0.0, w_r2=20.0, w_marginal_ce=0.0, den_mode="exact", attrs_per_step=1),
            HetR2LossConfig(w_ce=0.0, w_r2=3.0, w_marginal_ce=0.0, den_mode="floored", min_attr_den_ratio=0.9),
        ):
            combined = make_het_r2_step_fn(cfg, {"syn": table_syn, "alt": table_alt})
            standalone = {
                "syn": make_het_r2_step_fn(cfg, {"syn": table_syn}),
                "alt": make_het_r2_step_fn(cfg, {"alt": table_alt}),
            }
            tables = {"syn": table_syn, "alt": table_alt}
            for dataset_name, qid, num_options in (
                ("syn", "syn:Q1", 4),
                ("syn", "syn:Q2", 4),
                ("alt", "alt:Q1", 5),
                ("alt", "alt:Q3", 5),
            ):
                with self.subTest(cfg=cfg.as_dict(), qid=qid):
                    stubs = _stub_batch(dataset_name, qid, num_options)
                    m_combined = _ToyLinearKevModel(hidden_dim=6, num_options=num_options, seed=5)
                    m_alone = _ToyLinearKevModel(hidden_dim=6, num_options=num_options, seed=5)
                    m_combined.zero_grad()
                    loss_c, info_c = combined(m_combined, stubs, 3, "cpu", random.Random(11), step=1)
                    m_alone.zero_grad()
                    loss_a, info_a = standalone[dataset_name](m_alone, stubs, 3, "cpu", random.Random(11), step=1)

                    self.assertEqual(loss_c, loss_a)
                    self.assertTrue(torch.equal(m_combined.weight.grad, m_alone.weight.grad))
                    self.assertTrue(torch.equal(m_combined.bias.grad, m_alone.bias.grad))
                    self.assertEqual(set(info_c), set(info_a))
                    for key in sorted(set(info_c) - timing_keys):
                        self.assertEqual(
                            np.float64(info_c[key]).tobytes(), np.float64(info_a[key]).tobytes(), f"step_info[{key!r}]"
                        )
                    self.assertEqual(info_c["r2_backward_scale"], tables[dataset_name].rms_human_shift())

    def test_multi_dataset_step_fn_fail_fast(self) -> None:
        table_syn, table_alt = self._two_survey_tables()
        cfg = HetR2LossConfig(w_ce=0.0, w_r2=1.0)

        with self.assertRaises(ValueError):
            make_het_r2_step_fn(cfg, {})
        with self.assertRaises(TypeError):
            make_het_r2_step_fn(cfg, table_syn)  # type: ignore[arg-type]
        with self.assertRaises(ValueError):
            make_het_r2_step_fn(cfg, {"alt": table_syn})

        # A second table over the same `syn:` qids collides at dispatch-build time
        table_dup = build_het_r2_table(
            _make_synthetic_survey_df(),
            dataset_name="dup",
            attributes=("gender",),
            include_country=False,
            min_level_n=5,
        )
        with self.assertRaisesRegex(ValueError, "appears in both"):
            make_het_r2_step_fn(cfg, {"syn": table_syn, "dup": table_dup})

        step_fn = make_het_r2_step_fn(cfg, {"syn": table_syn, "alt": table_alt})
        model = _ToyLinearKevModel(hidden_dim=6, num_options=5, seed=1)
        with self.assertRaises(KeyError):
            step_fn(model, _stub_batch("other", "other:Q9", 4), 3, "cpu", random.Random(0), step=1)
        # A batch mixing two datasets is rejected; a qid outside the batch's dataset table is rejected
        with self.assertRaises(ValueError):
            step_fn(model, [*_stub_batch("syn", "syn:Q1", 4), *_stub_batch("alt", "alt:Q1", 5)], 3, "cpu", random.Random(0), step=1)
        with self.assertRaises(KeyError):
            step_fn(model, [*_stub_batch("syn", "syn:Q1", 4), *_stub_batch("syn", "alt:Q1", 5)], 3, "cpu", random.Random(0), step=1)


if __name__ == "__main__":
    unittest.main()
