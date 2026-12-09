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


class TestHetR2Loss(unittest.TestCase):
    """Verify exactness, fail-fast invariants, and scaling of `src.losses.het_r2`."""

    def test_exact_autograd_and_end_to_end_step(self) -> None:
        res = verify_het_r2_loss_exact()
        self.assertLess(res["loss_parity_diff"], 1e-12)
        self.assertLess(res["ce_parity_diff"], 1e-12)
        self.assertLess(res["max_weight_grad_diff"], 1e-12)
        self.assertLess(res["max_bias_grad_diff"], 1e-12)
        self.assertLess(res["end_to_end_max_grad_diff"], 1e-12)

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

    def test_q_batches_required_and_exact_keys(self) -> None:
        df = _make_synthetic_survey_df()
        table = build_het_r2_table(
            df,
            dataset_name="syn",
            attributes=("gender", "age"),
            include_country=False,
            min_level_n=5,
        )
        cfg = HetR2LossConfig(w_ce=0.0, w_r2=1.0, w_marginal_ce=0.0, den_mode="exact")
        with self.assertRaises(TypeError):
            make_het_r2_step_fn(cfg, table, q_batches_by_qid=None)  # type: ignore[arg-type]
        with self.assertRaises(KeyError):
            make_het_r2_step_fn(cfg, table, q_batches_by_qid={"syn:Q1": 1})

    def test_stub_stream_a_isolation_and_rms_scaling(self) -> None:
        df = _make_synthetic_survey_df()
        table = build_het_r2_table(
            df,
            dataset_name="syn",
            attributes=("gender", "age"),
            include_country=False,
            min_level_n=5,
        )
        q_batches = {"syn:Q1": 2, "syn:Q2": 1}
        stubs = [{"dataset": "syn", "qids": ["syn:Q1"], "num_options": [4]}]

        # w_ce == 0.0 works on stripped stubs and scales gradient by rms_human_shift
        m_scaled = _ToyLinearKevModel(hidden_dim=6, num_options=4, seed=11)
        m_unscaled = _ToyLinearKevModel(hidden_dim=6, num_options=4, seed=11)
        step_scaled = make_het_r2_step_fn(
            HetR2LossConfig(w_ce=0.0, w_r2=1.0, normalize_r2_by_rms_shift=True),
            table,
            q_batches_by_qid=q_batches,
        )
        step_unscaled = make_het_r2_step_fn(
            HetR2LossConfig(w_ce=0.0, w_r2=1.0, normalize_r2_by_rms_shift=False),
            table,
            q_batches_by_qid=q_batches,
        )
        m_scaled.zero_grad()
        _, out_scaled = step_scaled(m_scaled, stubs, 4, "cpu", random.Random(0))
        m_unscaled.zero_grad()
        _, out_unscaled = step_unscaled(m_unscaled, stubs, 4, "cpu", random.Random(0))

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
            table,
            q_batches_by_qid=q_batches,
        )
        with self.assertRaises(KeyError):
            step_with_ce(m_scaled, stubs, 4, "cpu", random.Random(0))


if __name__ == "__main__":
    unittest.main()
