"""CPU-only unit tests for `src.losses.contrast` and `src.losses.common`."""

from __future__ import annotations

from pathlib import Path
import sys
import unittest

import torch

PAPER_DIR = Path(__file__).resolve().parents[1]
if str(PAPER_DIR) not in sys.path:
    sys.path.insert(0, str(PAPER_DIR))

from src.losses.contrast import (  # noqa: E402
    ContrastLossConfig,
    select_contrast_mask,
    verify_contrast_two_pass_exact,
)


class TestContrastLoss(unittest.TestCase):
    """Verify ContrastLossConfig validation, scoping masks, and two-pass gradient exactness."""

    def test_config_validation(self) -> None:
        cfg = ContrastLossConfig(w_ce=1.0, w_contrast=3.0, contrast_scope="soft_only")
        self.assertEqual(cfg.as_dict()["contrast_scope"], "soft_only")

        with self.assertRaises(ValueError):
            ContrastLossConfig(w_ce=0.0, w_contrast=0.0)
        with self.assertRaises(ValueError):
            ContrastLossConfig(w_ce=-1.0, w_contrast=1.0)
        with self.assertRaises(ValueError):
            ContrastLossConfig(w_ce=1.0, w_contrast=1.0, contrast_scope="invalid")  # type: ignore[arg-type]

    def test_select_contrast_mask(self) -> None:
        batch = [
            {"marginal_n": 25},
            {"marginal_n": 1},
            {"marginal_n": 4},
            {"marginal_n": 1},
        ]
        soft_mask = select_contrast_mask(batch, "soft_only", device=torch.device("cpu"))
        all_mask = select_contrast_mask(batch, "all", device=torch.device("cpu"))
        self.assertEqual(soft_mask.tolist(), [True, False, True, False])
        self.assertEqual(all_mask.tolist(), [True, True, True, True])
        with self.assertRaises(ValueError):
            select_contrast_mask(batch, "bad_scope", device=torch.device("cpu"))  # type: ignore[arg-type]

    def test_validate_same_question_batch_failure_modes(self) -> None:
        from src.losses.common import validate_same_question_batch

        good = [
            {"qids": ["s:Q1"], "num_options": [4]},
            {"qids": ["s:Q1"], "num_options": [4]},
        ]
        self.assertEqual(validate_same_question_batch(good, min_batch_size=2), ("s:Q1", 4))

        with self.assertRaises(ValueError):
            validate_same_question_batch([], min_batch_size=1)
        with self.assertRaises(ValueError):
            validate_same_question_batch(good[:1], min_batch_size=2)
        with self.assertRaises(ValueError):
            validate_same_question_batch(
                [{"qids": ["s:Q1"], "num_options": [4]}, {"qids": ["s:Q2"], "num_options": [4]}],
                min_batch_size=2,
            )
        with self.assertRaises(ValueError):
            validate_same_question_batch(
                [{"qids": ["s:Q1"], "num_options": [4]}, {"qids": ["s:Q1"], "num_options": [5]}],
                min_batch_size=2,
            )

    def test_two_pass_autograd_exactness(self) -> None:
        for w_contrast in (0.0, 3.0, 10.0):
            diffs = verify_contrast_two_pass_exact(w_ce=1.0, w_contrast=w_contrast)
            self.assertLess(diffs["all"], 1e-10)
            self.assertLess(diffs["soft_only"], 1e-10)

    def test_validate_simplex_targets_rejects_bad_rows(self) -> None:
        from src.losses.common import validate_simplex_targets

        good = torch.tensor([[0.25, 0.75], [1.0, 0.0]], dtype=torch.float64)
        validate_simplex_targets(good)

        with self.assertRaises(ValueError):
            validate_simplex_targets(torch.tensor([[0.5, 0.6]], dtype=torch.float64))
        with self.assertRaises(ValueError):
            validate_simplex_targets(torch.tensor([[-0.1, 1.1]], dtype=torch.float64))


if __name__ == "__main__":
    unittest.main()
