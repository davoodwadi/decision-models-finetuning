"""CPU unit tests for `exp2/step0_calibration/eb_training_poc.py`."""

from __future__ import annotations

import contextlib
import io
from pathlib import Path
import sys

import numpy as np
import pytest
import torch

EXP2_DIR = Path(__file__).resolve().parents[1]
for p in (EXP2_DIR, EXP2_DIR / "step0_calibration"):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

from eb_training_poc import (
    eb_blend_partworths,
    evaluate_seed_methods,
    jackknife_subset_mse,
    run_single_split_seed,
    split_train_val_respondents,
    subset_normalized_partworths,
)
from src.ols import build_respondent_split, fit_ols_slopes, normalize_partworths
from src.pipeline import SingleNConfig, prepare_single_n_data
from src.training import snapshot_trainable_weights


class _FakeEncoder:
    def prepare(self, view):
        qid, q = next(iter(view["questions"].items()))
        target = torch.tensor(list(q["target"].values()), dtype=torch.float32)
        feat = torch.tensor([float(len(str(qid))), float(hash(str(qid)) % 17) / 17.0], dtype=torch.float32)
        return {"feat": feat, "ids": [0, 1, 2]}, [{"target": target}]


class _FakeKevModel(torch.nn.Module):
    def __init__(self, num_options: int = 3):
        super().__init__()
        self.encoder = _FakeEncoder()
        self.head = torch.nn.Linear(2, num_options)
        with torch.no_grad():
            self.head.weight.zero_()
            self.head.bias.copy_(torch.tensor([0.1, -0.1, 0.0]))

    def trainable_parameters(self):
        return list(self.parameters())

    def forward(self, encs, shared_prefix=False):
        feats = torch.stack([e["feat"] for e in encs], dim=0)
        logits = self.head(feats)
        return [[logits[i]] for i in range(len(encs))]


def test_eb_blend_and_split_validation():
    m = np.array([1.0, -1.0, 0.0])
    h = np.array([2.0, -2.0, 0.0])  # d2 = 2/3
    blended, alpha = eb_blend_partworths(m, h, v_hat=1.0 / 3.0)
    assert alpha == pytest.approx(0.5)
    assert np.allclose(blended, 0.5 * m + 0.5 * h)

    # Clips cleanly at 0 when v_hat >= d2
    blended_zero, alpha_zero = eb_blend_partworths(m, h, v_hat=10.0)
    assert alpha_zero == 0.0
    assert np.allclose(blended_zero, m)

    # Disjoint exact split
    ids = tuple(f"r{i}" for i in range(25))
    t_ids, v_ids = split_train_val_respondents(ids, n_train=15, n_val=10, seed=0)
    assert len(t_ids) == 15 and len(v_ids) == 10
    assert set(t_ids).isdisjoint(set(v_ids))
    assert set(t_ids) | set(v_ids) == set(ids)

    with pytest.raises(ValueError, match="Invalid split sizes"):
        split_train_val_respondents(ids, n_train=15, n_val=5, seed=0)


def test_run_single_split_seed_and_evaluate_on_vaccines2020_cpu(tmp_path: Path):
    cfg = SingleNConfig(
        dataset="vaccines_2020",
        persona_regime="shared",
        n_recruited=25,
        seed=0,
        n_folds=5,
        sampling="random",
        model="kev-0.8b-exp1-row5",
    )
    with contextlib.redirect_stdout(io.StringIO()):
        data = prepare_single_n_data(cfg, show_summary=False)

    design = data.design
    choice_df = data.choice_df
    full_pw = normalize_partworths(fit_ols_slopes(design.design_matrix, design.human_outcomes), design.attributes)
    recruited_ids = build_respondent_split(
        choice_df, n_recruited=25, seed=1, n_folds=5, sampling="random"
    ).recruited_ids

    # Jackknife fails fast on < 2 respondents and returns positive finite float on 25 respondents
    with pytest.raises(ValueError, match="at least 2"):
        jackknife_subset_mse(design, recruited_ids[:1])
    v_hat_25 = jackknife_subset_mse(design, recruited_ids)
    assert np.isfinite(v_hat_25) and v_hat_25 > 0.0
    assert subset_normalized_partworths(design, recruited_ids).shape == full_pw.shape

    # Synthetic full-dataset probs from the tiny mock model (zero GPU)
    rng = np.random.default_rng(7)
    step0_probs = rng.dirichlet([2.0, 2.0, 1.0], size=len(choice_df)).astype(np.float64)
    step0_pw = normalize_partworths(
        fit_ols_slopes(
            design.design_matrix,
            np.column_stack((step0_probs[:, 0], step0_probs[:, 1])).reshape(-1),
        ),
        design.attributes,
    )

    model = _FakeKevModel(num_options=3)
    init_weights = snapshot_trainable_weights(model)

    def _fake_full_eval(m):
        bias_shift = float(m.head.bias[0].detach().item())
        p = step0_probs.copy()
        p[:, 0] = np.clip(p[:, 0] + 0.05 * bias_shift, 1e-4, 0.99)
        p /= p.sum(axis=1, keepdims=True)
        return p

    seed_dir = tmp_path / "seed_1"
    res = run_single_split_seed(
        seed=1,
        choice_df=choice_df,
        design=design,
        persona_cols=data.persona_cols,
        include_country=cfg.include_country,
        recruited_ids=recruited_ids,
        n_train=15,
        n_val=10,
        step0_probs=step0_probs,
        seed_dir=seed_dir,
        kev=model,
        initial_weights=init_weights,
        max_epochs=2.0,
        learning_rate=5e-2,
        lr_schedule="constant",
        batch_size=32,
        micro_batch_size=16,
        eval_batch_size=32,
        group_tasks_per_respondent=5,
        retrain=True,
        show_progress=False,
        show_live_table=False,
        full_eval_fn=_fake_full_eval,
    )

    # Initial weights must be restored identically in `finally:`
    for orig, curr in zip(init_weights, model.trainable_parameters(), strict=True):
        assert torch.allclose(orig, curr.detach().cpu())

    assert len(res["history_df"]) == 6  # step 0..5 for 2 epochs of 75 tasks at batch_size=32
    assert (seed_dir / "history.csv").is_file()
    assert (seed_dir / "probs_tstar.npy").is_file()
    assert (seed_dir / "meta.json").is_file()

    # Reload with retrain=False and kev=None
    reloaded = run_single_split_seed(
        seed=1,
        choice_df=choice_df,
        design=design,
        persona_cols=data.persona_cols,
        include_country=cfg.include_country,
        recruited_ids=recruited_ids,
        n_train=15,
        n_val=10,
        step0_probs=step0_probs,
        seed_dir=seed_dir,
        retrain=False,
        show_progress=False,
        show_live_table=False,
    )
    assert reloaded["best_step"] == res["best_step"]
    assert np.allclose(reloaded["probs_tstar"], res["probs_tstar"])

    # Evaluate all 5 methods cleanly with zero NaNs
    metrics = evaluate_seed_methods(design, full_pw=full_pw, step0_pw=step0_pw, seed_result=reloaded)
    for k, v in metrics.items():
        assert np.isfinite(v), f"Non-finite metric {k}={v}"
    assert 0.0 <= metrics["step0_eb_alpha"] <= 1.0
    assert 0.0 <= metrics["trained_eb_alpha"] <= 1.0
    assert 0.0 <= metrics["trained_s25_eb_alpha"] <= 1.0


def test_study1_pilot_eb_runner_food_labels_fast() -> None:
    """Smoke-test Study1PilotEBRunner on Food labels (stratified 6-arm delete-1 jackknife)."""
    from pilot_eb_study1 import Study1PilotEBRunner, eb_blend_partworths

    runner = Study1PilotEBRunner(
        "food_labels",
        n_draws=2,
        seed=0,
        cwd=EXP2_DIR / "step0_calibration",
    )
    assert runner.n_partworths == 6
    assert runner.n_regressions == 1
    assert len(runner.strata) == 6
    assert set(runner.model_pws.keys()) == {"kev-0.8b", "kev-4b", "kev-9b"}
    for n in runner.cfg.n_grid:
        draw = runner.pilot_draws[n]
        assert len(draw["h_pws"]) == 2
        assert all(np.isfinite(v) and v > 0.0 for v in draw["v_hats"])
        blend, alpha = eb_blend_partworths(runner.model_pws["kev-9b"]["trained"], draw["h_pws"][0], draw["v_hats"][0])
        assert blend.shape == (6,)
        assert 0.0 <= alpha <= 1.0

