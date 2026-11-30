"""Fail-fast CPU unit tests for the self-contained Experiment 1 package (`exp1/data/` + `exp1/src/`)."""

from __future__ import annotations

import hashlib
import importlib.util
from pathlib import Path
import sys
import types

import matplotlib
matplotlib.use("Agg")
import numpy as np
import pandas as pd
import pytest
import torch
import torch.nn as nn

EXP1_DIR = Path(__file__).resolve().parents[1]
V2_DIR = EXP1_DIR.parent
if str(EXP1_DIR) not in sys.path:
    sys.path.insert(0, str(EXP1_DIR))

from data.base import CODE_DIR, CORE_PERSONA_ATTRS, DATA_DIR, DEFAULT_CACHE_DIR  # noqa: E402
from data.berke2023 import BERKE2023_PARQUET_PATH  # noqa: E402
from data.covid import COVID_PARQUET_PATH  # noqa: E402
from data.Forsythe2023 import FORSYTHE2023_PARQUET_PATH  # noqa: E402
from data.grummon2025 import GRUMMON2025_PARQUET_PATH  # noqa: E402
from data.kantorowicz2026 import KANTOROWICZ2026_PARQUET_PATH  # noqa: E402
from data.Kriner2026 import KRINER2026_PARQUET_PATH  # noqa: E402
from data.magistro2025 import MAGISTRO2025_PARQUET_PATH  # noqa: E402
from data.persona_spec import DEFAULT_SPEC_PATH, load_persona_spec  # noqa: E402
from data.wu2025 import WU2025_PARQUET_PATH  # noqa: E402

from src import runs  # noqa: E402
from src.batching import build_epoch_samples, steps_per_epoch  # noqa: E402
from src.config import (  # noqa: E402
    DEFAULT_BEST_METRIC,
    DEFAULT_EVAL_EVERY_BY_REGIME,
    DEFAULT_VAL_DATASETS,
    Exp1TrainConfig,
    REGIME_TRAIN_DATASETS,
    build_regime_config,
)
from src.display import make_val_row  # noqa: E402
from src.items import build_items, build_items_cached, encoding_modules  # noqa: E402
from src.model_state import reset_trainable, snapshot_trainable  # noqa: E402
from src.ols import (  # noqa: E402
    METRIC_NAMES,
    PRIMARY_METRIC_NAMES,
    build_population_eval,
    compare_population_betas,
    evaluate_predictions,
    fit_human_ols,
    flat_probs_from_predictions,
    normalized_partworths_df,
    split_by_task,
)
from src.studies import (  # noqa: E402
    BERKE2023,
    COVID,
    FORSYTHE2023,
    GRUMMON2025,
    KANTOROWICZ2026,
    KRINER2026,
    MAGISTRO2025,
    SHARED_PERSONA_ATTRS,
    STUDIES,
    VAL_STUDY_NAMES,
    VALID_PERSONA_REGIMES,
    WU2025,
    compute_shared_persona_cols,
    get_study,
    resolve_persona_cols,
)
from src.trainer import ce_one_pass_step, load_run, run_training  # noqa: E402
from src.validation import (  # noqa: E402
    TrainingPathValidator,
    _forward_modules,
    forward_chunk_logits,
    validate_all,
    validate_all_cached,
)


# ---------------------------------------------------------------- helpers


def _load_v2_normalized_partworths():
    spec = importlib.util.spec_from_file_location(
        "_v2_normalized_partworths", V2_DIR / "src" / "normalized_partworths.py"
    )
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    sys.modules["_v2_normalized_partworths"] = mod
    spec.loader.exec_module(mod)
    return mod


class DummyKevModel(nn.Module):
    """Deterministic lightweight CPU model matching the KEV interface used by `exp1/src/`."""

    def __init__(self, feat_dim: int = 8) -> None:
        super().__init__()
        self.feat_dim = feat_dim
        self.linear = nn.Linear(feat_dim, 1, dtype=torch.float64)
        nn.init.normal_(self.linear.weight, mean=0.0, std=0.1)
        nn.init.zeros_(self.linear.bias)
        self.tok = types.SimpleNamespace(name_or_path="dummy-tok")
        self.encoder = types.SimpleNamespace(option_isolation=True)
        self.checkpointing_enabled = False
        self.net = types.SimpleNamespace(
            lm=types.SimpleNamespace(gradient_checkpointing_disable=self._disable_ckpt)
        )

    def _disable_ckpt(self) -> None:
        self.checkpointing_enabled = False

    def enable_checkpointing(self) -> None:
        self.checkpointing_enabled = True

    def trainable_parameters(self):
        return [p for p in self.parameters() if p.requires_grad]

    def _encode_option_features(self, state: str, question: str, option: str) -> torch.Tensor:
        # Deterministic feature vector per (state, question, option); sha256, not hash(), so it is stable across processes
        digest = hashlib.sha256(repr((state, question, option)).encode("utf-8")).hexdigest()
        seed = int(digest[:8], 16) % (2**31 - 1)
        gen = torch.Generator().manual_seed(seed)
        return torch.randn(self.feat_dim, generator=gen, dtype=torch.float64)

    def prepare(self, view: dict) -> tuple[dict, list[dict]]:
        state = str(view["state"])
        q_feats = []
        targets = []
        for q in view["questions"].values():
            criteria = q["criteria"]
            target_map = q["target"]
            if isinstance(criteria, dict):
                opt_items = list(criteria.items())
            else:
                opt_items = [(str(i), text) for i, text in enumerate(criteria)]
            feats = torch.stack(
                [self._encode_option_features(state, str(q["instructions"]), f"{k}:{v}") for k, v in opt_items]
            )
            q_feats.append(feats)
            targets.append({"target": torch.tensor([float(target_map[k]) for k, _ in opt_items], dtype=torch.float64)})
        return {"q_features": q_feats}, targets

    def forward(self, batch: list[dict], shared_prefix: bool = False) -> list[list[torch.Tensor]]:
        # Matches `models.kev_pointer.KevPointerModel.forward(batch, shared_prefix=False) -> list[list[Tensor]]`
        assert isinstance(shared_prefix, bool)
        return [[self.linear(qf).squeeze(-1) for qf in enc["q_features"]] for enc in batch]


def _make_synthetic_choice_df(study, n_respondents: int) -> pd.DataFrame:
    full_df = study.load_choice_df()
    caseids = list(dict.fromkeys(full_df["CASEID"]))[:n_respondents]
    return full_df[full_df["CASEID"].isin(caseids)].reset_index(drop=True)


# ---------------------------------------------------------------- 1. Frozen data isolation


def test_frozen_data_snapshot_is_isolated() -> None:
    assert DATA_DIR == EXP1_DIR / "data"
    assert DEFAULT_SPEC_PATH.resolve() == EXP1_DIR / "data" / "persona_spec.yaml"
    assert DEFAULT_CACHE_DIR == EXP1_DIR / ".cache"
    assert CODE_DIR == EXP1_DIR.parents[2]

    for path in (
        WU2025_PARQUET_PATH,
        BERKE2023_PARQUET_PATH,
        KRINER2026_PARQUET_PATH,
        GRUMMON2025_PARQUET_PATH,
        COVID_PARQUET_PATH,
        KANTOROWICZ2026_PARQUET_PATH,
        MAGISTRO2025_PARQUET_PATH,
        FORSYTHE2023_PARQUET_PATH,
    ):
        assert path.resolve().is_relative_to(EXP1_DIR / "data"), f"Path escapes exp1/data: {path}"
        assert path.is_file(), f"Missing frozen parquet: {path}"


def test_all_seven_studies_load_expected_task_counts() -> None:
    expected = {
        "wu2025": 18_591,
        "berke2023": 36_297,
        "kriner2026": 5_000,
        "grummon2025": 33_798,
        "covid": 9_855,
        "kantorowicz2026": 26_823,
        "magistro2025": 21_005,
        "forsythe2023": 24_390,
    }
    for name, expected_rows in expected.items():
        study = get_study(name)
        df = study.load_choice_df()
        assert len(df) == expected_rows, f"{name}: got {len(df)} != {expected_rows}"

    berke_pieces = split_by_task(BERKE2023.load_choice_df(), "berke2023")
    assert tuple(berke_pieces) == REGIME_TRAIN_DATASETS["drones"]
    assert sum(len(df) for df in berke_pieces.values()) == 36_297


# ---------------------------------------------------------------- 2. Persona column resolution


def test_resolve_persona_cols_presets_and_fail_fast() -> None:
    kriner_df = KRINER2026.load_choice_df()
    specs = load_persona_spec()

    all_cols = resolve_persona_cols(kriner_df, "all")
    core_cols = resolve_persona_cols(kriner_df, "core")
    none_cols = resolve_persona_cols(kriner_df, "none")

    assert "country" not in all_cols
    assert "state" in all_cols and "vote_choice_2024" in all_cols
    assert set(core_cols).issubset(set(CORE_PERSONA_ATTRS))
    assert set(core_cols).issubset(set(all_cols))
    assert "vote_choice_2024" not in core_cols
    assert none_cols == ()
    assert all(c in specs for c in all_cols)

    explicit = resolve_persona_cols(kriner_df, ("gender", "age", "state"))
    assert explicit == ("gender", "age", "state")

    with pytest.raises(ValueError, match="Unknown persona_cols preset"):
        resolve_persona_cols(kriner_df, "invalid_preset")
    with pytest.raises(ValueError, match="duplicate"):
        resolve_persona_cols(kriner_df, ("gender", "gender"))
    with pytest.raises(ValueError, match="country"):
        resolve_persona_cols(kriner_df, ("country", "gender"))
    with pytest.raises(KeyError, match="persona_spec.yaml"):
        resolve_persona_cols(kriner_df, ("not_a_real_persona_attr",))
    with pytest.raises(KeyError, match="missing from choice_df"):
        resolve_persona_cols(kriner_df, ("snap_benefits",))


# ---------------------------------------------------------------- 3. OLS + Normalized Part-Worth parity


@pytest.mark.parametrize(
    "study_name,v2_key",
    [
        ("kriner2026", "kriner"),
        ("grummon2025", "grummon"),
        ("covid", "covid"),
        ("kantorowicz2026", "kantorowicz"),
        ("magistro2025", "magistro"),
        ("wu2025", None),
        ("berke2023", None),
        ("forsythe2023", None),
    ],
)
def test_ols_and_normalized_partworths_exact_parity(study_name: str, v2_key: str | None) -> None:
    study = get_study(study_name)
    choice_df = study.load_choice_df()
    rows = study.regression_rows(choice_df)
    specs = study.regression_specs(rows)

    # 1. Exact parity between statsmodels.OLS and our linear operator B @ y_flat
    sm_tidy = fit_human_ols(rows, specs).set_index("term")

    records = [{"CASEID": str(r.CASEID), "qid": str(r.qid)} for r in choice_df.itertuples(index=False)]
    eval_ops = build_population_eval(study, choice_df, specs, records)

    # Synthetic predictions: mix human one-hot with uniform probabilities so model != human and non-degenerate
    rng = np.random.default_rng(123)
    preds = []
    human_choices = []
    for row in choice_df.itertuples(index=False):
        oh = np.asarray(row.one_hot, dtype=np.float64)
        k = len(oh)
        human_choices.append(int(np.argmax(oh)))
        noise = rng.dirichlet(np.ones(k))
        preds.append(0.65 * oh + 0.35 * noise)

    metrics, beta_df, norm_pw_df = evaluate_predictions(eval_ops, preds, human_choices)

    # Raw human betas must match statsmodels to machine precision
    max_ols_diff = float((beta_df["human_pop_beta"] - sm_tidy.loc[beta_df.index, "human_beta"]).abs().max())
    assert max_ols_diff < 1e-12, f"{study_name}: OLS mismatch {max_ols_diff}"

    # Verify all 3 primary metrics + diagnostics are present and finite
    for m in METRIC_NAMES:
        assert m in metrics and np.isfinite(metrics[m]), f"{study_name}: invalid metric {m}={metrics.get(m)}"
    assert metrics["ce"] > 0.0
    assert metrics["beta_mse"] > 0.0
    assert metrics["norm_beta_mse"] > 0.0

    # 2. Verify Option A normalization invariants per regression: zero-centered per attribute & mean range == 1.0
    for reg_name, reg_df in norm_pw_df.groupby("model", sort=False):
        for col in ("human_pop_beta", "model_pop_beta"):
            attr_ranges = []
            for _attr_name, attr_df in reg_df.groupby("attribute", sort=False):
                vals = attr_df[col].to_numpy(dtype=np.float64)
                assert abs(vals.mean()) < 1e-12, f"{study_name}/{reg_name}: non-zero attribute mean"
                attr_ranges.append(float(vals.max() - vals.min()))
            assert abs(np.mean(attr_ranges) - 1.0) < 1e-12, f"{study_name}/{reg_name}: mean range != 1.0"

    # 3. Verify scale invariance of norm_beta_mse: uniformly scaling synthetic slopes leaves norm_beta_mse unchanged
    scaled_betas = beta_df.copy()
    scaled_betas["model_pop_beta"] = scaled_betas["model_pop_beta"] * 0.37
    scaled_pw = normalized_partworths_df(scaled_betas, eval_ops["attribute_specs"], dataset_label=study_name)
    assert float((scaled_pw["model_pop_beta"] - norm_pw_df["model_pop_beta"]).abs().max()) < 1e-12

    # 4. For the 5 eval/val studies, verify exact 1e-12 parity with v2's `src/normalized_partworths.py`
    if v2_key is not None:
        v2_mod = _load_v2_normalized_partworths()
        v2_pw = v2_mod.normalized_partworths_df(beta_df, v2_key)
        v2_mse = v2_mod.normalized_mse_for_dataset(beta_df, v2_key)
        assert list(norm_pw_df.index) == list(v2_pw.index)
        assert float((norm_pw_df["human_pop_beta"] - v2_pw["human_pop_beta"]).abs().max()) < 1e-12
        assert float((norm_pw_df["model_pop_beta"] - v2_pw["model_pop_beta"]).abs().max()) < 1e-12
        assert abs(metrics["norm_beta_mse"] - v2_mse) < 1e-12


# ---------------------------------------------------------------- 4. Config & selection metrics


def test_config_regimes_and_selection_metrics() -> None:
    assert VAL_STUDY_NAMES == DEFAULT_VAL_DATASETS == ("kriner2026", "forsythe2023")
    assert DEFAULT_BEST_METRIC == "val/ce_over_null"
    assert DEFAULT_EVAL_EVERY_BY_REGIME == {"electricity": 64, "drones": 128, "drones_electricity": 128}

    cfg_elec = build_regime_config("electricity")
    assert cfg_elec.train_datasets == ("wu2025",)
    assert cfg_elec.val_datasets == ("kriner2026", "forsythe2023")
    assert cfg_elec.eval_every_by_validator == {"kriner2026": 64, "forsythe2023": 64}
    assert cfg_elec.best_metric == DEFAULT_BEST_METRIC == "val/ce_over_null"

    cfg_drones = build_regime_config("drones", best_metric="kriner2026/beta_mse")
    assert len(cfg_drones.train_datasets) == 4
    assert cfg_drones.eval_every_by_validator == {"kriner2026": 128, "forsythe2023": 128}
    assert cfg_drones.best_metric == "kriner2026/beta_mse"

    cfg_pool = build_regime_config("drones_electricity", best_metric="kriner2026/norm_beta_mse")
    assert len(cfg_pool.train_datasets) == 5
    assert cfg_pool.eval_every_by_validator == {"kriner2026": 128, "forsythe2023": 128}
    assert cfg_pool.best_metric == "kriner2026/norm_beta_mse"

    cfg_single_norm = build_regime_config(
        "electricity", val_datasets=("kriner2026",), best_metric="kriner2026/ce_over_null"
    )
    assert cfg_single_norm.best_metric == "kriner2026/ce_over_null"

    # Reject unknown regime, invalid selection metric, or unsynchronized composite cadence
    with pytest.raises(KeyError):
        build_regime_config("unknown_regime")
    with pytest.raises(ValueError, match="best_metric"):
        build_regime_config("electricity", best_metric="kriner2026/spearman_rho")
    with pytest.raises(ValueError, match="not in val_datasets"):
        build_regime_config("electricity", best_metric="grummon2025/ce")
    with pytest.raises(ValueError, match="synchronized eval_every"):
        build_regime_config(
            "electricity",
            val_datasets=("kriner2026", "forsythe2023"),
            eval_every={"kriner2026": 64, "forsythe2023": 128},
            best_metric="val/ce_over_null",
        )


# ---------------------------------------------------------------- 5. Exact micro-chunk CE gradient equivalence


def test_ce_one_pass_micro_chunk_exact_gradient_equivalence() -> None:
    torch.manual_seed(0)
    model = DummyKevModel(feat_dim=6)
    init = snapshot_trainable(model)

    wu_sub = _make_synthetic_choice_df(WU2025, n_respondents=3)  # ~30 tasks
    pcols = resolve_persona_cols(wu_sub, "core")
    items = build_items(
        model.prepare,
        {"wu2025": WU2025},
        {"wu2025": wu_sub},
        {"wu2025": pcols},
        show_progress=False,
    )["wu2025"]
    sample = items[:11]

    grads_by_chunk = {}
    ce_by_chunk = {}
    for mc in (1, 3, len(sample)):
        reset_trainable(model, init)
        ce_val, _ = ce_one_pass_step(model, sample, micro_chunk=mc, device="cpu")
        ce_by_chunk[mc] = ce_val
        grads_by_chunk[mc] = {
            n: p.grad.detach().clone() for n, p in model.named_parameters() if p.requires_grad
        }

    for mc in (1, 3):
        assert abs(ce_by_chunk[mc] - ce_by_chunk[len(sample)]) < 1e-12
        for pname in grads_by_chunk[mc]:
            diff = float((grads_by_chunk[mc][pname] - grads_by_chunk[len(sample)][pname]).abs().max())
            assert diff < 1e-12, f"micro_chunk={mc} grad mismatch on {pname}: {diff}"


# ---------------------------------------------------------------- 6. End-to-end training, 3 selection metrics, resume & load_run


@pytest.mark.parametrize("selection_metric", ["kriner2026/ce", "kriner2026/beta_mse", "kriner2026/norm_beta_mse"])
def test_end_to_end_training_selection_and_load_run(tmp_path: Path, selection_metric: str) -> None:
    torch.manual_seed(7)
    model = DummyKevModel(feat_dim=8)
    init = snapshot_trainable(model)

    wu_sub = _make_synthetic_choice_df(WU2025, n_respondents=4)
    kriner_sub = _make_synthetic_choice_df(KRINER2026, n_respondents=40)
    wu_pcols = resolve_persona_cols(wu_sub, "all")
    kriner_pcols = resolve_persona_cols(kriner_sub, "all")

    cache_dir = tmp_path / "cache"
    items_by_ds, items_report = build_items_cached(
        model,
        {"wu2025": WU2025},
        {"wu2025": wu_sub},
        {"wu2025": wu_pcols},
        cache_dir=cache_dir,
        show_progress=False,
    )
    assert items_report.loc["wu2025", "source"] == "built"

    # Second call must hit cache
    items_by_ds_2, items_report_2 = build_items_cached(
        model,
        {"wu2025": WU2025},
        {"wu2025": wu_sub},
        {"wu2025": wu_pcols},
        cache_dir=cache_dir,
        show_progress=False,
    )
    assert items_report_2.loc["wu2025", "source"] == "cache"
    assert len(items_by_ds_2["wu2025"]) == len(items_by_ds["wu2025"])

    kriner_items = build_items(
        model.prepare,
        {"kriner2026": KRINER2026},
        {"kriner2026": kriner_sub},
        {"kriner2026": kriner_pcols},
        show_progress=False,
    )["kriner2026"]
    kriner_rows = KRINER2026.regression_rows(kriner_sub)
    kriner_specs = KRINER2026.regression_specs(kriner_rows)
    validator = TrainingPathValidator(
        KRINER2026,
        kriner_sub,
        kriner_specs,
        kriner_items,
        persona_cols=kriner_pcols,
        eval_chunk=16,
    )
    validators = {"kriner2026": validator}

    step0_val, step0_report = validate_all_cached(
        model,
        validators,
        init,
        model_key={"name": "dummy", "feat_dim": 8},
        cache_dir=cache_dir,
        show_progress=False,
    )
    assert step0_report.loc["kriner2026", "source"] == "computed"

    cfg = build_regime_config(
        "electricity",
        sample_size=12,
        val_datasets=("kriner2026",),
        eval_every=2,
        best_metric=selection_metric,
        epochs=2,
        lr=2e-2,
        micro_chunk=4,
        gradient_checkpointing=False,
        seed=42,
    )
    run_dir = tmp_path / f"run_{selection_metric.replace('/', '_')}"
    result = run_training(
        model,
        init,
        items_by_ds,
        validators,
        step0_val,
        cfg,
        run_dir=run_dir,
        run_metadata={"test": True},
        live_display=False,
    )

    assert result.best["metric"] == selection_metric
    assert (run_dir / "checkpoints" / "best.pt").is_file()
    assert (run_dir / "checkpoints" / "last.pt").is_file()
    assert (run_dir / "partworths" / f"best_step_{int(result.best['step']):06d}.csv").is_file()

    # Best step must match argmin of `selection_metric` across `val_history_df`
    expected_best_idx = int(result.val_history_df[selection_metric].idxmin())
    expected_best_step = int(result.val_history_df.loc[expected_best_idx, "step"])
    assert int(result.best["step"]) == expected_best_step

    # Reload from disk and verify exact match (allowing 1-ULP JSON/CSV float formatting)
    reloaded = load_run(run_dir)
    assert reloaded.best["metric"] == result.best["metric"]
    assert reloaded.best["mode"] == result.best["mode"]
    assert reloaded.best["step"] == result.best["step"]
    assert reloaded.best["value"] == pytest.approx(result.best["value"], rel=1e-14, abs=1e-15)
    assert len(reloaded.step_df) == len(result.step_df) == steps_per_epoch(items_by_ds, cfg) * cfg.epochs
    assert list(reloaded.best_validation["kriner2026"][2].index) == list(
        result.best_validation["kriner2026"][2].index
    )

    # Calling run_training again on a finished run returns the loaded result without retraining
    loaded_again = run_training(
        model,
        init,
        items_by_ds,
        validators,
        step0_val,
        cfg,
        run_dir=run_dir,
        run_metadata={"test": True},
        live_display=False,
    )
    assert loaded_again.best["step"] == result.best["step"]
    assert loaded_again.best["value"] == pytest.approx(result.best["value"], rel=1e-14, abs=1e-15)


def test_exact_resume_determinism(tmp_path: Path) -> None:
    torch.manual_seed(11)
    model = DummyKevModel(feat_dim=6)
    init = snapshot_trainable(model)

    wu_sub = _make_synthetic_choice_df(WU2025, n_respondents=3)
    kriner_sub = _make_synthetic_choice_df(KRINER2026, n_respondents=40)
    wu_pcols = resolve_persona_cols(wu_sub, "core")
    kriner_pcols = resolve_persona_cols(kriner_sub, "core")

    items_by_ds = build_items(
        model.prepare, {"wu2025": WU2025}, {"wu2025": wu_sub}, {"wu2025": wu_pcols}, show_progress=False
    )
    kriner_items = build_items(
        model.prepare, {"kriner2026": KRINER2026}, {"kriner2026": kriner_sub}, {"kriner2026": kriner_pcols}, show_progress=False
    )["kriner2026"]
    validator = TrainingPathValidator(
        KRINER2026,
        kriner_sub,
        KRINER2026.regression_specs(KRINER2026.regression_rows(kriner_sub)),
        kriner_items,
        persona_cols=kriner_pcols,
        eval_chunk=16,
    )
    validators = {"kriner2026": validator}
    reset_trainable(model, init)
    step0_val = validate_all(model, validators)

    cfg = build_regime_config(
        "electricity",
        sample_size=10,
        val_datasets=("kriner2026",),
        eval_every=2,
        best_metric="kriner2026/ce",
        epochs=2,
        lr=1e-2,
        micro_chunk=5,
        gradient_checkpointing=False,
        seed=99,
    )

    # 1. Uninterrupted reference run
    ref_dir = tmp_path / "ref"
    ref_res = run_training(
        model, init, items_by_ds, validators, step0_val, cfg, run_dir=ref_dir, run_metadata={"run": "ref"}, live_display=False
    )

    # 2. Simulate an interruption right after validation at step 2 by interrupting on the 2nd validator call
    res_dir = tmp_path / "resumed"
    orig_validate = validator.validate
    calls = {"n": 0}

    def interrupt_after_first_val(m, progress_bar=None):
        calls["n"] += 1
        out = orig_validate(m, progress_bar)
        if calls["n"] == 2:
            raise KeyboardInterrupt("simulated interrupt after step 2")
        return out

    validator.validate = interrupt_after_first_val
    with pytest.raises(KeyboardInterrupt):
        run_training(
            model, init, items_by_ds, validators, step0_val, cfg, run_dir=res_dir, run_metadata={"run": "ref"}, live_display=False
        )
    assert runs.read_run_json(res_dir)["status"] == runs.STATUS_INTERRUPTED

    # Restore validator and resume to completion
    validator.validate = orig_validate
    resumed_res = run_training(
        model, init, items_by_ds, validators, step0_val, cfg, run_dir=res_dir, run_metadata={"run": "ref"}, live_display=False
    )

    assert len(runs.read_run_json(res_dir)["resumes"]) == 1
    assert np.allclose(ref_res.step_df["ce_loss"].to_numpy(), resumed_res.step_df["ce_loss"].to_numpy(), atol=1e-12)
    assert np.allclose(
        ref_res.val_history_df["kriner2026/norm_beta_mse"].to_numpy(),
        resumed_res.val_history_df["kriner2026/norm_beta_mse"].to_numpy(),
        atol=1e-12,
    )
    assert ref_res.best["step"] == resumed_res.best["step"]
    assert abs(ref_res.best["value"] - resumed_res.best["value"]) < 1e-12


def test_kev_forward_api_signature_and_option_count_guard() -> None:
    import inspect
    import models.kev_pointer

    real_params = list(inspect.signature(models.kev_pointer.KevPointerModel.forward).parameters)
    dummy_params = list(inspect.signature(DummyKevModel.forward).parameters)
    assert dummy_params == real_params == ["self", "batch", "shared_prefix"]

    model = DummyKevModel(feat_dim=4)
    bad_item = {
        "caseid": "case_bad",
        "enc": {"q_features": [torch.zeros((3, 4), dtype=torch.float64)]},
        "num_options": [2],
    }
    with pytest.raises(ValueError, match="option counts"):
        forward_chunk_logits(model, [bad_item], device="cpu")


def test_cache_fingerprint_modules_are_deterministic() -> None:
    enc_names = {m.__name__ for m in encoding_modules()}
    fwd_names = {m.__name__ for m in _forward_modules()}
    assert {"data.base", "data.persona_spec", "models.base", "kev.api", "kev.model", "models.kev_pointer"} <= enc_names
    assert {"kev.shared_prefix", "kev.fused_qwen35", "kev.cuda_graphs"} <= fwd_names


def test_held_out_test_persistence_and_signature_validation(tmp_path: Path) -> None:
    run_dir = tmp_path / "run_test_best"
    run_dir.mkdir()
    best = {"step": 928, "metric": "kriner2026/ce", "mode": "min", "value": 0.6762}
    persona_cols_by_dataset = {"grummon2025": ("gender", "age"), "covid": ("gender", "age")}

    sample_metrics = {
        "ce": 0.91,
        "beta_mse": 0.004,
        "norm_beta_mse": 0.05,
        "beta_mae": 0.04,
        "beta_mape_pct": 12.0,
        "spearman_rho": 0.85,
        "partworth_cosine": 0.88,
        "eval_wall_sec": 1.2,
        "eval_ms_per_task": 0.4,
    }
    sample_beta = pd.DataFrame(
        {"human_beta": [0.1, -0.2], "model_beta": [0.09, -0.18], "diff": [-0.01, 0.02]},
        index=pd.Index(["a", "b"], name="term"),
    )
    sample_pw = pd.DataFrame(
        {"human_pop_beta": [0.5, -0.5], "model_pop_beta": [0.48, -0.48], "diff": [-0.02, 0.02]},
        index=pd.Index(["a", "b"], name="term"),
    )
    results = {
        "grummon2025": (sample_metrics, sample_beta, sample_pw),
        "covid": ({**sample_metrics, "ce": 1.05}, sample_beta, sample_pw),
    }

    assert not runs.held_out_test_matches(
        run_dir,
        expected_best=best,
        expected_persona_cols_by_dataset=persona_cols_by_dataset,
        expected_include_country=False,
    )

    written_df = runs.write_held_out_test(
        run_dir,
        results,
        best=best,
        persona_cols_by_dataset=persona_cols_by_dataset,
        include_country=False,
    )
    assert list(written_df.index) == ["grummon2025", "covid"]
    assert runs.held_out_test_matches(
        run_dir,
        expected_best=best,
        expected_persona_cols_by_dataset=persona_cols_by_dataset,
        expected_include_country=False,
    )

    # Signature must reject changed best step, persona columns, or include_country
    assert not runs.held_out_test_matches(
        run_dir,
        expected_best={**best, "step": 640},
        expected_persona_cols_by_dataset=persona_cols_by_dataset,
        expected_include_country=False,
    )
    assert not runs.held_out_test_matches(
        run_dir,
        expected_best=best,
        expected_persona_cols_by_dataset={"grummon2025": (), "covid": ()},
        expected_include_country=False,
    )
    assert not runs.held_out_test_matches(
        run_dir,
        expected_best=best,
        expected_persona_cols_by_dataset=persona_cols_by_dataset,
        expected_include_country=True,
    )

    metrics_df, betas_by_ds, pws_by_ds, meta = runs.read_held_out_test(run_dir)
    assert metrics_df.loc["covid", "ce"] == pytest.approx(1.05)
    assert set(betas_by_ds) == {"grummon2025", "covid"}
    assert set(pws_by_ds) == {"grummon2025", "covid"}
    assert meta["best_step"] == 928


def test_onecycle_final_step_and_staggered_validators(tmp_path: Path) -> None:
    torch.manual_seed(19)
    model = DummyKevModel(feat_dim=6)
    init = snapshot_trainable(model)

    wu_sub = _make_synthetic_choice_df(WU2025, n_respondents=4)
    kriner_sub = _make_synthetic_choice_df(KRINER2026, n_respondents=40)
    grummon_sub = _make_synthetic_choice_df(GRUMMON2025, n_respondents=30)
    wu_pcols = resolve_persona_cols(wu_sub, "core")
    kriner_pcols = resolve_persona_cols(kriner_sub, "core")
    grummon_pcols = resolve_persona_cols(grummon_sub, "core")

    items_by_ds = build_items(
        model.prepare, {"wu2025": WU2025}, {"wu2025": wu_sub}, {"wu2025": wu_pcols}, show_progress=False
    )
    kriner_items = build_items(
        model.prepare, {"kriner2026": KRINER2026}, {"kriner2026": kriner_sub}, {"kriner2026": kriner_pcols}, show_progress=False
    )["kriner2026"]
    grummon_items = build_items(
        model.prepare, {"grummon2025": GRUMMON2025}, {"grummon2025": grummon_sub}, {"grummon2025": grummon_pcols}, show_progress=False
    )["grummon2025"]

    validators = {
        "kriner2026": TrainingPathValidator(
            KRINER2026,
            kriner_sub,
            KRINER2026.regression_specs(KRINER2026.regression_rows(kriner_sub)),
            kriner_items,
            persona_cols=kriner_pcols,
            eval_chunk=16,
        ),
        "grummon2025": TrainingPathValidator(
            GRUMMON2025,
            grummon_sub,
            GRUMMON2025.regression_specs(GRUMMON2025.regression_rows(grummon_sub)),
            grummon_items,
            persona_cols=grummon_pcols,
            eval_chunk=16,
        ),
    }
    reset_trainable(model, init)
    step0_val = validate_all(model, validators)

    # Staggered intervals: kriner2026 runs every step, grummon2025 runs every 3 steps; select on grummon2025/norm_beta_mse
    cfg = build_regime_config(
        "electricity",
        sample_size=10,
        val_datasets=("kriner2026", "grummon2025"),
        eval_every={"kriner2026": 1, "grummon2025": 3},
        best_metric="grummon2025/norm_beta_mse",
        epochs=2,
        lr=1e-2,
        lr_schedule="onecycle",
        micro_chunk=5,
        seed=42,
    )
    assert cfg.gradient_checkpointing is False
    run_dir = tmp_path / "staggered"
    result = run_training(
        model,
        init,
        items_by_ds,
        validators,
        step0_val,
        cfg,
        run_dir=run_dir,
        run_metadata={"test": "staggered"},
        live_display=False,
    )
    # Step 0 has NaN lr; final step LR must be strictly smaller than peak (did not wrap back up)
    assert np.isnan(result.val_history_df.loc[0, "lr"])
    lrs = result.step_df["lr"].to_numpy()
    assert len(lrs) >= 4
    assert lrs[-1] < float(lrs.max())
    # Both validators must be populated on best_validation even if best occurred on a partial-eval step
    assert set(result.best_validation) == {"kriner2026", "grummon2025"}
    for name in ("kriner2026", "grummon2025"):
        assert np.isfinite(result.best_row[f"{name}/norm_beta_mse"])
    # Gradients must be cleared after training
    assert all(p.grad is None for p in model.trainable_parameters())


def test_shared_persona_regime_across_all_studies() -> None:
    assert VALID_PERSONA_REGIMES == ("none", "shared", "all")
    choice_dfs_by_dataset = {name: study.load_choice_df() for name, study in STUDIES.items()}
    computed_shared = compute_shared_persona_cols(choice_dfs_by_dataset)
    assert computed_shared == SHARED_PERSONA_ATTRS

    # Every dataset resolves all three regimes cleanly and fails fast if a shared column is dropped
    for dataset_name, choice_df in choice_dfs_by_dataset.items():
        assert resolve_persona_cols(choice_df, "none") == ()
        assert resolve_persona_cols(choice_df, "shared") == SHARED_PERSONA_ATTRS
        assert set(SHARED_PERSONA_ATTRS) <= set(resolve_persona_cols(choice_df, "all")), dataset_name

    wu_missing_shared = choice_dfs_by_dataset["wu2025"].drop(columns=[SHARED_PERSONA_ATTRS[0]])
    with pytest.raises(KeyError, match="missing shared persona columns"):
        resolve_persona_cols(wu_missing_shared, "shared")

    cfg = build_regime_config("electricity", persona_cols="shared")
    assert cfg.persona_spec_for("wu2025") == "shared"
    assert cfg.as_dict()["persona_cols"] == "shared"


# ---------------------------------------------------------------- crash safety of best.pt / last.pt


def _small_resume_setup():
    """Build the tiny CPU model, items, validators, and config shared by the crash-safety tests."""
    torch.manual_seed(11)
    model = DummyKevModel(feat_dim=6)
    init = snapshot_trainable(model)

    wu_sub = _make_synthetic_choice_df(WU2025, n_respondents=3)
    kriner_sub = _make_synthetic_choice_df(KRINER2026, n_respondents=40)
    wu_pcols = resolve_persona_cols(wu_sub, "core")
    kriner_pcols = resolve_persona_cols(kriner_sub, "core")
    items_by_ds = build_items(
        model.prepare, {"wu2025": WU2025}, {"wu2025": wu_sub}, {"wu2025": wu_pcols}, show_progress=False
    )
    kriner_items = build_items(
        model.prepare, {"kriner2026": KRINER2026}, {"kriner2026": kriner_sub}, {"kriner2026": kriner_pcols}, show_progress=False
    )["kriner2026"]
    validator = TrainingPathValidator(
        KRINER2026,
        kriner_sub,
        KRINER2026.regression_specs(KRINER2026.regression_rows(kriner_sub)),
        kriner_items,
        persona_cols=kriner_pcols,
        eval_chunk=16,
    )
    validators = {"kriner2026": validator}
    reset_trainable(model, init)
    step0_val = validate_all(model, validators)
    cfg = build_regime_config(
        "electricity",
        sample_size=10,
        val_datasets=("kriner2026",),
        eval_every=2,
        best_metric="kriner2026/ce",
        epochs=2,
        lr=1e-2,
        micro_chunk=5,
        gradient_checkpointing=False,
        seed=99,
    )
    return model, init, items_by_ds, validators, step0_val, cfg


@pytest.mark.parametrize("crash_point", ["before_last_saved", "before_best_promoted"])
def test_sudden_death_during_checkpoint_save_resumes_consistently(tmp_path: Path, monkeypatch, crash_point: str) -> None:
    """A job killed between staging a new best and promoting it must resume to the uninterrupted result."""
    model, init, items_by_ds, validators, step0_val, cfg = _small_resume_setup()

    # Count every validation as a new best so each one stages and promotes best.pt (dummy features do not transfer)
    def always_better(candidate, current, mode):
        return True

    monkeypatch.setattr(runs, "is_better", always_better)
    reference = run_training(
        model, init, items_by_ds, validators, step0_val, cfg, run_dir=tmp_path / "ref", run_metadata={"run": "ref"}, live_display=False
    )
    assert reference.best["step"] == len(reference.step_df), "every validation should have become the best"

    # 1. Kill the run (RuntimeError leaves status 'running', like a dead node) the first time a step>0 best is staged
    crash_dir = tmp_path / "crashed"
    original_save_last = runs.save_last
    original_promote = runs.promote_pending_best
    calls = {"save_last": 0, "promote": 0}

    def save_last_dying_after_staged_best(run_dir, state):
        calls["save_last"] += 1
        if crash_point == "before_last_saved" and calls["save_last"] > 1 and runs.pending_best_path(run_dir).exists():
            raise RuntimeError("simulated node death before last.pt was saved")
        original_save_last(run_dir, state)

    def promote_dying_after_last_saved(run_dir):
        calls["promote"] += 1
        if crash_point == "before_best_promoted" and calls["promote"] == 2:
            raise RuntimeError("simulated node death before best.pt.new was promoted")
        original_promote(run_dir)

    monkeypatch.setattr(runs, "save_last", save_last_dying_after_staged_best)
    monkeypatch.setattr(runs, "promote_pending_best", promote_dying_after_last_saved)
    with pytest.raises(RuntimeError, match="simulated node death"):
        run_training(
            model, init, items_by_ds, validators, step0_val, cfg, run_dir=crash_dir, run_metadata={"run": "ref"}, live_display=False
        )
    assert runs.pending_best_path(crash_dir).exists()
    assert runs.read_run_json(crash_dir)["status"] == runs.STATUS_RUNNING

    # 2. Resume with the real save functions and compare against the uninterrupted run
    monkeypatch.setattr(runs, "save_last", original_save_last)
    monkeypatch.setattr(runs, "promote_pending_best", original_promote)
    resumed = run_training(
        model, init, items_by_ds, validators, step0_val, cfg, run_dir=crash_dir, run_metadata={"run": "ref"}, live_display=False
    )
    assert not runs.pending_best_path(crash_dir).exists()
    assert resumed.best == reference.best
    assert runs.load_best(crash_dir)["best"] == reference.best
    reference_weights = runs.load_best(tmp_path / "ref")["trainable"]
    resumed_weights = runs.load_best(crash_dir)["trainable"]
    for name, tensor in reference_weights.items():
        assert torch.allclose(tensor, resumed_weights[name], atol=1e-12), name


def test_reconcile_best_discards_stale_pending_and_rejects_mismatch(tmp_path: Path) -> None:
    """A staged best that last.pt never recorded is dropped; a best.pt that disagrees with last.pt raises."""
    model = DummyKevModel(feat_dim=6)
    run_dir = tmp_path / "run"
    (run_dir / "checkpoints").mkdir(parents=True)
    recorded_best = {"metric": "kriner2026/ce", "mode": "min", "step": 4, "value": 0.5}
    newer_best = {"metric": "kriner2026/ce", "mode": "min", "step": 6, "value": 0.4}

    # 1. best.pt matches last.pt's best; a stale newer staged best is discarded and best.pt kept
    runs.save_pending_best(run_dir, model, recorded_best)
    runs.promote_pending_best(run_dir)
    runs.save_pending_best(run_dir, model, newer_best)
    runs.reconcile_best_on_resume(run_dir, recorded_best)
    assert not runs.pending_best_path(run_dir).exists()
    assert runs.load_best(run_dir)["best"] == recorded_best

    # 2. best.pt from a different step than last.pt records (old save order crash) must fail loudly
    with pytest.raises(ValueError, match="no longer matches"):
        runs.reconcile_best_on_resume(run_dir, newer_best)


def test_atomic_writes_leave_no_temp_files(tmp_path: Path) -> None:
    """Crash-safe writers replace the target in place and clean up their temp files."""
    text_path = tmp_path / "run.json"
    runs.write_text_atomic(text_path, "{}")
    runs.write_text_atomic(text_path, '{"a": 1}')
    torch_path = tmp_path / "last.pt"
    runs.save_torch_atomic(torch_path, {"x": torch.ones(2)})
    assert text_path.read_text() == '{"a": 1}'
    assert torch.equal(torch.load(torch_path, weights_only=True)["x"], torch.ones(2))
    assert sorted(path.name for path in tmp_path.iterdir()) == ["last.pt", "run.json"]


def test_fixed_lora_alpha_config_and_runtime_guard(tmp_path: Path) -> None:
    """Exp1TrainConfig keeps lora_alpha fixed across ranks, and run_training rejects mismatched PEFT alpha."""
    from models.kev_pointer import KevPointerModel
    from src.config import FIXED_LORA_ALPHA
    from src.model_state import assert_model_lora_config, get_model_lora_config

    for rank in (16, 64, 128, 256):
        cfg = build_regime_config("drones_electricity", lora_rank=rank)
        assert cfg.lora_rank == rank
        assert cfg.lora_alpha == FIXED_LORA_ALPHA == 128
        as_dict = cfg.as_dict()
        assert as_dict["lora_rank"] == rank
        assert as_dict["lora_alpha"] == FIXED_LORA_ALPHA

    with pytest.raises(ValueError, match="lora_rank"):
        build_regime_config("electricity", lora_rank=0)
    with pytest.raises(ValueError, match="lora_alpha"):
        build_regime_config("electricity", lora_alpha=0)
    with pytest.raises(ValueError, match="full_finetune"):
        KevPointerModel.build("jaredpalmer/kev-0.8b", "cpu", full_finetune=True, lora_alpha=128)

    # Matching PEFT adapter passes; legacy 2 * lora_rank (=256 at r=128) fails loudly before training starts
    cfg_r128 = build_regime_config(
        "electricity",
        val_datasets=("kriner2026",),
        lora_rank=128,
        epochs=1,
        sample_size=4,
        eval_every=2,
        micro_chunk=2,
    )
    model = DummyKevModel(feat_dim=6)
    model.net.lm.peft_config = {"default": types.SimpleNamespace(r=128, lora_alpha=128)}
    assert get_model_lora_config(model) == (128, 128)
    assert_model_lora_config(model, cfg_r128)

    model.net.lm.peft_config = {"default": types.SimpleNamespace(r=128, lora_alpha=256)}
    with pytest.raises(ValueError, match="FIXED_LORA_ALPHA"):
        assert_model_lora_config(model, cfg_r128)

    # run_training itself must refuse to start when the attached adapter uses legacy 2 * r alpha
    wu_df = _make_synthetic_choice_df(WU2025, 4)
    kr_df = _make_synthetic_choice_df(KRINER2026, 4)
    train_items = build_items(
        model.prepare, {"wu2025": WU2025}, {"wu2025": wu_df}, {"wu2025": []}, show_progress=False
    )
    kr_items = build_items(
        model.prepare, {"kriner2026": KRINER2026}, {"kriner2026": kr_df}, {"kriner2026": []}, show_progress=False
    )["kriner2026"]
    val = TrainingPathValidator(
        KRINER2026,
        kr_df,
        KRINER2026.regression_specs(KRINER2026.regression_rows(kr_df)),
        kr_items,
        persona_cols=[],
        eval_chunk=8,
    )
    step0 = validate_all(model, {"kriner2026": val})
    with pytest.raises(ValueError, match="FIXED_LORA_ALPHA"):
        run_training(
            model,
            snapshot_trainable(model),
            train_items,
            {"kriner2026": val},
            step0,
            cfg_r128,
            tmp_path / "mismatched_alpha",
            {"test": True},
            live_display=False,
        )
    assert not (tmp_path / "mismatched_alpha").exists()


def test_decision_model_forwards_explicit_lora_alpha(monkeypatch) -> None:
    """DecisionModel applies explicit lora_alpha when provided and rejects non-positive values."""
    import peft
    import transformers
    from kev import model as kev_model_mod

    class _FakeBackbone(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.config = types.SimpleNamespace(hidden_size=16, model_type="qwen2")
            self.q_proj = nn.Linear(16, 16)

    captured_cfgs = []

    def _fake_from_pretrained(*args, **kwargs):
        return types.SimpleNamespace(model=_FakeBackbone())

    def _fake_get_peft_model(lm, cfg):
        captured_cfgs.append(cfg)
        return lm

    monkeypatch.setattr(transformers.AutoModelForCausalLM, "from_pretrained", _fake_from_pretrained)
    monkeypatch.setattr(peft, "get_peft_model", _fake_get_peft_model)
    monkeypatch.setattr(kev_model_mod, "pad_id", lambda tok: 0)
    monkeypatch.setattr(kev_model_mod, "is_hybrid", lambda cfg: False)

    fake_tok = types.SimpleNamespace()
    kev_model_mod.DecisionModel("fake-base", fake_tok, "cpu", lora=128, lora_alpha=128)
    assert captured_cfgs[-1].r == 128
    assert captured_cfgs[-1].lora_alpha == 128

    # Omitting lora_alpha keeps upstream kev default (2 * lora) so other experiments are unaffected
    kev_model_mod.DecisionModel("fake-base", fake_tok, "cpu", lora=16)
    assert captured_cfgs[-1].r == 16
    assert captured_cfgs[-1].lora_alpha == 32

    with pytest.raises(ValueError, match="lora_alpha"):
        kev_model_mod.DecisionModel("fake-base", fake_tok, "cpu", lora=128, lora_alpha=0)


def test_shipped_adapter_check_reads_checkpoint_rank_and_alpha(monkeypatch) -> None:
    """Off-the-shelf config must equal the shipped kev-0.8b adapter (rank 16, alpha 32 in its adapter_config.json)."""
    from src.model_state import assert_matches_shipped_adapter

    monkeypatch.setenv("HF_HUB_OFFLINE", "1")
    shipped_base = "jaredpalmer/kev-0.8b@bf75a6a8848ea6960ff2ed108d9ed44c2941174f"

    # Matching rank and alpha pass
    shipped_config = build_regime_config("drones_electricity", lora_rank=16, lora_alpha=32)
    assert_matches_shipped_adapter(shipped_base, shipped_config)

    # The fixed training alpha at the shipped rank (scale 8 instead of 2) is not the shipped model
    with pytest.raises(ValueError, match="ships LoRA rank 16 with alpha 32"):
        assert_matches_shipped_adapter(shipped_base, build_regime_config("drones_electricity", lora_rank=16, lora_alpha=128))

    # A training rank with its fixed alpha is not the shipped model either
    with pytest.raises(ValueError, match="ships LoRA rank 16 with alpha 32"):
        assert_matches_shipped_adapter(shipped_base, build_regime_config("drones_electricity", lora_rank=64, lora_alpha=128))


def test_composite_val_ce_over_null_and_dual_validator_training(tmp_path: Path) -> None:
    """Synchronized kriner2026 + forsythe2023 validation selects best.pt on equal-weighted CE / ln(K)."""
    torch.manual_seed(23)
    model = DummyKevModel(feat_dim=6)
    init = snapshot_trainable(model)

    wu_sub = _make_synthetic_choice_df(WU2025, n_respondents=3)
    kriner_sub = _make_synthetic_choice_df(KRINER2026, n_respondents=40)
    # Draw both Car and SUV respondents so full Forsythe2023 regression design is full rank
    forsythe_full = FORSYTHE2023.load_choice_df()
    car_ids = list(dict.fromkeys(forsythe_full.loc[forsythe_full["v"] == "car_choice", "CASEID"]))[:25]
    suv_ids = list(dict.fromkeys(forsythe_full.loc[forsythe_full["v"] == "suv_choice", "CASEID"]))[:25]
    forsythe_sub = forsythe_full[forsythe_full["CASEID"].isin(set(car_ids + suv_ids))].reset_index(drop=True)

    items_by_ds = build_items(
        model.prepare, {"wu2025": WU2025}, {"wu2025": wu_sub}, {"wu2025": ()}, show_progress=False
    )
    kriner_items = build_items(
        model.prepare, {"kriner2026": KRINER2026}, {"kriner2026": kriner_sub}, {"kriner2026": ()}, show_progress=False
    )["kriner2026"]
    forsythe_items = build_items(
        model.prepare,
        {"forsythe2023": FORSYTHE2023},
        {"forsythe2023": forsythe_sub},
        {"forsythe2023": ()},
        show_progress=False,
    )["forsythe2023"]

    kriner_validator = TrainingPathValidator(
        KRINER2026,
        kriner_sub,
        KRINER2026.regression_specs(KRINER2026.regression_rows(kriner_sub)),
        kriner_items,
        persona_cols=(),
        eval_chunk=16,
    )
    forsythe_validator = TrainingPathValidator(
        FORSYTHE2023,
        forsythe_sub,
        FORSYTHE2023.regression_specs(FORSYTHE2023.regression_rows(forsythe_sub)),
        forsythe_items,
        persona_cols=(),
        eval_chunk=32,
    )
    assert kriner_validator.null_ce == pytest.approx(float(np.log(2.0)), rel=0.0, abs=1e-12)
    assert forsythe_validator.null_ce == pytest.approx(float(np.log(3.0)), rel=0.0, abs=1e-12)

    validators = {"kriner2026": kriner_validator, "forsythe2023": forsythe_validator}
    reset_trainable(model, init)
    step0_val = validate_all(model, validators)

    # Verify make_val_row computes exact 50/50 composite on full rows and NaN on partial rows
    null_ces = {"kriner2026": kriner_validator.null_ce, "forsythe2023": forsythe_validator.null_ce}
    full_row = make_val_row(
        step=0,
        epoch=0,
        rows_seen=0,
        train_ce=float("nan"),
        validator_names=["kriner2026", "forsythe2023"],
        validation=step0_val,
        lr=float("nan"),
        train_elapsed_sec=0.0,
        null_ce_by_validator=null_ces,
    )
    expected_comp = 0.5 * (
        step0_val["kriner2026"][0]["ce"] / np.log(2.0) + step0_val["forsythe2023"][0]["ce"] / np.log(3.0)
    )
    assert full_row["val/ce_over_null"] == pytest.approx(expected_comp, rel=0.0, abs=1e-12)
    partial_row = make_val_row(
        step=1,
        epoch=1,
        rows_seen=10,
        train_ce=0.7,
        validator_names=["kriner2026", "forsythe2023"],
        validation={"kriner2026": step0_val["kriner2026"]},
        lr=1e-2,
        train_elapsed_sec=1.0,
        null_ce_by_validator=null_ces,
    )
    assert np.isnan(partial_row["val/ce_over_null"])
    assert np.isnan(partial_row["forsythe2023/ce_over_null"])

    # Run end-to-end dual-validator training using default val_datasets and default best_metric ("val/ce_over_null")
    cfg = build_regime_config(
        "electricity",
        sample_size=10,
        eval_every=2,
        persona_cols="none",
        epochs=2,
        lr=1e-2,
        micro_chunk=5,
        gradient_checkpointing=False,
        seed=42,
    )
    assert cfg.val_datasets == ("kriner2026", "forsythe2023")
    assert cfg.best_metric == "val/ce_over_null"

    run_dir = tmp_path / "dual_composite"
    result = run_training(
        model,
        init,
        items_by_ds,
        validators,
        step0_val,
        cfg,
        run_dir=run_dir,
        run_metadata={"test": "dual_composite"},
        live_display=False,
    )
    assert result.best["metric"] == "val/ce_over_null"
    vh = result.val_history_df
    expected_series = 0.5 * (vh["kriner2026/ce"] / np.log(2.0) + vh["forsythe2023/ce"] / np.log(3.0))
    assert np.allclose(vh["val/ce_over_null"].to_numpy(), expected_series.to_numpy(), atol=1e-12)
    expected_best_step = int(vh.loc[int(vh["val/ce_over_null"].idxmin()), "step"])
    assert int(result.best["step"]) == expected_best_step
    assert set(result.best_validation) == {"kriner2026", "forsythe2023"}
    assert result.summary["best_val_ce_over_null"] == pytest.approx(result.best["value"], rel=1e-12)

    # Round-trip reload from disk and verify exact match
    reloaded = load_run(run_dir)
    assert reloaded.best["metric"] == "val/ce_over_null"
    assert reloaded.best["step"] == result.best["step"]
    assert reloaded.best["value"] == pytest.approx(result.best["value"], rel=1e-12)


def test_load_run_backward_compatible_with_legacy_single_validator_folder(tmp_path: Path) -> None:
    """`load_run` must still load finished legacy runs whose CSVs predate `val/ce_over_null` columns."""
    model, init, items_by_ds, validators, step0_val, cfg = _small_resume_setup()
    run_dir = tmp_path / "legacy_run"
    result = run_training(
        model,
        init,
        items_by_ds,
        validators,
        step0_val,
        cfg,
        run_dir=run_dir,
        run_metadata={"test": "legacy"},
        live_display=False,
    )

    # Strip the new ce_over_null columns from val_history.csv and best_validation.csv to simulate a pre-update run
    for csv_name in ("val_history.csv", "best_validation.csv"):
        csv_path = run_dir / csv_name
        df = pd.read_csv(csv_path)
        drop_cols = [col for col in df.columns if "ce_over_null" in col]
        assert drop_cols, f"expected ce_over_null columns in {csv_name}"
        df.drop(columns=drop_cols).to_csv(csv_path, index=False)

    reloaded = load_run(run_dir)
    assert reloaded.best["metric"] == "kriner2026/ce"
    assert reloaded.best["step"] == result.best["step"]
    assert reloaded.best["value"] == pytest.approx(result.best["value"], rel=1e-12)
