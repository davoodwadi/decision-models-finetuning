"""Fail-fast unit tests for the unified Experiment 2 pipeline (`exp2/data/` + `exp2/src/`)."""

from __future__ import annotations

import json
import math
from pathlib import Path
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import pytest
import statsmodels.api as sm

# Keep `exp2/` ahead of `code/` on sys.path so `import data.*` always resolves to `exp2/data/`
EXP2_DIR = Path(__file__).resolve().parents[1]
if str(EXP2_DIR) not in sys.path:
    sys.path.insert(0, str(EXP2_DIR))

from data.base import CODE_DIR, build_long_records, group_records_by_state, make_view  # noqa: E402
from data.kreps2021 import KREPS2021_PARQUET_PATH, load_kreps2021_df  # noqa: E402
from data.persona_spec import DEFAULT_SPEC_PATH, load_persona_spec  # noqa: E402
from src.ols import (  # noqa: E402
    VACCINES_2021_ATTRIBUTES,
    attach_predictions_df,
    build_respondent_split,
    build_vaccines_2021_design,
    evaluate_replacement,
    evaluate_split_metrics,
    fit_ols_slopes,
    normalize_partworths,
    raw_slope_table,
    task_probs_to_ols_outcomes,
)


@pytest.fixture(scope="module")
def vaccines_2021_df() -> pd.DataFrame:
    raw_df = load_kreps2021_df()
    return raw_df.loc[raw_df["v"] == "vax_bin"].reset_index(drop=True)


def test_data_snapshot_isolated_inside_exp2() -> None:
    """Verify every data module and file path resolves strictly inside `exp2/data/`, never live `code/data/`."""
    import data
    import data.base
    import data.kreps2021
    import data.persona_spec

    expected_data_root = (EXP2_DIR / "data").resolve()
    for path in (DEFAULT_SPEC_PATH, KREPS2021_PARQUET_PATH):
        assert path.resolve().is_relative_to(expected_data_root), f"{path} is outside {expected_data_root}"
        assert path.exists(), f"Missing frozen data file: {path}"
    for module in (data, data.base, data.persona_spec, data.kreps2021):
        module_path = Path(module.__file__).resolve()
        assert module_path.is_relative_to(expected_data_root), f"{module.__name__} loaded from {module_path}"


def test_vaccines_2021_dataset_personas_and_nested_splits(vaccines_2021_df: pd.DataFrame) -> None:
    """Verify exact panel dimensions, canonical persona columns, and nested respondent-level CV splits."""
    assert len(vaccines_2021_df) == 1_096 * 7
    assert vaccines_2021_df["CASEID"].nunique() == 1_096
    assert (vaccines_2021_df.groupby("CASEID").size() == 7).all()

    persona_specs = load_persona_spec()
    persona_cols_2021 = [col for col in persona_specs if col in vaccines_2021_df.columns and col != "country"]
    assert len(persona_cols_2021) == 23
    assert "country" in vaccines_2021_df.columns

    # Nested prefix property: S_25 ⊂ S_50 ⊂ S_100 under the same seed
    s25 = build_respondent_split(vaccines_2021_df, n_recruited=25, seed=0, n_folds=5)
    s50 = build_respondent_split(vaccines_2021_df, n_recruited=50, seed=0, n_folds=5)
    s100 = build_respondent_split(vaccines_2021_df, n_recruited=100, seed=0, n_folds=5)
    assert set(s25.recruited_ids) < set(s50.recruited_ids) < set(s100.recruited_ids)
    assert len(s100.recruited_ids) == 100 and len(s100.unrecruited_ids) == 996
    assert int(s100.recruited_mask.sum()) == 700 and int(s100.unrecruited_mask.sum()) == 6_972
    assert len(s100.fold_val_id_sets) == 5 and all(len(f) == 20 for f in s100.fold_val_id_sets)
    assert set().union(*s100.fold_val_id_sets) == set(s100.recruited_ids)

    with pytest.raises(ValueError, match="n_recruited"):
        build_respondent_split(vaccines_2021_df, n_recruited=3, seed=0, n_folds=5)


def test_ols_matches_statsmodels_and_option_a_invariants(vaccines_2021_df: pd.DataFrame) -> None:
    """Verify exact numpy vs. statsmodels OLS parity and Option A zero-sum / unit-mean-range invariants."""
    design = build_vaccines_2021_design(vaccines_2021_df)
    assert design.design_matrix.shape == (len(vaccines_2021_df), 12)

    numpy_slopes = fit_ols_slopes(design.design_matrix, design.human_outcomes)
    statsmodels_slopes = sm.OLS(design.human_outcomes, design.design_matrix).fit().params[1:]
    np.testing.assert_allclose(numpy_slopes, statsmodels_slopes, rtol=1e-10, atol=1e-12)

    normalized = normalize_partworths(numpy_slopes, VACCINES_2021_ATTRIBUTES)
    assert normalized.shape == (16,)
    cursor = 0
    attribute_ranges = []
    for attr in VACCINES_2021_ATTRIBUTES:
        attribute_block = normalized[cursor : cursor + attr.num_levels]
        cursor += attr.num_levels
        assert abs(float(attribute_block.sum())) < 1e-12
        attribute_ranges.append(float(attribute_block.max() - attribute_block.min()))
    assert abs(float(np.mean(attribute_ranges)) - 1.0) < 1e-12

    human_one_hot_matrix = np.stack(vaccines_2021_df["one_hot"].to_numpy())
    np.testing.assert_allclose(
        task_probs_to_ols_outcomes(human_one_hot_matrix, design),
        design.human_outcomes,
        atol=1e-15,
    )


def test_evaluate_replacement_and_attach_predictions(vaccines_2021_df: pd.DataFrame) -> None:
    """Verify replacement identities, Table 2 `human_vs_unrecruited_mse`, fail-fast checks, and CE attachment."""
    design = build_vaccines_2021_design(vaccines_2021_df)
    split = build_respondent_split(vaccines_2021_df, n_recruited=50, seed=0, n_folds=5)
    recruited_n50 = set(split.recruited_ids)

    # A perfect oracle model must yield 0.0 hybrid and heldout/full model MSE for any n
    oracle_metrics = evaluate_replacement(design, recruited_n50, design.human_outcomes.copy())
    assert oracle_metrics["num_recruited"] == 50.0
    assert oracle_metrics["num_unrecruited"] == float(1_096 - 50)
    assert oracle_metrics["hybrid_mse"] == pytest.approx(0.0, abs=1e-15)
    assert oracle_metrics["heldout_model_mse"] == pytest.approx(0.0, abs=1e-15)
    assert oracle_metrics["full_model_mse"] == pytest.approx(0.0, abs=1e-15)
    assert oracle_metrics["human_only_mse"] > 0.0
    assert oracle_metrics["human_vs_unrecruited_mse"] > oracle_metrics["human_only_mse"]

    # At n=0, hybrid_mse equals full_model_mse, and human_only_mse / human_vs_unrecruited_mse are NaN
    rng = np.random.default_rng(7)
    noisy_outcomes = np.clip(
        design.human_outcomes + rng.normal(0.0, 0.25, size=len(design.human_outcomes)), 0.01, 0.99
    )
    metrics_n0 = evaluate_replacement(design, set(), noisy_outcomes)
    assert math.isnan(metrics_n0["human_only_mse"])
    assert math.isnan(metrics_n0["human_vs_unrecruited_mse"])
    assert metrics_n0["hybrid_mse"] == pytest.approx(metrics_n0["full_model_mse"], abs=1e-15)
    assert metrics_n0["hybrid_mse"] == pytest.approx(metrics_n0["heldout_model_mse"], abs=1e-15)

    # Unknown respondent IDs must fail fast instead of silently treating them as absent
    with pytest.raises(ValueError, match="do not exist"):
        evaluate_replacement(design, {"NON_EXISTENT_CASEID"}, noisy_outcomes)

    # attach_predictions_df must align probabilities and compute exact nats CE
    uniform_probs = np.full((len(vaccines_2021_df), 2), 0.5, dtype=np.float64)
    preds_df = attach_predictions_df(vaccines_2021_df, uniform_probs)
    assert len(preds_df) == len(vaccines_2021_df)
    np.testing.assert_allclose(preds_df["task_ce_nats"].to_numpy(), np.log(2.0), rtol=1e-12)


def test_data_base_records_grouping_and_strict_kev_encoding(vaccines_2021_df: pd.DataFrame) -> None:
    """Verify `exp2/data/base.py` records, state grouping, and strict KEV encoding across all persona attributes."""
    if str(CODE_DIR) not in sys.path:
        sys.path.append(str(CODE_DIR))
    from models.kev_pointer import KevEncoder

    encoder = KevEncoder.for_base("jaredpalmer/kev-0.8b")
    persona_specs = load_persona_spec()

    first_three_ids = vaccines_2021_df["CASEID"].drop_duplicates().iloc[:3]
    sample_df = vaccines_2021_df.loc[vaccines_2021_df["CASEID"].isin(first_three_ids)].reset_index(drop=True)
    persona_cols = [col for col in persona_specs if col in sample_df.columns and col != "country"]

    records = build_long_records(sample_df, persona_cols=persona_cols, include_country=False, year="kreps2021")
    assert len(records) == 3 * 7

    grouped_bundle = group_records_by_state(records, name="test_vaccines_2021")
    assert len(grouped_bundle["records"]) == len(sample_df)
    assert len(grouped_bundle["packed_views"]) <= 3

    for packed_view in grouped_bundle["packed_views"]:
        encoded_inputs, prepared_questions = encoder.prepare(packed_view)
        assert len(encoded_inputs["ids"]) > 0
        assert len(prepared_questions) == len(packed_view["questions"])

    preview_header, preview_text = encoder.preview(make_view(records[0]))
    assert "strict=True" in preview_header
    assert "<|fim_prefix|>" in preview_text and "<|fim_middle|>" in preview_text and "<|box_start|>" in preview_text


def test_effective_weight_survives_parameter_offload() -> None:
    """Verify `_effective_weight` on a merged `nn.Linear` is not wiped when `mod.weight.data` is offloaded."""
    import torch
    from data.base import _effective_weight

    linear_layer = torch.nn.Linear(8, 4, bias=False, dtype=torch.bfloat16)
    expected_weight = linear_layer.weight.detach().clone()
    effective_weight = _effective_weight(linear_layer, torch.bfloat16)

    linear_layer.weight.data = torch.empty(0, dtype=torch.bfloat16)
    assert effective_weight.shape == (4, 8)
    assert torch.equal(effective_weight, expected_weight)


def test_eval_cache_probs_and_df_roundtrip_and_invalidation(tmp_path: Path) -> None:
    """Verify hit/miss, force_recompute, key-change invalidation, and tampered-metadata fail-fast."""
    from src.cache import file_sha256, load_or_compute_df, load_or_compute_probs

    digest = file_sha256(DEFAULT_SPEC_PATH)
    assert len(digest) == 64

    call_count = 0
    expected_probs = np.array([[0.25, 0.75], [0.6, 0.4]], dtype=np.float64)

    def compute_probs() -> np.ndarray:
        nonlocal call_count
        call_count += 1
        return expected_probs.copy()

    key = {"checkpoint": "kev-0.8b", "task": "vax_bin", "persona_spec_sha256": digest}

    probs_1, hit_1 = load_or_compute_probs("test_probs", key, compute_probs, cache_dir=tmp_path, verbose=False)
    probs_2, hit_2 = load_or_compute_probs("test_probs", key, compute_probs, cache_dir=tmp_path, verbose=False)
    assert not hit_1 and hit_2 and call_count == 1
    np.testing.assert_array_equal(probs_1, expected_probs)
    np.testing.assert_array_equal(probs_2, expected_probs)

    _, hit_3 = load_or_compute_probs(
        "test_probs", key, compute_probs, cache_dir=tmp_path, force_recompute=True, verbose=False
    )
    assert not hit_3 and call_count == 2

    meta_files = list(tmp_path.glob("test_probs_*.meta.json"))
    assert len(meta_files) == 1
    meta_files[0].write_text(json.dumps({"key": {"corrupted": True}}), encoding="utf-8")
    with pytest.raises(ValueError, match="Cache key mismatch"):
        load_or_compute_probs("test_probs", key, compute_probs, cache_dir=tmp_path, verbose=False)

    df_calls = 0
    expected_df = pd.DataFrame({"n": [25, 100], "mse": [0.4, 0.15]})

    def compute_df() -> pd.DataFrame:
        nonlocal df_calls
        df_calls += 1
        return expected_df.copy()

    df_1, df_hit_1 = load_or_compute_df("test_df", {"n_grid": [25, 100]}, compute_df, cache_dir=tmp_path, verbose=False)
    df_2, df_hit_2 = load_or_compute_df("test_df", {"n_grid": [25, 100]}, compute_df, cache_dir=tmp_path, verbose=False)
    assert not df_hit_1 and df_hit_2 and df_calls == 1
    pd.testing.assert_frame_equal(df_1, expected_df)
    pd.testing.assert_frame_equal(df_2, expected_df)


def test_step_kfold_carryover_and_full_sample_training() -> None:
    """Verify carry-over stream, step-based K-fold CV parity vs. independent folds, refit modes, and RNG isolation."""
    import torch
    from src.training import (
        CarryOverBatchStream,
        epochs_to_steps,
        evaluate_binary_items_ce,
        resolve_refit_steps,
        restore_trainable_weights,
        run_step_kfold_cv,
        snapshot_trainable_weights,
        summarize_cv_history,
        train_full_sample_steps,
        train_one_step,
    )

    # 0. Verify CarryOverBatchStream emits exact batch_size and drops zero tasks across boundaries
    toy_items = [{"id": i} for i in range(10)]
    stream = CarryOverBatchStream(toy_items, batch_size=4, shuffle_rng=np.random.default_rng(7))
    batches = [stream.next_batch() for _ in range(5)]  # 5 * 4 = 20 = exactly 2 passes over 10 items
    assert all(len(b) == 4 for b in batches)
    seen_ids = [item["id"] for b in batches for item in b]
    assert sorted(seen_ids) == sorted(list(range(10)) * 2)

    # Even when batch_size > len(items), stream wraps cleanly without dropping or short batches
    tiny_stream = CarryOverBatchStream([{"id": 0}, {"id": 1}, {"id": 2}], batch_size=5, shuffle_rng=np.random.default_rng(3))
    tiny_batches = [tiny_stream.next_batch() for _ in range(3)]  # 3 * 5 = 15 = 5 full passes
    assert all(len(b) == 5 for b in tiny_batches)
    assert sorted(item["id"] for b in tiny_batches for item in b) == sorted([0, 1, 2] * 5)

    assert epochs_to_steps(10, num_tasks=140, batch_size=32) == 44
    assert epochs_to_steps(0, num_tasks=140, batch_size=32) == 0
    assert resolve_refit_steps(12, mode="raw_steps", full_train_tasks=175, mean_fold_train_tasks=140.0) == 12
    assert resolve_refit_steps(12, mode="match_epochs", full_train_tasks=175, mean_fold_train_tasks=140.0) == 15
    assert resolve_refit_steps(0, mode="match_epochs", full_train_tasks=175, mean_fold_train_tasks=140.0) == 0
    with pytest.raises(ValueError, match="Unknown refit_steps_mode"):
        resolve_refit_steps(12, mode="invalid", full_train_tasks=175, mean_fold_train_tasks=140.0)  # type: ignore[arg-type]

    class SyntheticBinaryModel(torch.nn.Module):
        def __init__(self, dim: int = 6):
            super().__init__()
            self.dropout = torch.nn.Dropout(p=0.2)
            self.linear = torch.nn.Linear(dim, 2, bias=True)

        def trainable_parameters(self):
            return [p for p in self.parameters() if p.requires_grad]

        def forward(self, encs: list[dict], shared_prefix: bool = False):
            assert shared_prefix is False, "Single-question items should use shared_prefix=False"
            feats = torch.stack([e["x"] for e in encs], dim=0)
            logits = self.linear(self.dropout(feats))
            return [[logits[i]] for i in range(len(encs))]

    # Build 15 synthetic respondents x 2 tasks = 30 binary items across 3 folds (20 train tasks/fold)
    rng = np.random.default_rng(123)
    true_w = rng.normal(size=(6, 2))
    items: list[dict] = []
    caseids = [f"resp_{i:02d}" for i in range(15)]
    for cid in caseids:
        for t in range(2):
            x = rng.normal(size=(6,)).astype(np.float32)
            target_idx = int(np.argmax(x @ true_w))
            items.append({"caseid": cid, "qid": f"{cid}_t{t}", "enc": {"x": torch.tensor(x)}, "target_idx": target_idx})

    fold_val_sets = [set(caseids[0:5]), set(caseids[5:10]), set(caseids[10:15])]

    torch.manual_seed(0)
    shared_model = SyntheticBinaryModel()
    init_weights = snapshot_trainable_weights(shared_model)

    # 1. Run step-based K-fold CV (eval_every_steps=2, max_epochs=3 -> round(3*20/8)=8 steps)
    callback_steps: list[int] = []
    torch.manual_seed(111)
    cv_res_a = run_step_kfold_cv(
        shared_model,
        init_weights,
        items,
        fold_val_sets,
        max_epochs=3,
        eval_every_steps=2,
        learning_rate=3e-2,
        weight_decay=0.01,
        batch_size=8,
        micro_batch_size=3,
        eval_batch_size=4,
        grad_clip_norm=1.0,
        train_shuffle_seed=42,
        show_progress=False,
        verbose=False,
        on_eval_end=lambda df: callback_steps.append(int(df["step"].max())),
    )
    assert cv_res_a.max_steps == 8
    assert callback_steps == [0, 2, 4, 6, 8]

    torch.manual_seed(999)
    cv_res_b = run_step_kfold_cv(
        shared_model,
        init_weights,
        items,
        fold_val_sets,
        max_epochs=3,
        eval_every_steps=2,
        learning_rate=3e-2,
        weight_decay=0.01,
        batch_size=8,
        micro_batch_size=3,
        eval_batch_size=4,
        grad_clip_norm=1.0,
        train_shuffle_seed=42,
        show_progress=False,
        verbose=False,
    )
    pd.testing.assert_frame_equal(
        cv_res_a.cv_df.drop(columns=["step_sec"]),
        cv_res_b.cv_df.drop(columns=["step_sec"]),
    )
    assert len(cv_res_a.cv_df) == 3 * len(callback_steps)
    assert cv_res_a.best_step > 0
    assert len(cv_res_a.best_fold_weights) == 3
    for fold_w_a, fold_w_b in zip(cv_res_a.best_fold_weights, cv_res_b.best_fold_weights, strict=True):
        for tensor_a, tensor_b in zip(fold_w_a, fold_w_b, strict=True):
            assert torch.equal(tensor_a, tensor_b)

    # Verify pooled held-out CE AND best_fold_weights match independent sequential step training bit-for-bit
    for k, val_ids in enumerate(fold_val_sets):
        ind_model = SyntheticBinaryModel()
        restore_trainable_weights(ind_model, init_weights)
        ind_opt = torch.optim.AdamW(ind_model.trainable_parameters(), lr=3e-2, weight_decay=0.01)
        train_slice = [it for it in items if it["caseid"] not in val_ids]
        val_slice = [it for it in items if it["caseid"] in val_ids]
        ind_stream = CarryOverBatchStream(train_slice, batch_size=8, shuffle_rng=np.random.default_rng(42 + k))
        torch.manual_seed(42 + k)
        for step in range(1, cv_res_a.max_steps + 1):
            train_one_step(
                ind_model,
                ind_opt,
                ind_stream.next_batch(),
                micro_batch_size=3,
                grad_clip_norm=1.0,
            )
            if step in callback_steps:
                ref_ce = evaluate_binary_items_ce(ind_model, val_slice, batch_size=4)
                got_ce = float(
                    cv_res_a.cv_df.loc[(cv_res_a.cv_df["fold"] == k) & (cv_res_a.cv_df["step"] == step), "heldout_ce"].iloc[0]
                )
                assert ref_ce == pytest.approx(got_ce, rel=0.0, abs=1e-12)
            if step == cv_res_a.best_step:
                ind_snap = snapshot_trainable_weights(ind_model)
                for got_t, ref_t in zip(cv_res_a.best_fold_weights[k], ind_snap, strict=True):
                    assert torch.equal(got_t, ref_t), f"Fold {k} best_fold_weights diverged at s*={step}"

    pooled, mean_tr, best_s, best_ep, best_ce = summarize_cv_history(cv_res_a.cv_df)
    assert best_s == cv_res_a.best_step
    assert best_ep == pytest.approx(cv_res_a.best_epoch, abs=1e-12)
    assert best_ce == pytest.approx(cv_res_a.best_pooled_heldout_ce, abs=1e-15)
    assert len(pooled) == len(callback_steps) and len(mean_tr) == len(callback_steps)

    # 2. Overlapping or incomplete fold partitions must fail fast
    bad_overlap = [set(caseids[0:6]), set(caseids[5:10]), set(caseids[10:15])]
    with pytest.raises(ValueError, match="pairwise disjoint"):
        run_step_kfold_cv(
            shared_model, init_weights, items, bad_overlap,
            max_epochs=1, eval_every_steps=1, learning_rate=1e-2, weight_decay=0.0,
            batch_size=8, micro_batch_size=4, eval_batch_size=4,
            grad_clip_norm=1.0, train_shuffle_seed=0, show_progress=False, verbose=False,
        )

    # 3. Full-sample refit: num_steps=0 restores exact off-the-shelf weights; >0 lowers CE and isolates RNG
    refit_w0, refit_h0 = train_full_sample_steps(
        shared_model, init_weights, items, num_steps=0, learning_rate=3e-2,
        weight_decay=0.01, batch_size=8, micro_batch_size=3, grad_clip_norm=1.0,
        train_shuffle_seed=45, show_progress=False, verbose=False,
    )
    assert len(refit_h0) == 0
    for a, b in zip(init_weights, refit_w0, strict=True):
        assert torch.equal(a, b)

    ce_before = evaluate_binary_items_ce(shared_model, items, batch_size=8)
    torch.manual_seed(111)
    refit_w_a, refit_hist = train_full_sample_steps(
        shared_model, init_weights, items, num_steps=12, learning_rate=5e-2,
        weight_decay=0.01, batch_size=8, micro_batch_size=3, grad_clip_norm=1.0,
        train_shuffle_seed=45, show_progress=False, verbose=False,
    )
    torch.manual_seed(999)
    refit_w_b, _ = train_full_sample_steps(
        shared_model, init_weights, items, num_steps=12, learning_rate=5e-2,
        weight_decay=0.01, batch_size=8, micro_batch_size=3, grad_clip_norm=1.0,
        train_shuffle_seed=45, show_progress=False, verbose=False,
    )
    for a, b in zip(refit_w_a, refit_w_b, strict=True):
        assert torch.equal(a, b), "Full-sample refit must be invariant to caller RNG state"
    restore_trainable_weights(shared_model, refit_w_a)
    ce_after = evaluate_binary_items_ce(shared_model, items, batch_size=8)
    assert len(refit_hist) == 12 and ce_after < ce_before


def test_paired_split_metrics_diagnostics_and_single_n_run_cache(
    vaccines_2021_df: pd.DataFrame,
    tmp_path: Path,
) -> None:
    """Verify paired metrics, diagnostic tables, `src.viz` plots/stylers, and `runs/single_n/` persistence."""
    from src.cache import (
        checkpoint_slug,
        list_saved_runs,
        load_matching_epoch0_2021_probs,
        load_or_compute_probs,
        load_saved_run,
        save_run_artifacts,
        single_n_run_dir,
    )
    from src.diagnostics import (
        build_single_run_comparison_table,
        compare_calibration_table,
        compare_partworths_table,
        compare_regimes_table,
        cv_history_pivot_table,
    )
    from src.viz import (
        plot_cv_curves,
        plot_fold_and_ensemble_mse,
        plot_partworth_comparison,
        plot_probability_distributions,
        plot_sweep_learning_curves,
        style_cv_progress_table,
        style_single_run_comparison_table,
    )

    design = build_vaccines_2021_design(vaccines_2021_df)
    split = build_respondent_split(vaccines_2021_df, n_recruited=50, seed=0, n_folds=5)
    recruited_ids = set(split.recruited_ids)
    unrecruited_ids = set(split.unrecruited_ids)

    # Oracle probabilities must give exact 0.0 hybrid, heldout, recruited, and full model MSE
    oracle_probs = np.stack(vaccines_2021_df["one_hot"].to_numpy()).astype(np.float64)
    oracle_metrics = evaluate_split_metrics(design, vaccines_2021_df, recruited_ids, oracle_probs)
    assert oracle_metrics["hybrid_mse"] == pytest.approx(0.0, abs=1e-15)
    assert oracle_metrics["heldout_model_mse"] == pytest.approx(0.0, abs=1e-15)
    assert oracle_metrics["recruited_model_mse"] == pytest.approx(0.0, abs=1e-15)
    assert oracle_metrics["full_model_mse"] == pytest.approx(0.0, abs=1e-15)
    assert oracle_metrics["human_only_mse"] > 0.0
    assert oracle_metrics["human_vs_unrecruited_mse"] > 0.0

    # Misaligned choice_df row order must fail fast instead of silently mismatching design
    reversed_df = vaccines_2021_df.iloc[::-1].reset_index(drop=True)
    with pytest.raises(ValueError, match="alignment mismatch"):
        evaluate_split_metrics(design, reversed_df, recruited_ids, oracle_probs)

    # Diagnostic tables and `src.viz` plots/stylers execute cleanly
    raw_df = raw_slope_table(design, design.human_outcomes, design.human_outcomes)
    assert len(raw_df) == 16 and np.allclose(raw_df["model_minus_human"].to_numpy(), 0.0, atol=1e-15)

    probs_by_regime = {"Oracle": oracle_probs}
    reg_df = compare_regimes_table(design, vaccines_2021_df, recruited_ids, probs_by_regime)
    pw_norm = compare_partworths_table(design, probs_by_regime, normalize=True, recruited_ids=recruited_ids)
    pw_raw = compare_partworths_table(design, probs_by_regime, normalize=False, recruited_ids=recruited_ids)
    cal_df = compare_calibration_table(vaccines_2021_df, unrecruited_ids, probs_by_regime)
    assert len(reg_df) == 1 and len(pw_norm) == 16 and len(pw_raw) == 16 and cal_df["binary_accuracy"].iloc[0] == 1.0

    fold_probs_mock = np.stack([np.clip(oracle_probs * (0.85 + 0.02 * k) + 0.05, 0.01, 0.99) for k in range(5)], axis=0)
    fold_probs_mock = fold_probs_mock / fold_probs_mock.sum(axis=-1, keepdims=True)
    pooled_probs_mock = fold_probs_mock.mean(axis=0)
    comparison_df = build_single_run_comparison_table(
        design,
        vaccines_2021_df,
        recruited_ids,
        off_the_shelf_probs=oracle_probs,
        fold_probs=fold_probs_mock,
        pooled_probs=pooled_probs_mock,
        retrained_probs=oracle_probs,
        best_step=4,
        best_epoch=0.46,
        refit_steps=4,
        refit_steps_mode="raw_steps",
    )
    # Rows: S_n human + Off-the-shelf + 5 folds + Fold mean + Fold SD + Pooled + Retrained = 11
    assert len(comparison_df) == 11
    assert (comparison_df["kind"] == "fold").sum() == 5
    assert style_single_run_comparison_table(comparison_df, n_recruited=50, best_step=4, best_epoch=0.46).to_html()

    cv_df = pd.DataFrame(
        [
            {"fold": 0, "step": 0, "epoch": 0.0, "train_ce": np.nan, "heldout_ce": 0.65, "heldout_tasks": 70, "step_sec": 1.2},
            {"fold": 1, "step": 0, "epoch": 0.0, "train_ce": np.nan, "heldout_ce": 0.67, "heldout_tasks": 70, "step_sec": 1.2},
            {"fold": 0, "step": 2, "epoch": 0.23, "train_ce": 0.55, "heldout_ce": 0.58, "heldout_tasks": 70, "step_sec": 2.4},
            {"fold": 1, "step": 2, "epoch": 0.23, "train_ce": 0.56, "heldout_ce": 0.60, "heldout_tasks": 70, "step_sec": 2.4},
        ]
    )
    assert list(cv_history_pivot_table(cv_df).index) == [0, 2]
    assert style_cv_progress_table(cv_df, n_recruited=50, max_steps=2).to_html()

    for fig in (
        plot_cv_curves(cv_df, n_recruited=50),
        plot_fold_and_ensemble_mse(comparison_df, n_recruited=50, best_step=4, best_epoch=0.46),
        plot_partworth_comparison(design, probs_by_regime, recruited_ids=recruited_ids, normalize=True),
        plot_partworth_comparison(design, probs_by_regime, recruited_ids=recruited_ids, normalize=False),
        plot_probability_distributions(vaccines_2021_df, unrecruited_ids, probs_by_regime),
    ):
        plt.close(fig)

    summary_df = pd.DataFrame(
        [
            {
                "n": 25,
                "human_only_mse": 0.12,
                "human_vs_unrecruited_mse": 0.13,
                "off_the_shelf_hybrid_mse": 0.08,
                "pooled_hybrid_mse": 0.055,
                "trained_hybrid_mse": 0.06,
                "off_the_shelf_heldout_model_mse": 0.09,
                "pooled_heldout_model_mse": 0.065,
                "trained_heldout_model_mse": 0.07,
                "trained_recruited_model_mse": 0.05,
                "off_the_shelf_heldout_model_ce_nats": 0.64,
                "pooled_heldout_model_ce_nats": 0.60,
                "trained_heldout_model_ce_nats": 0.61,
            },
            {
                "n": 100,
                "human_only_mse": 0.04,
                "human_vs_unrecruited_mse": 0.05,
                "off_the_shelf_hybrid_mse": 0.07,
                "pooled_hybrid_mse": 0.028,
                "trained_hybrid_mse": 0.03,
                "off_the_shelf_heldout_model_mse": 0.09,
                "pooled_heldout_model_mse": 0.038,
                "trained_heldout_model_mse": 0.04,
                "trained_recruited_model_mse": 0.03,
                "off_the_shelf_heldout_model_ce_nats": 0.64,
                "pooled_heldout_model_ce_nats": 0.57,
                "trained_heldout_model_ce_nats": 0.58,
            },
        ]
    )
    plt.close(plot_sweep_learning_curves(summary_df))

    # single_n_run_dir collision safety across checkpoints & LoRA ranks + exact-config round-trip
    assert checkpoint_slug("jaredpalmer/kev-0.8b@bf75a6a8848ea6960ff2ed108d9ed44c2941174f") == "kev-0.8b"
    run_cfg = {
        "n_recruited": 50,
        "seed": 0,
        "n_folds": 5,
        "vaccines_2021_task": "vax_bin",
        "include_country": False,
        "persona_cols": ["gender", "age"],
        "kev_base_checkpoint": "jaredpalmer/kev-0.8b@bf75a6a8848ea6960ff2ed108d9ed44c2941174f",
        "lora_rank": 16,
        "weights_dtype": "bf16",
        "head_temperature": 1.0,
        "max_epochs": 10,
        "max_steps": 88,
        "eval_every_steps": 1,
        "refit_steps_mode": "raw_steps",
        "learning_rate": 5e-6,
        "weight_decay": 0.01,
        "batch_size": 32,
        "micro_batch_size": 16,
        "grad_clip_norm": 1.0,
        "train_shuffle_seed": 0,
        "vaccines_2021_parquet_sha256": "aaa",
        "persona_spec_sha256": "bbb",
    }
    dir_a = single_n_run_dir(run_cfg, store_dir=tmp_path)
    dir_b = single_n_run_dir({**run_cfg, "lora_rank": 8}, store_dir=tmp_path)
    dir_c = single_n_run_dir({**run_cfg, "refit_steps_mode": "match_epochs"}, store_dir=tmp_path)
    assert len({dir_a, dir_b, dir_c}) == 3

    assert load_saved_run(dir_a, expected_config=run_cfg, expected_num_tasks=len(vaccines_2021_df)) is None

    # Mismatched pooled_probs vs fold_probs.mean(axis=0) must fail fast on save
    with pytest.raises(ValueError, match="does not match fold_probs.mean"):
        save_run_artifacts(
            dir_a,
            run_cfg,
            cv_df,
            oracle_probs,
            fold_probs=fold_probs_mock,
            pooled_probs=oracle_probs,
        )

    save_run_artifacts(
        dir_a,
        run_cfg,
        cv_df,
        oracle_probs,
        fold_probs=fold_probs_mock,
        pooled_probs=pooled_probs_mock,
    )
    loaded = load_saved_run(dir_a, expected_config=run_cfg, expected_num_tasks=len(vaccines_2021_df))
    assert loaded is not None and loaded["config"] == run_cfg
    np.testing.assert_array_equal(loaded["trained_probs"], oracle_probs)
    np.testing.assert_array_equal(loaded["fold_probs"], fold_probs_mock)
    np.testing.assert_array_equal(loaded["pooled_probs"], pooled_probs_mock)
    pd.testing.assert_frame_equal(loaded["cv_df"], cv_df)

    # Config mismatch on an existing run_dir must fail fast
    with pytest.raises(ValueError, match="different design"):
        load_saved_run(
            dir_a,
            expected_config={**run_cfg, "learning_rate": 1e-5},
            expected_num_tasks=len(vaccines_2021_df),
        )

    # list_saved_runs discovers the completed run and reports best_step=2
    runs_df = list_saved_runs(tmp_path)
    assert len(runs_df) == 1
    assert runs_df["model_slug"].iloc[0] == "kev-0.8b"
    assert int(runs_df["n"].iloc[0]) == 50
    assert int(runs_df["best_step"].iloc[0]) == 2
    assert runs_df["best_epoch"].iloc[0] == pytest.approx(0.23, abs=1e-12)
    assert runs_df["refit_steps_mode"].iloc[0] == "raw_steps"

    # Legacy epoch-only cv_history.csv (missing 'step') must fail fast in load_saved_run and be skipped by list_saved_runs
    legacy_dir = tmp_path / "legacy_epoch_run"
    legacy_dir.mkdir()
    cv_df.drop(columns=["step"]).to_csv(legacy_dir / "cv_history.csv", index=False)
    (legacy_dir / "config.json").write_text((dir_a / "config.json").read_text())
    np.save(legacy_dir / "trained_probs.npy", oracle_probs)
    np.save(legacy_dir / "fold_probs.npy", fold_probs_mock)
    np.save(legacy_dir / "pooled_probs.npy", pooled_probs_mock)
    with pytest.raises(ValueError, match="missing columns"):
        load_saved_run(legacy_dir, expected_config=run_cfg, expected_num_tasks=len(vaccines_2021_df))
    assert len(list_saved_runs(tmp_path)) == 1

    # Missing fold_probs.npy must fail fast in load_saved_run and be excluded from list_saved_runs
    (dir_a / "fold_probs.npy").unlink()
    with pytest.raises(FileNotFoundError, match="fold_probs.npy"):
        load_saved_run(dir_a, expected_config=run_cfg, expected_num_tasks=len(vaccines_2021_df))
    assert list_saved_runs(tmp_path).empty

    # Exact off-the-shelf cache lookup must match run_cfg verbatim across multiple cached models
    eval_cache = tmp_path / "eval_cache"
    cfg_a = run_cfg
    cfg_b = {**run_cfg, "kev_base_checkpoint": "jaredpalmer/kev-4b@deadbeef"}
    probs_a = np.full((4, 2), 0.25, dtype=np.float64)
    probs_b = np.full((4, 2), 0.75, dtype=np.float64)
    for cfg, arr in ((cfg_a, probs_a), (cfg_b, probs_b)):
        key = {
            "checkpoint": cfg["kev_base_checkpoint"],
            "weights_dtype": cfg["weights_dtype"],
            "head_temperature": cfg["head_temperature"],
            "task": cfg["vaccines_2021_task"],
            "include_country": cfg["include_country"],
            "persona_cols": cfg["persona_cols"],
            "parquet_sha256": cfg["vaccines_2021_parquet_sha256"],
            "persona_spec_sha256": cfg["persona_spec_sha256"],
        }
        load_or_compute_probs("vaccines_2021_epoch0", key, lambda a=arr: a, cache_dir=eval_cache, verbose=False)

    matched_a, _ = load_matching_epoch0_2021_probs(cfg_a, expected_num_tasks=4, cache_dir=eval_cache)
    matched_b, _ = load_matching_epoch0_2021_probs(cfg_b, expected_num_tasks=4, cache_dir=eval_cache)
    np.testing.assert_array_equal(matched_a, probs_a)
    np.testing.assert_array_equal(matched_b, probs_b)
    with pytest.raises(FileNotFoundError):
        load_matching_epoch0_2021_probs(
            {**cfg_a, "kev_base_checkpoint": "model-missing"}, expected_num_tasks=4, cache_dir=eval_cache
        )


def test_load_trainable_checkpoint_and_warm_start_cache(tmp_path: Path) -> None:
    """Verify strict `.pt` trainable-checkpoint loading and non-colliding warm-start run/cache keys."""
    import torch

    from src.cache import (
        list_saved_runs,
        load_matching_epoch0_2021_probs,
        load_or_compute_probs,
        save_run_artifacts,
        single_n_run_dir,
    )
    from src.training import load_trainable_checkpoint

    class TinyModel(torch.nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.frozen = torch.nn.Parameter(torch.ones(2, 2), requires_grad=False)
            self.lora_a = torch.nn.Parameter(torch.zeros(4, 3))
            self.head = torch.nn.Parameter(torch.zeros(2))

    model = TinyModel()
    target_a = torch.arange(12, dtype=torch.float32).reshape(4, 3) * 0.25
    target_h = torch.tensor([1.5, -0.5], dtype=torch.float32)
    ckpt_path = tmp_path / "best.pt"
    torch.save(
        {
            "trainable": {"lora_a": target_a, "head": target_h},
            "best": {"metric": "kriner2026/beta_mse", "mode": "min", "step": 1600, "value": 0.00462},
        },
        ckpt_path,
    )

    best_meta = load_trainable_checkpoint(model, ckpt_path)
    assert best_meta["step"] == 1600
    assert torch.equal(model.lora_a.detach(), target_a)
    assert torch.equal(model.head.detach(), target_h)
    assert torch.equal(model.frozen.detach(), torch.ones(2, 2))

    # Wrong LoRA rank / shape must fail fast without partially mutating model weights
    wrong_shape_path = tmp_path / "wrong_shape.pt"
    torch.save({"trainable": {"lora_a": torch.ones(2, 3), "head": torch.ones(2)}}, wrong_shape_path)
    with pytest.raises(ValueError, match="Shape mismatch"):
        load_trainable_checkpoint(model, wrong_shape_path)
    assert torch.equal(model.head.detach(), target_h)

    # Extra/missing keys and NaN weights must fail fast
    bad_keys_path = tmp_path / "bad_keys.pt"
    torch.save({"trainable": {"lora_a": target_a}}, bad_keys_path)
    with pytest.raises(ValueError, match="do not match model"):
        load_trainable_checkpoint(model, bad_keys_path)

    nan_path = tmp_path / "nan.pt"
    nan_a = target_a.clone()
    nan_a[0, 0] = float("nan")
    torch.save({"trainable": {"lora_a": nan_a, "head": target_h}}, nan_path)
    with pytest.raises(ValueError, match="Non-finite"):
        load_trainable_checkpoint(model, nan_path)

    # Warm-started run dirs, list_saved_runs slugs, and step-0 eval caches never collide with off-the-shelf
    base_cfg = {
        "n_recruited": 25,
        "seed": 0,
        "n_folds": 2,
        "vaccines_2021_task": "vax_bin",
        "include_country": False,
        "persona_cols": ["gender", "age"],
        "kev_base_checkpoint": "jaredpalmer/kev-0.8b@bf75a6a8848ea6960ff2ed108d9ed44c2941174f",
        "lora_rank": 16,
        "weights_dtype": "bf16",
        "head_temperature": 1.0,
        "max_epochs": 10,
        "max_steps": 44,
        "eval_every_steps": 1,
        "refit_steps_mode": "raw_steps",
        "learning_rate": 5e-6,
        "weight_decay": 0.01,
        "batch_size": 32,
        "micro_batch_size": 16,
        "grad_clip_norm": 1.0,
        "train_shuffle_seed": 0,
        "vaccines_2021_parquet_sha256": "aaa",
        "persona_spec_sha256": "bbb",
    }
    warm_cfg = {
        **base_cfg,
        "init_model_slug": "exp1-row5",
        "init_model_label": "Exp 1 choice-trained",
        "init_weights_path": "papers/sim-respondents/runs-rorqual/kev-0.8b/row5_full_berke_wu_ce_oracle/checkpoints/best.pt",
        "init_weights_sha256": "deadbeef1234",
        "lora_rank": 64,
    }
    base_dir = single_n_run_dir(base_cfg, store_dir=tmp_path / "runs")
    warm_dir = single_n_run_dir(warm_cfg, store_dir=tmp_path / "runs")
    assert base_dir.name.startswith("kev-0.8b_n25_")
    assert warm_dir.name.startswith("kev-0.8b_exp1-row5_n25_") and "_r64_" in warm_dir.name
    assert base_dir != warm_dir

    cv_df = pd.DataFrame(
        [
            {"fold": 0, "step": 0, "epoch": 0.0, "train_ce": np.nan, "heldout_ce": 0.65, "heldout_tasks": 35, "step_sec": 1.0},
            {"fold": 1, "step": 0, "epoch": 0.0, "train_ce": np.nan, "heldout_ce": 0.66, "heldout_tasks": 35, "step_sec": 1.0},
        ]
    )
    probs_base = np.full((4, 2), 0.5, dtype=np.float64)
    probs_warm = np.tile(np.array([[0.3, 0.7]]), (4, 1))
    save_run_artifacts(base_dir, base_cfg, cv_df, probs_base, fold_probs=np.stack([probs_base, probs_base]), pooled_probs=probs_base)
    save_run_artifacts(warm_dir, warm_cfg, cv_df, probs_warm, fold_probs=np.stack([probs_warm, probs_warm]), pooled_probs=probs_warm)

    runs_df = list_saved_runs(tmp_path / "runs")
    assert set(runs_df["model_slug"]) == {"kev-0.8b", "kev-0.8b_exp1-row5"}

    eval_cache = tmp_path / "eval_cache"
    base_key = {
        "checkpoint": base_cfg["kev_base_checkpoint"],
        "weights_dtype": base_cfg["weights_dtype"],
        "head_temperature": 1.0,
        "task": base_cfg["vaccines_2021_task"],
        "include_country": False,
        "persona_cols": base_cfg["persona_cols"],
        "parquet_sha256": "aaa",
        "persona_spec_sha256": "bbb",
    }
    warm_key = {**base_key, "init_weights_sha256": warm_cfg["init_weights_sha256"], "lora_rank": 64}
    load_or_compute_probs("vaccines_2021_epoch0", base_key, lambda: probs_base, cache_dir=eval_cache, verbose=False)
    load_or_compute_probs("vaccines_2021_epoch0", warm_key, lambda: probs_warm, cache_dir=eval_cache, verbose=False)

    got_base, p_base = load_matching_epoch0_2021_probs(base_cfg, expected_num_tasks=4, cache_dir=eval_cache)
    got_warm, p_warm = load_matching_epoch0_2021_probs(warm_cfg, expected_num_tasks=4, cache_dir=eval_cache)
    assert p_base != p_warm
    np.testing.assert_array_equal(got_base, probs_base)
    np.testing.assert_array_equal(got_warm, probs_warm)


def test_full_sample_mse_every_eval_diagnostic(
    vaccines_2021_df: pd.DataFrame, tmp_path: Path
) -> None:
    """Verify diagnostic per-eval full-sample MSE tracking never perturbs CV training and renders cleanly."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import torch

    from src.cache import single_n_run_dir
    from src.diagnostics import cv_history_pivot_table
    from src.ols import (
        build_respondent_split,
        build_vaccines_2021_design,
        compute_full_sample_mse,
        evaluate_split_metrics,
    )
    from src.training import run_step_kfold_cv, snapshot_trainable_weights
    from src.viz import plot_cv_curves, style_cv_progress_table

    design = build_vaccines_2021_design(vaccines_2021_df)
    split = build_respondent_split(vaccines_2021_df, n_recruited=10, seed=0, n_folds=2)

    rng = np.random.default_rng(7)
    p0 = rng.uniform(0.15, 0.85, size=(len(vaccines_2021_df),))
    sample_probs = np.column_stack([p0, 1.0 - p0])
    expected_full_mse = evaluate_split_metrics(
        design, vaccines_2021_df, split.recruited_ids, sample_probs
    )["full_model_mse"]
    assert np.isclose(compute_full_sample_mse(design, sample_probs), expected_full_mse, atol=1e-12)

    class ToyBinaryModel(torch.nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.linear = torch.nn.Linear(2, 2)

        def trainable_parameters(self) -> list[torch.nn.Parameter]:
            return list(self.parameters())

        def forward(self, encs: list[dict], shared_prefix: bool = False):
            xs = torch.stack([e["x"] for e in encs], dim=0)
            logits = self.linear(xs)
            return [[logits[i]] for i in range(len(encs))]

    torch.manual_seed(0)
    model = ToyBinaryModel()
    init_weights = snapshot_trainable_weights(model)

    items: list[dict] = []
    for cid_idx in range(6):
        cid = f"R{cid_idx}"
        for t in range(4):
            feat = torch.tensor([1.0 if cid_idx % 2 == 0 else -1.0, float(t - 1.5)], dtype=torch.float32)
            items.append(
                {
                    "caseid": cid,
                    "qid": f"q{t}",
                    "enc": {"x": feat, "ids": [0] * (t + 1)},
                    "target_idx": int(cid_idx % 2),
                }
            )
    folds = (frozenset({"R0", "R1", "R2"}), frozenset({"R3", "R4", "R5"}))

    # Baseline CV without full-sample MSE diagnostic
    res_plain = run_step_kfold_cv(
        model,
        init_weights,
        items,
        folds,
        max_epochs=1.0,
        max_steps=3,
        eval_every_steps=1,
        learning_rate=5e-2,
        weight_decay=0.0,
        batch_size=4,
        micro_batch_size=2,
        eval_batch_size=8,
        grad_clip_norm=1.0,
        train_shuffle_seed=11,
        show_progress=False,
    )
    assert "full_sample_mse" not in res_plain.cv_df.columns
    assert "pooled_full_sample_mse" not in res_plain.cv_df.columns

    # Diagnostic CV with full-sample MSE on every eval step + cached step0_full_probs
    predict_calls = 0

    def _predict_full(m: ToyBinaryModel) -> np.ndarray:
        nonlocal predict_calls
        predict_calls += 1
        # Deterministic probs controlled by model weights so each fold/step has a distinct MSE
        shift = float(m.linear.weight.detach().mean().item()) * 0.1
        probs_0 = np.clip(p0 + shift, 0.05, 0.95)
        return np.column_stack([probs_0, 1.0 - probs_0])

    res_diag = run_step_kfold_cv(
        model,
        init_weights,
        items,
        folds,
        max_epochs=1.0,
        max_steps=3,
        eval_every_steps=1,
        learning_rate=5e-2,
        weight_decay=0.0,
        batch_size=4,
        micro_batch_size=2,
        eval_batch_size=8,
        grad_clip_norm=1.0,
        train_shuffle_seed=11,
        show_progress=False,
        full_sample_predict_fn=_predict_full,
        full_sample_mse_fn=lambda probs: compute_full_sample_mse(design, probs),
        step0_full_probs=sample_probs,
    )

    # Step 0 reused step0_full_probs, so _predict_full was called only for steps 1..3 x 2 folds = 6 times
    assert predict_calls == 6
    assert res_diag.best_step == res_plain.best_step
    np.testing.assert_allclose(res_diag.cv_df["heldout_ce"], res_plain.cv_df["heldout_ce"], atol=1e-12)
    np.testing.assert_allclose(
        res_diag.cv_df["train_ce"].dropna(), res_plain.cv_df["train_ce"].dropna(), atol=1e-12
    )
    for k in range(len(folds)):
        for w_a, w_b in zip(res_diag.best_fold_weights[k], res_plain.best_fold_weights[k], strict=True):
            assert torch.equal(w_a, w_b)

    assert {"full_sample_mse", "pooled_full_sample_mse"}.issubset(res_diag.cv_df.columns)
    assert np.all(np.isfinite(res_diag.cv_df["full_sample_mse"]))
    assert np.all(np.isfinite(res_diag.cv_df["pooled_full_sample_mse"]))
    step0_rows = res_diag.cv_df[res_diag.cv_df["step"] == 0]
    assert np.allclose(step0_rows["full_sample_mse"], expected_full_mse, atol=1e-12)
    assert np.allclose(step0_rows["pooled_full_sample_mse"], expected_full_mse, atol=1e-12)

    # Pivot table, styled table, and 2-panel plot render cleanly
    pivot = cv_history_pivot_table(res_diag.cv_df)
    assert "mean fold full MSE" in pivot.columns
    assert "pooled full MSE" in pivot.columns
    html = style_cv_progress_table(res_diag.cv_df, n_recruited=10, max_steps=3).to_html()
    assert "pooled full MSE" in html and "diag." in html
    fig = plot_cv_curves(res_diag.cv_df, n_recruited=10)
    assert len(fig.axes) >= 2
    plt.close(fig)

    # Fail-fast when only one of the two diagnostic callbacks is supplied
    with pytest.raises(ValueError, match="must both be provided"):
        run_step_kfold_cv(
            model,
            init_weights,
            items,
            folds,
            max_epochs=1.0,
            max_steps=1,
            eval_every_steps=1,
            learning_rate=5e-2,
            weight_decay=0.0,
            batch_size=4,
            micro_batch_size=2,
            eval_batch_size=8,
            grad_clip_norm=1.0,
            train_shuffle_seed=11,
            show_progress=False,
            full_sample_predict_fn=_predict_full,
        )

    # Distinct _fullmse_ run directory slug when enabled
    base_cfg = {
        "kev_base_checkpoint": "jaredpalmer/kev-0.8b@bf75a6a8848ea6960ff2ed108d9ed44c2941174f",
        "n_recruited": 25,
        "seed": 0,
        "n_folds": 5,
        "lora_rank": 16,
        "learning_rate": 5e-6,
        "max_epochs": 10,
        "eval_every_steps": 1,
    }
    diag_cfg = {**base_cfg, "track_full_sample_mse_every_eval": True}
    base_dir = single_n_run_dir(base_cfg, store_dir=tmp_path)
    diag_dir = single_n_run_dir(diag_cfg, store_dir=tmp_path)
    assert "_fullmse_" not in base_dir.name
    assert "_fullmse_" in diag_dir.name
    assert base_dir != diag_dir


def test_persona_stratified_respondent_sampling(
    vaccines_2021_df: pd.DataFrame, tmp_path: Path
) -> None:
    """Verify marginal & joint persona stratification, nestedness, balance, config reload, and run-dir tagging."""
    from data.persona_spec import load_persona_spec
    from src.cache import list_saved_runs, save_run_artifacts, single_n_run_dir
    from src.diagnostics import (
        summarize_persona_balance,
        summarize_persona_value_distributions,
        summarize_split_stratification,
    )
    from src.ols import build_respondent_split, build_respondent_split_from_config

    persona_specs = load_persona_spec()
    persona_cols = [c for c in persona_specs if c in vaccines_2021_df.columns and c != "country"]

    # 1. Stratified marginal: nested across n, reproducible for fixed seed, independent across seeds
    s25 = build_respondent_split(
        vaccines_2021_df,
        n_recruited=25,
        seed=0,
        n_folds=5,
        sampling="stratified_marginal",
        stratify_cols=persona_cols,
        stratify_top_k=10,
    )
    s50 = build_respondent_split(
        vaccines_2021_df,
        n_recruited=50,
        seed=0,
        n_folds=5,
        sampling="stratified_marginal",
        stratify_cols=persona_cols,
        stratify_top_k=10,
    )
    s25_repeat = build_respondent_split(
        vaccines_2021_df,
        n_recruited=25,
        seed=0,
        n_folds=5,
        sampling="stratified_marginal",
        stratify_cols=persona_cols,
        stratify_top_k=10,
    )
    s25_seed2 = build_respondent_split(
        vaccines_2021_df,
        n_recruited=25,
        seed=2,
        n_folds=5,
        sampling="stratified_marginal",
        stratify_cols=persona_cols,
        stratify_top_k=10,
    )
    assert s50.recruited_ids[:25] == s25.recruited_ids
    assert s25.recruited_ids == s25_repeat.recruited_ids
    assert s25.fold_val_id_sets == s25_repeat.fold_val_id_sets
    # Different seeds should produce genuinely different respondent draws (not collapsed to one deterministic set)
    assert len(set(s25.recruited_ids) & set(s25_seed2.recruited_ids)) < 10
    # Valid exact K-fold partition of S_n and exact complement U_n
    all_ids = set(vaccines_2021_df["CASEID"].astype(str).unique())
    assert set(s25.recruited_ids) | set(s25.unrecruited_ids) == all_ids
    assert set(s25.recruited_ids).isdisjoint(set(s25.unrecruited_ids))
    assert [len(f) for f in s25.fold_val_id_sets] == [5, 5, 5, 5, 5]
    assert set().union(*s25.fold_val_id_sets) == set(s25.recruited_ids)

    # 2. Marginal persona TVD is dramatically lower than random sampling
    rand25 = build_respondent_split(vaccines_2021_df, n_recruited=25, seed=0, n_folds=5, sampling="random")
    bal_strat = summarize_persona_balance(vaccines_2021_df, s25.recruited_ids, persona_cols)
    bal_rand = summarize_persona_balance(vaccines_2021_df, rand25.recruited_ids, persona_cols)
    assert list(bal_strat.columns) == ["attribute", "num_levels", "covered_levels", "tvd", "max_abs_diff"]
    assert float(bal_strat["tvd"].mean()) < 0.6 * float(bal_rand["tvd"].mean())
    bal_all = summarize_persona_balance(vaccines_2021_df, all_ids, persona_cols)
    assert np.allclose(bal_all["tvd"], 0.0, atol=1e-12)

    strat_diag = summarize_split_stratification(vaccines_2021_df, s25, persona_cols, reference_split=rand25)
    assert len(strat_diag) == 7  # S_n + 5 folds + Fold mean
    assert strat_diag.iloc[0]["subset"] == "S_n (n=25)"
    assert strat_diag.iloc[-1]["subset"] == "Fold mean"
    assert float(strat_diag.iloc[-1]["mean_tvd"]) < float(strat_diag.iloc[-1]["random_mean_tvd"])
    assert float(strat_diag.iloc[-1]["train_split_mean_tvd"]) < float(strat_diag.iloc[-1]["random_train_tvd"])

    dist_tables = summarize_persona_value_distributions(
        vaccines_2021_df, s25, ["gender", "education", "political_party"], reference_split=rand25
    )
    assert set(dist_tables.keys()) == {"gender", "education", "political_party"}
    for tbl in dist_tables.values():
        assert {"pop_%", "S_n_%", "random_%", "F0_%", "F4_%"}.issubset(tbl.columns)
        assert np.allclose(tbl.sum(axis=0), 100.0, atol=1e-9)

    # 3. Stratified joint: proportional Hamilton quotas on (political_party, gender)
    joint_cols = ["political_party", "gender"]
    sj25 = build_respondent_split(
        vaccines_2021_df,
        n_recruited=25,
        seed=0,
        n_folds=5,
        sampling="stratified_joint",
        stratify_cols=joint_cols,
    )
    assert len(sj25.recruited_ids) == 25
    assert [len(f) for f in sj25.fold_val_id_sets] == [5, 5, 5, 5, 5]
    bal_joint = summarize_persona_balance(vaccines_2021_df, sj25.recruited_ids, joint_cols)
    assert float(bal_joint["tvd"].max()) < 0.08

    # 4. Fail-fast validation on bad arguments or task-varying columns
    with pytest.raises(ValueError, match="Unknown sampling strategy"):
        build_respondent_split(vaccines_2021_df, n_recruited=25, seed=0, n_folds=5, sampling="bogus")  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="stratify_cols must be provided"):
        build_respondent_split(vaccines_2021_df, n_recruited=25, seed=0, n_folds=5, sampling="stratified_marginal")
    with pytest.raises(ValueError, match="stratify_top_k"):
        build_respondent_split(
            vaccines_2021_df,
            n_recruited=25,
            seed=0,
            n_folds=5,
            sampling="stratified_marginal",
            stratify_cols=["gender"],
            stratify_top_k=0,
        )
    with pytest.raises(KeyError, match="missing from choice_df"):
        build_respondent_split(
            vaccines_2021_df,
            n_recruited=25,
            seed=0,
            n_folds=5,
            sampling="stratified_marginal",
            stratify_cols=["nonexistent_col"],
        )
    with pytest.raises(ValueError, match="vary within the same CASEID"):
        build_respondent_split(
            vaccines_2021_df,
            n_recruited=25,
            seed=0,
            n_folds=5,
            sampling="stratified_marginal",
            stratify_cols=["qid"],
        )

    # 5. build_respondent_split_from_config + single_n_run_dir + list_saved_runs
    base_cfg = {
        "kev_base_checkpoint": "jaredpalmer/kev-0.8b@bf75a6a8848ea6960ff2ed108d9ed44c2941174f",
        "n_recruited": 25,
        "seed": 0,
        "n_folds": 5,
        "lora_rank": 16,
        "learning_rate": 5e-6,
        "max_epochs": 10,
        "eval_every_steps": 1,
        "refit_steps_mode": "raw_steps",
    }
    strat_cfg = {
        **base_cfg,
        "sampling": "stratified_marginal",
        "stratify_cols": persona_cols,
        "stratify_top_k": 10,
    }
    assert build_respondent_split_from_config(vaccines_2021_df, base_cfg).recruited_ids == rand25.recruited_ids
    assert build_respondent_split_from_config(vaccines_2021_df, strat_cfg).recruited_ids == s25.recruited_ids

    rand_dir = single_n_run_dir(base_cfg, store_dir=tmp_path)
    strat_dir = single_n_run_dir(strat_cfg, store_dir=tmp_path)
    assert "_stratified_marginal_" not in rand_dir.name
    assert "_stratified_marginal_" in strat_dir.name
    assert rand_dir != strat_dir

    cv_df = pd.DataFrame(
        [
            {"fold": f, "step": 0, "epoch": 0.0, "train_ce": np.nan, "heldout_ce": 0.65 + 0.01 * f, "heldout_tasks": 35, "step_sec": 1.0}
            for f in range(5)
        ]
    )
    probs = np.full((4, 2), 0.5, dtype=np.float64)
    fold_probs = np.stack([probs] * 5)
    save_run_artifacts(rand_dir, base_cfg, cv_df, probs, fold_probs=fold_probs, pooled_probs=probs)
    save_run_artifacts(strat_dir, strat_cfg, cv_df, probs, fold_probs=fold_probs, pooled_probs=probs)
    runs_df = list_saved_runs(tmp_path)
    assert set(runs_df["sampling"]) == {"random", "stratified_marginal"}


def test_heldout_mse_checkpoint_selection(
    vaccines_2021_df: pd.DataFrame, tmp_path: Path
) -> None:
    """Verify out-of-fold held-out MSE tracking, checkpoint selection, row_idx safety, viz, and cache tagging."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import torch

    from data.base import build_long_records
    from src.cache import list_saved_runs, save_run_artifacts, single_n_run_dir
    from src.diagnostics import cv_history_pivot_table
    from src.ols import (
        build_respondent_split,
        build_vaccines_2021_design,
        compute_subset_partworth_cosine,
        compute_subset_partworth_metrics,
        compute_subset_partworth_mse,
        fit_ols_slopes,
        normalize_partworths,
        normalized_mse,
        partworth_cosine_similarity,
    )
    from src.training import (
        evaluate_binary_items_ce,
        evaluate_binary_items_ce_and_probs,
        get_cv_selection_series,
        is_higher_better_metric,
        run_step_kfold_cv,
        select_best_step,
        snapshot_trainable_weights,
        summarize_cv_history,
    )
    from src.viz import plot_cv_curves, style_cv_progress_table

    design = build_vaccines_2021_design(vaccines_2021_df)
    split = build_respondent_split(vaccines_2021_df, n_recruited=25, seed=0, n_folds=5)
    recruited_ids = set(split.recruited_ids)

    # 1. build_long_records emits exact 0-based row_idx matching vaccines_2021_df & design 1-to-1
    records = build_long_records(
        vaccines_2021_df,
        persona_cols=["gender", "age"],
        include_country=False,
        year="kreps2021",
    )
    assert [r["row_idx"] for r in records] == list(range(len(vaccines_2021_df)))

    recruited_records = [r for r in records if str(r["CASEID"]) in recruited_ids]
    rec_row_idx = np.asarray([r["row_idx"] for r in recruited_records], dtype=np.int64)

    # 2. compute_subset_partworth_mse matches direct OLS normalization & validates inputs
    rng = np.random.default_rng(7)
    p0 = rng.uniform(0.15, 0.85, size=len(rec_row_idx))
    sub_probs = np.column_stack([p0, 1.0 - p0])
    got_mse = compute_subset_partworth_mse(design, rec_row_idx, sub_probs)
    got_cos = compute_subset_partworth_cosine(design, rec_row_idx, sub_probs)
    got_both = compute_subset_partworth_metrics(design, rec_row_idx, sub_probs)
    exp_h = normalize_partworths(
        fit_ols_slopes(design.design_matrix[rec_row_idx], design.human_outcomes[rec_row_idx]),
        design.attributes,
    )
    exp_m = normalize_partworths(
        fit_ols_slopes(design.design_matrix[rec_row_idx], p0),
        design.attributes,
    )
    exp_cos = float(np.dot(exp_m, exp_h) / (np.linalg.norm(exp_m) * np.linalg.norm(exp_h)))
    assert got_mse == pytest.approx(normalized_mse(exp_m, exp_h), abs=1e-12)
    assert got_cos == pytest.approx(exp_cos, abs=1e-12)
    assert got_both[0] == pytest.approx(got_mse, abs=1e-12)
    assert got_both[1] == pytest.approx(got_cos, abs=1e-12)
    # Cosine similarity is strictly scale-invariant and fails fast on zero norm
    assert partworth_cosine_similarity(exp_m * 0.25, exp_h * 3.0) == pytest.approx(exp_cos, abs=1e-12)
    with pytest.raises(ValueError, match="non-positive norm"):
        partworth_cosine_similarity(np.zeros_like(exp_m), exp_h)
    with pytest.raises(ValueError, match="duplicate"):
        compute_subset_partworth_mse(design, np.append(rec_row_idx[:3], rec_row_idx[0]), sub_probs[:4])
    with pytest.raises(ValueError, match="out of bounds"):
        compute_subset_partworth_mse(design, np.array([-1, 0]), sub_probs[:2])

    # 3. Lightweight linear model over design-matrix features on the real Vaccines 2021 S_25 tasks
    n_feats = design.design_matrix.shape[1]

    class ToyDesignModel(torch.nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.linear = torch.nn.Linear(n_feats, 2)

        def trainable_parameters(self) -> list[torch.nn.Parameter]:
            return list(self.parameters())

        def forward(self, encs: list[dict], shared_prefix: bool = False):
            xs = torch.stack([e["x"] for e in encs], dim=0)
            logits = self.linear(xs)
            return [[logits[i]] for i in range(len(encs))]

    torch.manual_seed(0)
    model = ToyDesignModel()
    init_weights = snapshot_trainable_weights(model)

    items = [
        {
            "row_idx": int(rec["row_idx"]),
            "caseid": str(rec["CASEID"]),
            "qid": str(rec["qid"]),
            "enc": {
                "x": torch.tensor(design.design_matrix[int(rec["row_idx"])], dtype=torch.float32),
                "ids": [0] * (1 + (int(rec["row_idx"]) % 5)),
            },
            "target_idx": int(np.argmax(rec["human_dist"])),
        }
        for rec in recruited_records
    ]

    # Single-pass CE + probs matches evaluate_binary_items_ce bit-for-bit
    ce_only = evaluate_binary_items_ce(model, items, batch_size=32)
    ce_both, probs_both = evaluate_binary_items_ce_and_probs(model, items, batch_size=32)
    assert ce_both == pytest.approx(ce_only, abs=1e-12)
    assert probs_both.shape == (len(items), 2)
    np.testing.assert_allclose(probs_both.sum(axis=1), 1.0, atol=1e-6)

    # Run CV under all three selection metrics with identical training trajectory
    res_ce = run_step_kfold_cv(
        model,
        init_weights,
        items,
        split.fold_val_id_sets,
        max_epochs=1.0,
        max_steps=4,
        eval_every_steps=1,
        learning_rate=0.25,
        weight_decay=0.0,
        batch_size=32,
        micro_batch_size=16,
        eval_batch_size=64,
        grad_clip_norm=1.0,
        train_shuffle_seed=0,
        show_progress=False,
        design=design,
        selection_metric="pooled_heldout_ce",
    )
    res_mf_mse = run_step_kfold_cv(
        model,
        init_weights,
        items,
        split.fold_val_id_sets,
        max_epochs=1.0,
        max_steps=4,
        eval_every_steps=1,
        learning_rate=0.25,
        weight_decay=0.0,
        batch_size=32,
        micro_batch_size=16,
        eval_batch_size=64,
        grad_clip_norm=1.0,
        train_shuffle_seed=0,
        show_progress=False,
        design=design,
        selection_metric="mean_fold_heldout_mse",
    )
    res_mf_cos = run_step_kfold_cv(
        model,
        init_weights,
        items,
        split.fold_val_id_sets,
        max_epochs=1.0,
        max_steps=4,
        eval_every_steps=1,
        learning_rate=0.25,
        weight_decay=0.0,
        batch_size=32,
        micro_batch_size=16,
        eval_batch_size=64,
        grad_clip_norm=1.0,
        train_shuffle_seed=0,
        show_progress=False,
        design=design,
        selection_metric="mean_fold_heldout_cosine",
    )

    assert {"heldout_mse", "heldout_cosine"}.issubset(res_mf_mse.cv_df.columns)
    assert "pooled_heldout_mse" not in res_mf_mse.cv_df.columns
    assert np.all(np.isfinite(res_mf_mse.cv_df["heldout_mse"]))
    assert np.all(np.isfinite(res_mf_mse.cv_df["heldout_cosine"]))
    # Identical training curves regardless of selection metric
    np.testing.assert_allclose(res_ce.cv_df["heldout_ce"], res_mf_mse.cv_df["heldout_ce"], atol=1e-12)
    np.testing.assert_allclose(
        res_mf_mse.cv_df["heldout_mse"], res_mf_cos.cv_df["heldout_mse"], atol=1e-12
    )
    np.testing.assert_allclose(
        res_mf_mse.cv_df["heldout_cosine"], res_mf_cos.cv_df["heldout_cosine"], atol=1e-12
    )
    assert not is_higher_better_metric("pooled_heldout_ce")
    assert not is_higher_better_metric("mean_fold_heldout_mse")
    assert is_higher_better_metric("mean_fold_heldout_cosine")
    assert res_mf_mse.selection_metric == "mean_fold_heldout_mse"
    assert res_mf_cos.selection_metric == "mean_fold_heldout_cosine"
    assert res_mf_mse.best_step == select_best_step(
        get_cv_selection_series(res_mf_mse.cv_df, "mean_fold_heldout_mse"), "mean_fold_heldout_mse"
    )
    assert res_mf_cos.best_step == int(
        get_cv_selection_series(res_mf_cos.cv_df, "mean_fold_heldout_cosine").idxmax()
    )

    # 4. Diverging CE vs. MSE vs. cosine synthetic cv_df proves each selector picks its own exact extremum
    div_df = pd.DataFrame(
        [
            # step 0: high CE, moderate MSE, highest cosine (idxmax -> step 0!)
            {"fold": 0, "step": 0, "epoch": 0.0, "train_ce": np.nan, "heldout_ce": 1.10, "heldout_tasks": 35, "heldout_mse": 0.30, "heldout_cosine": 0.42},
            {"fold": 1, "step": 0, "epoch": 0.0, "train_ce": np.nan, "heldout_ce": 1.10, "heldout_tasks": 35, "heldout_mse": 0.30, "heldout_cosine": 0.38},
            # step 1: intermediate
            {"fold": 0, "step": 1, "epoch": 0.2, "train_ce": 0.90, "heldout_ce": 0.80, "heldout_tasks": 35, "heldout_mse": 0.26, "heldout_cosine": 0.30},
            {"fold": 1, "step": 1, "epoch": 0.2, "train_ce": 0.90, "heldout_ce": 0.80, "heldout_tasks": 35, "heldout_mse": 0.24, "heldout_cosine": 0.32},
            # step 2: mean_fold_heldout_mse minimized here!
            {"fold": 0, "step": 2, "epoch": 0.4, "train_ce": 0.70, "heldout_ce": 0.72, "heldout_tasks": 35, "heldout_mse": 0.18, "heldout_cosine": 0.20},
            {"fold": 1, "step": 2, "epoch": 0.4, "train_ce": 0.70, "heldout_ce": 0.72, "heldout_tasks": 35, "heldout_mse": 0.20, "heldout_cosine": 0.18},
            # step 3: CE still falling, MSE diverging, cosine lowest!
            {"fold": 0, "step": 3, "epoch": 0.6, "train_ce": 0.55, "heldout_ce": 0.65, "heldout_tasks": 35, "heldout_mse": 0.35, "heldout_cosine": 0.05},
            {"fold": 1, "step": 3, "epoch": 0.6, "train_ce": 0.55, "heldout_ce": 0.65, "heldout_tasks": 35, "heldout_mse": 0.37, "heldout_cosine": 0.03},
        ]
    )
    assert summarize_cv_history(div_df, selection_metric="pooled_heldout_ce")[2] == 3
    assert summarize_cv_history(div_df, selection_metric="mean_fold_heldout_mse")[2] == 2
    assert summarize_cv_history(div_df, selection_metric="mean_fold_heldout_cosine")[2] == 0

    # 5. Fail-fast checks: rejected leaky metric, missing design, missing row_idx
    with pytest.raises(ValueError, match="Unsupported selection_metric"):
        summarize_cv_history(div_df, selection_metric="pooled_heldout_mse")  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="design is required"):
        run_step_kfold_cv(
            model,
            init_weights,
            items,
            split.fold_val_id_sets,
            max_epochs=1.0,
            max_steps=1,
            eval_every_steps=1,
            learning_rate=0.1,
            weight_decay=0.0,
            batch_size=32,
            micro_batch_size=16,
            eval_batch_size=64,
            grad_clip_norm=1.0,
            train_shuffle_seed=0,
            show_progress=False,
            selection_metric="mean_fold_heldout_mse",
        )
    bad_items = [{k: v for k, v in items[0].items() if k != "row_idx"}, *items[1:]]
    with pytest.raises(KeyError, match="missing 'row_idx'"):
        run_step_kfold_cv(
            model,
            init_weights,
            bad_items,
            split.fold_val_id_sets,
            max_epochs=1.0,
            max_steps=1,
            eval_every_steps=1,
            learning_rate=0.1,
            weight_decay=0.0,
            batch_size=32,
            micro_batch_size=16,
            eval_batch_size=64,
            grad_clip_norm=1.0,
            train_shuffle_seed=0,
            show_progress=False,
            design=design,
            selection_metric="mean_fold_heldout_mse",
        )

    # 6. Compact default pivot table (per-fold CE & MSE excluded), opt-in fold cols, styled table, plots, cache
    compact_pivot = cv_history_pivot_table(res_mf_mse.cv_df)
    assert "fold 0 held-out CE" not in compact_pivot.columns
    assert "fold 0 held-out MSE" not in compact_pivot.columns
    assert "fold 0 held-out cosine" not in compact_pivot.columns
    assert "pooled held-out MSE" not in compact_pivot.columns
    assert {
        "epoch",
        "pooled held-out CE",
        "mean train CE",
        "mean fold held-out cosine",
        "mean fold held-out MSE",
    }.issubset(compact_pivot.columns)
    pivot = cv_history_pivot_table(
        res_mf_mse.cv_df,
        include_fold_heldout_ce=True,
        include_fold_heldout_mse=True,
        include_fold_heldout_cosine=True,
    )
    assert {
        "fold 0 held-out CE",
        "fold 0 held-out MSE",
        "fold 0 held-out cosine",
        "mean fold held-out cosine",
        "mean fold held-out MSE",
    }.issubset(pivot.columns)
    assert "pooled held-out MSE" not in pivot.columns
    html = style_cv_progress_table(
        div_df, n_recruited=25, max_steps=3, selection_metric="mean_fold_heldout_mse", include_fold_heldout_mse=True
    ).to_html()
    assert "selecting on mean fold held-out MSE" in html and "best s*=2" in html
    html_cos = style_cv_progress_table(
        div_df, n_recruited=25, max_steps=3, selection_metric="mean_fold_heldout_cosine"
    ).to_html()
    assert "selecting on mean fold held-out cosine" in html_cos and "best s*=0" in html_cos
    assert "fold 0 held-out CE" not in html_cos and "fold 0 held-out MSE" not in html_cos
    fig = plot_cv_curves(div_df, n_recruited=25, selection_metric="mean_fold_heldout_mse")
    assert len(fig.axes) >= 2
    plt.close(fig)
    fig_cos = plot_cv_curves(div_df, n_recruited=25, selection_metric="mean_fold_heldout_cosine")
    assert len(fig_cos.axes) >= 2
    plt.close(fig_cos)

    base_cfg = {
        "kev_base_checkpoint": "jaredpalmer/kev-0.8b@bf75a6a8848ea6960ff2ed108d9ed44c2941174f",
        "n_recruited": 25,
        "seed": 0,
        "n_folds": 5,
        "lora_rank": 16,
        "learning_rate": 5e-6,
        "max_epochs": 10,
        "eval_every_steps": 1,
        "refit_steps_mode": "raw_steps",
    }
    mse_cfg = {**base_cfg, "selection_metric": "mean_fold_heldout_mse"}
    cos_cfg = {**base_cfg, "selection_metric": "mean_fold_heldout_cosine"}
    ce_dir = single_n_run_dir(base_cfg, store_dir=tmp_path)
    mse_dir = single_n_run_dir(mse_cfg, store_dir=tmp_path)
    cos_dir = single_n_run_dir(cos_cfg, store_dir=tmp_path)
    assert "_mean_fold_heldout_mse_" not in ce_dir.name
    assert "_mean_fold_heldout_mse_" in mse_dir.name
    assert "_mean_fold_heldout_cosine_" in cos_dir.name
    assert len({ce_dir, mse_dir, cos_dir}) == 3

    probs_dummy = np.full((4, 2), 0.5, dtype=np.float64)
    fold_dummy = np.stack([probs_dummy] * 5)
    save_run_artifacts(ce_dir, base_cfg, div_df, probs_dummy, fold_probs=fold_dummy, pooled_probs=probs_dummy)
    save_run_artifacts(mse_dir, mse_cfg, div_df, probs_dummy, fold_probs=fold_dummy, pooled_probs=probs_dummy)
    save_run_artifacts(cos_dir, cos_cfg, div_df, probs_dummy, fold_probs=fold_dummy, pooled_probs=probs_dummy)
    runs_df = list_saved_runs(tmp_path).set_index("selection_metric")
    assert int(runs_df.loc["pooled_heldout_ce", "best_step"]) == 3
    assert int(runs_df.loc["mean_fold_heldout_mse", "best_step"]) == 2
    assert int(runs_df.loc["mean_fold_heldout_cosine", "best_step"]) == 0


def test_onecycle_lr_schedule_kfold_and_refit(tmp_path: Path) -> None:
    """Verify OneCycleLR per-fold isolation, CV-prefix refit replay, table formatting, fail-fast, and run-dir tagging."""
    import torch

    from src.cache import single_n_run_dir
    from src.diagnostics import cv_history_pivot_table
    from src.training import (
        build_lr_scheduler,
        run_step_kfold_cv,
        snapshot_trainable_weights,
        train_full_sample_steps,
    )
    from src.viz import style_cv_progress_table

    class ToyLinear(torch.nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.linear = torch.nn.Linear(3, 2)

        def trainable_parameters(self) -> list[torch.nn.Parameter]:
            return list(self.parameters())

        def forward(self, encs: list[dict], shared_prefix: bool = False):
            xs = torch.stack([e["x"] for e in encs], dim=0)
            logits = self.linear(xs)
            return [[logits[i]] for i in range(len(encs))]

    # 1. Fail-fast validation on bad schedule or degenerate warmup (pct_start * total_steps <= 1)
    dummy_opt = torch.optim.AdamW([torch.nn.Parameter(torch.zeros(2))], lr=5e-6)
    with pytest.raises(ValueError, match="Unsupported lr_schedule"):
        build_lr_scheduler(dummy_opt, lr_schedule="cosine", max_lr=5e-6, total_steps=20)  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="pct_start \\* total_steps > 1.0"):
        build_lr_scheduler(dummy_opt, lr_schedule="onecycle", max_lr=5e-6, total_steps=10, pct_start=0.1)

    # 2. Exact expected OneCycleLR sequence across 12 steps (pct_start=0.25 -> 3.0 > 1.0)
    ref_opt = torch.optim.AdamW([torch.nn.Parameter(torch.zeros(2))], lr=5e-3)
    ref_sched = torch.optim.lr_scheduler.OneCycleLR(
        ref_opt, max_lr=5e-3, total_steps=12, pct_start=0.25, div_factor=25.0, final_div_factor=1e4
    )
    expected_lrs: list[float] = []
    for _ in range(12):
        expected_lrs.append(float(ref_opt.param_groups[0]["lr"]))
        ref_opt.step()
        ref_sched.step()

    torch.manual_seed(0)
    model = ToyLinear()
    init_weights = snapshot_trainable_weights(model)
    rng = np.random.default_rng(123)
    items = []
    for r in range(6):
        cid = f"R{r}"
        for t in range(4):
            x = rng.normal(size=3).astype(np.float32)
            items.append(
                {
                    "caseid": cid,
                    "qid": f"q{t}",
                    "enc": {"x": torch.tensor(x), "ids": [0, 1]},
                    "target_idx": int((r + t) % 2),
                }
            )
    folds = [{"R0", "R1"}, {"R2", "R3"}, {"R4", "R5"}]

    res = run_step_kfold_cv(
        model,
        init_weights,
        items,
        folds,
        max_epochs=1.0,
        max_steps=12,
        eval_every_steps=1,
        learning_rate=5e-3,
        weight_decay=0.01,
        batch_size=4,
        micro_batch_size=2,
        eval_batch_size=8,
        grad_clip_norm=1.0,
        train_shuffle_seed=7,
        lr_schedule="onecycle",
        onecycle_pct_start=0.25,
        onecycle_div_factor=25.0,
        onecycle_final_div_factor=1e4,
        show_progress=False,
    )
    assert "lr" in res.cv_df.columns
    assert res.cv_df.loc[res.cv_df["step"] == 0, "lr"].isna().all()
    for step_idx in range(1, 13):
        step_lrs = res.cv_df.loc[res.cv_df["step"] == step_idx, "lr"].to_numpy()
        # Every fold gets the exact same OneCycleLR value at each step
        np.testing.assert_allclose(step_lrs, expected_lrs[step_idx - 1], rtol=1e-12, atol=1e-15)

    # 3. Full-S_n refit replays the exact CV OneCycleLR prefix when scheduler_total_steps=12
    _, refit_df = train_full_sample_steps(
        model,
        init_weights,
        items,
        num_steps=5,
        learning_rate=5e-3,
        weight_decay=0.01,
        batch_size=4,
        micro_batch_size=2,
        grad_clip_norm=1.0,
        train_shuffle_seed=10,
        lr_schedule="onecycle",
        scheduler_total_steps=12,
        onecycle_pct_start=0.25,
        onecycle_div_factor=25.0,
        onecycle_final_div_factor=1e4,
        show_progress=False,
    )
    np.testing.assert_allclose(refit_df["lr"].to_numpy(), expected_lrs[:5], rtol=1e-12, atol=1e-15)

    # Fail-fast when scheduler_total_steps < num_steps
    with pytest.raises(ValueError, match="scheduler_total_steps"):
        train_full_sample_steps(
            model,
            init_weights,
            items,
            num_steps=6,
            learning_rate=5e-3,
            weight_decay=0.01,
            batch_size=4,
            micro_batch_size=2,
            grad_clip_norm=1.0,
            train_shuffle_seed=10,
            lr_schedule="onecycle",
            scheduler_total_steps=5,
            show_progress=False,
        )

    # 4. Pivot table and styled HTML display the active lr column cleanly
    pivot = cv_history_pivot_table(res.cv_df)
    assert "lr" in pivot.columns
    html = style_cv_progress_table(res.cv_df, n_recruited=6, max_steps=12).to_html()
    assert "2.00e-04" in html

    # 5. single_n_run_dir tags _onecycle without colliding with constant-LR runs
    base_cfg = {
        "kev_base_checkpoint": "jaredpalmer/kev-0.8b@bf75a6a8848ea6960ff2ed108d9ed44c2941174f",
        "n_recruited": 25,
        "seed": 0,
        "n_folds": 5,
        "lora_rank": 16,
        "learning_rate": 5e-6,
        "max_epochs": 10,
        "eval_every_steps": 1,
        "selection_metric": "mean_fold_heldout_cosine",
    }
    oc_cfg = {**base_cfg, "lr_schedule": "onecycle", "onecycle_pct_start": 0.1}
    d_const = single_n_run_dir(base_cfg, store_dir=tmp_path)
    d_oc = single_n_run_dir(oc_cfg, store_dir=tmp_path)
    assert "_onecycle_" not in d_const.name
    assert "_onecycle_" in d_oc.name
    assert d_const != d_oc


def test_refactored_four_block_single_n_pipeline(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Verify the 4-block single-n pipeline end-to-end (config validation, train/save, and zero-GPU reload)."""
    import types
    import torch

    import src.pipeline as pipeline_mod
    from src.pipeline import (
        SingleNConfig,
        load_single_n_model,
        prepare_single_n_data,
        score_and_plot_single_n,
        train_single_n_cv,
    )

    # 1. Fail-fast config validation
    with pytest.raises(ValueError, match="n_recruited"):
        SingleNConfig(n_recruited=3, n_folds=5)
    with pytest.raises(ValueError, match="init_model_slug"):
        SingleNConfig(init_weights_pt=tmp_path / "best.pt", lora_rank=64)
    with pytest.raises(ValueError, match="Unsupported sampling"):
        SingleNConfig(sampling="bogus")  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="selection_metric"):
        SingleNConfig(selection_metric="bogus")  # type: ignore[arg-type]

    # 2. Fake lightweight CPU KEV model (same surface used by src/pipeline.py & src/training.py)
    class FakeEncoder:
        def prepare(self, view: dict) -> tuple[dict, list[dict]]:
            q = next(iter(view["questions"].values()))
            prompt = str(view.get("state", "")) + str(q.get("question", ""))
            val = float((sum(ord(ch) for ch in prompt) % 17) - 8) / 8.0
            target_map = q["target"]
            opts = list(target_map.keys())
            opt_bias = float(len(opts[0]) - len(opts[1])) / 100.0
            target_vec = torch.tensor([float(target_map[o]) for o in opts], dtype=torch.float64)
            return (
                {"x": torch.tensor([val, opt_bias], dtype=torch.float32), "ids": [0, 1, 2]},
                [{"target": target_vec}],
            )

    class FakeKev(torch.nn.Module):
        def __init__(self, lora_rank: int) -> None:
            super().__init__()
            self.linear = torch.nn.Linear(2, 2)
            self.encoder = FakeEncoder()
            self.meta = types.SimpleNamespace(lora=lora_rank)
            self.net = types.SimpleNamespace(head=types.SimpleNamespace(temperature=1.0))

        def trainable_parameters(self) -> list[torch.nn.Parameter]:
            return list(self.parameters())

        def forward(self, encs: list[dict], shared_prefix: bool = False):
            xs = torch.stack([e["x"] for e in encs], dim=0)
            logits = self.linear(xs)
            return [[logits[i]] for i in range(len(encs))]

        def save(self, out_dir: Path, extra: dict | None = None) -> None:
            out_dir = Path(out_dir)
            out_dir.mkdir(parents=True, exist_ok=True)
            (out_dir / "saved_meta.json").write_text(json.dumps(extra or {}, sort_keys=True), encoding="utf-8")

    def fake_build_kev(checkpoint: str, *, device: str, lora_rank: int, weights_dtype: str) -> FakeKev:
        torch.manual_seed(0)
        return FakeKev(lora_rank=lora_rank)

    def fake_predict_grouped(model: FakeKev, eval_bundle: dict, show_progress: bool = False) -> list[np.ndarray]:
        records = eval_bundle["records"]
        w = float(model.linear.weight.detach().mean().item())
        out = []
        for idx, rec in enumerate(records):
            bias = 0.05 * ((idx % 7) - 3) + 0.1 * np.tanh(w)
            p0 = float(np.clip(0.5 + bias, 0.1, 0.9))
            out.append(np.array([p0, 1.0 - p0], dtype=np.float64))
        return out

    monkeypatch.setattr(pipeline_mod, "_default_build_kev_model", fake_build_kev)
    monkeypatch.setattr(pipeline_mod, "predict_probs_grouped", fake_predict_grouped)

    # 3. Fail-fast CUDA check when CUDA is requested on CPU
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    cfg_train = SingleNConfig(
        n_recruited=25,
        seed=0,
        n_folds=5,
        sampling="stratified_marginal",
        stratify_cols=None,
        stratify_top_k=10,
        max_epochs=2,
        eval_every_steps=1,
        selection_metric="mean_fold_heldout_cosine",
        learning_rate=1e-6,
        lr_schedule="onecycle",
        onecycle_pct_start=0.25,
        runs_dir=tmp_path / "runs",
        eval_cache_dir=tmp_path / "eval_cache",
        retrain=True,
    )
    data = prepare_single_n_data(cfg_train, show_summary=False)
    assert data.should_train is True
    assert data.strat_diag_df is not None
    assert "_stratified_marginal_" in data.run_dir.name
    assert "_mean_fold_heldout_cosine_" in data.run_dir.name
    assert "_onecycle_" in data.run_dir.name

    with pytest.raises(RuntimeError, match="CUDA GPU required"):
        load_single_n_model(data, device="cuda", show_progress=False)

    # 4. Run full 4-block train + score + plot + save flow on CPU
    bundle = load_single_n_model(data, device="cpu", show_progress=False)
    assert bundle.kev is not None
    assert bundle.step0_probs.shape == (len(data.vaccines_2021_df), 2)
    assert len(bundle.recruited_items or []) == 25 * 7

    cv_outcome = train_single_n_cv(
        data, bundle, show_progress=False, show_live_table=False, show_cv_curves=True
    )
    assert cv_outcome.fig_cv is not None
    plt.close(cv_outcome.fig_cv)
    assert cv_outcome.best_fold_weights is not None and len(cv_outcome.best_fold_weights) == 5

    res_train = score_and_plot_single_n(
        data,
        bundle,
        cv_outcome,
        show_progress=False,
        show_table=False,
        show_plot=True,
        release_model=True,
    )
    assert res_train.fig_mse is not None
    plt.close(res_train.fig_mse)
    assert bundle.kev is None and bundle.initial_weights is None and cv_outcome.best_fold_weights is None
    assert (data.run_dir / "final_model" / "saved_meta.json").is_file()
    assert (data.run_dir / "trained_probs.npy").is_file()
    assert {"estimate", "kind", "full_sample_mse", "hybrid_mse"}.issubset(res_train.comparison_df.columns)

    # 5. Reload saved run with retrain=False without touching model builder or GPU
    def _must_not_build(*args, **kwargs):
        raise AssertionError("_default_build_kev_model must not be called when retrain=False")

    monkeypatch.setattr(pipeline_mod, "_default_build_kev_model", _must_not_build)
    cfg_reload = SingleNConfig(
        n_recruited=25,
        seed=0,
        n_folds=5,
        sampling="stratified_marginal",
        stratify_cols=None,
        stratify_top_k=10,
        max_epochs=2,
        eval_every_steps=1,
        selection_metric="mean_fold_heldout_cosine",
        learning_rate=1e-6,
        lr_schedule="onecycle",
        onecycle_pct_start=0.25,
        runs_dir=tmp_path / "runs",
        eval_cache_dir=tmp_path / "eval_cache",
        retrain=False,
    )
    data_r = prepare_single_n_data(cfg_reload, show_summary=False)
    assert data_r.should_train is False and data_r.run_dir == data.run_dir
    bundle_r = load_single_n_model(data_r, device="cuda", show_progress=False)
    assert bundle_r.kev is None and bundle_r.step0_from_cache is True
    cv_r = train_single_n_cv(data_r, bundle_r, show_progress=False, show_live_table=False, show_cv_curves=False)
    res_reload = score_and_plot_single_n(
        data_r, bundle_r, cv_r, show_progress=False, show_table=False, show_plot=True
    )
    assert res_reload.fig_mse is not None
    plt.close(res_reload.fig_mse)
    assert res_reload.best_step == res_train.best_step
    np.testing.assert_allclose(res_reload.fold_probs, res_train.fold_probs, atol=1e-12)
    np.testing.assert_allclose(res_reload.pooled_probs, res_train.pooled_probs, atol=1e-12)
    np.testing.assert_allclose(res_reload.retrained_probs, res_train.retrained_probs, atol=1e-12)
    pd.testing.assert_frame_equal(res_reload.comparison_df, res_train.comparison_df)


def test_model_presets_and_multi_model_loader(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Verify off-the-shelf (rank 16), rank-expanded, and Experiment 1 (rank 64) model loading across 0.8B/4B/9B."""
    import types
    import torch

    import src.pipeline as pipeline_mod
    from src.pipeline import (
        KEV_08B_CHECKPOINT,
        KEV_4B_CHECKPOINT,
        KEV_9B_CHECKPOINT,
        MODEL_PRESETS,
        ModelSpec,
        SingleNConfig,
        list_model_presets,
        load_kev_model,
        prepare_single_n_data,
        resolve_model_spec,
    )

    # 1. Registry covers all 3 off-the-shelf (rank 16) + 9 Experiment 1 (rank 64) presets
    presets_df = list_model_presets()
    assert len(presets_df) == 12
    for base in ("kev-0.8b", "kev-4b", "kev-9b"):
        assert MODEL_PRESETS[base].lora_rank == 16
        assert MODEL_PRESETS[base].init_weights_pt is None
        for suffix in ("exp1-row5", "exp1-row3", "exp1-row2b"):
            spec = MODEL_PRESETS[f"{base}-{suffix}"]
            assert spec.lora_rank == 64
            assert spec.init_weights_pt is not None and spec.init_weights_pt.is_file()
    assert MODEL_PRESETS["kev-0.8b"].kev_base_checkpoint == KEV_08B_CHECKPOINT
    assert MODEL_PRESETS["kev-4b"].kev_base_checkpoint == KEV_4B_CHECKPOINT
    assert MODEL_PRESETS["kev-9b"].kev_base_checkpoint == KEV_9B_CHECKPOINT

    # 2. Exact hash parity with 02b (Exp 1 0.8B row5 rank 64) via one-word `model=` preset
    cfg_02b = SingleNConfig(
        model="kev-0.8b-exp1-row5",
        sampling="random",
        selection_metric="pooled_heldout_ce",
        lr_schedule="constant",
        learning_rate=5e-6,
        retrain=True,
    )
    assert cfg_02b.lora_rank == 64 and cfg_02b.init_model_slug == "exp1-row5"
    data_02b = prepare_single_n_data(cfg_02b, show_summary=False)
    assert data_02b.run_dir.name == "kev-0.8b_exp1-row5_n25_seed0_k5_r64_lr5e-06_e10_ev1_3eab3475"

    # 3. Fail-fast validation on unknown preset, rank conflicts, or ambiguous overrides
    with pytest.raises(KeyError, match="Unknown model preset"):
        resolve_model_spec("kev-0.8b-exp1-row99")
    with pytest.raises(ValueError, match="saved weights require lora_rank=64"):
        SingleNConfig(model="kev-4b-exp1-row5", lora_rank=16)
    with pytest.raises(ValueError, match="Cannot combine model="):
        SingleNConfig(model="kev-0.8b", kev_base_checkpoint=KEV_4B_CHECKPOINT)
    with pytest.raises(ValueError, match="lora_rank must be set explicitly"):
        SingleNConfig(init_weights_pt=tmp_path / "best.pt", init_model_slug="custom")

    # 4. Off-the-shelf rank expansion (16 -> 64) is allowed cleanly
    cfg_exp = SingleNConfig(model="kev-4b", lora_rank=64, gradient_checkpointing=True)
    assert cfg_exp.kev_base_checkpoint == KEV_4B_CHECKPOINT and cfg_exp.lora_rank == 64

    # 5. load_kev_model loads both off-the-shelf (rank 16) and Exp 1 rank-64 .pt + gradient_checkpointing
    built_calls: list[tuple[str, int, str]] = []

    class DummyKev(torch.nn.Module):
        def __init__(self, lora_rank: int) -> None:
            super().__init__()
            self.lora_a = torch.nn.Parameter(torch.zeros(lora_rank, 3))
            self.head = torch.nn.Parameter(torch.zeros(2))
            self.meta = types.SimpleNamespace(lora=lora_rank)
            self.net = types.SimpleNamespace(head=types.SimpleNamespace(temperature=1.0))
            self.checkpointing_enabled = False

        def enable_checkpointing(self) -> None:
            self.checkpointing_enabled = True

    def fake_build(ckpt: str, *, device: str, lora_rank: int, weights_dtype: str) -> DummyKev:
        built_calls.append((ckpt, lora_rank, weights_dtype))
        return DummyKev(lora_rank=lora_rank)

    monkeypatch.setattr(pipeline_mod, "_default_build_kev_model", fake_build)

    # Off-the-shelf rank 16
    m_ots, spec_ots, meta_ots = load_kev_model("kev-0.8b", device="cpu")
    assert spec_ots.lora_rank == 16 and meta_ots == {} and m_ots.lora_a.shape == (16, 3)
    assert not m_ots.checkpointing_enabled

    # Custom rank-64 Experiment 1-format .pt checkpoint + gradient checkpointing
    ckpt_64 = tmp_path / "exp1_r64_best.pt"
    target_a = torch.full((64, 3), 0.75, dtype=torch.float32)
    target_h = torch.tensor([1.25, -0.5], dtype=torch.float32)
    torch.save(
        {"trainable": {"lora_a": target_a, "head": target_h}, "best": {"step": 1472, "value": 0.00073}},
        ckpt_64,
    )
    custom_spec = ModelSpec(
        name="kev-4b-exp1-custom",
        kev_base_checkpoint=KEV_4B_CHECKPOINT,
        lora_rank=64,
        init_weights_pt=ckpt_64,
        init_model_slug="exp1-custom",
        init_model_label="Exp 1 custom",
    )
    m_exp1, spec_exp1, meta_exp1 = load_kev_model(custom_spec, device="cpu", gradient_checkpointing=True)
    assert spec_exp1.lora_rank == 64 and meta_exp1["step"] == 1472
    assert m_exp1.checkpointing_enabled is True
    assert torch.equal(m_exp1.lora_a.detach(), target_a)
    assert torch.equal(m_exp1.head.detach(), target_h)
    assert built_calls == [
        (KEV_08B_CHECKPOINT, 16, "bf16"),
        (KEV_4B_CHECKPOINT, 64, "bf16"),
    ]


def test_preloaded_bundle_reuse_and_pooled_cosine_rejected(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Verify pooled_heldout_cosine is rejected (cross-fold OLS leakage) and preloaded bundle reuse works across seeds."""
    import types
    import torch

    import src.pipeline as pipeline_mod
    from src.cache import list_saved_runs
    from src.pipeline import (
        SingleNConfig,
        load_single_n_model,
        prepare_single_n_data,
        score_and_plot_single_n,
        train_single_n_cv,
    )
    from src.training import VALID_SELECTION_METRICS, get_cv_selection_series

    assert "pooled_heldout_cosine" not in VALID_SELECTION_METRICS
    assert "pooled_heldout_mse" not in VALID_SELECTION_METRICS
    with pytest.raises(ValueError, match="selection_metric"):
        SingleNConfig(selection_metric="pooled_heldout_cosine")  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="selection_metric"):
        SingleNConfig(selection_metric="pooled_heldout_mse")  # type: ignore[arg-type]

    build_count = 0

    class DummyEncoder:
        def prepare(self, view: dict):
            q_spec = next(iter(view["questions"].values()))
            target = torch.tensor(list(q_spec["target"].values()), dtype=torch.float32)
            return {"ids": [0] * 10}, [{"target": target}]

    class DummyModel:
        def __init__(self, lora_rank: int = 16) -> None:
            self.weight = torch.nn.Parameter(torch.zeros(2, dtype=torch.float32))
            self.encoder = DummyEncoder()
            self.meta = types.SimpleNamespace(lora=lora_rank)
            self.net = types.SimpleNamespace(head=types.SimpleNamespace(temperature=1.0))
            self.training = False

        def trainable_parameters(self):
            return [self.weight]

        def named_parameters(self):
            yield "weight", self.weight

        def train(self, mode: bool = True):
            self.training = bool(mode)
            return self

        def eval(self):
            self.training = False
            return self

        def forward(self, encs, *, shared_prefix: bool = False):
            out = []
            for idx, enc in enumerate(encs):
                scale = float((idx % 5) - 2) * 0.1 + 0.05
                out.append([self.weight * scale + torch.tensor([0.2 * scale, -0.2 * scale])])
            return out

        def save(self, out_dir: Path, *, extra: dict | None = None) -> None:
            out_dir.mkdir(parents=True, exist_ok=True)
            torch.save({"weight": self.weight.detach().cpu()}, out_dir / "head.pt")

    def fake_build(ckpt: str, *, device: str, lora_rank: int, weights_dtype: str):
        nonlocal build_count
        build_count += 1
        return DummyModel(lora_rank=lora_rank)

    def fake_predict_probs_grouped(model, bundle, *, show_progress: bool = False):
        n_tasks = len(bundle["records"])
        w = float(model.weight[0].detach().item())
        p0 = np.clip(0.5 + 0.08 * np.sin(np.arange(n_tasks) + w), 0.05, 0.95)
        return np.stack([p0, 1.0 - p0], axis=1).astype(np.float64)

    monkeypatch.setattr(pipeline_mod, "_default_build_kev_model", fake_build)
    monkeypatch.setattr(pipeline_mod, "predict_probs_grouped", fake_predict_probs_grouped)

    runs_dir = tmp_path / "runs"
    cache_dir = tmp_path / "cache"

    # Seed 0: loads model once and runs mean_fold_heldout_cosine selection end-to-end
    cfg0 = SingleNConfig(
        n_recruited=25,
        n_folds=5,
        seed=0,
        sampling="stratified_marginal",
        selection_metric="mean_fold_heldout_cosine",
        lr_schedule="onecycle",
        learning_rate=1e-4,
        max_epochs=3.0,
        eval_every_steps=1,
        runs_dir=runs_dir,
        eval_cache_dir=cache_dir,
    )
    data0 = prepare_single_n_data(cfg0, show_summary=False)
    bundle0 = load_single_n_model(data0, device="cpu", show_progress=False)
    cv0 = train_single_n_cv(
        data0, bundle0, show_progress=False, show_live_table=False, show_cv_curves=False
    )
    assert "pooled_heldout_cosine" not in cv0.cv_df.columns
    assert "pooled_heldout_mse" not in cv0.cv_df.columns
    sel0 = get_cv_selection_series(cv0.cv_df, "mean_fold_heldout_cosine")
    assert cv0.best_step == int(sel0.idxmax())
    assert np.isclose(cv0.best_selection_value, float(sel0.loc[cv0.best_step]))

    res0 = score_and_plot_single_n(
        data0, bundle0, cv0, show_progress=False, show_table=False, show_plot=False, release_model=False
    )
    assert res0.run_dir.is_dir()

    # Seed 1: reuses preloaded bundle without calling fake_build again
    cfg1 = SingleNConfig(
        n_recruited=25,
        n_folds=5,
        seed=1,
        sampling="random",
        selection_metric="mean_fold_heldout_cosine",
        lr_schedule="onecycle",
        learning_rate=1e-4,
        max_epochs=3.0,
        eval_every_steps=1,
        runs_dir=runs_dir,
        eval_cache_dir=cache_dir,
    )
    data1 = prepare_single_n_data(cfg1, show_summary=False)
    bundle1 = load_single_n_model(data1, device="cpu", show_progress=False, preloaded=bundle0)
    assert build_count == 1
    assert bundle1.kev is bundle0.kev
    cv1 = train_single_n_cv(
        data1, bundle1, show_progress=False, show_live_table=False, show_cv_curves=False
    )
    score_and_plot_single_n(
        data1, bundle1, cv1, show_progress=False, show_table=False, show_plot=False
    )

    saved_df = list_saved_runs(runs_dir)
    assert len(saved_df) == 2
    assert set(saved_df["selection_metric"]) == {"mean_fold_heldout_cosine"}

    # Fail-fast if preloaded bundle has a different model spec
    cfg_mismatch = SingleNConfig(
        model="kev-4b",
        seed=2,
        selection_metric="mean_fold_heldout_cosine",
        runs_dir=runs_dir,
        eval_cache_dir=cache_dir,
    )
    data_mm = prepare_single_n_data(cfg_mismatch, show_summary=False)
    with pytest.raises(ValueError, match="preloaded model_spec"):
        load_single_n_model(data_mm, device="cpu", show_progress=False, preloaded=bundle0)


def test_grouped_batch_stream_and_pipeline_integration(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Verify data-layer respondent grouping (`group_tasks_per_respondent`) in CarryOverBatchStream and pipeline."""
    import types
    import torch

    import src.pipeline as pipeline_mod
    from src.cache import list_saved_runs
    from src.pipeline import (
        SingleNConfig,
        load_single_n_model,
        prepare_single_n_data,
        score_and_plot_single_n,
        train_single_n_cv,
    )
    from src.training import CarryOverBatchStream

    # Build 6 synthetic respondents x 7 tasks = 42 tasks (matching Vaccines 2021 structure)
    items = [
        {"caseid": f"R{r:02d}", "qid": f"q{q}", "id": r * 7 + q}
        for r in range(6)
        for q in range(7)
    ]

    # 1) t=1 matches flat i.i.d. permutation byte-for-byte
    s_default = CarryOverBatchStream(items, batch_size=10, shuffle_rng=np.random.default_rng(123))
    s_t1 = CarryOverBatchStream(
        items, batch_size=10, shuffle_rng=np.random.default_rng(123), group_tasks_per_respondent=1
    )
    for _ in range(6):
        assert [x["id"] for x in s_default.next_batch()] == [x["id"] for x in s_t1.next_batch()]

    # 2) t=7 emits full consecutive 7-task respondent runs with zero dropped/duplicated tasks per epoch
    s_t7 = CarryOverBatchStream(
        items, batch_size=14, shuffle_rng=np.random.default_rng(7), group_tasks_per_respondent=7
    )
    epoch1 = s_t7.next_batch() + s_t7.next_batch() + s_t7.next_batch()  # 42 tasks = 1 exact epoch
    assert sorted(x["id"] for x in epoch1) == list(range(42))
    # Count contiguous runs of same caseid: with t=7 and 6 respondents, must be exactly 6 runs of length 7
    runs_t7: list[tuple[str, int]] = []
    for x in epoch1:
        if runs_t7 and runs_t7[-1][0] == x["caseid"]:
            runs_t7[-1] = (x["caseid"], runs_t7[-1][1] + 1)
        else:
            runs_t7.append((x["caseid"], 1))
    assert len(runs_t7) == 6
    assert all(length == 7 for _, length in runs_t7)

    # 3) t=4 splits each 7-task respondent into chunks of sizes {4, 3} with exact epoch coverage
    s_t4 = CarryOverBatchStream(
        items, batch_size=21, shuffle_rng=np.random.default_rng(4), group_tasks_per_respondent=4
    )
    epoch1_t4 = s_t4.next_batch() + s_t4.next_batch()
    assert sorted(x["id"] for x in epoch1_t4) == list(range(42))
    # Explicit group_keys works on integer row indices identically to dict items
    idx_stream = CarryOverBatchStream(
        list(range(len(items))),
        batch_size=21,
        shuffle_rng=np.random.default_rng(4),
        group_tasks_per_respondent=4,
        group_keys=[x["caseid"] for x in items],
    )
    epoch1_idx = idx_stream.next_batch() + idx_stream.next_batch()
    assert epoch1_idx == [x["id"] for x in epoch1_t4]

    # 4) Fail-fast validations
    with pytest.raises(ValueError, match="group_tasks_per_respondent"):
        CarryOverBatchStream(items, batch_size=4, shuffle_rng=np.random.default_rng(0), group_tasks_per_respondent=0)
    with pytest.raises(TypeError, match="caseid"):
        CarryOverBatchStream(list(range(10)), batch_size=4, shuffle_rng=np.random.default_rng(0), group_tasks_per_respondent=2)
    with pytest.raises(ValueError, match="group_keys length"):
        CarryOverBatchStream(list(range(10)), batch_size=4, shuffle_rng=np.random.default_rng(0), group_tasks_per_respondent=2, group_keys=["a", "b"])
    with pytest.raises(ValueError, match="group_tasks_per_respondent"):
        SingleNConfig(group_tasks_per_respondent=0)

    # 5) Cache directory isolation + end-to-end pipeline run with t=7
    runs_dir = tmp_path / "runs"
    cache_dir = tmp_path / "cache"
    cfg_iid = SingleNConfig(
        n_recruited=25, n_folds=5, seed=0, sampling="stratified_marginal",
        selection_metric="mean_fold_heldout_cosine", lr_schedule="onecycle", learning_rate=1e-4,
        max_epochs=3.0, eval_every_steps=1, group_tasks_per_respondent=1,
        runs_dir=runs_dir, eval_cache_dir=cache_dir,
    )
    cfg_grp = SingleNConfig(
        n_recruited=25, n_folds=5, seed=0, sampling="stratified_marginal",
        selection_metric="mean_fold_heldout_cosine", lr_schedule="onecycle", learning_rate=1e-4,
        max_epochs=3.0, eval_every_steps=1, group_tasks_per_respondent=7,
        runs_dir=runs_dir, eval_cache_dir=cache_dir,
    )
    data_iid = prepare_single_n_data(cfg_iid, show_summary=False)
    data_grp = prepare_single_n_data(cfg_grp, show_summary=False)
    assert "group_tasks_per_respondent" not in data_iid.run_config
    assert data_grp.run_config["group_tasks_per_respondent"] == 7
    assert "_grp7_" in data_grp.run_dir.name
    assert data_iid.run_dir != data_grp.run_dir

    class DummyEncoder:
        def prepare(self, view: dict):
            q_spec = next(iter(view["questions"].values()))
            target = torch.tensor(list(q_spec["target"].values()), dtype=torch.float32)
            return {"ids": [0] * 10}, [{"target": target}]

    class DummyModel:
        def __init__(self, lora_rank: int = 16) -> None:
            self.weight = torch.nn.Parameter(torch.zeros(2, dtype=torch.float32))
            self.encoder = DummyEncoder()
            self.meta = types.SimpleNamespace(lora=lora_rank)
            self.net = types.SimpleNamespace(head=types.SimpleNamespace(temperature=1.0))
            self.training = False
        def trainable_parameters(self): return [self.weight]
        def named_parameters(self): yield "weight", self.weight
        def train(self, mode: bool = True): self.training = bool(mode); return self
        def eval(self): self.training = False; return self
        def forward(self, encs, *, shared_prefix: bool = False):
            return [[self.weight * ((i % 5 - 2) * 0.1 + 0.05) + torch.tensor([0.1, -0.1])] for i, _ in enumerate(encs)]
        def save(self, out_dir: Path, *, extra=None):
            out_dir.mkdir(parents=True, exist_ok=True)
            torch.save({"weight": self.weight.detach().cpu()}, out_dir / "head.pt")

    monkeypatch.setattr(pipeline_mod, "_default_build_kev_model", lambda ckpt, **kw: DummyModel(lora_rank=kw["lora_rank"]))
    monkeypatch.setattr(
        pipeline_mod,
        "predict_probs_grouped",
        lambda m, b, **kw: np.stack(
            [np.clip(0.5 + 0.08 * np.sin(np.arange(len(b["records"])) + float(m.weight[0].detach())), 0.05, 0.95),
             1.0 - np.clip(0.5 + 0.08 * np.sin(np.arange(len(b["records"])) + float(m.weight[0].detach())), 0.05, 0.95)],
            axis=1,
        ).astype(np.float64),
    )

    bundle = load_single_n_model(data_grp, device="cpu", show_progress=False)
    cv_out = train_single_n_cv(data_grp, bundle, show_progress=False, show_live_table=False, show_cv_curves=False)
    score_and_plot_single_n(data_grp, bundle, cv_out, show_progress=False, show_table=False, show_plot=False)
    saved_df = list_saved_runs(runs_dir)
    assert list(saved_df["group_tasks_per_respondent"]) == [7]


def test_evaluate_n0_models_caching_cleanup_and_plot(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Verify evaluate_n0_models scores multiple scales, releases CUDA graphs, caches exactly, and plots cleanly."""
    import types
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import torch

    import src.pipeline as pipeline_mod
    from src.pipeline import KEV_08B_CHECKPOINT, KEV_4B_CHECKPOINT, ModelSpec, evaluate_n0_models
    from src.viz import plot_n0_model_size_comparison

    # Create a tiny valid Experiment 1-format checkpoint so lora_rank=64 path is tested too
    ckpt_pt = tmp_path / "exp1_r64.pt"
    torch.save(
        {
            "trainable": {"weight": torch.tensor([0.3, -0.3], dtype=torch.float32)},
            "best": {"step": 500, "value": 0.01},
        },
        ckpt_pt,
    )

    spec_08b_ots = ModelSpec(
        name="kev-0.8b",
        kev_base_checkpoint=KEV_08B_CHECKPOINT,
        lora_rank=16,
    )
    spec_08b_exp1 = ModelSpec(
        name="kev-0.8b-exp1-row5",
        kev_base_checkpoint=KEV_08B_CHECKPOINT,
        lora_rank=64,
        init_weights_pt=ckpt_pt,
        init_model_slug="exp1-row5",
        init_model_label="Exp 1 choice-trained",
    )
    spec_4b_ots = ModelSpec(
        name="kev-4b",
        kev_base_checkpoint=KEV_4B_CHECKPOINT,
        lora_rank=16,
    )

    build_calls: list[str] = []
    released_graphs: list[int] = []

    class DummyKev(torch.nn.Module):
        def __init__(self, ckpt: str, lora_rank: int) -> None:
            super().__init__()
            self.ckpt = ckpt
            self.weight = torch.nn.Parameter(torch.zeros(2, dtype=torch.float32))
            self.meta = types.SimpleNamespace(lora=lora_rank)
            self.net = types.SimpleNamespace(head=types.SimpleNamespace(temperature=1.0), graphs="mock_graphs")

    def fake_build(ckpt: str, *, device: str, lora_rank: int, weights_dtype: str) -> DummyKev:
        build_calls.append(f"{ckpt}:{lora_rank}")
        return DummyKev(ckpt, lora_rank)

    def fake_release(model: DummyKev) -> None:
        released_graphs.append(model.meta.lora)
        model.net.graphs = None

    def fake_predict(model: DummyKev, bundle: dict, *, show_progress: bool = False):
        n_tasks = len(bundle["records"])
        shift = 0.06 if model.meta.lora == 64 else (0.04 if "4b" in model.ckpt else 0.02)
        p0 = np.clip(0.55 + shift * np.sin(np.arange(n_tasks) * 0.37) + 0.05 * float(model.weight[0].detach()), 0.05, 0.95)
        return np.stack([p0, 1.0 - p0], axis=1).astype(np.float64)

    monkeypatch.setattr(pipeline_mod, "_default_build_kev_model", fake_build)
    monkeypatch.setattr(pipeline_mod, "release_cuda_graphs", fake_release)
    monkeypatch.setattr(pipeline_mod, "predict_probs_grouped", fake_predict)

    cache_dir = tmp_path / "eval_cache"
    models = [spec_08b_ots, spec_08b_exp1, spec_4b_ots]

    # First pass computes all 3 models, caches each, and releases graphs after every model
    res1 = evaluate_n0_models(models, device="cpu", eval_cache_dir=cache_dir, show_progress=False)
    assert len(build_calls) == 3
    assert released_graphs == [16, 64, 16]
    assert list(res1.summary_df["from_cache"]) == [False, False, False]
    assert list(res1.summary_df["model_size"]) == ["KEV-0.8B", "KEV-0.8B", "KEV-4B"]
    assert list(res1.summary_df["regime"]) == ["Off-the-shelf", "Exp 1 choice-trained", "Off-the-shelf"]
    assert np.isnan(res1.summary_df.loc[0, "mse_pct_vs_ots"])
    assert np.isfinite(res1.summary_df.loc[1, "mse_pct_vs_ots"])
    assert np.isfinite(res1.summary_df.loc[1, "ce_pct_vs_ots"])
    assert np.all(np.isfinite(res1.summary_df["full_mse"]))
    assert np.all(np.isfinite(res1.summary_df["full_cosine"]))
    assert np.all(np.isfinite(res1.summary_df["ce_nats"]))

    # Second pass hits disk cache for all 3 models without calling fake_build or touching CUDA
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    res2 = evaluate_n0_models(models, device="cuda", eval_cache_dir=cache_dir, show_progress=False)
    assert len(build_calls) == 3
    assert list(res2.summary_df["from_cache"]) == [True, True, True]
    for name in res1.probs_by_model:
        np.testing.assert_allclose(res1.probs_by_model[name], res2.probs_by_model[name], atol=1e-12)

    # Plot renders cleanly with valid Axes
    fig = plot_n0_model_size_comparison(res2.summary_df)
    assert len(fig.axes) == 3
    plt.close(fig)

    # Explicit empty persona_cols=[] (no-persona ablation) packs all 288 unique profiles under one
    # empty state and uses a distinct content-addressed cache key without colliding with full personas.
    seen_bundles: list[dict] = []

    def fake_predict_capture(model: DummyKev, bundle: dict, *, show_progress: bool = False):
        seen_bundles.append(bundle)
        return fake_predict(model, bundle, show_progress=show_progress)

    monkeypatch.setattr(pipeline_mod, "predict_probs_grouped", fake_predict_capture)
    res_nop = evaluate_n0_models(
        [spec_08b_ots],
        persona_cols=[],
        device="cpu",
        eval_cache_dir=cache_dir,
        show_progress=False,
    )
    assert list(res_nop.summary_df["from_cache"]) == [False]
    assert len(seen_bundles) == 1
    assert len(seen_bundles[0]["packed_views"]) == 1
    assert seen_bundles[0]["packed_views"][0]["state"] == ""
    assert len(seen_bundles[0]["packed_views"][0]["questions"]) == 288
    res_nop_cached = evaluate_n0_models(
        [spec_08b_ots],
        persona_cols=[],
        device="cuda",
        eval_cache_dir=cache_dir,
        show_progress=False,
    )
    assert list(res_nop_cached.summary_df["from_cache"]) == [True]

    # Fail-fast on empty or duplicate models
    with pytest.raises(ValueError, match="non-empty"):
        evaluate_n0_models([], device="cpu", eval_cache_dir=cache_dir)
    with pytest.raises(ValueError, match="Duplicate model name"):
        evaluate_n0_models([spec_08b_ots, spec_08b_ots], device="cpu", eval_cache_dir=cache_dir)


def test_vaccines_2020_design_parity_and_three_persona_regimes(tmp_path: Path) -> None:
    """Verify Vaccines 2020 3-option OLS parity with Study 1 (<1e-12), 3 persona regimes, and identical splits."""
    from data.base import build_long_records, make_view
    from data.vaccines2020 import (
        VACCINES_2020_ALL_PERSONA_COLS,
        VACCINES_2020_SHARED_PERSONA_COLS,
        load_vaccines2020_df,
    )
    from src.ols import (
        build_vaccines_2020_design,
        compute_subset_partworth_metrics,
        evaluate_split_metrics,
        fit_ols_slopes,
        task_probs_to_ols_outcomes,
    )
    from src.pipeline import SingleNConfig, prepare_single_n_data

    raw_df = load_vaccines2020_df()
    vax_df = raw_df[raw_df["v"] == "vax_choice"].reset_index(drop=True)
    design = build_vaccines_2020_design(vax_df)
    assert design.dataset_name == "vaccines_2020"
    assert design.rows_per_task == 2
    assert design.num_options == 3
    assert design.num_tasks == len(vax_df) == 9_855
    assert design.design_matrix.shape == (2 * 9_855, 12)

    # Exact parity against Study 1's saved human OLS AMCEs
    s1_betas_csv = (
        EXP2_DIR.parents[2]
        / "papers"
        / "sim-respondents"
        / "runs-rorqual"
        / "kev-0.8b"
        / "row5_full_berke_wu_ce_oracle"
        / "test_best"
        / "betas.csv"
    )
    if s1_betas_csv.is_file():
        b_df = pd.read_csv(s1_betas_csv)
        b_cov = b_df[b_df["validator"] == "covid"].reset_index(drop=True)
        assert list(design.slope_names) == list(b_cov["term"])
        human_slopes = fit_ols_slopes(design.design_matrix, design.human_outcomes)
        np.testing.assert_allclose(
            human_slopes, b_cov["human_pop_beta"].to_numpy(dtype=np.float64), atol=1e-12, rtol=0.0
        )

    # All 3 persona regimes recruit the exact same S_n and 5 folds with distinct run dirs
    datas = {}
    for regime, expected_cols in (
        ("none", ()),
        ("shared", VACCINES_2020_SHARED_PERSONA_COLS),
        ("all", VACCINES_2020_ALL_PERSONA_COLS),
    ):
        cfg = SingleNConfig(
            dataset="vaccines_2020",
            persona_regime=regime,
            n_recruited=25,
            seed=0,
            n_folds=5,
            sampling="stratified_marginal",
            max_epochs=10,
            eval_every_steps=1,
            selection_metric="mean_fold_heldout_cosine",
            lr_schedule="onecycle",
            group_tasks_per_respondent=5,
            runs_dir=tmp_path / "runs",
            eval_cache_dir=tmp_path / "cache",
        )
        d = prepare_single_n_data(cfg, show_summary=False)
        assert tuple(d.persona_cols) == expected_cols
        assert d.design.num_options == 3
        datas[regime] = d

    assert datas["none"].split.recruited_ids == datas["shared"].split.recruited_ids == datas["all"].split.recruited_ids
    assert (
        datas["none"].split.fold_val_id_sets
        == datas["shared"].split.fold_val_id_sets
        == datas["all"].split.fold_val_id_sets
    )
    assert len({datas[r].run_dir for r in ("none", "shared", "all")}) == 3

    # Verify prompt state strings on respondent 0 across all 3 regimes
    rec_none = build_long_records(vax_df.head(1), persona_cols=[], include_country=False, year="covid")[0]
    rec_shared = build_long_records(
        vax_df.head(1), persona_cols=list(VACCINES_2020_SHARED_PERSONA_COLS), include_country=False, year="covid"
    )[0]
    rec_all = build_long_records(
        vax_df.head(1), persona_cols=list(VACCINES_2020_ALL_PERSONA_COLS), include_country=False, year="covid"
    )[0]
    assert make_view(rec_none)["state"] == ""
    assert len(make_view(rec_shared)["state"].splitlines()) == 7
    assert len(make_view(rec_all)["state"].splitlines()) > 7

    # 3-option probability conversion, subset metrics, split evaluation, and fail-fast on wrong arity
    rng = np.random.default_rng(7)
    probs_3 = rng.dirichlet([1.0, 1.0, 1.0], size=len(vax_df))
    ols_y = task_probs_to_ols_outcomes(probs_3, design)
    assert ols_y.shape == (2 * len(vax_df),)
    np.testing.assert_allclose(ols_y[:2], probs_3[0, :2])
    fold0_idx = np.flatnonzero(vax_df["CASEID"].astype(str).isin(datas["shared"].split.fold_val_id_sets[0]).to_numpy())
    f_mse, f_cos = compute_subset_partworth_metrics(design, fold0_idx, probs_3[fold0_idx])
    assert np.isfinite(f_mse) and -1.0 <= f_cos <= 1.0
    split_m = evaluate_split_metrics(design, vax_df, datas["shared"].recruited_ids, probs_3)
    assert np.isfinite(split_m["full_model_mse"]) and np.isfinite(split_m["hybrid_mse"])
    assert np.isfinite(split_m["heldout_model_ce_nats"])

    with pytest.raises(ValueError, match="expected task_probabilities shape"):
        task_probs_to_ols_outcomes(probs_3[:, :2], design)


def test_vaccines_2020_four_block_kfold_pipeline_and_reload(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Run all 4 pipeline blocks end-to-end on CPU for Vaccines 2020 (3-option) and verify disk reload."""
    import types
    import torch
    import src.pipeline as pipeline_mod
    from src.pipeline import (
        SingleNConfig,
        load_single_n_model,
        prepare_single_n_data,
        score_and_plot_single_n,
        train_single_n_cv,
    )

    class DummyEncoder:
        def prepare(self, view: dict):
            q_spec = next(iter(view["questions"].values()))
            target = torch.tensor(list(q_spec["target"].values()), dtype=torch.float64)
            state_len = len(view["state"])
            return {"ids": [1, 2, 3], "state_len": state_len}, [{"target": target}]

    class DummyKev3Opt(torch.nn.Module):
        def __init__(self, lora_rank: int) -> None:
            super().__init__()
            self.w = torch.nn.Parameter(torch.tensor([0.2, -0.1, 0.0], dtype=torch.float32))
            self.meta = types.SimpleNamespace(lora=lora_rank)
            self.net = types.SimpleNamespace(head=types.SimpleNamespace(temperature=1.0), graphs=None)
            self.encoder = DummyEncoder()

        def trainable_parameters(self):
            return [self.w]

        def forward(self, encs: list[dict], shared_prefix: bool = False):
            out = []
            for idx, enc in enumerate(encs):
                shift = 0.05 * ((idx % 5) - 2) + 0.001 * float(enc["state_len"])
                logits = self.w + torch.tensor([shift, -shift, 0.0], dtype=torch.float32)
                out.append([logits])
            return out

        def save(self, path: Path, extra: dict | None = None) -> None:
            Path(path).mkdir(parents=True, exist_ok=True)
            (Path(path) / "dummy.txt").write_text("ok", encoding="utf-8")

    def fake_build(ckpt: str, *, device: str, lora_rank: int, weights_dtype: str) -> DummyKev3Opt:
        return DummyKev3Opt(lora_rank)

    seen_bundles: list[dict] = []

    def fake_predict(model: DummyKev3Opt, bundle: dict, *, show_progress: bool = False):
        seen_bundles.append(bundle)
        n_tasks = len(bundle["records"])
        w_np = model.w.detach().cpu().numpy().astype(np.float64)
        base = np.stack(
            [
                w_np[0] + 0.3 * np.sin(np.arange(n_tasks) * 0.13),
                w_np[1] + 0.3 * np.cos(np.arange(n_tasks) * 0.17),
                np.full(n_tasks, w_np[2], dtype=np.float64),
            ],
            axis=1,
        )
        ex = np.exp(base - base.max(axis=1, keepdims=True))
        return ex / ex.sum(axis=1, keepdims=True)

    monkeypatch.setattr(pipeline_mod, "_default_build_kev_model", fake_build)
    monkeypatch.setattr(pipeline_mod, "predict_probs_grouped", fake_predict)

    runs_dir = tmp_path / "runs"
    cache_dir = tmp_path / "cache"

    for regime in ("none", "shared"):
        cfg = SingleNConfig(
            dataset="vaccines_2020",
            persona_regime=regime,
            model="kev-0.8b",
            n_recruited=25,
            seed=0,
            n_folds=5,
            sampling="stratified_marginal",
            max_epochs=2,
            eval_every_steps=2,
            selection_metric="mean_fold_heldout_cosine",
            refit_steps_mode="raw_steps",
            learning_rate=1e-2,
            lr_schedule="onecycle",
            onecycle_pct_start=0.25,
            batch_size=32,
            micro_batch_size=16,
            eval_batch_size=32,
            group_tasks_per_respondent=5,
            track_full_sample_mse_every_eval=(regime == "shared"),
            runs_dir=runs_dir,
            eval_cache_dir=cache_dir,
            retrain=True,
        )
        data = prepare_single_n_data(cfg, show_summary=False)
        bundle = load_single_n_model(data, device="cpu", show_progress=False)
        assert bundle.step0_probs.shape == (9_855, 3)
        if regime == "none":
            assert len(seen_bundles[-1]["packed_views"]) == 1
            assert seen_bundles[-1]["packed_views"][0]["state"] == ""

        cv_out = train_single_n_cv(
            data, bundle, show_progress=False, show_live_table=False, show_cv_curves=False
        )
        if regime == "shared":
            assert {"full_sample_mse", "pooled_full_sample_mse"}.issubset(cv_out.cv_df.columns)
            assert np.all(np.isfinite(cv_out.cv_df["full_sample_mse"]))
            assert np.all(np.isfinite(cv_out.cv_df["pooled_full_sample_mse"]))
            assert "_fullmse_" in data.run_dir.name
        res = score_and_plot_single_n(
            data, bundle, cv_out, show_progress=False, show_table=False, show_plot=False
        )
        assert res.fold_probs.shape == (5, 9_855, 3)
        assert res.pooled_probs.shape == (9_855, 3)
        assert res.retrained_probs.shape == (9_855, 3)
        assert np.all(np.isfinite(res.comparison_df["full_sample_mse"]))
        assert np.all(np.isfinite(res.comparison_df["hybrid_mse"]))

        # Reload saved run with retrain=False and CUDA disabled (no model load needed)
        monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
        cfg_reload = SingleNConfig(
            dataset="vaccines_2020",
            persona_regime=regime,
            model="kev-0.8b",
            n_recruited=25,
            seed=0,
            n_folds=5,
            sampling="stratified_marginal",
            max_epochs=2,
            eval_every_steps=2,
            selection_metric="mean_fold_heldout_cosine",
            refit_steps_mode="raw_steps",
            learning_rate=1e-2,
            lr_schedule="onecycle",
            onecycle_pct_start=0.25,
            batch_size=32,
            micro_batch_size=16,
            eval_batch_size=32,
            group_tasks_per_respondent=5,
            track_full_sample_mse_every_eval=(regime == "shared"),
            runs_dir=runs_dir,
            eval_cache_dir=cache_dir,
            retrain=False,
        )
        data_re = prepare_single_n_data(cfg_reload, show_summary=False)
        assert not data_re.should_train
        bundle_re = load_single_n_model(data_re, device="cuda", show_progress=False)
        assert bundle_re.kev is None and bundle_re.step0_from_cache
        cv_re = train_single_n_cv(
            data_re, bundle_re, show_progress=False, show_live_table=False, show_cv_curves=False
        )
        res_re = score_and_plot_single_n(
            data_re, bundle_re, cv_re, show_progress=False, show_table=False, show_plot=False
        )
        np.testing.assert_allclose(res_re.retrained_probs, res.retrained_probs, atol=1e-12)
        np.testing.assert_allclose(res_re.fold_probs, res.fold_probs, atol=1e-12)

