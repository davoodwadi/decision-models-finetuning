"""Fail-fast unit tests for the simplified Experiment 2 pipeline (`exp2/data/` + `exp2/src/ols.py`)."""

from __future__ import annotations

import math
from pathlib import Path
import sys

import numpy as np
import pandas as pd
import pytest
import statsmodels.api as sm

# Keep `exp2/` ahead of `code/` on sys.path so `import data.*` always resolves to `exp2/data/`
EXP2_DIR = Path(__file__).resolve().parents[1]
V2_SRC_DIR = EXP2_DIR.parent / "src"
if str(EXP2_DIR) not in sys.path:
    sys.path.insert(0, str(EXP2_DIR))
if str(V2_SRC_DIR) not in sys.path:
    sys.path.append(str(V2_SRC_DIR))

from data.base import CODE_DIR, build_long_records, group_records_by_state, make_view  # noqa: E402
from data.covid import COVID_PARQUET_PATH, load_covid_df  # noqa: E402
from data.kreps2021 import KREPS2021_PARQUET_PATH, load_kreps2021_df  # noqa: E402
from data.persona_spec import DEFAULT_SPEC_PATH, load_persona_spec  # noqa: E402
from src.ols import (  # noqa: E402
    VACCINES_2020_ATTRIBUTES,
    VACCINES_2021_ATTRIBUTES,
    attach_predictions_df,
    build_vaccines_2020_design,
    build_vaccines_2021_design,
    evaluate_replacement,
    fit_ols_slopes,
    interpolate_effective_human_n,
    normalize_partworths,
    partworth_table,
    task_probs_to_ols_outcomes,
)


@pytest.fixture(scope="module")
def vaccines_2021_df() -> pd.DataFrame:
    raw_df = load_kreps2021_df()
    return raw_df.loc[raw_df["v"] == "vax_bin"].reset_index(drop=True)


@pytest.fixture(scope="module")
def vaccines_2020_df() -> pd.DataFrame:
    raw_df = load_covid_df()
    return raw_df.loc[raw_df["v"] == "vax_choice"].reset_index(drop=True)


def test_data_snapshot_isolated_inside_exp2() -> None:
    """Verify every data module and file path resolves strictly inside `exp2/data/`, never live `code/data/`."""
    import data
    import data.base
    import data.covid
    import data.kreps2021
    import data.persona_spec

    expected_data_root = (EXP2_DIR / "data").resolve()
    for path in (DEFAULT_SPEC_PATH, KREPS2021_PARQUET_PATH, COVID_PARQUET_PATH):
        assert path.resolve().is_relative_to(expected_data_root), f"{path} is outside {expected_data_root}"
        assert path.exists(), f"Missing frozen data file: {path}"
    for module in (data, data.base, data.persona_spec, data.kreps2021, data.covid):
        module_path = Path(module.__file__).resolve()
        assert module_path.is_relative_to(expected_data_root), f"{module.__name__} loaded from {module_path}"


def test_datasets_and_canonical_personas(
    vaccines_2021_df: pd.DataFrame,
    vaccines_2020_df: pd.DataFrame,
) -> None:
    """Verify exact panel dimensions and canonical `persona_spec.yaml` columns on both datasets."""
    assert len(vaccines_2021_df) == 1_096 * 7
    assert vaccines_2021_df["CASEID"].nunique() == 1_096
    assert (vaccines_2021_df.groupby("CASEID").size() == 7).all()

    assert len(vaccines_2020_df) == 1_971 * 5
    assert vaccines_2020_df["CASEID"].nunique() == 1_971
    assert (vaccines_2020_df.groupby("CASEID").size() == 5).all()

    persona_specs = load_persona_spec()
    persona_cols_2021 = [col for col in persona_specs if col in vaccines_2021_df.columns and col != "country"]
    persona_cols_2020 = [col for col in persona_specs if col in vaccines_2020_df.columns and col != "country"]
    assert len(persona_cols_2021) == 23
    assert len(persona_cols_2020) == 16
    assert "country" in vaccines_2021_df.columns and "country" in vaccines_2020_df.columns


def test_ols_matches_statsmodels_and_option_a_invariants(
    vaccines_2021_df: pd.DataFrame,
    vaccines_2020_df: pd.DataFrame,
) -> None:
    """Verify exact numpy vs. statsmodels OLS parity and Option A zero-sum / unit-mean-range invariants."""
    dataset_configs = (
        (vaccines_2021_df, build_vaccines_2021_design, VACCINES_2021_ATTRIBUTES, 11, 16),
        (vaccines_2020_df, build_vaccines_2020_design, VACCINES_2020_ATTRIBUTES, 11, 18),
    )
    for choice_df, build_design, attributes, expected_slopes, expected_levels in dataset_configs:
        design = build_design(choice_df)
        assert design.design_matrix.shape[1] == 1 + expected_slopes

        # Numpy lstsq solver must match statsmodels OLS to machine precision
        numpy_slopes = fit_ols_slopes(design.design_matrix, design.human_outcomes)
        statsmodels_slopes = sm.OLS(design.human_outcomes, design.design_matrix).fit().params[1:]
        np.testing.assert_allclose(numpy_slopes, statsmodels_slopes, rtol=1e-10, atol=1e-12)

        # Option A invariants: every attribute sums to 0, and mean attribute range equals 1
        normalized = normalize_partworths(numpy_slopes, attributes)
        assert normalized.shape == (expected_levels,)
        cursor = 0
        attribute_ranges = []
        for attr in attributes:
            attribute_block = normalized[cursor : cursor + attr.num_levels]
            cursor += attr.num_levels
            assert abs(float(attribute_block.sum())) < 1e-12
            attribute_ranges.append(float(attribute_block.max() - attribute_block.min()))
        assert abs(float(np.mean(attribute_ranges)) - 1.0) < 1e-12

        # Converting ground-truth one_hot vectors through task_probs_to_ols_outcomes must recover human_outcomes
        human_one_hot_matrix = np.stack(choice_df["one_hot"].to_numpy())
        np.testing.assert_allclose(
            task_probs_to_ols_outcomes(human_one_hot_matrix, design),
            design.human_outcomes,
            atol=1e-15,
        )


def test_vaccines_2020_human_partworths_match_v2_normalized_partworths(
    vaccines_2020_df: pd.DataFrame,
) -> None:
    """Verify exact numerical consistency between exp2's Vaccines 2020 OLS and v2's `normalized_partworths.py`."""
    import normalized_partworths as v2_partworths

    design = build_vaccines_2020_design(vaccines_2020_df)
    exp2_table = partworth_table(design, design.human_outcomes)

    raw_slopes = fit_ols_slopes(design.design_matrix, design.human_outcomes)
    v2_covid_spec = v2_partworths.DATASET_SPECS["covid"]["covid"]
    raw_terms = [
        raw_term
        for attr_spec in v2_covid_spec.values()
        for raw_term, _ in attr_spec.non_ref_levels
    ]
    v2_input_df = pd.DataFrame(
        {
            "model": "covid",
            "human_pop_beta": raw_slopes,
            "model_pop_beta": raw_slopes,
        },
        index=raw_terms,
    )
    v2_reference_df = v2_partworths.normalized_partworths_df(v2_input_df, "covid")
    np.testing.assert_allclose(
        exp2_table["human_partworth"].to_numpy(),
        v2_reference_df["human_pop_beta"].to_numpy(),
        rtol=1e-12,
        atol=1e-12,
    )


def test_evaluate_replacement_and_attach_predictions(vaccines_2021_df: pd.DataFrame) -> None:
    """Verify replacement identities, fail-fast checks, prediction attachment, and effective-n interpolation."""
    design = build_vaccines_2021_design(vaccines_2021_df)
    sorted_ids = sorted(vaccines_2021_df["CASEID"].unique().tolist())
    recruited_n50 = set(np.random.default_rng(0).permutation(sorted_ids)[:50].tolist())

    # A perfect oracle model must yield 0.0 hybrid and heldout/full model MSE for any n
    oracle_metrics = evaluate_replacement(design, recruited_n50, design.human_outcomes.copy())
    assert oracle_metrics["num_recruited"] == 50.0
    assert oracle_metrics["num_unrecruited"] == float(len(sorted_ids) - 50)
    assert oracle_metrics["hybrid_mse"] == pytest.approx(0.0, abs=1e-15)
    assert oracle_metrics["heldout_model_mse"] == pytest.approx(0.0, abs=1e-15)
    assert oracle_metrics["full_model_mse"] == pytest.approx(0.0, abs=1e-15)
    assert oracle_metrics["human_only_mse"] > 0.0

    # At n=0, hybrid_mse equals full_model_mse, and human_only_mse is undefined (NaN)
    rng = np.random.default_rng(7)
    noisy_outcomes = np.clip(
        design.human_outcomes + rng.normal(0.0, 0.25, size=len(design.human_outcomes)), 0.01, 0.99
    )
    metrics_n0 = evaluate_replacement(design, set(), noisy_outcomes)
    assert math.isnan(metrics_n0["human_only_mse"])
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

    # Effective-n interpolation checks (exact interior match + NaN outside bounds)
    mock_human_curve = pd.DataFrame({"num_recruited": [5, 25, 100, 300], "mean_mse": [0.40, 0.20, 0.10, 0.02]})
    effective_n, saving_pct = interpolate_effective_human_n(
        target_mse=0.10, num_recruited=25, human_baseline_curve=mock_human_curve
    )
    assert effective_n == pytest.approx(100.0)
    assert saving_pct == pytest.approx(75.0)
    oob_n, oob_pct = interpolate_effective_human_n(
        target_mse=0.005, num_recruited=25, human_baseline_curve=mock_human_curve
    )
    assert math.isnan(oob_n) and math.isnan(oob_pct)


def test_data_base_records_grouping_and_strict_kev_encoding(
    vaccines_2021_df: pd.DataFrame,
    vaccines_2020_df: pd.DataFrame,
) -> None:
    """Verify `exp2/data/base.py` records, state grouping, and strict KEV encoding across all persona attributes."""
    if str(CODE_DIR) not in sys.path:
        sys.path.append(str(CODE_DIR))
    from models.kev_pointer import KevEncoder

    encoder = KevEncoder.for_base("jaredpalmer/kev-0.8b")
    persona_specs = load_persona_spec()

    for dataset_label, choice_df, tasks_per_respondent in (
        ("vaccines_2021", vaccines_2021_df, 7),
        ("vaccines_2020", vaccines_2020_df, 5),
    ):
        # Take the first 3 respondents and use all canonical persona columns present in the dataset
        first_three_ids = choice_df["CASEID"].drop_duplicates().iloc[:3]
        sample_df = choice_df.loc[choice_df["CASEID"].isin(first_three_ids)].reset_index(drop=True)
        persona_cols = [col for col in persona_specs if col in sample_df.columns and col != "country"]

        records = build_long_records(sample_df, persona_cols=persona_cols, include_country=False)
        assert len(records) == 3 * tasks_per_respondent

        grouped_bundle = group_records_by_state(records, name=f"test_{dataset_label}")
        assert len(grouped_bundle["records"]) == len(sample_df)
        assert len(grouped_bundle["packed_views"]) <= 3

        # Every packed view must tokenize cleanly under strict=True (zero truncation)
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

    # Simulate `_offload_proj` emptying `linear_layer.weight.data`
    linear_layer.weight.data = torch.empty(0, dtype=torch.bfloat16)
    assert effective_weight.shape == (4, 8)
    assert torch.equal(effective_weight, expected_weight)


def test_eval_cache_probs_and_df_roundtrip_and_invalidation(tmp_path: Path) -> None:
    """Verify hit/miss, force_recompute, key-change invalidation, and tampered-metadata fail-fast."""
    import json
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

    # First call computes & writes; second call hits cache without invoking compute_fn
    probs_1, hit_1 = load_or_compute_probs("test_probs", key, compute_probs, cache_dir=tmp_path, verbose=False)
    probs_2, hit_2 = load_or_compute_probs("test_probs", key, compute_probs, cache_dir=tmp_path, verbose=False)
    assert not hit_1 and hit_2 and call_count == 1
    np.testing.assert_array_equal(probs_1, expected_probs)
    np.testing.assert_array_equal(probs_2, expected_probs)

    # force_recompute bypasses existing cache
    _, hit_3 = load_or_compute_probs(
        "test_probs", key, compute_probs, cache_dir=tmp_path, force_recompute=True, verbose=False
    )
    assert not hit_3 and call_count == 2

    # Tampered sidecar metadata must fail fast with ValueError
    meta_files = list(tmp_path.glob("test_probs_*.meta.json"))
    assert len(meta_files) == 1
    meta_files[0].write_text(json.dumps({"key": {"corrupted": True}}), encoding="utf-8")
    with pytest.raises(ValueError, match="Cache key mismatch"):
        load_or_compute_probs("test_probs", key, compute_probs, cache_dir=tmp_path, verbose=False)

    # DataFrame cache round-trip (miss then hit)
    df_calls = 0
    expected_df = pd.DataFrame({"num_recruited": [5, 25], "mean_mse": [0.4, 0.15]})

    def compute_df() -> pd.DataFrame:
        nonlocal df_calls
        df_calls += 1
        return expected_df.copy()

    df_1, df_hit_1 = load_or_compute_df("test_curve", {"n_grid": [5, 25]}, compute_df, cache_dir=tmp_path, verbose=False)
    df_2, df_hit_2 = load_or_compute_df("test_curve", {"n_grid": [5, 25]}, compute_df, cache_dir=tmp_path, verbose=False)
    assert not df_hit_1 and df_hit_2 and df_calls == 1
    pd.testing.assert_frame_equal(df_1, expected_df)
    pd.testing.assert_frame_equal(df_2, expected_df)


def test_synchronized_kfold_matches_independent_fold_models_bit_for_bit() -> None:
    """Audit `train_synchronized_kfold` for zero cross-fold leakage or optimizer-state corruption.

    Runs `train_synchronized_kfold` on a single shared synthetic model swapped across K=3 folds and
    asserts bit-for-bit weight equality (`torch.equal`) and exact pooled OOF CE agreement against
    training K completely independent models and AdamW optimizers from scratch.
    """
    import torch
    from src.training import (
        _infinite_shuffled_batches,
        compute_adjusted_refit_steps,
        evaluate_binary_items_ce,
        restore_trainable_weights,
        run_single_optimizer_step,
        snapshot_trainable_weights,
        train_full_sample_refit,
        train_synchronized_kfold,
    )

    class SyntheticBinaryModel(torch.nn.Module):
        def __init__(self, dim: int = 6):
            super().__init__()
            self.linear = torch.nn.Linear(dim, 2, bias=True)

        def trainable_parameters(self):
            return [p for p in self.parameters() if p.requires_grad]

        def forward(self, encs: list[dict], shared_prefix: bool = True):
            feats = torch.stack([e["x"] for e in encs], dim=0)
            logits = self.linear(feats)
            return [[logits[i]] for i in range(len(encs))]

    # Build 15 synthetic respondents x 2 tasks = 30 binary items across 3 folds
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

    # 1. Run synchronized step-interleaved K-fold on the single shared model
    sync_res = train_synchronized_kfold(
        shared_model,
        init_weights,
        items,
        fold_val_sets,
        learning_rate=2e-2,
        weight_decay=0.01,
        batch_size=8,
        micro_batch_size=3,  # non-divisible micro-batch size exercises exact accumulation math
        eval_batch_size=4,
        eval_every_steps=2,
        max_steps=6,
        patience_evals=None,
        grad_clip_norm=1.0,
        train_shuffle_seed=42,
        show_progress=False,
    )

    # 2. Reference: train K=3 completely independent models + AdamW optimizers with identical batches
    for k, val_ids in enumerate(fold_val_sets):
        ind_model = SyntheticBinaryModel()
        restore_trainable_weights(ind_model, init_weights)
        ind_opt = torch.optim.AdamW(ind_model.trainable_parameters(), lr=2e-2, weight_decay=0.01)
        train_slice = [it for it in items if it["caseid"] not in val_ids]
        val_slice = [it for it in items if it["caseid"] in val_ids]
        batch_gen = _infinite_shuffled_batches(train_slice, batch_size=8, base_seed=42 + 1000 * k)

        for step in range(1, 7):
            ind_model.train()
            _, batch_items = next(batch_gen)
            run_single_optimizer_step(ind_model, ind_opt, batch_items, micro_batch_size=3, grad_clip_norm=1.0)
            if step in (2, 4, 6):
                ref_val_ce = evaluate_binary_items_ce(ind_model, val_slice, batch_size=4)
                sync_val_ce = float(
                    sync_res.pooled_history_df.loc[
                        sync_res.pooled_history_df["optimizer_steps"] == step, f"fold_{k}_val_ce"
                    ].iloc[0]
                )
                assert ref_val_ce == pytest.approx(sync_val_ce, rel=0.0, abs=1e-12)

        ind_final = snapshot_trainable_weights(ind_model)
        for ref_t, sync_t in zip(ind_final, sync_res.fold_last_weights[k], strict=True):
            assert torch.equal(ref_t, sync_t), f"Fold {k} diverged between independent and synchronized K-fold!"

    # 3. Verify compute_adjusted_refit_steps and train_full_sample_refit
    assert compute_adjusted_refit_steps(0, 28, 35, batch_size=32) == 0
    assert compute_adjusted_refit_steps(5, 28, 35, batch_size=32) == 5
    assert compute_adjusted_refit_steps(100, 2800, 3500, batch_size=32) == 125

    refit_w0, refit_h0 = train_full_sample_refit(
        shared_model, init_weights, items, refit_steps=0, learning_rate=2e-2,
        weight_decay=0.01, batch_size=8, micro_batch_size=3, grad_clip_norm=1.0,
        train_shuffle_seed=42, show_progress=False,
    )
    assert len(refit_h0) == 0
    for a, b in zip(init_weights, refit_w0, strict=True):
        assert torch.equal(a, b)

    ce_before = evaluate_binary_items_ce(shared_model, items, batch_size=8)
    refit_w, refit_hist = train_full_sample_refit(
        shared_model, init_weights, items, refit_steps=10, learning_rate=5e-2,
        weight_decay=0.01, batch_size=8, micro_batch_size=3, grad_clip_norm=1.0,
        train_shuffle_seed=42, show_progress=False,
    )
    restore_trainable_weights(shared_model, refit_w)
    ce_after = evaluate_binary_items_ce(shared_model, items, batch_size=8)
    assert len(refit_hist) == 10 and ce_after < ce_before


def test_paired_split_metrics_diagnostics_and_per_component_reuse(
    vaccines_2021_df: pd.DataFrame,
    tmp_path: Path,
) -> None:
    """Verify paired metrics (`evaluate_split_metrics`), diagnostic tables, and Part A/B disk reuse."""
    from src.cache import (
        KFOLD_MATCH_FIELDS,
        canonical_kfold_dir,
        load_reusable_kfold_part_a,
        load_reusable_refit_part_b,
        save_kfold_part_a,
        save_refit_part_b,
    )
    from src.diagnostics import compare_calibration_table, compare_partworths_table, compare_regimes_table
    from src.ols import evaluate_split_metrics, raw_slope_table

    design = build_vaccines_2021_design(vaccines_2021_df)
    sorted_ids = sorted(vaccines_2021_df["CASEID"].unique().tolist())
    recruited_ids = set(sorted_ids[:50])
    unrecruited_ids = set(sorted_ids[50:])

    # Oracle probabilities must give exact 0.0 hybrid, heldout, recruited, and full model MSE
    oracle_probs = np.stack(vaccines_2021_df["one_hot"].to_numpy()).astype(np.float64)
    oracle_metrics = evaluate_split_metrics(design, vaccines_2021_df, recruited_ids, oracle_probs)
    assert oracle_metrics["hybrid_mse"] == pytest.approx(0.0, abs=1e-15)
    assert oracle_metrics["heldout_model_mse"] == pytest.approx(0.0, abs=1e-15)
    assert oracle_metrics["recruited_model_mse"] == pytest.approx(0.0, abs=1e-15)
    assert oracle_metrics["full_model_mse"] == pytest.approx(0.0, abs=1e-15)
    assert oracle_metrics["human_only_mse"] > 0.0

    # Raw slope table and diagnostic tables run cleanly and agree on dimensions
    raw_df = raw_slope_table(design, design.human_outcomes, design.human_outcomes)
    assert len(raw_df) == 16 and np.allclose(raw_df["model_minus_human"].to_numpy(), 0.0, atol=1e-15)

    probs_by_regime = {"Oracle": oracle_probs}
    reg_df = compare_regimes_table(design, vaccines_2021_df, recruited_ids, probs_by_regime)
    pw_norm = compare_partworths_table(design, probs_by_regime, normalize=True, recruited_ids=recruited_ids)
    pw_raw = compare_partworths_table(design, probs_by_regime, normalize=False, recruited_ids=recruited_ids)
    cal_df = compare_calibration_table(vaccines_2021_df, unrecruited_ids, probs_by_regime)
    assert len(reg_df) == 1 and len(pw_norm) == 16 and len(pw_raw) == 16 and cal_df["binary_accuracy"].iloc[0] == 1.0

    # Per-component reuse: Part A hits, Part B invalidates cleanly when refit_steps changes
    kfold_id = {field: f"val_{field}" for field in KFOLD_MATCH_FIELDS}
    kfold_id.update({"seed": 0, "num_recruited": 50, "n_folds": 5, "lora_rank": 16, "learning_rate": 5e-6})
    cdir = canonical_kfold_dir(kfold_id, store_dir=tmp_path)
    pooled_df = pd.DataFrame({"optimizer_steps": [0, 3, 6], "pooled_oof_val_ce": [1.0, 0.6, 0.7]})
    dummy_probs = np.full((len(vaccines_2021_df), 2), 0.5, dtype=np.float64)

    save_kfold_part_a(
        cdir, kfold_id, pooled_df=pooled_df, ensemble_probs=dummy_probs,
        best_oof_step=3, best_oof_val_ce=0.6, last_step=6,
    )
    loaded_a = load_reusable_kfold_part_a(
        kfold_id, expected_num_tasks=len(vaccines_2021_df), target_max_steps=12,
        canonical_dir=cdir, legacy_runs_dir=None,
    )
    assert loaded_a is not None and loaded_a["best_oof_step"] == 3

    # Changing a K-fold field must NOT reuse Part A
    drifted_id = {**kfold_id, "learning_rate": 1e-5}
    assert load_reusable_kfold_part_a(
        drifted_id, expected_num_tasks=len(vaccines_2021_df), target_max_steps=12,
        canonical_dir=cdir, legacy_runs_dir=None,
    ) is None

    # Part B hits for refit_steps=4, misses when refit_steps changes to 5
    refit_id_4 = {"num_recruited": 50, "refit_steps": 4}
    save_refit_part_b(cdir, refit_id_4, dummy_probs, completed_at="20261128-000000")
    assert load_reusable_refit_part_b(cdir, refit_id_4, expected_num_tasks=len(vaccines_2021_df)) is not None
    assert load_reusable_refit_part_b(
        cdir, {"num_recruited": 50, "refit_steps": 5}, expected_num_tasks=len(vaccines_2021_df)
    ) is None

