"""Unit tests of the per-dataset micro_chunk configuration and the automatic selection of GPU memory settings."""

from __future__ import annotations

from pathlib import Path
import sys

import pytest
import torch

EXP1_DIR = Path(__file__).resolve().parents[1]
if str(EXP1_DIR) not in sys.path:
    sys.path.insert(0, str(EXP1_DIR))

from src import runs
from src.config import BERKE_TASK_PIECES, build_regime_config
from src.memory_tune import (
    auto_tune_memory_config,
    candidate_micro_chunks,
    item_token_cost,
    worst_case_batch,
)


class _CpuDummyModel:
    def __init__(self) -> None:
        self._param = torch.nn.Parameter(torch.zeros(2, 2))

    def trainable_parameters(self):
        return [self._param]


def _fake_item(total_tokens: int) -> dict:
    return {
        "enc": {"ids": list(range(total_tokens))},
        "num_options": [2],
        "y_flat": torch.tensor([1.0, 0.0], dtype=torch.float64),
    }


def test_per_dataset_micro_chunk_config_and_resume_compatibility() -> None:
    per_ds = {
        BERKE_TASK_PIECES[0]: 40,
        BERKE_TASK_PIECES[1]: 20,
        BERKE_TASK_PIECES[2]: 20,
        BERKE_TASK_PIECES[3]: 40,
        "wu2025": 5,
    }
    cfg_dict = build_regime_config("drones_electricity", micro_chunk=per_ds, gradient_checkpointing=True)
    for ds, expected in per_ds.items():
        assert cfg_dict.micro_chunk_for(ds) == expected
    assert cfg_dict.as_dict()["micro_chunk"] == per_ds

    # Switching between a single micro_chunk and one per dataset, or changing grad_ckpt, must not prevent resumption
    cfg_scalar = build_regime_config("drones_electricity", micro_chunk=10, gradient_checkpointing=False)
    stored_id = {"config": cfg_scalar.as_dict(), "meta": {"note": "test"}}
    current_id = {"config": cfg_dict.as_dict(), "meta": {"note": "test"}}
    assert runs.identity_differences(stored_id, current_id) == []

    # Reject missing or additional dataset keys and values that are not positive
    with pytest.raises(ValueError, match="micro_chunk mapping keys"):
        build_regime_config("drones_electricity", micro_chunk={"wu2025": 5})
    with pytest.raises(ValueError, match="positive int"):
        build_regime_config("electricity", micro_chunk={"wu2025": 0})


def test_candidate_micro_chunks_and_worst_case_batch_ordering() -> None:
    assert candidate_micro_chunks(40) == [40, 20, 10, 8, 5, 4, 2, 1]
    assert candidate_micro_chunks(1) == [1]
    with pytest.raises(ValueError, match="positive int"):
        candidate_micro_chunks(0)

    items = [
        _fake_item(20),
        _fake_item(120),
        _fake_item(100),
        _fake_item(50),
    ]
    top2 = worst_case_batch(items, sample_size=2)
    assert [item_token_cost(x) for x in top2] == [120, 100]


def test_auto_tune_selects_per_dataset_chunks_and_faster_checkpointing_mode(tmp_path: Path) -> None:
    cfg = build_regime_config("drones_electricity", sample_size=40, micro_chunk=10, gradient_checkpointing=False)
    items_by_ds = {
        BERKE_TASK_PIECES[0]: [_fake_item(70)] * 80,   # 2 steps per epoch
        BERKE_TASK_PIECES[1]: [_fake_item(80)] * 80,   # 2 steps per epoch
        BERKE_TASK_PIECES[2]: [_fake_item(75)] * 80,   # 2 steps per epoch
        BERKE_TASK_PIECES[3]: [_fake_item(65)] * 80,   # 2 steps per epoch
        "wu2025": [_fake_item(480)] * 400,             # 10 steps per epoch (the largest weight)
    }
    dummy_model = _CpuDummyModel()

    # Case 1: on a 20 GiB MIG partition, grad_ckpt=False forces wu2025 down to chunk=4 (420 ms per step),
    # whereas grad_ckpt=True fits wu2025 at chunk=20 (240 ms per step), so grad_ckpt=True must be selected
    def probe_mig_like(grad_ckpt: bool, ds: str, k: int) -> tuple[bool, float, float, float]:
        if not grad_ckpt:
            max_k = 4 if ds == "wu2025" else 20
            step_ms = 420.0 if ds == "wu2025" else 95.0
            return (k <= max_k, step_ms, 15.0, 16.5)
        max_k = 20 if ds == "wu2025" else 40
        step_ms = 240.0 if ds == "wu2025" else 120.0
        return (k <= max_k, step_ms, 9.5, 11.0)

    res_mig = auto_tune_memory_config(
        model=dummy_model,
        init_snapshot={},
        items_by_dataset=items_by_ds,
        config=cfg,
        verbose=False,
        _probe_override=probe_mig_like,
    )
    assert res_mig.gradient_checkpointing is True
    assert res_mig.micro_chunk_by_dataset == {
        BERKE_TASK_PIECES[0]: 40,
        BERKE_TASK_PIECES[1]: 40,
        BERKE_TASK_PIECES[2]: 40,
        BERKE_TASK_PIECES[3]: 40,
        "wu2025": 20,
    }
    assert res_mig.config.gradient_checkpointing is True
    assert res_mig.config.micro_chunk_for("wu2025") == 20
    assert res_mig.config.micro_chunk_for(BERKE_TASK_PIECES[0]) == 40
    assert int(res_mig.summary_df["selected"].sum()) == 5

    # Case 2: on a large GPU, grad_ckpt=False fits large micro-batches and is faster than grad_ckpt=True, so it must be selected
    def probe_large_gpu(grad_ckpt: bool, ds: str, k: int) -> tuple[bool, float, float, float]:
        if not grad_ckpt:
            max_k = 20 if ds == "wu2025" else 40
            return (k <= max_k, 140.0 if ds == "wu2025" else 70.0, 22.0, 24.0)
        return (k <= 40, 210.0 if ds == "wu2025" else 105.0, 11.0, 12.0)

    res_large = auto_tune_memory_config(
        model=dummy_model,
        init_snapshot={},
        items_by_dataset=items_by_ds,
        config=cfg,
        verbose=False,
        _probe_override=probe_large_gpu,
    )
    assert res_large.gradient_checkpointing is False
    assert res_large.micro_chunk_by_dataset["wu2025"] == 20
    assert res_large.micro_chunk_by_dataset[BERKE_TASK_PIECES[0]] == 40

    # Case 3: neither setting fits even at micro_chunk=1, so an error must be raised
    with pytest.raises(RuntimeError, match="No feasible"):
        auto_tune_memory_config(
            model=dummy_model,
            init_snapshot={},
            items_by_dataset=items_by_ds,
            config=cfg,
            verbose=False,
            _probe_override=lambda *_: (False, float("inf"), float("inf"), float("inf")),
        )

    # Case 4: probing is skipped for a run that has already finished (unless from_scratch=True)
    run_dir = tmp_path / "finished_run"
    runs.create_run_folder(run_dir, {"config": cfg.as_dict(), "metadata": {"note": "test"}})
    runs.set_status(run_dir, runs.STATUS_FINISHED, summary={"best_step": 1})
    calls: list[tuple] = []

    def fail_if_called(*args):
        calls.append(args)
        raise AssertionError("Probing should have been skipped for a finished run")

    res_skip = auto_tune_memory_config(
        model=dummy_model,
        init_snapshot={},
        items_by_dataset=items_by_ds,
        config=cfg,
        run_dir=run_dir,
        from_scratch=False,
        verbose=False,
        _probe_override=fail_if_called,
    )
    assert res_skip.skipped_reason == "run already finished"
    assert calls == []
