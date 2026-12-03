"""Verify numerical parity of staged native-`kev` CHOICE checkpoints on GPU.

Loads each exported directory under `staging/choice-{0.8b,4b,9b}` strictly through the public end-user
`kev.checkpoint.Checkpoint(...).load("cuda")` API, scores all 5,000 `Flights` (`kriner2026`) tasks
via native `model.encode` / `model.probs_and_prefix` / `model.probs_with_prefix`, and checks that
the resulting nCE and y-standardized MSE_beta match the `Table W12` values stored in `head.pt`.

Run on GPU:
    .venv-cu13/bin/python code/papers/sim-respondents-v2/release/verify_hf_parity.py
"""

from __future__ import annotations

import argparse
import gc
import sys
import time
from pathlib import Path

import torch

RELEASE_DIR = Path(__file__).resolve().parent
PAPER_DIR = RELEASE_DIR.parent
EXP1_ROOT = PAPER_DIR / "exp1"
REPO_ROOT = PAPER_DIR.parents[2]
CODE_ROOT = REPO_ROOT / "code"
KEV_ROOT = CODE_ROOT / "kev"
SIGMA_CACHE_PATH = EXP1_ROOT / ".cache" / "test_eval" / "study_sigmas.json"
DEFAULT_STAGING_ROOT = RELEASE_DIR / "staging"

for import_root in (EXP1_ROOT, CODE_ROOT, KEV_ROOT):
    if str(import_root) not in sys.path:
        sys.path.insert(0, str(import_root))

from data.base import build_long_records, group_records_by_state, make_view
from kev.checkpoint import Checkpoint
from models.kev_pointer import options_and_targets
from src.eval_plots import load_study_sigmas
from src.ols import build_population_eval, centered_partworths_df, evaluate_predictions
from src.studies import get_study
from src.validation import uniform_null_ce

DEFAULT_MODELS = ("choice-0.8b", "choice-4b", "choice-9b")


def score_bundle_native_kev(tok, model, bundle: dict, *, batch_size: int = 64) -> list[list[float]]:
    """Score all tasks in a state-grouped bundle strictly through `kev.model.KevModel` serving APIs."""
    packed_probs: list[list[list[float]]] = []
    for view in bundle["packed_views"]:
        kev_record, _ = options_and_targets(view)
        state_text = kev_record["state"]
        questions = kev_record["questions"]

        view_probs: list[list[float]] = []
        cached_prefix = None
        for start in range(0, len(questions), batch_size):
            chunk_questions = questions[start : start + batch_size]
            enc = model.encode(tok, {"state": state_text, "questions": chunk_questions})
            if cached_prefix is None:
                chunk_probs, cached_prefix = model.probs_and_prefix(enc)
            else:
                chunk_probs = model.probs_with_prefix(enc, cached_prefix)
            if len(chunk_probs) != len(chunk_questions):
                raise RuntimeError(f"Expected {len(chunk_questions)} prob vectors, got {len(chunk_probs)}")
            view_probs.extend([float(v) for v in p.tolist()] for p in chunk_probs)
        packed_probs.append(view_probs)

    # Unpack from state-grouped views back into flat record order matching eval_ops
    predictions: list[list[float]] = []
    for row_map in bundle["unpack_idx"]:
        if len(row_map) != 1:
            raise ValueError(f"Expected 1 question per record in unpack_idx, got {len(row_map)}")
        view_idx, q_pos = row_map[0]
        predictions.append(packed_probs[view_idx][q_pos])
    return predictions


def verify_models(
    staging_root: Path,
    model_slugs: list[str],
    *,
    device: str,
    batch_size: int,
    nce_tol: float,
    mse_tol: float,
) -> None:
    """Verify each staged CHOICE model on `Flights` (`kriner2026`) against `head.pt` provenance."""
    if device == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA requested for parity check but no CUDA GPU is available")

    study = get_study("kriner2026")
    choice_df = study.load_choice_df()
    sigmas = load_study_sigmas("kriner2026", sigma_cache_path=SIGMA_CACHE_PATH)

    long_records = build_long_records(choice_df, persona_cols=[], include_country=False, year=study.name)
    bundle = group_records_by_state(long_records, view_fn=make_view, name="kriner2026_parity", valid=True)
    human_choices = [[float(v) for v in rec["human_dist"]].index(1.0) for rec in bundle["records"]]
    specs = study.regression_specs(study.regression_rows(choice_df))
    eval_ops = build_population_eval(study, choice_df, specs, bundle["records"])
    null_ce = uniform_null_ce(eval_ops)

    for slug in model_slugs:
        stage_dir = staging_root / slug
        if not stage_dir.is_dir():
            raise FileNotFoundError(f"Staged checkpoint directory not found: {stage_dir}")

        ckpt = Checkpoint(str(stage_dir))
        expected = ckpt.meta.extra["validation_metrics"]
        expected_nce = float(expected["flights_nce"])
        expected_mse = float(expected["flights_mse_beta"])

        t0 = time.perf_counter()
        tok, model = ckpt.load(device)
        try:
            preds = score_bundle_native_kev(tok, model, bundle, batch_size=batch_size)
        finally:
            del model, tok
            gc.collect()
            if device == "cuda":
                torch.cuda.empty_cache()

        core_metrics, beta_df, _ = evaluate_predictions(eval_ops, preds, human_choices)
        partworths = centered_partworths_df(
            beta_df,
            study.attribute_specs,
            sigmas=sigmas,
            dataset_label="kriner2026",
        )
        observed_nce = float(core_metrics["ce"]) / null_ce
        observed_mse = float((partworths["diff_cohen_d"] ** 2).mean())
        nce_diff = abs(observed_nce - expected_nce)
        mse_diff = abs(observed_mse - expected_mse)
        elapsed = time.perf_counter() - t0

        status = "PASS" if (nce_diff <= nce_tol and mse_diff <= mse_tol) else "FAIL"
        print(
            f"[{status}] {slug} ({elapsed:.1f}s) | "
            f"Flights nCE: got {observed_nce:.6f} vs expected {expected_nce:.6f} (|diff|={nce_diff:.2e}) | "
            f"MSE_beta: got {observed_mse:.6f} vs expected {expected_mse:.6f} (|diff|={mse_diff:.2e})"
        )
        if status != "PASS":
            raise AssertionError(
                f"{slug}: parity check failed (nce_diff={nce_diff:.6f} > {nce_tol} or mse_diff={mse_diff:.6f} > {mse_tol})"
            )


def main() -> None:
    parser = argparse.ArgumentParser(description="Verify staged CHOICE HF checkpoints via native kev.checkpoint on GPU.")
    parser.add_argument("--staging-root", type=Path, default=DEFAULT_STAGING_ROOT)
    parser.add_argument("--models", nargs="+", default=list(DEFAULT_MODELS))
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--nce-tol", type=float, default=1e-3)
    parser.add_argument("--mse-tol", type=float, default=2e-4)
    args = parser.parse_args()
    verify_models(
        args.staging_root.resolve(),
        args.models,
        device=args.device,
        batch_size=args.batch_size,
        nce_tol=args.nce_tol,
        mse_tol=args.mse_tol,
    )


if __name__ == "__main__":
    main()
