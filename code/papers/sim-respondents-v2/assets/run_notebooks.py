#!/usr/bin/env python3
"""Execute the sim-respondents-v2 manuscript asset notebooks on CPU.

Runs all (or a filtered subset of) the figure- and table-generating notebooks
in place using the workspace `.venv-cu13` environment with `CUDA_VISIBLE_DEVICES=""`
and a headless matplotlib backend (`Agg`).

Examples:
    ./run_notebooks.py                          # run all 11 asset notebooks
    ./run_notebooks.py --figures                # run only figure notebooks
    ./run_notebooks.py --tables                 # run only table notebooks
    ./run_notebooks.py fig-results-overall      # run one notebook by name
    ./run_notebooks.py --figures --render docx  # run figures, then render DOCX
    ./run_notebooks.py --list                   # show what would run
"""

from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import dataclass
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import time


ASSETS_DIR = Path(__file__).resolve().parent
PAPER_CODE_DIR = ASSETS_DIR.parent
REPO_ROOT = ASSETS_DIR.parents[3]
VENV_DIR = REPO_ROOT / ".venv-cu13"
MANUSCRIPT_DIR = REPO_ROOT / "manuscript" / "sim-respondents-v2"
MANUSCRIPT_QMD = MANUSCRIPT_DIR / "manuscript-decision-model-training_marketing-science.qmd"


@dataclass(frozen=True)
class NotebookSpec:
    """One manuscript asset notebook and its metadata."""

    name: str
    path: Path
    kind: str  # "figure", "table", or "both"
    outputs: str


ASSET_NOTEBOOKS: tuple[NotebookSpec, ...] = (
    NotebookSpec(
        name="tbl-datasets",
        path=ASSETS_DIR / "tbl-datasets.ipynb",
        kind="table",
        outputs="tbl-datasets.md",
    ),
    NotebookSpec(
        name="fig-results-overall",
        path=ASSETS_DIR / "fig-results-overall.ipynb",
        kind="figure",
        outputs="fig-results-overall.{png,pdf}",
    ),
    NotebookSpec(
        name="fig-choice-distributions",
        path=PAPER_CODE_DIR / "exp1" / "notebooks" / "06-posthoc-diagnostics" / "03-plot-high-entropy-distributions.ipynb",
        kind="figure",
        outputs="fig-choice-distributions.png",
    ),
    NotebookSpec(
        name="tbl-results-mse",
        path=ASSETS_DIR / "tbl-results-mse.ipynb",
        kind="table",
        outputs="tbl-results-mse.md",
    ),
    NotebookSpec(
        name="exp2-pilot-eb",
        path=ASSETS_DIR / "exp2-pilot-eb-summary.ipynb",
        kind="both",
        outputs="fig-exp2-pilot-eb.{png,pdf}, apptbl-exp2-pilot-eb.md",
    ),
    NotebookSpec(
        name="apptbl-hyperparameters",
        path=ASSETS_DIR / "training-regimes" / "apptbl-hyperparameters.ipynb",
        kind="table",
        outputs="training-regimes/apptbl-hyperparameters.md",
    ),
    NotebookSpec(
        name="apptbl-checkpoint-selection",
        path=ASSETS_DIR / "training-regimes" / "apptbl-checkpoint-selection.ipynb",
        kind="table",
        outputs="training-regimes/apptbl-checkpoint-selection.md",
    ),
    NotebookSpec(
        name="appfig-training-curves",
        path=ASSETS_DIR / "training-regimes" / "appfig-training-curves.ipynb",
        kind="figure",
        outputs="training-regimes/appfig-training-curves.{png,pdf}",
    ),
    NotebookSpec(
        name="appfig-validation-by-dataset",
        path=ASSETS_DIR / "training-regimes" / "appfig-validation-by-dataset.ipynb",
        kind="figure",
        outputs="training-regimes/appfig-validation-by-dataset.{png,pdf}",
    ),
    NotebookSpec(
        name="appendix-ols",
        path=ASSETS_DIR / "appendix-ols" / "build-appendix-ols.ipynb",
        kind="both",
        outputs="appendix-ols/appfig-*-slopes.{png,pdf}, apptbl-*-slopes.md",
    ),
    NotebookSpec(
        name="apptbl-release-models",
        path=ASSETS_DIR / "release-models" / "apptbl-release-models.ipynb",
        kind="table",
        outputs="release-models/apptbl-release-models.md",
    ),
)


def select_notebooks(
    filters: list[str],
    figures_only: bool,
    tables_only: bool,
) -> list[NotebookSpec]:
    """Filter ASSET_NOTEBOOKS by kind flags and optional name/path substrings."""
    if figures_only and tables_only:
        raise ValueError("Pass either --figures or --tables, not both.")

    candidates = list(ASSET_NOTEBOOKS)
    if figures_only:
        candidates = [nb for nb in candidates if nb.kind in ("figure", "both")]
    elif tables_only:
        candidates = [nb for nb in candidates if nb.kind in ("table", "both")]

    if not filters:
        return candidates

    selected: list[NotebookSpec] = []
    seen: set[str] = set()
    for raw_filter in filters:
        needle = raw_filter.lower()
        matches = [
            nb
            for nb in candidates
            if needle in nb.name.lower() or needle in str(nb.path).lower()
        ]
        if not matches:
            available = ", ".join(nb.name for nb in candidates)
            raise ValueError(f"Filter {raw_filter!r} matched no notebooks. Available: {available}")
        for nb in matches:
            if nb.name not in seen:
                selected.append(nb)
                seen.add(nb.name)
    return selected


def build_jupyter_env(kernelspec_root: Path, venv_python: Path) -> dict[str, str]:
    """Create a temporary python3 kernelspec pointing at the workspace venv."""
    kernel_dir = kernelspec_root / "kernels" / "python3"
    kernel_dir.mkdir(parents=True, exist_ok=True)
    kernel_spec = {
        "argv": [str(venv_python), "-m", "ipykernel_launcher", "-f", "{connection_file}"],
        "display_name": "Python 3 (.venv-cu13)",
        "language": "python",
    }
    (kernel_dir / "kernel.json").write_text(json.dumps(kernel_spec, indent=2), encoding="utf-8")

    env = os.environ.copy()
    # Keep all asset notebook runs strictly on CPU and headless
    env["CUDA_VISIBLE_DEVICES"] = ""
    env["MPLBACKEND"] = "Agg"
    existing_jupyter_path = env.get("JUPYTER_PATH", "")
    env["JUPYTER_PATH"] = (
        f"{kernelspec_root}:{existing_jupyter_path}" if existing_jupyter_path else str(kernelspec_root)
    )
    return env


def run_one_notebook(
    spec: NotebookSpec,
    jupyter_bin: Path,
    env: dict[str, str],
    timeout_seconds: int,
) -> tuple[NotebookSpec, float, subprocess.CompletedProcess[str]]:
    """Execute one notebook in place from its parent directory."""
    if not spec.path.is_file():
        raise FileNotFoundError(f"Missing notebook: {spec.path}")

    command = [
        str(jupyter_bin),
        "nbconvert",
        "--to",
        "notebook",
        "--execute",
        "--inplace",
        "--ExecutePreprocessor.kernel_name=python3",
        f"--ExecutePreprocessor.timeout={timeout_seconds}",
        spec.path.name,
    ]
    start = time.monotonic()
    result = subprocess.run(
        command,
        cwd=spec.path.parent,
        env=env,
        capture_output=True,
        text=True,
        check=False,
    )
    elapsed = time.monotonic() - start
    return spec, elapsed, result


def render_manuscript(target: str) -> None:
    """Render the Quarto manuscript to pdf, docx, or all configured formats."""
    if not MANUSCRIPT_QMD.is_file():
        raise FileNotFoundError(f"Missing manuscript file: {MANUSCRIPT_QMD}")

    command = ["quarto", "render", MANUSCRIPT_QMD.name]
    if target != "all":
        command.extend(["--to", target])

    print(f"\n[RENDER] {' '.join(command)} (cwd={MANUSCRIPT_DIR})", flush=True)
    start = time.monotonic()
    subprocess.run(command, cwd=MANUSCRIPT_DIR, check=True)
    elapsed = time.monotonic() - start
    print(f"[RENDER OK {elapsed:.1f}s] target={target}", flush=True)


def parse_args(argv: list[str]) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Execute sim-respondents-v2 asset notebooks on CPU using .venv-cu13."
    )
    parser.add_argument(
        "filters",
        nargs="*",
        help="Optional notebook names or path substrings (default: run all asset notebooks).",
    )
    parser.add_argument(
        "--figures",
        action="store_true",
        help="Run only notebooks that generate figures.",
    )
    parser.add_argument(
        "--tables",
        action="store_true",
        help="Run only notebooks that generate tables.",
    )
    parser.add_argument(
        "-j",
        "--jobs",
        type=int,
        default=4,
        help="Maximum notebooks to execute concurrently (default: 4).",
    )
    parser.add_argument(
        "--timeout",
        type=int,
        default=600,
        help="Per-cell execution timeout in seconds (default: 600).",
    )
    parser.add_argument(
        "--render",
        nargs="?",
        const="all",
        choices=("all", "pdf", "docx"),
        default=None,
        help="Optionally run `quarto render` on the manuscript after notebooks finish.",
    )
    parser.add_argument(
        "--list",
        action="store_true",
        help="List matching notebooks without executing them.",
    )
    return parser.parse_args(argv)


def main(argv: list[str]) -> int:
    args = parse_args(argv)
    if args.jobs < 1:
        raise ValueError(f"--jobs must be >= 1, got {args.jobs}")

    notebooks = select_notebooks(args.filters, args.figures, args.tables)

    if args.list:
        for nb in notebooks:
            rel_path = nb.path.relative_to(REPO_ROOT)
            print(f"{nb.name:30s} [{nb.kind:6s}]  {rel_path}  ->  {nb.outputs}")
        if args.render is not None:
            print(f"\nWould also render manuscript: target={args.render} ({MANUSCRIPT_QMD.relative_to(REPO_ROOT)})")
        return 0

    venv_python = VENV_DIR / "bin" / "python"
    jupyter_bin = VENV_DIR / "bin" / "jupyter"
    if not venv_python.is_file():
        raise FileNotFoundError(f"Workspace venv python not found: {venv_python}")
    if not jupyter_bin.is_file():
        raise FileNotFoundError(f"Workspace jupyter binary not found: {jupyter_bin}")

    total_start = time.monotonic()
    print(f"Running {len(notebooks)} notebook(s) on CPU with jobs={args.jobs}...", flush=True)

    failures: list[tuple[NotebookSpec, subprocess.CompletedProcess[str]]] = []
    with tempfile.TemporaryDirectory(prefix="sim_resp_kernelspec_") as tmp_dir:
        env = build_jupyter_env(Path(tmp_dir), venv_python)
        with ThreadPoolExecutor(max_workers=min(args.jobs, len(notebooks))) as executor:
            future_to_spec = {
                executor.submit(run_one_notebook, nb, jupyter_bin, env, args.timeout): nb
                for nb in notebooks
            }
            for future in as_completed(future_to_spec):
                spec, elapsed, result = future.result()
                if result.returncode == 0:
                    print(f"  [OK   {elapsed:5.1f}s] {spec.name} ({spec.outputs})", flush=True)
                else:
                    print(f"  [FAIL {elapsed:5.1f}s] {spec.name}", file=sys.stderr, flush=True)
                    failures.append((spec, result))

    total_elapsed = time.monotonic() - total_start
    if failures:
        print(f"\n{len(failures)}/{len(notebooks)} notebook(s) failed ({total_elapsed:.1f}s total):", file=sys.stderr)
        for spec, result in failures:
            print(f"\n--- {spec.name} ({spec.path}) ---", file=sys.stderr)
            if result.stderr.strip():
                print(result.stderr.strip(), file=sys.stderr)
            elif result.stdout.strip():
                print(result.stdout.strip(), file=sys.stderr)
        return 1

    print(f"\nAll {len(notebooks)} notebook(s) completed in {total_elapsed:.1f}s.", flush=True)

    if args.render is not None:
        render_manuscript(args.render)

    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
