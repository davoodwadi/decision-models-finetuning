# jmr: code for the jmr paper

The manuscript is `manuscript/jmr/manuscript-jmr.qmd`. This folder holds everything that produces its numbers, tables and figures. Its layout, module names, variable names and run folders copy the Marketing Science paper's code (`code/papers/sim-respondents-v2/exp1/`), so a notebook cell written for one reads the same in the other.

## Rules

Only `kev/` (the Kev model library) and `models/` (`KevPointerModel`) are shared from `code/`. Everything else is this paper's own copy, so a change here never changes another paper, and the reverse. `data/` holds this paper's loaders and survey datasets (ISSP 2015 to 2024 and WVS Wave 7, plus `benchmarks.py` for held-out consumer benchmark loaders). `src/` holds the training and evaluation modules, copied from `exp1/src/` and changed only where survey answer distributions differ from choice tasks. Checkpoints and run folders are not copied, so a notebook here may read another paper's run folders but never writes into them. The cache is this paper's `.cache/`. Locally the environment is the repository's `.venv-cu13`, and on the clusters it is `~/envs/kev-cu13`.

## Folders

| Folder | Contents |
|---|---|
| `data/` | `base.py` (records, Kev views, fused evaluation; copied from `exp1/data/base.py`), `issp.py`, `wvs.py`, and `benchmarks.py` (survey and consumer benchmark loaders), `persona_spec.py` and `persona_spec.yaml`, and the dataset folders `issp2015/` to `issp2024/`, `WVS-Wave7/`, `SHED/`, `HINTS/`, `Twin-2K-500/`, and `Twin-2K-500-Mega-Study/` |
| `src/` | Training and evaluation modules (table below) |
| `tests/` | CPU-only structural, import, layering, and loss unit tests |
| `train/` | Training notebooks, each with a `.md` file of the same name holding its prose |
| `analysis/` | Evaluation and analysis notebooks |
| `assets/` | One notebook per manuscript figure or table, named by its Quarto label |
| `slurm/` | Batch jobs for running a notebook on Rorqual or Nibi (submitted from this folder) |
| `sync/` | rsync scripts between this folder and the clusters (`runs/` on the cluster to `runs-rorqual/` and `runs-nibi/` here) |
| `runs/` | Run folders written by `train/` notebooks |
| `historical-runs/` | Earlier code and notebooks, kept for reference (`src-pre-exp1/` is the trainer this layout replaced) |

`manuscript/jmr/assets` is a symlink to `assets/`.

## Subpackages in `src/`

`src/` is organized into six acyclic layers from foundational utilities up to reusable experiment pipelines.

| Subpackage | Contents |
|---|---|
| `src/core/` | `config.py` (`TrainConfig`, metric names, OneCycle shape), `model_state.py` (model builder with explicit `lora_alpha`, snapshots, device sync), `cache.py` (atomic cache and fingerprinting), `progress.py` (`HtmlProgress`, `NullProgress`), `runs.py` (run folder, `best.pt` and `last.pt`, exact resume) |
| `src/datasets/` | `wvs7_val50.py` (curated WVS Wave 7 US marginal loader), `studies.py` (`STUDIES` registry and `resolve_persona_cols`), `items.py` (`build_items`, `items_summary`), `marginals.py` (1-trait and k-trait empirical marginal lookups), `batching.py` (IID and question-grouped epoch batching) |
| `src/evaluation/` | `het_metrics.py` (`compute_het_metrics`, `compute_human_split_half`, option scoring), `validation.py` (`PopulationValidator`, `segment_table`, `validate_all`, `validate_all_cached`), `dev_eval.py` (WVS7 val50 and dev evaluation suite) |
| `src/losses/` | `common.py` (shared soft-target validation, view encoding, CE/KL bits, gradient norm), `contrast.py` (between-respondent contrast loss), `het_r2/` (`config.py`, `table.py`, `step.py`, `verify.py` for direct heterogeneity $R^2_{\text{het}}$ training) |
| `src/training/` | `trainer.py` (`ce_one_pass_step`, `run_training`, `load_run`), `marginal_trainer.py` (`MarginalConfig`, `soft_ce_one_pass_step`, `run_marginal_training`), `memory_tune.py` (`auto_tune_memory_config`), `display.py` (`LiveDisplay`, KDE plots) |
| `src/pipelines/` | `hints_diag/` (`spec.py`, `data_prep.py`, `evaluation.py`, `runner.py` for the HINTS 7 to SHED 2025 diagnostic pipeline) |

## Standard setup

The first code cell of every notebook walks up from the notebook's folder to the folder holding `src/__init__.py` and puts it first on `sys.path`. Importing `src` then appends `code/` and `code/kev`, so `data` and `src` always load from this paper and `kev` and `models` from `code/`. `train/00-train-issp2022.ipynb` is the template for a training notebook.
