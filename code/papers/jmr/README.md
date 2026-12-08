# jmr: code for the jmr paper

The manuscript is `manuscript/jmr/manuscript-jmr.qmd`. This folder holds everything that produces its numbers, tables and figures. Its layout, module names, variable names and run folders copy the Marketing Science paper's code (`code/papers/sim-respondents-v2/exp1/`), so a notebook cell written for one reads the same in the other.

## Rules

Only `kev/` (the Kev model library) and `models/` (`KevPointerModel`) are shared from `code/`. Everything else is this paper's own copy, so a change here never changes another paper, and the reverse. `data/` holds this paper's loaders and survey datasets (ISSP 2015 to 2024 and WVS Wave 7, plus `benchmarks.py` for held-out consumer benchmark loaders). `src/` holds the training and evaluation modules, copied from `exp1/src/` and changed only where survey answer distributions differ from choice tasks. Checkpoints and run folders are not copied, so a notebook here may read another paper's run folders but never writes into them. The cache is this paper's `.cache/`. Locally the environment is the repository's `.venv-cu13`, and on the clusters it is `~/envs/kev-cu13`.

## Folders

| Folder | Contents |
|---|---|
| `data/` | `base.py` (records, Kev views, fused evaluation; copied from `exp1/data/base.py`), `issp.py`, `wvs.py`, and `benchmarks.py` (survey and consumer benchmark loaders), `persona_spec.py` and `persona_spec.yaml`, and the dataset folders `issp2015/` to `issp2024/`, `WVS-Wave7/`, `SHED/`, `HINTS/`, `Twin-2K-500/`, and `Twin-2K-500-Mega-Study/` |
| `src/` | Training and evaluation modules (table below) |
| `train/` | Training notebooks, each with a `.md` file of the same name holding its prose |
| `analysis/` | Evaluation and analysis notebooks |
| `assets/` | One notebook per manuscript figure or table, named by its Quarto label |
| `slurm/` | Batch jobs for running a notebook on Rorqual or Nibi (submitted from this folder) |
| `sync/` | rsync scripts between this folder and the clusters (`runs/` on the cluster to `runs-rorqual/` and `runs-nibi/` here) |
| `runs/` | Run folders written by `train/` notebooks |
| `historical-runs/` | Earlier code and notebooks, kept for reference (`src-pre-exp1/` is the trainer this layout replaced) |

`manuscript/jmr/assets` is a symlink to `assets/`.

## Modules in `src/`

| Module | Contents | Change from `exp1/src/` |
|---|---|---|
| `config.py` | `TrainConfig`, metric names, OneCycle shape | every field required; metrics `ce`, `dist_kl`, `ce_over_null` instead of OLS betas |
| `studies.py` | `STUDIES` registry (ISSP years for training, `issp2022_v1_gender` and `wvs7_val50` for validation), `resolve_persona_cols` | survey datasets instead of choice studies |
| `items.py` | `build_items`, `items_summary` | items are tokenized in the training step, because each view shuffles persona order |
| `batching.py` | `steps_per_epoch`, `build_epoch_samples` | none |
| `validation.py` | `PopulationValidator`, `segment_table`, `validate_all`, `validate_all_cached`, `validation_metrics_frame` | KL, CE, mean answer position and between-segment contrast per segment instead of OLS |
| `trainer.py` | `ce_one_pass_step`, `run_training`, `load_run` | none beyond the above |
| `runs.py` | run folder, `best.pt` and `last.pt`, exact resume | `segments/` tables instead of `betas/` and `partworths/` |
| `display.py` | `HtmlProgress`, `LiveDisplay` | panels for train CE, validation KL and CE, segment answer positions, between-segment contrast |
| `memory_tune.py` | `auto_tune_memory_config` | items ranked by character length instead of token count |
| `model_state.py`, `cache.py` | model builder with explicit `lora_alpha`, weight snapshots, atomic cache | none |

## Standard setup

The first code cell of every notebook walks up from the notebook's folder to the folder holding `src/trainer.py` and puts it first on `sys.path`. Importing `src` then appends `code/` and `code/kev`, so `data` and `src` always load from this paper and `kev` and `models` from `code/`. `train/00-train-issp2022.ipynb` is the template for a training notebook.
