# Experiment 1 on Compute Canada (`rorqual` & `nibi`)

Four small scripts for running Experiment 1 notebooks on Compute Canada—either interactively in JupyterLab/VS Code or via batch `sbatch`—with:
- **Isolated experiment codebase** at `~/links/projects/def-yuma/wadi/experiments/sim-respondents-v2-exp1/` (bringing its own `src/`, frozen `data/`, `notebooks/`, and vendored `vendor/{kev,models}` while sharing `~/envs/kev-cu13` and offline `$HF_HOME`).
- **Safe one-way syncs**: `push.sh` syncs code/data/notebooks (never touches remote `runs/` or deletes anything in `.cache/`) and copies missing `.cache/persona_study/step0_*.pkl` baseline caches with `--ignore-existing` (never overwriting remote files or pushing `items_*.pkl`); `pull.sh` pulls newer or missing remote runs directly into local `exp1/runs/` with **both `checkpoints/best.pt` and `checkpoints/last.pt`** so any run can be inspected or resumed locally, while automatically skipping runs where local is ahead or a different run already has progress (unless `--force` is passed). It also copies `.cache/persona_study/` files missing locally (never overwriting existing ones).
- **Shared MIG GPUs by default** (`2g.20gb` for 0.8B/4B, `3g.40gb` for 9B, or `--mig 1g.10gb` when `GRADIENT_CHECKPOINTING = True`) with proportional CPU/RAM per cluster.

## Usage

Run from `code/papers/sim-respondents-v2/exp1/`:

```bash
# 1. Push isolated code + frozen data + notebooks to rorqual (preview with -n first)
cluster/push.sh rorqual -n
cluster/push.sh rorqual

# 2a. Interactive mode on rorqual: open notebooks/ in JupyterLab or VS Code and run normally.
# 2b. Batch mode on rorqual (one notebook, several notebooks, or a whole folder):
cd ~/links/projects/def-yuma/wadi/experiments/sim-respondents-v2-exp1
cluster/submit.sh --dry-run notebooks/05-*.ipynb notebooks/06-*.ipynb notebooks/07-*.ipynb
cluster/submit.sh notebooks/05-*.ipynb notebooks/06-*.ipynb notebooks/07-*.ipynb

# Optional overrides:
cluster/submit.sh --mig 1g.10gb notebooks/02-*.ipynb   # when GRADIENT_CHECKPOINTING = True
cluster/submit.sh --mig 3g.40gb --time 16:00:00 notebooks/train-9b/

# 3. Pull all newer/missing runs (best.pt + last.pt + test_best/) directly into exp1/runs/
cluster/pull.sh rorqual -n
cluster/pull.sh rorqual
```

Swap `rorqual` for `nibi` or `fir` in `push.sh` and `pull.sh` to use another cluster (`submit.sh` reads the cluster from `$CC_CLUSTER`, which every Alliance cluster sets). CPU/RAM per slice follow the Alliance "Recommended per GPU" table; logs and executed notebooks go under each cluster's own `$SCRATCH`.

## Clusters and Folders (`cluster/paths.sh`)

| Cluster | GPUs | Experiment folder | HuggingFace cache (`HF_HOME`) | Storage |
|---|---|---|---|---|
| `rorqual` | H100 80 GB | `~/links/projects/def-yuma/wadi/experiments/sim-respondents-v2-exp1` | `~/links/projects/def-yuma/wadi/hf` | project (backed up) |
| `nibi` | H100 80 GB | `~/links/projects/def-yuma/wadi/experiments/sim-respondents-v2-exp1` | `~/links/projects/def-yuma/wadi/hf` | project (backed up) |
| `narval` | A100 40 GB | `~/projects/def-yuma/wadi/experiments/sim-respondents-v2-exp1` | `~/projects/def-yuma/wadi/hf` | project (backed up) |
| `fir` | H100 80 GB | `~/scratch/experiments/sim-respondents-v2-exp1` | `$SCRATCH/hf` | **scratch**: no backup; files untouched for 60 days are purged on the 15th, so pull finished runs promptly (def-yuma has no project directory on Fir yet) |

Every cluster uses the same `~/envs/kev-cu13` (identical package list to rorqual) and writes logs and executed notebooks to `$SCRATCH/experiments/sim-respondents-v2-exp1/{logs,executed}`. On Narval, `submit.sh` uses A100 names (`a100_3g.20gb` for 0.8B, a whole `a100` for 4B/9B) and doubles the default walltime.

## MIG Slice Defaults (`submit.sh`)

| Profile | Slurm GRES | `rorqual` CPU / RAM | `nibi` CPU / RAM | `fir` CPU / RAM | Typical Use |
|---|---|---:|---:|---:|---|
| `1g.10gb` | `nvidia_h100_80gb_hbm3_1g.10gb:1` | `2c / 15G` | `2c / 31G` | `1c / 35G` | `kev-0.8b` with `GRADIENT_CHECKPOINTING = True` (~3.7 GiB peak) |
| `2g.20gb` *(default for 0.8B/4B)* | `nvidia_h100_80gb_hbm3_2g.20gb:1` | `4c / 30G` | `4c / 62G` | `3c / 70G` | `kev-0.8b` as-is (`<= 17.4 GiB`), or `kev-4b` with `GRADIENT_CHECKPOINTING = True` |
| `3g.40gb` *(default for 9B)* | `nvidia_h100_80gb_hbm3_3g.40gb:1` | `8c / 60G` | `6c / 124G` | `6c / 140G` | `kev-9b` with `GRADIENT_CHECKPOINTING = True` |
| `h100` *(opt-in override)* | `h100:1` | `16c / 120G` | `14c / 250G` | `12c / 280G` | Full 80 GB H100 (only via `--mig h100`) |
