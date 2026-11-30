# Daily Compute Canada commands for Experiment 1

This reference covers the commands used every day to push Experiment 1 notebooks to Compute Canada, run them on shared H100 MIG slices on `rorqual` or `nibi`, monitor progress, and pull completed runs back to the laptop. Every local command below should be run from `code/papers/sim-respondents-v2/exp1/` on your laptop, and every cluster command should be run from `~/links/projects/def-yuma/wadi/experiments/sim-respondents-v2-exp1/` on `rorqual` or `nibi`.

## Pushing code, frozen data, and notebooks from the laptop

Before launching any job on a cluster, preview the sync with `-n` and then push your updated files. The push script stages `src/`, `data/`, `notebooks/`, `cluster/`, `tests/`, and Experiment 1's own vendored copies of `kev/` and `models/`. Because each subfolder is synced individually with checksums, cluster `runs/` is never touched, and `.cache/persona_study/` receives only missing `step0_*.pkl` baseline cache files via `--ignore-existing` without ever overwriting or deleting existing remote cache files or uploading `items_*.pkl`.

```bash
cd code/papers/sim-respondents-v2/exp1

# Preview what will be pushed (makes zero remote changes)
cluster/push.sh rorqual -n

# Push to rorqual (or replace rorqual with nibi)
cluster/push.sh rorqual
cluster/push.sh nibi
```

## Connecting to a cluster

Open a shell on `rorqual` or `nibi` and move into the isolated Experiment 1 folder. Both clusters use the exact same symlinked project path and shared Python virtual environment.

```bash
ssh rorqual
cd ~/links/projects/def-yuma/wadi/experiments/sim-respondents-v2-exp1
```

To use Nibi instead, replace `ssh rorqual` with `ssh nibi` and run the same `cd` command.

## Submitting notebooks in batch mode

Use `cluster/submit.sh` on the cluster to queue one notebook, multiple notebooks in parallel, or every notebook inside a folder. Always preview with `--dry-run` first if you want to double-check the MIG slice, CPU count, memory, and walltime. Executed notebook copies are written to `/scratch/wadi/experiments/sim-respondents-v2-exp1/executed/` rather than `notebooks/`, keeping your synced notebook folder clean.

```bash
# Preview exact Slurm commands without submitting
cluster/submit.sh --dry-run notebooks/05-*.ipynb notebooks/06-*.ipynb notebooks/07-*.ipynb

# Submit a single notebook
cluster/submit.sh notebooks/05-persona-none-08b-drones-electricity.ipynb

# Submit multiple notebooks in parallel on separate MIG slices
cluster/submit.sh notebooks/05-*.ipynb notebooks/06-*.ipynb notebooks/07-*.ipynb

# Submit every .ipynb file inside a folder
cluster/submit.sh notebooks/
```

By default, `submit.sh` chooses a conservative shared MIG slice and proportional CPU and RAM limits from the notebook filename (`2g.20gb` for 0.8B and 4B notebooks, and `3g.40gb` for 9B notebooks) while reading the cluster (`rorqual`, `nibi` or `fir`) from `$CC_CLUSTER`. You can override the GPU slice or walltime whenever needed, e.g., requesting `1g.10gb` for a 0.8B notebook that has `GRADIENT_CHECKPOINTING = True`.

```bash
# Use the smallest 10 GB MIG slice (for 0.8B notebooks with GRADIENT_CHECKPOINTING = True)
cluster/submit.sh --mig 1g.10gb notebooks/02-parity-check-08b-electricity.ipynb

# Override both MIG slice and walltime
cluster/submit.sh --mig 3g.40gb --time 16:00:00 notebooks/07-persona-all-08b-drones-electricity.ipynb
```

The table below lists the exact MIG profiles and proportional per-cluster CPU and memory allocations applied by `submit.sh`.

| Profile | Slurm GRES | Rorqual CPU and RAM | Nibi CPU and RAM | Fir CPU and RAM | Typical use |
|---|---|---:|---:|---:|---|
| `1g.10gb` | `nvidia_h100_80gb_hbm3_1g.10gb:1` | 2 CPUs, 15G | 2 CPUs, 31G | 1 CPU, 35G | `kev-0.8b` with `GRADIENT_CHECKPOINTING = True` |
| `2g.20gb` | `nvidia_h100_80gb_hbm3_2g.20gb:1` | 4 CPUs, 30G | 4 CPUs, 62G | 3 CPUs, 70G | `kev-0.8b` as-is, or `kev-4b` with `GRADIENT_CHECKPOINTING = True` |
| `3g.40gb` | `nvidia_h100_80gb_hbm3_3g.40gb:1` | 8 CPUs, 60G | 6 CPUs, 124G | 6 CPUs, 140G | `kev-9b` with `GRADIENT_CHECKPOINTING = True` |
| `h100` | `h100:1` | 16 CPUs, 120G | 14 CPUs, 250G | 12 CPUs, 280G | Full 80 GB H100 escape hatch only |

## Running notebooks interactively on a shared GPU

If you prefer an interactive terminal session on a MIG node (for example, to debug a cell or start an interactive Jupyter server), request a shared MIG slice with `salloc`, load the Alliance modules, activate the shared virtual environment, and point HuggingFace to the offline model cache.

```bash
# On rorqual (20 GB MIG slice, 2 hours, proportional 4 CPUs / 30G RAM)
salloc --account=def-yuma --gpus=nvidia_h100_80gb_hbm3_2g.20gb:1 --cpus-per-task=4 --mem=30G --time=02:00:00

# Inside the allocated node
module load python/3.13.2 arrow/25.0.0
source ~/envs/kev-cu13/bin/activate
export HF_HOME=$HOME/links/projects/def-yuma/wadi/hf
export HF_HUB_OFFLINE=1
export TRANSFORMERS_OFFLINE=1
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
cd ~/links/projects/def-yuma/wadi/experiments/sim-respondents-v2-exp1
```

On Nibi, use the same `salloc` command with `--cpus-per-task=4 --mem=62G` for `2g.20gb` (or `--cpus-per-task=2 --mem=31G` for `1g.10gb`). If you launch JupyterLab or connect via VS Code directly inside `~/links/projects/def-yuma/wadi/experiments/sim-respondents-v2-exp1/`, opening any file under `notebooks/` automatically imports the isolated `src/`, `data/`, and `vendor/` packages without extra path configuration.

## Monitoring jobs, inspecting logs, and cancelling

Check your Slurm queue, stream live validation progress from the scratch log files, or inspect the status of saved runs under `runs/` directly from the cluster login node.

```bash
# View your active and pending Slurm jobs
squeue -u $USER -o "%.10i %.38j %.8T %.10M %.10l %.32b %R"

# List recent log files and follow one live
ls -lt /scratch/wadi/experiments/sim-respondents-v2-exp1/logs/ | head
tail -f /scratch/wadi/experiments/sim-respondents-v2-exp1/logs/<job-name>-<jobid>.out

# List executed notebook snapshots saved on scratch
ls -lt /scratch/wadi/experiments/sim-respondents-v2-exp1/executed/ | head

# Check the status and best validation metric of every saved run
python3 -c 'import json; from pathlib import Path
for p in sorted(Path("runs").rglob("run.json")):
    d = json.loads(p.read_text())
    s = d["summary"]
    best = f"{s[\"best_value\"]:.5f} @{s[\"best_step\"]}" if s else "-"
    tb = "done" if (p.parent / "test_best" / "meta.json").is_file() else "missing"
    print(f"{p.parent} | status={d[\"status\"]} | best={best} | test_best={tb}")'

# Cancel a specific job or all your queued and running jobs
scancel <jobid>
scancel -u $USER
```

## Resuming an interrupted run

Every notebook defaults to `FROM_SCRATCH = False`, and the trainer atomically checkpoints `checkpoints/last.pt` after every validation evaluation (every 32 steps). If a job hits walltime or is cancelled mid-training, simply submit the same notebook again with `cluster/submit.sh` and training will resume cleanly from the exact saved step, optimizer state, learning-rate schedule, and RNG state.

## Pulling trained or in-progress runs back to the laptop

Run `cluster/pull.sh` from your laptop whenever you want to pull newer or missing runs from `rorqual` or `nibi` directly into local `exp1/runs/`. Each pulled run includes both `checkpoints/best.pt` and `checkpoints/last.pt` alongside `run.json`, CSV histories, and `test_best/`, so you can inspect finished models or immediately resume an in-progress run locally with `FROM_SCRATCH = False`. Before syncing, the script compares each remote run's `created` timestamp, status, and completed step count against the matching local folder. Local-only runs are never touched, runs where your laptop is already up to date or ahead are skipped automatically, and conflicting runs with different `created` timestamps and local progress are skipped unless you explicitly pass `--force`. Every pull also copies any `.cache/persona_study/` files (tokenized training items and step-0 validations) that your laptop does not have yet, so caches built on the cluster are not rebuilt locally; existing local cache files are never overwritten, and `.cache/encs_*.pkl` files are not copied.

```bash
cd code/papers/sim-respondents-v2/exp1

# Preview per-run decisions and file diffs from rorqual
cluster/pull.sh rorqual -n

# Pull all newer or missing runs (including best.pt, last.pt, CSVs, and test_best/) into exp1/runs/
cluster/pull.sh rorqual

# Lightweight pull without checkpoints/ (metadata, CSVs, and test_best/ only)
cluster/pull.sh rorqual --no-checkpoints

# Pull from nibi into exp1/runs/
cluster/pull.sh nibi
```

## Cleaning up scratch logs and executed notebooks

Slurm logs and executed `.ipynb` copies accumulate on scratch rather than project storage, so you can periodically clear old logs without affecting any saved models or results under `runs/`.

```bash
# On rorqual or nibi: check scratch disk usage and remove old logs or executed notebooks
du -sh /scratch/wadi/experiments/sim-respondents-v2-exp1/*
rm -f /scratch/wadi/experiments/sim-respondents-v2-exp1/logs/*.out
rm -f /scratch/wadi/experiments/sim-respondents-v2-exp1/executed/*.ipynb
```
