#!/bin/bash
#SBATCH --account=def-yuma
#SBATCH --gpus-per-node=a100:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=48G
#SBATCH --time=6:00:00
#SBATCH --output=%x-%j.out
# Runs one notebook top to bottom on one Narval A100 (40 GB) with nbconvert. The source notebook is not modified; the
# executed copy is saved next to it.
# Arguments: the notebook's path relative to the paper folder (code/papers/jmr) and, optionally, the regime(s) to
# train: one name or several separated by commas, exported as REGIME. A hints_diag notebook guards each regime cell
# with `regime_selected(EXP, name)`, so the job trains only those regimes and then evaluates them; the same notebook
# run locally (no REGIME) trains every regime, reloading finished ones.
#   with a regime:    executed copy <notebook>.<regime>.narval.ipynb (commas become +), so parallel jobs never
#                     write the same file
#   without a regime: executed copy <notebook>.narval.ipynb
# Every regime of a notebook, one job each: slurm/submit-regimes-narval.sh <notebook> [regime ...] [-- sbatch options]
# One job by hand, from the paper folder on Narval:
#   sbatch --job-name=<notebook>-<regime> slurm/train-notebook-narval.sbatch train/<folder>/<notebook>.ipynb <regime>
# --time=6:00:00: one het-r2 regime ran at ~2.4 s/step on a Narval A100 (4,650 steps ~3.1 h), plus model load and
# het_eval. A job that times out continues its regime from its last checkpoint when resubmitted. A 20 GB MIG slice
# also fits (~13 GB peak VRAM): sbatch --gpus-per-node=a100_3g.20gb:1 --cpus-per-task=4 ...
set -euo pipefail

if [ "$#" -lt 1 ] || [ "$#" -gt 2 ]; then
    echo "Usage: sbatch --job-name=<name> slurm/train-notebook-narval.sbatch <folder>/<notebook>.ipynb [regime[,regime...]]" >&2
    exit 1
fi
NOTEBOOK_PATH="$1"
REGIME_ARG="${2:-}"

module load python/3.13.2 arrow/25.0.0
source ~/envs/kev-cu13/bin/activate
export HF_HOME=$HOME/projects/def-yuma/wadi/hf
export HF_HUB_OFFLINE=1
export TRANSFORMERS_OFFLINE=1
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export OMP_NUM_THREADS="${SLURM_CPUS_PER_TASK:-8}"

cd "$SLURM_SUBMIT_DIR"
if [ ! -f src/__init__.py ]; then
    echo "Submit from the paper folder (no src/__init__.py in $PWD)" >&2
    exit 1
fi
if [ ! -f "$NOTEBOOK_PATH" ]; then
    echo "Notebook $NOTEBOOK_PATH not found in $PWD" >&2
    exit 1
fi
NOTEBOOK_NAME="$(basename "$NOTEBOOK_PATH" .ipynb)"

if [ -n "$REGIME_ARG" ]; then
    # A notebook without regime guards would ignore REGIME and train every regime in every job
    if ! grep -q 'regime_selected(' "$NOTEBOOK_PATH"; then
        echo "$NOTEBOOK_PATH has no regime_selected(...) guards, so it would ignore REGIME=$REGIME_ARG" >&2
        exit 1
    fi
    export REGIME="$REGIME_ARG"
    OUTPUT_NAME="${NOTEBOOK_NAME}.${REGIME_ARG//,/+}.narval.ipynb"
else
    unset REGIME
    OUTPUT_NAME="${NOTEBOOK_NAME}.narval.ipynb"
fi

echo "job $SLURM_JOB_ID ($NOTEBOOK_PATH, REGIME=${REGIME:-<all>}) on $(hostname), started $(date)"
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader

# --output is relative to the notebook's own folder, so the executed copy lands next to the notebook
jupyter nbconvert --to notebook --execute "$NOTEBOOK_PATH" \
    --output "$OUTPUT_NAME" \
    --ExecutePreprocessor.kernel_name=kev-cu13 \
    --ExecutePreprocessor.timeout=-1

echo "finished $(date)"
