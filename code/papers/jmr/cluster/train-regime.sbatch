#!/usr/bin/env bash
# Submit one JMR het-r2 ablation regime (or --prep-only) on Narval.
#
# Usage (from code/papers/jmr on Narval):
#   sbatch cluster/train-regime.sbatch --prep-only
#   sbatch cluster/train-regime.sbatch --regime legacy_unscaled_r2
#   sbatch cluster/train-regime.sbatch --regime rms_scaled_r2_w3
#
# Optional: swap `--gres=gpu:a100:1` for `--gres=gpu:a100_3g.20gb:1` (20 GB MIG, ~13 GB peak VRAM)
# if the full A100 queue is busy. One regime runs at ~2.5 s/step on a Narval A100 (4,650 steps ~3.3 h, plus het_eval);
# a job that times out resumes from its last checkpoint when resubmitted with the same --regime.
#
#SBATCH --account=def-yuma
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --gres=gpu:a100:1
#SBATCH --time=04:00:00
#SBATCH --job-name=jmr-het-r2
#SBATCH --output=%x-%j.out

set -euo pipefail

if [[ $# -lt 1 ]]; then
    echo "Usage: sbatch cluster/train-regime.sbatch [--prep-only | --regime <name> [extra args...]]" >&2
    exit 2
fi

PAPER_DIR="${SLURM_SUBMIT_DIR:-$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)}"
if [[ ! -f "${PAPER_DIR}/cluster/run_ablation_regime.py" ]]; then
    echo "ERROR: submit from code/papers/jmr (missing ${PAPER_DIR}/cluster/run_ablation_regime.py)" >&2
    exit 1
fi

module --quiet load python/3.13.2 arrow/25.0.0
# shellcheck disable=SC1091
source "${HOME}/envs/kev-cu13/bin/activate"

export HF_HOME="${HOME}/projects/def-yuma/wadi/hf"
export HF_HUB_OFFLINE=1
export TRANSFORMERS_OFFLINE=1
export PYTORCH_CUDA_ALLOC_CONF="expandable_segments:True"
export OMP_NUM_THREADS="${SLURM_CPUS_PER_TASK:-4}"
export PYTHONUNBUFFERED=1

cd "${PAPER_DIR}"
echo "[sbatch] host=$(hostname) job=${SLURM_JOB_ID:-local} args=$*"
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader

python cluster/run_ablation_regime.py "$@"
