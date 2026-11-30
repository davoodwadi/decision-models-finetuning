#!/usr/bin/env bash
# Execute one Experiment 1 notebook via `jupyter nbconvert --execute` on a Compute Canada GPU / MIG slice.
#
# Resource flags (--gpus, --cpus-per-task, --mem, --time, --job-name, --output) are supplied by
# `cluster/submit.sh`. Executed notebook copies are written to `$SCRATCH/.../executed/` so `notebooks/`
# stays clean for future `cluster/push.sh` updates.
#
#SBATCH --account=def-yuma
#SBATCH --nodes=1
#SBATCH --ntasks=1

set -euo pipefail

if [[ $# -lt 1 ]]; then
    echo "Usage: sbatch cluster/train-notebook.sbatch <notebook.ipynb>" >&2
    exit 2
fi

NOTEBOOK="$1"
EXP1_DIR="${EXP1_DIR:-$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)}"
SCRATCH_ROOT="${SCRATCH}/experiments/sim-respondents-v2-exp1"
OUT_DIR="${SCRATCH_ROOT}/executed"
mkdir -p "${OUT_DIR}" "${SCRATCH_ROOT}/logs"

# Load Alliance modules and shared compiled Python venv (torch, transformers, peft, pyarrow, jupyter)
module --quiet load python/3.13.2 arrow/25.0.0
# shellcheck disable=SC1091
source "${HOME}/envs/kev-cu13/bin/activate"

# Strict offline HuggingFace cache (per-cluster location, see cluster/paths.sh) + allocator fragmentation guard
# shellcheck disable=SC1091
source "${EXP1_DIR}/cluster/paths.sh"
export HF_HOME="$(exp1_hf_home "${EXP1_CLUSTER:?EXP1_CLUSTER is set by cluster/submit.sh}")"
export HF_HUB_OFFLINE=1
export TRANSFORMERS_OFFLINE=1
export PYTORCH_CUDA_ALLOC_CONF="expandable_segments:True"
export OMP_NUM_THREADS="${SLURM_CPUS_PER_TASK:-1}"

cd "${EXP1_DIR}"
if [[ ! -f "${NOTEBOOK}" ]]; then
    echo "ERROR: notebook not found: ${EXP1_DIR}/${NOTEBOOK}" >&2
    exit 1
fi

# Fail-fast isolation check: src, data, kev, and models must all resolve inside this experiment folder
python - "${EXP1_DIR}" <<'PY'
import sys
from pathlib import Path
root = Path(sys.argv[1]).resolve()
sys.path.insert(0, str(root))
import src, data, kev, models
for name, mod in (("src", src), ("data", data), ("kev", kev), ("models", models)):
    path = Path(mod.__file__).resolve()
    if not path.is_relative_to(root):
        raise RuntimeError(f"Isolation check failed: {name} resolved outside {root}: {path}")
print(f"[isolated OK] src/data/vendor/{{kev,models}} all resolve inside {root}")
PY

STEM="$(basename "${NOTEBOOK}" .ipynb)"
OUT_NB="${OUT_DIR}/${STEM}-${SLURM_JOB_ID:-local}.ipynb"

echo "[sbatch] host=$(hostname) job=${SLURM_JOB_ID:-local} notebook=${NOTEBOOK}"
echo "[sbatch] executed output -> ${OUT_NB}"
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader || true

jupyter nbconvert --to notebook --execute \
    --ExecutePreprocessor.timeout=-1 \
    --output "${OUT_NB}" \
    "${NOTEBOOK}"
