#!/usr/bin/env bash
# One-way Laptop -> Compute Canada push for Experiment 1 (`sim-respondents-v2/exp1`).
#
# Pushes ONLY code, frozen data, notebooks, and Experiment 1's own vendored copies of `kev/` and `models/`
# into `~/links/projects/def-yuma/wadi/experiments/sim-respondents-v2-exp1/`.
# Each owned subfolder is synced individually with `--checksum`, so cluster `runs/` and `.cache/` can
# NEVER be touched, overwritten, or deleted by this script.
#
# Usage:
#   cluster/push.sh rorqual -n    # dry-run preview (makes no remote changes)
#   cluster/push.sh rorqual       # push to rorqual
#   cluster/push.sh nibi          # push to nibi
set -euo pipefail

if [[ $# -lt 1 ]]; then
    echo "Usage: $0 <rorqual|nibi|fir|narval> [-n|--dry-run]" >&2
    exit 2
fi

CLUSTER="$1"
shift
case "${CLUSTER}" in
    rorqual|nibi|fir|narval) ;;
    *) echo "ERROR: cluster must be 'rorqual', 'nibi', 'fir' or 'narval', got '${CLUSTER}'" >&2; exit 2 ;;
esac

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
EXP1_DIR="$(cd "${SCRIPT_DIR}/.." && pwd)"
CODE_ROOT="$(cd "${EXP1_DIR}/../../.." && pwd)"
# Experiment folder on this cluster (project space on rorqual/nibi, $SCRATCH on Fir; see cluster/paths.sh)
# shellcheck disable=SC1091
source "${SCRIPT_DIR}/paths.sh"
REMOTE_ROOT="$(exp1_remote_root "${CLUSTER}")"
# Expanded on the cluster: each cluster sets its own $SCRATCH (e.g. /scratch/wadi, or $HOME/scratch on Fir)
SCRATCH_ROOT='${SCRATCH}/experiments/sim-respondents-v2-exp1'

# Detect dry-run so `-n` stays 100% side-effect-free on the cluster
IS_DRY_RUN=0
for arg in "$@"; do
    case "${arg}" in
        -n|--dry-run) IS_DRY_RUN=1 ;;
    esac
done

STAGE_DIR="$(mktemp -d "${TMPDIR:-/tmp}/exp1-push-XXXXXX")"
trap 'rm -rf "${STAGE_DIR}"' EXIT

# Stage Experiment 1's own code + frozen data + notebooks + vendored kev/ & models/
mkdir -p "${STAGE_DIR}/vendor"
for sub in src data notebooks cluster tests; do
    rsync -a \
        --exclude '__pycache__/' \
        --exclude '*.pyc' \
        --exclude '.pytest_cache/' \
        --exclude '.ipynb_checkpoints/' \
        "${EXP1_DIR}/${sub}/" "${STAGE_DIR}/${sub}/"
done
rsync -a --exclude '__pycache__/' --exclude '*.pyc' "${CODE_ROOT}/kev/kev/" "${STAGE_DIR}/vendor/kev/"
rsync -a --exclude '__pycache__/' --exclude '*.pyc' "${CODE_ROOT}/models/" "${STAGE_DIR}/vendor/models/"
chmod +x "${STAGE_DIR}/cluster/"*.sh "${STAGE_DIR}/cluster/train-notebook.sbatch"

# Record exact git provenance so run.json captures commit SHA outside any .git worktree
python3 - "${EXP1_DIR}" "${STAGE_DIR}/PUSH_MANIFEST.json" "${CLUSTER}" <<'PY'
from datetime import datetime, timezone
import json, subprocess, sys
from pathlib import Path

exp1_dir, out_path, cluster = Path(sys.argv[1]), Path(sys.argv[2]), sys.argv[3]
commit = subprocess.run(["git", "rev-parse", "HEAD"], cwd=exp1_dir, capture_output=True, text=True, check=True).stdout.strip()
dirty = bool(subprocess.run(["git", "status", "--porcelain"], cwd=exp1_dir, capture_output=True, text=True, check=True).stdout.strip())
out_path.write_text(json.dumps({
    "experiment": "sim-respondents-v2-exp1",
    "cluster": cluster,
    "commit": commit,
    "uncommitted_changes": dirty,
    "pushed_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
}, indent=2) + "\n")
PY

echo "[push] cluster=${CLUSTER} bundle=$(du -sh "${STAGE_DIR}" | awk '{print $1}')"
echo "[push] destination=${CLUSTER}:${REMOTE_ROOT}/ (runs/ and .cache/ are NEVER touched)"

if [[ "${IS_DRY_RUN}" -eq 1 ]]; then
    if ! ssh "${CLUSTER}" "test -d '${REMOTE_ROOT}/src'"; then
        echo "[push] DRY RUN: ${REMOTE_ROOT}/ does not exist yet; first push will upload:"
        (cd "${STAGE_DIR}" && find . -maxdepth 3 -not -path '.' | sort)
        exit 0
    fi
else
    ssh "${CLUSTER}" "mkdir -p '${REMOTE_ROOT}'/{src,data,notebooks,cluster,tests,vendor,runs,.cache} \"${SCRATCH_ROOT}\"/{executed,logs}"
fi

# Sync each owned code subfolder individually so runs/ and .cache/ can never be touched
for sub in src data notebooks cluster tests vendor; do
    rsync -av --checksum --delete "${STAGE_DIR}/${sub}/" "${CLUSTER}:${REMOTE_ROOT}/${sub}/" "$@"
done
rsync -av --checksum "${STAGE_DIR}/PUSH_MANIFEST.json" "${CLUSTER}:${REMOTE_ROOT}/PUSH_MANIFEST.json" "$@"

echo "[push] done."
