#!/usr/bin/env bash
# Pull JMR exploration run logs, validation trajectories, segments, and het_eval predictions from Narval, plus the
# notebooks Narval jobs executed (`train/<subpath>/*.narval.ipynb`, from slurm/train-notebook-narval.sbatch).
# Checkpoints (`checkpoints/`) are always excluded (~1.4 GB per regime).
#
# Usage:
#   ./code/papers/jmr/cluster/pull-narval.sh                      # pull het-r2-ablation + data-scaling (runs + notebooks)
#   ./code/papers/jmr/cluster/pull-narval.sh --subpath k-ablation # pull only one folder under runs/explore/
#   ./code/papers/jmr/cluster/pull-narval.sh -n                   # rsync dry run
set -euo pipefail

REMOTE_HOST="${NARVAL_HOST:-narval}"
REMOTE_DIR="${NARVAL_REMOTE_DIR:-projects/def-yuma/wadi/decision-models-finetuning/code}"
DEFAULT_SUBPATHS=("het-r2-ablation" "data-scaling")
SUBPATHS=()
EXTRA_ARGS=()

while [[ $# -gt 0 ]]; do
    case "$1" in
        --subpath)
            if [[ $# -lt 2 ]]; then
                echo "ERROR: --subpath requires a value" >&2
                exit 2
            fi
            SUBPATHS+=("$2")
            shift 2
            ;;
        *)
            EXTRA_ARGS+=("$1")
            shift
            ;;
    esac
done
EXPLICIT_SUBPATH=1
if [[ ${#SUBPATHS[@]} -eq 0 ]]; then
    SUBPATHS=("${DEFAULT_SUBPATHS[@]}")
    EXPLICIT_SUBPATH=0
fi

REPO_ROOT="$(cd "$(dirname "$0")/../../../.." && pwd)"

for SUBPATH in "${SUBPATHS[@]}"; do
    LOCAL_RUN_DIR="${REPO_ROOT}/code/papers/jmr/runs/explore/${SUBPATH}/"
    REMOTE_RUN_DIR="${REMOTE_HOST}:${REMOTE_DIR}/papers/jmr/runs/explore/${SUBPATH}/"
    mkdir -p "${LOCAL_RUN_DIR}"

    echo "[pull-narval] ${REMOTE_RUN_DIR} -> ${LOCAL_RUN_DIR} (checkpoints excluded)"
    set +e
    rsync -av --update --exclude='checkpoints/' "${EXTRA_ARGS[@]}" "${REMOTE_RUN_DIR}" "${LOCAL_RUN_DIR}"
    RSYNC_RC=$?
    set -e
    if [[ ${RSYNC_RC} -ne 0 ]]; then
        if [[ ${EXPLICIT_SUBPATH} -eq 0 && ${RSYNC_RC} -eq 23 ]]; then
            echo "[pull-narval] WARNING: ${REMOTE_RUN_DIR} not present on remote yet (rsync exit 23); skipping" >&2
        else
            exit ${RSYNC_RC}
        fi
    fi

    # Executed notebooks are optional: a folder without Narval notebook jobs has none, so a failure here only warns
    LOCAL_NB_DIR="${REPO_ROOT}/code/papers/jmr/train/${SUBPATH}/"
    REMOTE_NB_DIR="${REMOTE_HOST}:${REMOTE_DIR}/papers/jmr/train/${SUBPATH}/"
    mkdir -p "${LOCAL_NB_DIR}"
    echo "[pull-narval] ${REMOTE_NB_DIR}*.narval.ipynb -> ${LOCAL_NB_DIR}"
    if ! rsync -av --update --include='*.narval.ipynb' --exclude='*' "${EXTRA_ARGS[@]}" "${REMOTE_NB_DIR}" "${LOCAL_NB_DIR}"; then
        echo "[pull-narval] WARNING: could not pull executed notebooks from ${REMOTE_NB_DIR}" >&2
    fi
done
