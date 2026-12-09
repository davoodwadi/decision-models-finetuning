#!/usr/bin/env bash
# Push JMR code, shared `models/` + `kev/kev/` packages, JMR processed data parquets, and every notebook in `train/`
# (executed copies excluded; ~40 MB total) to Narval.
# Laptop -> Narval only; nothing is deleted on Narval, and --update preserves newer remote files.
# Pass extra rsync flags directly, e.g. `./code/papers/jmr/cluster/push-narval.sh -n` for a dry run.
set -euo pipefail

REMOTE_HOST="${NARVAL_HOST:-narval}"
REMOTE_DIR="${NARVAL_REMOTE_DIR:-projects/def-yuma/wadi/decision-models-finetuning/code}"

REPO_ROOT="$(cd "$(dirname "$0")/../../../.." && pwd)"
cd "${REPO_ROOT}/code"

rsync -avR --update \
    --exclude='__pycache__/' \
    --exclude='*.pyc' \
    --exclude='raw/' \
    --exclude='*.narval.ipynb' \
    --exclude='*.rorqual.ipynb' \
    --exclude='*.nibi.ipynb' \
    --rsync-path="mkdir -p ${REMOTE_DIR} && rsync" \
    models \
    kev/kev \
    papers/jmr/src \
    papers/jmr/cluster \
    papers/jmr/slurm \
    papers/jmr/data \
    papers/jmr/train \
    "${REMOTE_HOST}:${REMOTE_DIR}/" "$@"
