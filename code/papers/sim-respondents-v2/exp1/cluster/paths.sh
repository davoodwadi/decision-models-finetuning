#!/usr/bin/env bash
# Per-cluster storage locations for Experiment 1, sourced by push.sh, pull.sh and train-notebook.sbatch.
#
# rorqual, nibi: the def-yuma project space (~/links/projects/def-yuma -> /project/6028335).
# narval:        the def-yuma project space, linked as ~/projects/def-yuma (no ~/links on Narval).
# fir:           $SCRATCH, because def-yuma has no project directory on Fir yet. Scratch has no backup and
#                files whose ctime and atime are both older than 60 days are purged on the 15th of each month,
#                so pull finished runs promptly. Switch Fir to project space once Alliance creates it.

# Experiment folder, relative to $HOME on the cluster (as used by ssh and rsync from the laptop).
exp1_remote_root() {
    local cluster="$1"
    case "${cluster}" in
        rorqual|nibi) echo "links/projects/def-yuma/wadi/experiments/sim-respondents-v2-exp1" ;;
        fir)          echo "scratch/experiments/sim-respondents-v2-exp1" ;;
        narval)       echo "projects/def-yuma/wadi/experiments/sim-respondents-v2-exp1" ;;
        *) echo "ERROR: no Experiment 1 folder defined for cluster '${cluster}'" >&2; return 1 ;;
    esac
}

# Offline HuggingFace cache (HF_HOME), as an absolute path; call this on the cluster itself.
exp1_hf_home() {
    local cluster="$1"
    case "${cluster}" in
        rorqual|nibi) echo "${HOME}/links/projects/def-yuma/wadi/hf" ;;
        fir)          echo "${SCRATCH:?SCRATCH is not set}/hf" ;;
        narval)       echo "${HOME}/projects/def-yuma/wadi/hf" ;;
        *) echo "ERROR: no HuggingFace cache defined for cluster '${cluster}'" >&2; return 1 ;;
    esac
}
