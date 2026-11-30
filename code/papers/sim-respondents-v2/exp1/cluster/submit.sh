#!/usr/bin/env bash
# Submit one or more Experiment 1 notebooks (or folders of notebooks) to Slurm on rorqual, nibi, fir or narval,
# using shared GPU slices and the Alliance-recommended CPU/RAM per GPU by default (cluster read from $CC_CLUSTER).
#
# Run on the cluster inside its Experiment 1 folder (see cluster/paths.sh; `~/scratch/experiments/...` on Fir):
#   cluster/submit.sh notebooks/16-lora256-alpha128-lr5e-5-08b-drones-electricity.ipynb
#   cluster/submit.sh notebooks/16-*.ipynb notebooks/17-*.ipynb
#   cluster/submit.sh --mig 3g.40gb --time 03:00:00 notebooks/12-lora128-lr5e-5-08b-drones-electricity.ipynb
#   cluster/submit.sh --dry-run notebooks/16-*.ipynb
set -euo pipefail

MIG_OVERRIDE=""
TIME_OVERRIDE=""
DRY_RUN=0
TARGETS=()

while [[ $# -gt 0 ]]; do
    case "$1" in
        --mig)      MIG_OVERRIDE="$2"; shift 2 ;;
        --time)     TIME_OVERRIDE="$2"; shift 2 ;;
        -n|--dry-run) DRY_RUN=1; shift ;;
        -h|--help)
            sed -n '2,10p' "$0"
            exit 0
            ;;
        *) TARGETS+=("$1"); shift ;;
    esac
done

if [[ ${#TARGETS[@]} -eq 0 ]]; then
    echo "Usage: $0 [--mig 1g.10gb|2g.20gb|3g.40gb|h100 (narval: a100_1g.5gb|a100_2g.10gb|a100_3g.20gb|a100)] [--time HH:MM:SS] [-n|--dry-run] <notebook.ipynb|folder>..." >&2
    exit 2
fi

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
EXP1_DIR="$(cd "${SCRIPT_DIR}/.." && pwd)"
SBATCH_SCRIPT="${SCRIPT_DIR}/train-notebook.sbatch"
# Each Alliance cluster sets $SCRATCH at login (e.g. /scratch/wadi, or $HOME/scratch on Fir)
LOGS_DIR="${SCRATCH:?SCRATCH is not set}/experiments/sim-respondents-v2-exp1/logs"

# Detect the cluster for its CPU/RAM-per-GPU limits: Alliance clusters set $CC_CLUSTER (rorqual, nibi, fir);
# hostnames are not reliable (Fir's login node is just "login1"). EXP1_CLUSTER overrides it (used by tests).
if [[ -n "${EXP1_CLUSTER:-}" ]]; then
    CLUSTER="${EXP1_CLUSTER}"
elif [[ -n "${CC_CLUSTER:-}" ]]; then
    CLUSTER="${CC_CLUSTER}"
else
    echo "ERROR: cannot tell which cluster this is (\$CC_CLUSTER unset); set EXP1_CLUSTER=rorqual|nibi|fir" >&2
    exit 2
fi
case "${CLUSTER}" in
    rorqual|nibi|fir|narval) ;;
    *) echo "ERROR: unsupported cluster '${CLUSTER}' (expected rorqual, nibi, fir or narval)" >&2; exit 2 ;;
esac

# Collect all .ipynb files (expanding folders in sorted order)
NOTEBOOKS=()
for target in "${TARGETS[@]}"; do
    if [[ -d "${target}" ]]; then
        while IFS= read -r nb; do
            NOTEBOOKS+=("${nb}")
        done < <(find "${target}" -maxdepth 1 -name '*.ipynb' ! -name '*.ipynb_checkpoints*' | sort)
    elif [[ -f "${target}" ]]; then
        NOTEBOOKS+=("${target}")
    else
        echo "ERROR: target not found: ${target}" >&2
        exit 1
    fi
done

if [[ ${#NOTEBOOKS[@]} -eq 0 ]]; then
    echo "ERROR: no .ipynb files matched" >&2
    exit 1
fi

[[ "${DRY_RUN}" -eq 0 ]] && mkdir -p "${LOGS_DIR}"

resolve_resources() {
    local mig="$1"
    case "${CLUSTER}:${mig}" in
        rorqual:1g.10gb) echo "nvidia_h100_80gb_hbm3_1g.10gb:1 2 15G" ;;
        rorqual:2g.20gb) echo "nvidia_h100_80gb_hbm3_2g.20gb:1 4 30G" ;;
        rorqual:3g.40gb) echo "nvidia_h100_80gb_hbm3_3g.40gb:1 8 60G" ;;
        rorqual:h100)    echo "h100:1 16 120G" ;;
        nibi:1g.10gb)    echo "nvidia_h100_80gb_hbm3_1g.10gb:1 2 31G" ;;
        nibi:2g.20gb)    echo "nvidia_h100_80gb_hbm3_2g.20gb:1 4 62G" ;;
        nibi:3g.40gb)    echo "nvidia_h100_80gb_hbm3_3g.40gb:1 6 124G" ;;
        nibi:h100)       echo "h100:1 14 250G" ;;
        fir:1g.10gb)     echo "nvidia_h100_80gb_hbm3_1g.10gb:1 1 35G" ;;
        fir:2g.20gb)     echo "nvidia_h100_80gb_hbm3_2g.20gb:1 3 70G" ;;
        fir:3g.40gb)     echo "nvidia_h100_80gb_hbm3_3g.40gb:1 6 140G" ;;
        fir:h100)        echo "h100:1 12 280G" ;;
        narval:a100_1g.5gb)  echo "a100_1g.5gb:1 1 15G" ;;
        narval:a100_2g.10gb) echo "a100_2g.10gb:1 3 31G" ;;
        narval:a100_3g.20gb) echo "a100_3g.20gb:1 6 62G" ;;
        narval:a100)         echo "a100:1 12 124G" ;;
        *)
            echo "ERROR: unsupported cluster/mig '${CLUSTER}:${mig}' (H100 clusters: 1g.10gb, 2g.20gb, 3g.40gb, h100; narval: a100_1g.5gb, a100_2g.10gb, a100_3g.20gb, a100)" >&2
            return 1
            ;;
    esac
}

for nb in "${NOTEBOOKS[@]}"; do
    STEM="$(basename "${nb}" .ipynb)"
    STEM_LC="$(echo "${STEM}" | tr '[:upper:]' '[:lower:]')"

    # Conservative MIG + walltime defaults inferred from notebook name (override with --mig / --time)
    if [[ -n "${MIG_OVERRIDE}" ]]; then
        MIG="${MIG_OVERRIDE}"
    elif [[ "${CLUSTER}" == "narval" ]]; then
        # Narval has A100-40GB GPUs; its largest slice is 3g.20gb, so 4B and 9B take a whole A100
        if [[ "${STEM_LC}" == *9b* || "${STEM_LC}" == *4b* ]]; then
            MIG="a100"
        else
            MIG="a100_3g.20gb"
        fi
    elif [[ "${STEM_LC}" == *9b* ]]; then
        MIG="3g.40gb"
    elif [[ "${STEM_LC}" == *4b* ]]; then
        MIG="2g.20gb"
    else
        # 0.8B notebooks (02-07) with gradient_checkpointing=False peak at <=17.4 GiB -> 2g.20gb (1/4 H100).
        # Pass `--mig 1g.10gb` if the notebook sets GRADIENT_CHECKPOINTING = True (~3.7 GiB peak).
        MIG="2g.20gb"
    fi

    if [[ -n "${TIME_OVERRIDE}" ]]; then
        WALLTIME="${TIME_OVERRIDE}"
    elif [[ "${STEM_LC}" == *9b* ]]; then
        WALLTIME="23:30:00"
    elif [[ "${STEM_LC}" == *4b* ]]; then
        WALLTIME="12:00:00"
    else
        WALLTIME="06:00:00"
    fi
    # A100s (Narval) are slower than H100s: double the default walltime (estimate until a Narval run is timed)
    if [[ -z "${TIME_OVERRIDE}" && "${CLUSTER}" == "narval" ]]; then
        case "${WALLTIME}" in
            06:00:00) WALLTIME="12:00:00" ;;
            12:00:00) WALLTIME="24:00:00" ;;
            23:30:00) WALLTIME="47:00:00" ;;
        esac
    fi

    # Resolve outside a process substitution so an unknown slice stops the script instead of submitting empty values
    RESOURCES="$(resolve_resources "${MIG}")"
    read -r GRES CPUS MEM <<< "${RESOURCES}"

    CMD=(
        sbatch
        --account=def-yuma
        "--job-name=${STEM}"
        "--gpus=${GRES}"
        "--cpus-per-task=${CPUS}"
        "--mem=${MEM}"
        "--time=${WALLTIME}"
        "--output=${LOGS_DIR}/${STEM}-%j.out"
        "--export=ALL,EXP1_DIR=${EXP1_DIR},EXP1_CLUSTER=${CLUSTER}"
        "${SBATCH_SCRIPT}"
        "${nb}"
    )

    if [[ "${DRY_RUN}" -eq 1 ]]; then
        echo "[DRY-RUN] ${nb} -> ${CLUSTER} mig=${MIG} (${CPUS}c/${MEM}, time=${WALLTIME})"
        echo "  ${CMD[*]}"
    else
        echo "[SUBMIT] ${nb} -> ${CLUSTER} mig=${MIG} (${CPUS}c/${MEM}, time=${WALLTIME})"
        "${CMD[@]}"
    fi
done
