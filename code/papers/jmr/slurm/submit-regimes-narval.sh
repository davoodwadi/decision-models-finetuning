#!/bin/bash
# Submits one slurm/train-notebook-narval.sbatch job per regime of a hints_diag notebook, all at once, each training
# only its regime (REGIME) and saving its executed copy as <notebook>.<regime>.narval.ipynb. With no regimes named,
# every regime with a `regime_selected(EXP, "<name>")` cell in the notebook gets a job. A finished regime only reloads
# and re-evaluates, so name the ones still to train.
# Each job is named <notebook>-<regime> (log: <notebook>-<regime>-<jobid>.out in the paper folder).
# Options after -- go to sbatch and override the script's defaults (a100, 8 CPUs, 48G, 6 h).
# Parallel jobs share the data split and step-0 caches; they are written atomically, so jobs that start before the
# caches exist only repeat that work. Each job's het_eval/diag_summary.json holds only its own regime: run the notebook
# once without REGIME afterwards (locally, or sbatch the notebook alone) to write the summary of every regime.
# Run on Narval from anywhere:
#   slurm/submit-regimes-narval.sh train/<folder>/<notebook>.ipynb
#   slurm/submit-regimes-narval.sh train/<folder>/<notebook>.ipynb legacy_unscaled_r2 rms_scaled_r2_w3
#   slurm/submit-regimes-narval.sh train/<folder>/<notebook>.ipynb legacy_unscaled_r2 -- --time=4:00:00
set -euo pipefail

if [ "$#" -lt 1 ]; then
    echo "Usage: slurm/submit-regimes-narval.sh <folder>/<notebook>.ipynb [regime ...] [-- sbatch options...]" >&2
    exit 1
fi
NOTEBOOK_PATH="$1"
shift
REGIMES=()
while [ "$#" -gt 0 ] && [ "$1" != "--" ]; do
    REGIMES+=("$1")
    shift
done
[ "${1:-}" = "--" ] && shift
SBATCH_OPTS=("$@")

# sbatch runs the job from the folder it is called in: the paper folder
cd "$(dirname "$0")/.."
if [ ! -f "$NOTEBOOK_PATH" ]; then
    echo "Notebook $NOTEBOOK_PATH not found in $PWD" >&2
    exit 1
fi
NOTEBOOK_NAME="$(basename "$NOTEBOOK_PATH" .ipynb)"

# The notebook's trainable regimes: the names in its regime_selected(EXP, "<name>") guards
mapfile -t KNOWN < <(grep -o 'regime_selected(EXP, \\"[A-Za-z0-9_]*\\")' "$NOTEBOOK_PATH" | sed 's/.*\\"\(.*\)\\")/\1/' | awk '!seen[$0]++')
if [ "${#KNOWN[@]}" -eq 0 ]; then
    echo "$NOTEBOOK_PATH has no regime_selected(EXP, \"<name>\") cells" >&2
    exit 1
fi
if [ "${#REGIMES[@]}" -eq 0 ]; then
    REGIMES=("${KNOWN[@]}")
fi
for regime in "${REGIMES[@]}"; do
    if ! printf '%s\n' "${KNOWN[@]}" | grep -qx "$regime"; then
        echo "Unknown regime $regime; the notebook has: ${KNOWN[*]}" >&2
        exit 1
    fi
done

for regime in "${REGIMES[@]}"; do
    sbatch --job-name="${NOTEBOOK_NAME}-${regime}" "${SBATCH_OPTS[@]}" slurm/train-notebook-narval.sbatch "$NOTEBOOK_PATH" "$regime"
done
echo "Submitted ${#REGIMES[@]} jobs from $NOTEBOOK_PATH"
