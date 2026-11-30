#!/usr/bin/env bash
# One-way Compute Canada -> Laptop pull of Experiment 1 runs (`sim-respondents-v2/exp1`).
#
# Pulls newer or missing runs from `<cluster>:.../experiments/sim-respondents-v2-exp1/runs/` directly into
# local `exp1/runs/`, with `checkpoints/best.pt` but WITHOUT `checkpoints/last.pt` by default: last.pt (optimizer,
# scheduler and RNG state, ~3x best.pt) is only needed to resume training, so pass `--with-last` to pull it too. Uses a single `rsync` transfer (`--filter=merge ...`) so only
# approved run folders are ever scanned or transferred and SSH ControlMaster sessions are never exhausted.
#
# Safety invariants (evaluated per run folder before syncing):
#   - Local-only runs (not present on the cluster) are never touched or deleted.
#   - Remote runs with 0 completed steps and status != 'finished' are skipped (nothing trained yet).
#   - New cluster runs (with steps > 0 or status == 'finished') are pulled in full (`best.pt`, `run.json`, CSVs,
#     `test_best/`; plus `last.pt` with `--with-last`).
#   - Matching runs (`created` timestamp matches): pulled when remote is at least as far along as local and
#     differs (size/mtime rsync transfers only changed files; unchanged checkpoints transfer 0 bytes); skipped
#     automatically if local is already up to date or strictly ahead.
#   - Different runs (`created` timestamp differs): replaces only an empty 0-step non-finished local stub;
#     refuses to overwrite any local run that is finished or has trained steps > 0 unless `--force` is given.
#   - Always excludes `*.tmp` atomic staging files.
#   - Also copies `.cache/persona_study/` files missing locally (--ignore-existing; never `.cache/encs_*`).
#
# Usage:
#   cluster/pull.sh rorqual -n                 # dry-run preview of per-run decisions + file diffs
#   cluster/pull.sh rorqual                    # pull all newer/missing runs (best.pt, no last.pt) into exp1/runs/
#   cluster/pull.sh rorqual --with-last        # also pull last.pt (to resume a run locally)
#   cluster/pull.sh rorqual --no-checkpoints   # pull metadata/CSVs/test_best/ only
#   cluster/pull.sh nibi                       # pull from nibi into exp1/runs/
set -euo pipefail

if [[ $# -lt 1 ]]; then
    echo "Usage: $0 <rorqual|nibi|fir|narval> [-n|--dry-run] [--no-checkpoints | --with-last] [--force]" >&2
    exit 2
fi

CLUSTER="$1"
shift
case "${CLUSTER}" in
    rorqual|nibi|fir|narval) ;;
    *) echo "ERROR: cluster must be 'rorqual', 'nibi', 'fir' or 'narval', got '${CLUSTER}'" >&2; exit 2 ;;
esac

DRY_RUN=0
NO_CHECKPOINTS=0
WITH_LAST=0
FORCE=0
while [[ $# -gt 0 ]]; do
    case "$1" in
        -n|--dry-run)     DRY_RUN=1; shift ;;
        --no-checkpoints) NO_CHECKPOINTS=1; shift ;;
        --with-last)      WITH_LAST=1; shift ;;
        --force)          FORCE=1; shift ;;
        *) echo "ERROR: unknown flag '$1'" >&2; exit 2 ;;
    esac
done

if [[ "${NO_CHECKPOINTS}" -eq 1 && "${WITH_LAST}" -eq 1 ]]; then
    echo "ERROR: --no-checkpoints and --with-last contradict each other" >&2
    exit 2
fi

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
EXP1_DIR="$(cd "${SCRIPT_DIR}/.." && pwd)"
# Experiment folder on this cluster (project space on rorqual/nibi, $SCRATCH on Fir; see cluster/paths.sh)
# shellcheck disable=SC1091
source "${SCRIPT_DIR}/paths.sh"
REMOTE_ROOT="$(exp1_remote_root "${CLUSTER}")"
REMOTE_RUNS="${REMOTE_ROOT}/runs"
LOCAL_RUNS="${EXP1_DIR}/runs"

FILTER_FILE="$(mktemp "${TMPDIR:-/tmp}/exp1-pull-filter-XXXXXX")"
trap 'rm -f "${FILTER_FILE}"' EXIT

# Open a reusable SSH connection up front (visible MFA prompt) when none is running yet
if ! ssh -O check "${CLUSTER}" 2>/dev/null; then
    echo "[pull] opening SSH connection to ${CLUSTER} (MFA prompt follows)"
    ssh -fN "${CLUSTER}"
fi

# Copy new .cache/persona_study/ files (training items + step-0 validations) that this laptop does not have yet.
# Safe: file names hash the full cache key (code, data, persona, model), the key is re-checked on load, existing
# local files are never overwritten (--ignore-existing), and in-progress *.tmp files are skipped.
# Not .cache/encs_*.pkl: their key omits the encoding code, so a cluster copy could be stale under a current name.
REMOTE_CACHE="${REMOTE_ROOT}/.cache/persona_study"
LOCAL_CACHE="${EXP1_DIR}/.cache/persona_study"
if ssh -o BatchMode=yes "${CLUSTER}" "test -d '${REMOTE_CACHE}'"; then
    echo "[pull] syncing new .cache/persona_study/ files from ${CLUSTER} (existing local files are kept)"
    CACHE_RSYNC_ARGS=(-ah --itemize-changes --ignore-existing --exclude '*.tmp' --timeout=60)
    [[ "${DRY_RUN}" -eq 1 ]] && CACHE_RSYNC_ARGS+=(-n)
    [[ "${DRY_RUN}" -eq 0 ]] && mkdir -p "${LOCAL_CACHE}"
    rsync "${CACHE_RSYNC_ARGS[@]}" "${CLUSTER}:${REMOTE_CACHE}/" "${LOCAL_CACHE}/" < /dev/null
else
    echo "[pull] no .cache/persona_study/ on ${CLUSTER} yet; skipping cache sync"
fi

# Inspect remote vs. local run metadata (`created`, `status`, completed steps, checkpoint mtime/size) and emit a pull plan
PLAN_LINES="$(python3 - "${CLUSTER}" "${REMOTE_RUNS}" "${LOCAL_RUNS}" "${FORCE}" "${NO_CHECKPOINTS}" "${WITH_LAST}" <<'PY'
import json
import subprocess
import sys
from pathlib import Path

cluster = sys.argv[1]
remote_runs = sys.argv[2]
local_runs = Path(sys.argv[3])
force_flag = sys.argv[4] == "1"
no_checkpoints = sys.argv[5] == "1"
# last.pt only counts towards "up to date" when it is being pulled (--with-last)
with_last = sys.argv[6] == "1"


def count_completed_steps(run_dir: Path) -> int:
    csv_path = run_dir / "steps.csv"
    if not csv_path.is_file():
        return 0
    with csv_path.open("r", encoding="utf-8") as fh:
        lines = sum(1 for line in fh if line.strip())
    return max(0, lines - 1)


def file_sig(path: Path) -> list[int] | None:
    if not path.is_file():
        return None
    st = path.stat()
    return [int(st.st_mtime), int(st.st_size)]


remote_probe = f"""python3 - '{remote_runs}' <<'RPY'
import json, sys
from pathlib import Path
root = Path.home() / sys.argv[1]
def file_sig(p: Path):
    if not p.is_file():
        return None
    st = p.stat()
    return [int(st.st_mtime), int(st.st_size)]
out = {{}}
if root.is_dir():
    for rj in sorted(root.rglob("run.json")):
        rel = rj.parent.relative_to(root).as_posix()
        info = json.loads(rj.read_text())
        csv_path = rj.parent / "steps.csv"
        steps = 0
        if csv_path.is_file():
            with csv_path.open("r", encoding="utf-8") as fh:
                steps = max(0, sum(1 for line in fh if line.strip()) - 1)
        out[rel] = {{
            "status": info["status"],
            "created": info["created"],
            "steps": steps,
            "best_sig": file_sig(rj.parent / "checkpoints" / "best.pt"),
            "last_sig": file_sig(rj.parent / "checkpoints" / "last.pt"),
            "has_test_best": (rj.parent / "test_best" / "metrics.csv").is_file(),
        }}
print(json.dumps(out))
RPY"""

# BatchMode: never fall back to a hidden MFA login (output is captured, so a prompt would look like a hang)
proc = subprocess.run(["ssh", "-o", "BatchMode=yes", cluster, remote_probe], capture_output=True, text=True)
if proc.returncode != 0:
    err = proc.stderr.strip()
    if "Session open refused by peer" in err:
        raise SystemExit(
            f"ERROR: SSH ControlMaster for {cluster} refused a new session (MaxSessions reached).\n"
            f"Reset it with:  ssh -O exit {cluster}\n"
            f"Then reconnect or re-run pull.sh."
        )
    if "Permission denied" in err:
        raise SystemExit(
            f"ERROR: no open SSH connection to {cluster} could be reused.\n"
            f"Re-run pull.sh; it opens one first (MFA prompt)."
        )
    raise SystemExit(f"ERROR: ssh {cluster} probe failed (code {proc.returncode}):\n{err}")

remote_map = json.loads(proc.stdout)
if not remote_map:
    print(f"[pull] No runs found on {cluster}:{remote_runs}/", file=sys.stderr)
    sys.exit(0)

for rel, rinfo in sorted(remote_map.items()):
    local_dir = local_runs / rel
    local_rj = local_dir / "run.json"
    r_status, r_created, r_steps = rinfo["status"], rinfo["created"], int(rinfo["steps"])

    # Skip remote runs that haven't completed even 1 training step yet (unless --force)
    if not force_flag and r_status != "finished" and r_steps == 0:
        print(f"SKIP\t0\t{r_status}\t{rel}\tnothing trained yet on {cluster} (status={r_status}, steps=0)")
        continue

    if not local_rj.is_file():
        action, replace_stub, reason = "PULL", "0", f"new on {cluster} (status={r_status}, steps={r_steps})"
    else:
        linfo = json.loads(local_rj.read_text())
        l_status, l_created = linfo["status"], linfo["created"]
        l_steps = count_completed_steps(local_dir)
        l_best_sig = file_sig(local_dir / "checkpoints" / "best.pt")
        l_last_sig = file_sig(local_dir / "checkpoints" / "last.pt")
        l_has_test_best = (local_dir / "test_best" / "metrics.csv").is_file()
        ckpts_match = no_checkpoints or (
            l_best_sig == rinfo["best_sig"] and (not with_last or l_last_sig == rinfo["last_sig"])
        )

        if l_created == r_created:
            if l_status == "finished" and r_status != "finished":
                action, replace_stub = ("PULL" if force_flag else "SKIP"), "0"
                reason = f"local already finished ({l_steps} steps) while {cluster} is {r_status} ({r_steps} steps)"
            elif l_steps > r_steps:
                action, replace_stub = ("PULL" if force_flag else "SKIP"), "0"
                reason = f"local is ahead ({l_steps} steps > {cluster} {r_steps} steps)"
            elif (
                not force_flag
                and l_status == r_status == "finished"
                and l_steps == r_steps
                and ckpts_match
                and l_has_test_best == rinfo["has_test_best"]
            ):
                action, replace_stub = "SKIP", "0"
                reason = f"already up to date (finished, {l_steps} steps)"
            elif l_status == r_status == "finished" and l_steps == r_steps and not ckpts_match:
                action, replace_stub = "PULL", "0"
                reason = f"stale/missing local checkpoints ({l_steps} steps, status={r_status})"
            else:
                action, replace_stub = "PULL", "0"
                reason = f"same run ({l_steps} -> {r_steps} steps, status={r_status})"
        else:
            if l_status != "finished" and l_steps == 0 and (r_steps > 0 or r_status == "finished"):
                action, replace_stub = "PULL", "1"
                reason = f"replacing empty 0-step local stub with {cluster} run (status={r_status}, steps={r_steps})"
            elif force_flag:
                action, replace_stub = "PULL", "1"
                reason = f"--force replacing local ({l_status}, {l_steps} steps) with {cluster} ({r_status}, {r_steps} steps)"
            else:
                action, replace_stub = "CONFLICT", "0"
                reason = (
                    f"different run exists locally (local: {l_status}, {l_steps} steps, created={l_created}; "
                    f"{cluster}: {r_status}, {r_steps} steps, created={r_created}; pass --force to replace)"
                )

    print(f"{action}\t{replace_stub}\t{r_status}\t{rel}\t{reason}")
PY
)"

if [[ -z "${PLAN_LINES}" ]]; then
    echo "[pull] Nothing to sync."
    exit 0
fi

# Build one rsync filter file covering ONLY approved runs (single SSH/rsync transfer; never scans skipped runs)
{
    echo "- *.tmp"
    if [[ "${NO_CHECKPOINTS}" -eq 1 ]]; then
        echo "- checkpoints/"
    elif [[ "${WITH_LAST}" -eq 0 ]]; then
        # Resume-only state (~3x best.pt); pull it explicitly with --with-last
        echo "- checkpoints/last.pt"
    fi
} > "${FILTER_FILE}"

PULL_RELS=()
REPLACE_RELS=()
SKIPPED=0
CONFLICTS=0

while IFS=$'\t' read -r action replace_stub r_status rel reason; do
    if [[ "${action}" == "PULL" ]]; then
        echo "[pull] ${rel}: ${reason}"
        if [[ "${r_status}" == "running" ]]; then
            echo "       note: run is still marked 'running' on ${CLUSTER} (syncing latest atomic checkpoints)"
        fi
        PULL_RELS+=("${rel}")
        [[ "${replace_stub}" == "1" ]] && REPLACE_RELS+=("${rel}")
    elif [[ "${action}" == "CONFLICT" ]]; then
        echo "[skip-conflict] ${rel}: ${reason}"
        CONFLICTS=$((CONFLICTS + 1))
    else
        echo "[skip] ${rel}: ${reason}"
        SKIPPED=$((SKIPPED + 1))
    fi
done <<< "${PLAN_LINES}"

if [[ ${#PULL_RELS[@]} -eq 0 ]]; then
    echo "[pull] done (dry_run=${DRY_RUN}, pulled=0, skipped=${SKIPPED}, conflicts=${CONFLICTS})."
    exit 0
fi

# Add every parent directory prefix and the target run subtree to the filter file, then exclude everything else
python3 - "${FILTER_FILE}" "${PULL_RELS[@]}" <<'PY'
import sys
from pathlib import Path

filter_path = Path(sys.argv[1])
rels = sys.argv[2:]
seen_dirs: set[str] = set()
rules: list[str] = []
for rel in rels:
    parts = Path(rel).parts
    # Include ancestor directories so rsync descends to the selected run folder
    for depth in range(1, len(parts)):
        prefix = "/".join(parts[:depth])
        if prefix not in seen_dirs:
            seen_dirs.add(prefix)
            rules.append(f"+ /{prefix}/")
    rules.append(f"+ /{rel}/***")
rules.append("- *")

with filter_path.open("a", encoding="utf-8") as fh:
    fh.write("\n".join(rules) + "\n")
PY

# When replacing an empty 0-step stub (or --force replacing a different run), clear that single folder first
if [[ "${DRY_RUN}" -eq 0 && ${#REPLACE_RELS[@]} -gt 0 ]]; then
    for rel in "${REPLACE_RELS[@]}"; do
        rm -rf "${LOCAL_RUNS:?}/${rel}"
    done
fi

[[ "${DRY_RUN}" -eq 0 ]] && mkdir -p "${LOCAL_RUNS}"

RSYNC_ARGS=(-avh --progress --timeout=60 --filter="merge ${FILTER_FILE}")
[[ "${DRY_RUN}" -eq 1 ]] && RSYNC_ARGS+=(-n)

rsync "${RSYNC_ARGS[@]}" "${CLUSTER}:${REMOTE_RUNS}/" "${LOCAL_RUNS}/" < /dev/null
echo "[pull] done (dry_run=${DRY_RUN}, pulled=${#PULL_RELS[@]}, skipped=${SKIPPED}, conflicts=${CONFLICTS})."
