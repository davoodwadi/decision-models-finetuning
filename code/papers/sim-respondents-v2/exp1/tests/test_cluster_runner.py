"""Focused tests for the 4-script Compute Canada notebook workflow (`exp1/cluster/`)."""

from __future__ import annotations

import json
import os
from pathlib import Path
import subprocess
import sys

EXP1_DIR = Path(__file__).resolve().parents[1]
CLUSTER_DIR = EXP1_DIR / "cluster"
REPO_CODE_DIR = EXP1_DIR.parents[2]


def test_cluster_scripts_pass_bash_syntax_check():
    for script_name in ("push.sh", "pull.sh", "submit.sh", "train-notebook.sbatch"):
        script_path = CLUSTER_DIR / script_name
        assert script_path.is_file(), f"Missing {script_path}"
        subprocess.run(["bash", "-n", str(script_path)], check=True)


def test_submit_dry_run_infers_mig_slices_for_rorqual_and_nibi(tmp_path):
    """`submit.sh --dry-run` must auto-pick proportional MIG slices for single files and folders."""
    nb_dir = tmp_path / "notebooks"
    nb_dir.mkdir()
    nb_08b = nb_dir / "05-persona-none-08b-drones-electricity.ipynb"
    nb_9b = nb_dir / "09-train-9b-drones-electricity.ipynb"
    nb_08b.write_text("{}")
    nb_9b.write_text("{}")

    # Default auto-detection on rorqual (folder expansion)
    res_rorqual = subprocess.run(
        [str(CLUSTER_DIR / "submit.sh"), "--dry-run", str(nb_dir)],
        capture_output=True,
        text=True,
        check=True,
        env={"PATH": "/usr/bin:/bin", "EXP1_CLUSTER": "rorqual", "SCRATCH": "/scratch/wadi"},
    )
    assert "--gpus=nvidia_h100_80gb_hbm3_2g.20gb:1 --cpus-per-task=4 --mem=30G --time=06:00:00" in res_rorqual.stdout
    assert "--gpus=nvidia_h100_80gb_hbm3_3g.40gb:1 --cpus-per-task=8 --mem=60G --time=23:30:00" in res_rorqual.stdout

    # Explicit 1g.10gb MIG override on nibi
    res_nibi = subprocess.run(
        [str(CLUSTER_DIR / "submit.sh"), "--dry-run", "--mig", "1g.10gb", str(nb_08b)],
        capture_output=True,
        text=True,
        check=True,
        env={"PATH": "/usr/bin:/bin", "EXP1_CLUSTER": "nibi", "SCRATCH": "/scratch/wadi"},
    )
    assert "--gpus=nvidia_h100_80gb_hbm3_1g.10gb:1 --cpus-per-task=2 --mem=31G" in res_nibi.stdout

    # Fir: Alliance-recommended CPUs/RAM per slice and full H100; logs go under that cluster's own $SCRATCH
    res_fir = subprocess.run(
        [str(CLUSTER_DIR / "submit.sh"), "--dry-run", "--mig", "3g.40gb", str(nb_08b)],
        capture_output=True,
        text=True,
        check=True,
        env={"PATH": "/usr/bin:/bin", "EXP1_CLUSTER": "fir", "SCRATCH": "/home/wadi/scratch"},
    )
    assert "--gpus=nvidia_h100_80gb_hbm3_3g.40gb:1 --cpus-per-task=6 --mem=140G" in res_fir.stdout
    assert "--output=/home/wadi/scratch/experiments/sim-respondents-v2-exp1/logs/" in res_fir.stdout
    res_fir_h100 = subprocess.run(
        [str(CLUSTER_DIR / "submit.sh"), "--dry-run", "--mig", "h100", str(nb_9b)],
        capture_output=True,
        text=True,
        check=True,
        env={"PATH": "/usr/bin:/bin", "EXP1_CLUSTER": "fir", "SCRATCH": "/home/wadi/scratch"},
    )
    assert "--gpus=h100:1 --cpus-per-task=12 --mem=280G" in res_fir_h100.stdout

    # Narval (A100-40GB): 0.8B on the 20 GB slice, 9B on a whole A100, doubled walltime; H100 slice names are rejected
    res_narval = subprocess.run(
        [str(CLUSTER_DIR / "submit.sh"), "--dry-run", str(nb_dir)],
        capture_output=True,
        text=True,
        check=True,
        env={"PATH": "/usr/bin:/bin", "EXP1_CLUSTER": "narval", "SCRATCH": "/scratch/wadi"},
    )
    assert "--gpus=a100_3g.20gb:1 --cpus-per-task=6 --mem=62G --time=12:00:00" in res_narval.stdout
    assert "--gpus=a100:1 --cpus-per-task=12 --mem=124G --time=47:00:00" in res_narval.stdout
    res_narval_bad = subprocess.run(
        [str(CLUSTER_DIR / "submit.sh"), "--dry-run", "--mig", "3g.40gb", str(nb_08b)],
        capture_output=True,
        text=True,
        env={"PATH": "/usr/bin:/bin", "EXP1_CLUSTER": "narval", "SCRATCH": "/scratch/wadi"},
    )
    assert res_narval_bad.returncode != 0 and "unsupported cluster/mig 'narval:3g.40gb'" in res_narval_bad.stderr
    assert "[DRY-RUN]" not in res_narval_bad.stdout


def test_standalone_vendored_bundle_resolves_all_imports_inside_exp1(tmp_path):
    """A staged standalone Experiment 1 folder must resolve src, data, kev, models strictly inside itself."""
    bundle = tmp_path / "sim-respondents-v2-exp1"
    (bundle / "vendor").mkdir(parents=True)
    for sub in ("src", "data"):
        subprocess.run(
            ["rsync", "-a", "--exclude", "__pycache__/", f"{EXP1_DIR / sub}/", f"{bundle / sub}/"],
            check=True,
        )
    subprocess.run(
        ["rsync", "-a", "--exclude", "__pycache__/", f"{REPO_CODE_DIR / 'kev' / 'kev'}/", f"{bundle / 'vendor' / 'kev'}/"],
        check=True,
    )
    subprocess.run(
        ["rsync", "-a", "--exclude", "__pycache__/", f"{REPO_CODE_DIR / 'models'}/", f"{bundle / 'vendor' / 'models'}/"],
        check=True,
    )
    (bundle / "PUSH_MANIFEST.json").write_text(
        json.dumps({"commit": "abc123", "uncommitted_changes": False, "pushed_at": "2026-11-29T00:00:00+00:00"})
    )

    probe = """
import sys
from pathlib import Path
root = Path(sys.argv[1]).resolve()
sys.path.insert(0, str(root))
import src, data, kev, models
from src import runs
for name, mod in (("src", src), ("data", data), ("kev", kev), ("models", models)):
    p = Path(mod.__file__).resolve()
    assert p.is_relative_to(root), f"{name} leaked: {p}"
gs = runs.git_state(root)
assert gs["commit"] == "abc123" and gs["uncommitted_changes"] is False, gs
"""
    subprocess.run([sys.executable, "-c", probe, str(bundle)], cwd=bundle, check=True)


def test_pull_sh_per_run_decisions_and_both_checkpoints(tmp_path):
    """`pull.sh` must run ONE real rsync with filter rules: pull new/ahead runs (best.pt + last.pt), skip 0-step
    remote runs, replace empty 0-step local stubs, exclude *.tmp, and leave local-only/ahead/conflict runs untouched.
    """
    fake_exp1 = tmp_path / "exp1"
    (fake_exp1 / "cluster").mkdir(parents=True)
    pull_copy = fake_exp1 / "cluster" / "pull.sh"
    pull_copy.write_text((CLUSTER_DIR / "pull.sh").read_text())
    pull_copy.chmod(0o755)
    (fake_exp1 / "cluster" / "paths.sh").write_text((CLUSTER_DIR / "paths.sh").read_text())

    local_runs = fake_exp1 / "runs"
    remote_runs = tmp_path / "remote_runs"

    def make_run(
        root: Path,
        rel: str,
        status: str,
        created: str,
        steps: int,
        *,
        best_text: str | None = "best",
        last_text: str | None = "last",
        test_best: bool = False,
        add_tmp: bool = False,
    ):
        d = root / rel
        (d / "checkpoints").mkdir(parents=True, exist_ok=True)
        (d / "run.json").write_text(json.dumps({"status": status, "created": created}))
        if steps > 0:
            lines = ["step,loss"] + [f"{i},0.5" for i in range(1, steps + 1)]
            (d / "steps.csv").write_text("\n".join(lines) + "\n")
        if best_text is not None:
            (d / "checkpoints" / "best.pt").write_text(best_text)
        if last_text is not None:
            (d / "checkpoints" / "last.pt").write_text(last_text)
        if add_tmp:
            (d / "checkpoints" / "last.pt.tmp").write_text("partial")
        if test_best:
            (d / "test_best").mkdir(exist_ok=True)
            (d / "test_best" / "metrics.csv").write_text("dataset,ce\n")

    # Local state covering every branch
    make_run(local_runs, "grp/local_only", "finished", "2026-11-28T10:00:00", 100, best_text="local_only_best")
    make_run(local_runs, "grp/empty_stub", "interrupted", "2026-11-29T14:00:00", 0, best_text=None, last_text=None)
    (local_runs / "grp/empty_stub/stale.txt").write_text("stale")
    make_run(local_runs, "grp/local_ahead", "running", "2026-11-29T15:00:00", 200, last_text="local_step200")
    make_run(local_runs, "grp/up_to_date", "finished", "2026-11-29T12:00:00", 500, test_best=True, best_text="same")
    make_run(local_runs, "grp/conflict_run", "finished", "2026-11-29T11:00:00", 500, best_text="local_conflict")
    make_run(local_runs, "grp/remote_ahead", "interrupted", "2026-11-29T13:00:00", 100, last_text="old_step100")

    # Remote state on cluster
    make_run(remote_runs, "grp/zero_step_running", "running", "2026-11-29T16:20:00", 0, best_text=None, last_text=None)
    make_run(remote_runs, "grp/new_run", "running", "2026-11-29T16:00:00", 64, best_text="new_best", last_text="new_last", add_tmp=True)
    make_run(remote_runs, "grp/empty_stub", "interrupted", "2026-11-29T15:05:00", 320, best_text="stub_best", last_text="stub_last")
    make_run(remote_runs, "grp/local_ahead", "interrupted", "2026-11-29T15:00:00", 128, last_text="remote_step128")
    make_run(remote_runs, "grp/up_to_date", "finished", "2026-11-29T12:00:00", 500, test_best=True, best_text="same")
    make_run(remote_runs, "grp/conflict_run", "finished", "2026-11-29T16:10:00", 500, best_text="remote_conflict")
    make_run(remote_runs, "grp/remote_ahead", "finished", "2026-11-29T13:00:00", 500, best_text="best500", last_text="last500", test_best=True)

    # Pin identical timestamps on the up-to-date run's checkpoints, so its size+mtime signatures match on both sides
    for root in (local_runs, remote_runs):
        for checkpoint_name in ("best.pt", "last.pt"):
            os.utime(root / "grp/up_to_date/checkpoints" / checkpoint_name, (1_700_000_000, 1_700_000_000))

    def remote_info(rel: str, status: str, created: str, steps: int) -> dict:
        """What the cluster probe reports for one fake remote run (checkpoint signatures = [mtime, size])."""
        run_dir = remote_runs / rel

        def signature(path):
            return [int(path.stat().st_mtime), int(path.stat().st_size)] if path.is_file() else None

        return {
            "status": status,
            "created": created,
            "steps": steps,
            "best_sig": signature(run_dir / "checkpoints" / "best.pt"),
            "last_sig": signature(run_dir / "checkpoints" / "last.pt"),
            "has_test_best": (run_dir / "test_best" / "metrics.csv").is_file(),
        }

    remote_map = {
        "grp/zero_step_running": remote_info("grp/zero_step_running", "running", "2026-11-29T16:20:00", 0),
        "grp/new_run": remote_info("grp/new_run", "running", "2026-11-29T16:00:00", 64),
        "grp/empty_stub": remote_info("grp/empty_stub", "interrupted", "2026-11-29T15:05:00", 320),
        "grp/local_ahead": remote_info("grp/local_ahead", "interrupted", "2026-11-29T15:00:00", 128),
        "grp/up_to_date": remote_info("grp/up_to_date", "finished", "2026-11-29T12:00:00", 500),
        "grp/conflict_run": remote_info("grp/conflict_run", "finished", "2026-11-29T16:10:00", 500),
        "grp/remote_ahead": remote_info("grp/remote_ahead", "finished", "2026-11-29T13:00:00", 500),
    }

    # Remote and local step-0/items caches: one new remote file, one already local (must not be overwritten), one *.tmp
    remote_cache = tmp_path / "remote_cache"
    remote_cache.mkdir()
    (remote_cache / "items_wu2025_new.pkl").write_text("remote_new")
    (remote_cache / "step0_kriner2026_shared.pkl").write_text("remote_version")
    (remote_cache / "step0_covid_partial.pkl.123.tmp").write_text("partial")
    local_cache = fake_exp1 / ".cache" / "persona_study"
    local_cache.mkdir(parents=True)
    (local_cache / "step0_kriner2026_shared.pkl").write_text("local_version")

    fake_bin = tmp_path / "bin"
    fake_bin.mkdir()
    rsync_count_log = tmp_path / "rsync_count.log"
    (fake_bin / "ssh").write_text(f"#!/usr/bin/env bash\nprintf '%s\\n' '{json.dumps(remote_map)}'\n")
    (fake_bin / "ssh").chmod(0o755)
    # Delegate to the real /usr/bin/rsync after rewriting rorqual:<remote_runs>/ -> local tmp remote_runs/
    (fake_bin / "rsync").write_text(
        f"""#!/usr/bin/env bash
echo called >> '{rsync_count_log}'
args=()
for a in "$@"; do
    if [[ "$a" == rorqual:*/.cache/persona_study/ ]]; then
        args+=("{remote_cache}/")
    elif [[ "$a" == rorqual:* ]]; then
        args+=("{remote_runs}/")
    else
        args+=("$a")
    fi
done
exec /usr/bin/rsync "${{args[@]}}"
"""
    )
    (fake_bin / "rsync").chmod(0o755)

    res = subprocess.run(
        [str(pull_copy), "rorqual"],
        capture_output=True,
        text=True,
        check=True,
        env={"PATH": f"{fake_bin}:/usr/bin:/bin"},
    )
    assert "pulled=3, skipped=3, conflicts=1" in res.stdout, res.stdout
    # One rsync for the cache folder plus exactly ONE for all approved runs combined
    assert len(rsync_count_log.read_text().splitlines()) == 2

    # Cache sync adds only missing files, keeps local copies, and skips *.tmp
    assert (local_cache / "items_wu2025_new.pkl").read_text() == "remote_new"
    assert (local_cache / "step0_kriner2026_shared.pkl").read_text() == "local_version"
    assert not (local_cache / "step0_covid_partial.pkl.123.tmp").exists()

    # By default pulled runs get best.pt but NOT last.pt (resume-only state), and NO *.tmp
    assert (local_runs / "grp/new_run/checkpoints/best.pt").read_text() == "new_best"
    assert not (local_runs / "grp/new_run/checkpoints/last.pt").exists()
    assert not (local_runs / "grp/new_run/checkpoints/last.pt.tmp").exists()
    assert (local_runs / "grp/empty_stub/checkpoints/best.pt").read_text() == "stub_best"
    assert not (local_runs / "grp/empty_stub/checkpoints/last.pt").exists()
    assert not (local_runs / "grp/empty_stub/stale.txt").exists()
    assert (local_runs / "grp/remote_ahead/checkpoints/best.pt").read_text() == "best500"
    assert (local_runs / "grp/remote_ahead/checkpoints/last.pt").read_text() == "old_step100"
    assert (local_runs / "grp/remote_ahead/test_best/metrics.csv").is_file()

    # Skipped & protected runs were untouched
    assert not (local_runs / "grp/zero_step_running").exists()
    assert (local_runs / "grp/local_only/checkpoints/best.pt").read_text() == "local_only_best"
    assert (local_runs / "grp/local_ahead/checkpoints/last.pt").read_text() == "local_step200"
    assert (local_runs / "grp/conflict_run/checkpoints/best.pt").read_text() == "local_conflict"

    # --with-last also pulls last.pt; a finished run whose only difference is last.pt is pulled again for it
    res_with_last = subprocess.run(
        [str(pull_copy), "rorqual", "--with-last"],
        capture_output=True,
        text=True,
        check=True,
        env={"PATH": f"{fake_bin}:/usr/bin:/bin"},
    )
    assert (local_runs / "grp/new_run/checkpoints/last.pt").read_text() == "new_last"
    assert (local_runs / "grp/remote_ahead/checkpoints/last.pt").read_text() == "last500"
    assert "grp/remote_ahead: stale/missing local checkpoints" in res_with_last.stdout, res_with_last.stdout

    # --no-checkpoints and --with-last together are refused
    res_both = subprocess.run(
        [str(pull_copy), "rorqual", "--no-checkpoints", "--with-last"],
        capture_output=True,
        text=True,
        env={"PATH": f"{fake_bin}:/usr/bin:/bin"},
    )
    assert res_both.returncode != 0 and "contradict" in res_both.stderr


def test_push_sh_syncs_only_missing_step0_caches_without_touching_remote_files(tmp_path):
    """`push.sh` must push missing `step0_*.pkl` via `--ignore-existing` and never touch remote runs/items/existing files."""
    # Mirror minimal repo layout (`code/papers/sim-respondents-v2/exp1` + `code/kev/kev` + `code/models`)
    fake_code = tmp_path / "code"
    fake_exp1 = fake_code / "papers" / "sim-respondents-v2" / "exp1"
    for sub in ("src", "data", "notebooks", "cluster", "tests"):
        (fake_exp1 / sub).mkdir(parents=True)
    (fake_code / "kev" / "kev").mkdir(parents=True)
    (fake_code / "models").mkdir(parents=True)
    (fake_exp1 / "src" / "dummy.py").write_text("x = 1\n")
    (fake_code / "kev" / "kev" / "__init__.py").write_text("")
    (fake_code / "models" / "__init__.py").write_text("")

    push_copy = fake_exp1 / "cluster" / "push.sh"
    push_copy.write_text((CLUSTER_DIR / "push.sh").read_text())
    push_copy.chmod(0o755)
    (fake_exp1 / "cluster" / "paths.sh").write_text((CLUSTER_DIR / "paths.sh").read_text())
    (fake_exp1 / "cluster" / "train-notebook.sbatch").write_text("#!/usr/bin/env bash\n")

    # Initialize a tiny git repo inside fake_exp1 so PUSH_MANIFEST.json succeeds
    subprocess.run(["git", "init", "-q"], cwd=fake_exp1, check=True)
    subprocess.run(["git", "config", "user.email", "test@example.com"], cwd=fake_exp1, check=True)
    subprocess.run(["git", "config", "user.name", "Test"], cwd=fake_exp1, check=True)
    subprocess.run(["git", "add", "."], cwd=fake_exp1, check=True)
    subprocess.run(["git", "commit", "-q", "-m", "init"], cwd=fake_exp1, check=True)

    # Local cache: one new step0 file, one shared step0 file, one items file, one partial .tmp file
    local_cache = fake_exp1 / ".cache" / "persona_study"
    local_cache.mkdir(parents=True)
    (local_cache / "step0_covid_new.pkl").write_text("local_new")
    (local_cache / "step0_kriner2026_shared.pkl").write_text("local_version")
    (local_cache / "items_wu2025_huge.pkl").write_text("do_not_push")
    (local_cache / "step0_forsythe2023_partial.pkl.999.tmp").write_text("partial")

    # Remote tree: existing shared step0 file, cluster-only step0 file, cluster items file, and cluster runs/
    remote_root = tmp_path / "remote_exp1"
    remote_cache = remote_root / ".cache" / "persona_study"
    remote_cache.mkdir(parents=True)
    (remote_cache / "step0_kriner2026_shared.pkl").write_text("remote_version")
    (remote_cache / "step0_grummon2025_remote_only.pkl").write_text("remote_only")
    (remote_cache / "items_berke2023_remote.pkl").write_text("remote_items")
    (remote_root / "runs" / "keep_me").mkdir(parents=True)
    (remote_root / "runs" / "keep_me" / "run.json").write_text("{}")

    fake_bin = tmp_path / "bin"
    fake_bin.mkdir()
    (fake_bin / "ssh").write_text(
        f"""#!/usr/bin/env bash
mkdir -p "{remote_root}"/{{src,data,notebooks,cluster,tests,vendor,runs,.cache/persona_study}}
exit 0
"""
    )
    (fake_bin / "ssh").chmod(0o755)
    (fake_bin / "rsync").write_text(
        f"""#!/usr/bin/env bash
args=()
for a in "$@"; do
    if [[ "$a" == rorqual:* ]]; then
        rel="${{a#rorqual:*/sim-respondents-v2-exp1/}}"
        args+=("{remote_root}/${{rel}}")
    else
        args+=("$a")
    fi
done
exec /usr/bin/rsync "${{args[@]}}"
"""
    )
    (fake_bin / "rsync").chmod(0o755)

    subprocess.run(
        [str(push_copy), "rorqual"],
        capture_output=True,
        text=True,
        check=True,
        env={"PATH": f"{fake_bin}:/usr/bin:/bin", "HOME": str(tmp_path)},
    )

    # Missing step0_*.pkl was added; existing remote step0_*.pkl, remote-only files, items_*.pkl, and runs/ untouched
    assert (remote_cache / "step0_covid_new.pkl").read_text() == "local_new"
    assert (remote_cache / "step0_kriner2026_shared.pkl").read_text() == "remote_version"
    assert (remote_cache / "step0_grummon2025_remote_only.pkl").read_text() == "remote_only"
    assert (remote_cache / "items_berke2023_remote.pkl").read_text() == "remote_items"
    assert not (remote_cache / "items_wu2025_huge.pkl").exists()
    assert not (remote_cache / "step0_forsythe2023_partial.pkl.999.tmp").exists()
    assert (remote_root / "runs" / "keep_me" / "run.json").read_text() == "{}"
