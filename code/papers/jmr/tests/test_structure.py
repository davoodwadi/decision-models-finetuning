"""Structural, DAG-layering, config, and notebook-import verification tests (CPU-only)."""

from __future__ import annotations

import ast
import importlib
import json
from pathlib import Path
import sys
import tempfile
import unittest

PAPER_DIR = Path(__file__).resolve().parents[1]
if str(PAPER_DIR) not in sys.path:
    sys.path.insert(0, str(PAPER_DIR))

SRC_DIR = PAPER_DIR / "src"

LAYER_RANK: dict[str, int] = {
    "core": 0,
    "datasets": 1,
    "evaluation": 2,
    "losses": 3,
    "training": 4,
    "pipelines": 5,
}


def _module_name_for(py_file: Path) -> str:
    rel = py_file.relative_to(PAPER_DIR).with_suffix("")
    parts = list(rel.parts)
    if parts[-1] == "__init__":
        parts = parts[:-1]
    return ".".join(parts)


def _layer_of(mod_name: str) -> str | None:
    parts = mod_name.split(".")
    if len(parts) >= 2 and parts[0] == "src" and parts[1] in LAYER_RANK:
        return parts[1]
    return None


def _extract_src_imports(py_file: Path) -> set[str]:
    tree = ast.parse(py_file.read_text(encoding="utf-8"), filename=str(py_file))
    imported: set[str] = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                if alias.name == "src" or alias.name.startswith("src."):
                    imported.add(alias.name)
        elif isinstance(node, ast.ImportFrom) and node.module is not None:
            if node.module == "src":
                for alias in node.names:
                    imported.add(f"src.{alias.name}")
            elif node.module.startswith("src."):
                imported.add(node.module)
    return imported


class TestSrcStructure(unittest.TestCase):
    """Verify the 6-layer `src/` architecture, absence of flat leftovers, and notebook import parity."""

    def test_no_legacy_flat_modules_remain(self) -> None:
        top_level_py = sorted(p.name for p in SRC_DIR.glob("*.py"))
        self.assertEqual(top_level_py, ["__init__.py"])

    def test_all_subpackage_modules_import_cleanly(self) -> None:
        py_files = sorted(SRC_DIR.rglob("*.py"))
        self.assertGreaterEqual(len(py_files), 25)
        for py_file in py_files:
            mod_name = _module_name_for(py_file)
            mod = importlib.import_module(mod_name)
            self.assertIsNotNone(mod)
            if hasattr(mod, "__all__"):
                for sym in mod.__all__:
                    self.assertTrue(
                        hasattr(mod, sym),
                        f"{mod_name}.__all__ lists missing attribute {sym!r}",
                    )

    def test_strict_six_layer_dag_and_no_cycles(self) -> None:
        py_files = sorted(SRC_DIR.rglob("*.py"))
        all_mods = {_module_name_for(p) for p in py_files}
        graph: dict[str, set[str]] = {m: set() for m in all_mods}

        for py_file in py_files:
            src_mod = _module_name_for(py_file)
            src_layer = _layer_of(src_mod)
            for target in _extract_src_imports(py_file):
                dst_layer = _layer_of(target)
                if src_layer is not None and dst_layer is not None:
                    self.assertLessEqual(
                        LAYER_RANK[dst_layer],
                        LAYER_RANK[src_layer],
                        f"Layer violation: {src_mod} (layer {LAYER_RANK[src_layer]}:{src_layer}) "
                        f"imports {target} (layer {LAYER_RANK[dst_layer]}:{dst_layer})",
                    )
                if target in graph and target != src_mod:
                    # Skip package __init__ -> child module edge when checking module cycles
                    if not target.startswith(src_mod + "."):
                        graph[src_mod].add(target)

        # Standard 3-color DFS cycle check across all non-parent-to-child imports
        color: dict[str, int] = {m: 0 for m in graph}
        stack: list[str] = []

        def dfs(node: str) -> None:
            color[node] = 1
            stack.append(node)
            for nxt in sorted(graph[node]):
                if color[nxt] == 1:
                    cycle = " -> ".join(stack[stack.index(nxt) :] + [nxt])
                    self.fail(f"Circular import detected: {cycle}")
                if color[nxt] == 0:
                    dfs(nxt)
            stack.pop()
            color[node] = 2

        for mod in sorted(graph):
            if color[mod] == 0:
                dfs(mod)

    def test_active_notebook_src_imports_resolve(self) -> None:
        nb_dirs = [PAPER_DIR / "train", PAPER_DIR / "analysis", PAPER_DIR / "assets"]
        notebooks = sorted(
            p
            for d in nb_dirs
            if d.is_dir()
            for p in d.rglob("*.ipynb")
            if ".ipynb_checkpoints" not in p.parts
        )
        self.assertGreaterEqual(len(notebooks), 10)
        for nb_path in notebooks:
            nb = json.loads(nb_path.read_text(encoding="utf-8"))
            for idx, cell in enumerate(nb["cells"]):
                if cell["cell_type"] != "code":
                    continue
                code = "".join(cell["source"])
                tree = ast.parse(code, filename=f"{nb_path}:cell_{idx}")
                for node in ast.walk(tree):
                    if isinstance(node, ast.ImportFrom) and node.module and (
                        node.module == "src" or node.module.startswith("src.")
                    ):
                        mod = importlib.import_module(node.module)
                        for alias in node.names:
                            self.assertTrue(
                                hasattr(mod, alias.name),
                                f"{nb_path.relative_to(PAPER_DIR)} cell {idx}: "
                                f"{node.module} has no attribute {alias.name!r}",
                            )
                    elif isinstance(node, ast.Import):
                        for alias in node.names:
                            if alias.name == "src" or alias.name.startswith("src."):
                                importlib.import_module(alias.name)

    def test_data_modules_src_imports_resolve(self) -> None:
        data_py_files = sorted((PAPER_DIR / "data").glob("*.py"))
        self.assertGreaterEqual(len(data_py_files), 3)
        for py_path in data_py_files:
            tree = ast.parse(py_path.read_text(encoding="utf-8"), filename=str(py_path))
            for node in ast.walk(tree):
                if isinstance(node, ast.ImportFrom) and node.module and (
                    node.module == "src" or node.module.startswith("src.")
                ):
                    mod = importlib.import_module(node.module)
                    for alias in node.names:
                        self.assertTrue(
                            hasattr(mod, alias.name),
                            f"{py_path.relative_to(PAPER_DIR)}: {node.module} has no attribute {alias.name!r}",
                        )
                elif isinstance(node, ast.Import):
                    for alias in node.names:
                        if alias.name == "src" or alias.name.startswith("src."):
                            importlib.import_module(alias.name)

    def test_train_config_accepts_r2_het_best_metric(self) -> None:
        from src.core.config import TrainConfig

        cfg = TrainConfig(
            regime_name="test_r2_metric",
            train_datasets=("hints7_train80",),
            sample_size_by_dataset={"hints7_train80": 128},
            val_datasets=("hints7_val20", "shed2025"),
            eval_every_by_validator={"hints7_val20": 200, "shed2025": 200},
            best_metric="hints7_val20/R2_het_avg",
            best_mode="max",
            persona_cols={"hints7_train80": ("gender",), "hints7_val20": ("gender",), "shed2025": ("gender",)},
            include_country=False,
            epochs=1,
            lr=1e-5,
            lr_schedule="onecycle",
            weight_decay=0.01,
            grad_clip=2.0,
            micro_chunk=16,
            gradient_checkpointing=False,
            seed=0,
            lora_rank=128,
            lora_alpha=256,
        )
        self.assertEqual(cfg.best_metric, "hints7_val20/R2_het_avg")

        with self.assertRaises(ValueError):
            TrainConfig(
                regime_name="test_bad_metric",
                train_datasets=("hints7_train80",),
                sample_size_by_dataset={"hints7_train80": 128},
                val_datasets=("hints7_val20",),
                eval_every_by_validator={"hints7_val20": 200},
                best_metric="hints7_val20/not_a_real_metric",
                best_mode="max",
                persona_cols={"hints7_train80": ("gender",), "hints7_val20": ("gender",)},
                include_country=False,
                epochs=1,
                lr=1e-5,
                lr_schedule="onecycle",
                weight_decay=0.01,
                grad_clip=2.0,
                micro_chunk=16,
                gradient_checkpointing=False,
                seed=0,
                lora_rank=128,
                lora_alpha=256,
            )

    def test_resolve_paper_dir_from_nested_folder(self) -> None:
        from src.pipelines.hints_diag import resolve_paper_dir

        resolved = resolve_paper_dir(PAPER_DIR / "train" / "k-ablation")
        self.assertEqual(resolved, PAPER_DIR)

    def test_marginal_trainer_rejects_reserved_step_columns(self) -> None:
        from src.training.marginal_trainer import RESERVED_STEP_COLUMNS, _extract_step_info

        self.assertIn("was_clipped", RESERVED_STEP_COLUMNS)
        for col in sorted(RESERVED_STEP_COLUMNS):
            with self.assertRaises(ValueError):
                _extract_step_info({"fwd_ms": 1.0, "bwd_ms": 2.0, col: 0.5}, step=1)

        fwd_ms, bwd_ms, extra = _extract_step_info({"fwd_ms": 1.5, "bwd_ms": 2.5, "r2_loss": 0.4}, step=1)
        self.assertAlmostEqual(fwd_ms, 1.5)
        self.assertAlmostEqual(bwd_ms, 2.5)
        self.assertEqual(extra, {"r2_loss": 0.4})

    def test_het_model_cached_invalidates_on_meta_change(self) -> None:
        from types import SimpleNamespace
        from src.pipelines.hints_diag.evaluation import _het_model_cached, _het_pred_path
        from src.pipelines.hints_diag.spec import HET_EVAL_BENCHMARKS

        with tempfile.TemporaryDirectory() as tmp:
            het_dir = Path(tmp)
            exp = SimpleNamespace(from_scratch=False)
            data = SimpleNamespace(paths={"het_eval_dir": het_dir}, eval_manifest_sha256="abc123")
            extra = {"regime": "r2", "milestone": "best", "step": 200, "best_metric": "hints7_val20/R2_het_avg"}

            model_dir = het_dir / "r2_best"
            model_dir.mkdir(parents=True)
            for b in HET_EVAL_BENCHMARKS:
                _het_pred_path(data, "r2_best", b).write_bytes(b"stub")
            (model_dir / "meta.json").write_text(
                json.dumps({"manifest_sha256": "abc123", "meta": extra}),
                encoding="utf-8",
            )

            self.assertTrue(_het_model_cached(exp, data, "r2_best", extra))
            self.assertFalse(_het_model_cached(exp, data, "r2_best", {**extra, "step": 400}))
            self.assertFalse(
                _het_model_cached(exp, data, "r2_best", {**extra, "best_metric": "hints7_val20/dist_kl"})
            )

    def test_diag_experiment_regime_group_tag_and_ablation_notebook(self) -> None:
        from src.losses.het_r2 import HetR2LossConfig
        from src.pipelines.hints_diag import DiagExperiment, RegimeSpec

        base_regime = RegimeSpec(
            name="r2",
            label="R2",
            short="R2",
            color="#257de0",
            loss_config=HetR2LossConfig(w_ce=1.0, w_r2=1.0),
        )
        exp_default = DiagExperiment(
            notebook_name="nb_default",
            k_schedule=(1, 2, 3, 4),
            regimes=(base_regime,),
        )
        self.assertTrue(exp_default.run_tag.endswith("_r2"))

        exp_tagged = DiagExperiment(
            notebook_name="nb_tagged",
            run_group="het-r2-ablation",
            regime_group_tag="het_r2_ablation_v1",
            k_schedule=(1, 2, 3, 4),
            regimes=(base_regime,),
        )
        self.assertEqual(exp_tagged.run_tag, "lr1e-05_ep1_full_k1-2-3-4_het_r2_ablation_v1")

        for bad_tag in ("", "has space", "bad/slash", "bad\\slash"):
            with self.assertRaises(ValueError):
                DiagExperiment(
                    notebook_name="nb_bad",
                    regime_group_tag=bad_tag,
                    k_schedule=(1, 2, 3, 4),
                    regimes=(base_regime,),
                )

        # Verify the het-r2 ablation notebook setup cell constructs a valid 6-regime EXP on CPU,
        # including when launched from a symlinked path (as on SLURM/Rorqual)
        import os

        nb_path = PAPER_DIR / "train" / "het-r2-ablation" / "01-het-r2-loss-ablation-k1234.ipynb"
        self.assertTrue(nb_path.is_file(), f"Missing ablation notebook: {nb_path}")
        nb = json.loads(nb_path.read_text(encoding="utf-8"))
        setup_cell = next(c for c in nb["cells"] if c["id"] == "cell-setup")
        setup_code = "".join(setup_cell["source"])

        orig_cwd = os.getcwd()
        with tempfile.TemporaryDirectory() as tmp:
            symlink_dir = Path(tmp) / "jmr_link"
            symlink_dir.symlink_to(PAPER_DIR)
            try:
                os.chdir(symlink_dir / "train" / "het-r2-ablation")
                ns: dict[str, object] = {}
                exec(setup_code, ns)  # noqa: S102
            finally:
                os.chdir(orig_cwd)

        exp = ns["EXP"]
        assert isinstance(exp, DiagExperiment)
        self.assertEqual(ns["PAPER_DIR"], PAPER_DIR)
        self.assertEqual(exp.k_schedule, (1, 2, 3, 4))
        self.assertEqual(exp.grad_clip, 2.0)
        self.assertEqual(exp.best_metric, "hints7_val20/R2_het_avg")
        self.assertEqual(exp.best_mode, "max")
        self.assertEqual(len(exp.regimes), 6)
        expected_priority_order = [
            "rms_scaled_r2_w1_floored",
            "rms_scaled_r2_w3_floored",
            "r2_w3_marginal_ce_only",
            "rms_scaled_r2_w1",
            "legacy_unscaled_r2",
            "rms_scaled_r2_w3",
        ]
        self.assertEqual([r.name for r in exp.regimes], expected_priority_order)
        # Verify Priority 3 Stream-B-only arm uses w_ce=0.0 so runner skips Stream A augmentation
        self.assertEqual(exp.regimes[2].loss_config.w_ce, 0.0)
        self.assertEqual(exp.regimes[2].loss_config.w_marginal_ce, 1.0)

        # Verify each of the 6 regimes has its own priority-ordered cell calling run_diag_regime
        code_cells = [c for c in nb["cells"] if c["cell_type"] == "code"]
        train_cells = [c for c in code_cells if c["id"].startswith("cell-train-p")]
        self.assertEqual(
            [c["id"] for c in train_cells],
            [f"cell-train-p{i}" for i in range(1, 7)],
        )
        for cell, regime_name in zip(train_cells, expected_priority_order, strict=True):
            src = "".join(cell["source"])
            self.assertIn(f'RESULTS["{regime_name}"] = run_diag_regime(EXP, DATA, CTX, "{regime_name}")', src)
            self.assertNotIn("run_diag_regimes(", src)

        # Verify partial-run ACTIVE_EXP keeps identical run_tag/paths for any completed subset
        active_cell = next(c for c in code_cells if c["id"] == "cell-active-exp")
        active_code = "".join(active_cell["source"])
        partial_ns = {**ns, "RESULTS": {"rms_scaled_r2_w1_floored": object(), "r2_w3_marginal_ce_only": object()}}
        exec(active_code, partial_ns)  # noqa: S102
        active_exp = partial_ns["ACTIVE_EXP"]
        assert isinstance(active_exp, DiagExperiment)
        self.assertEqual([r.name for r in active_exp.regimes], ["rms_scaled_r2_w1_floored", "r2_w3_marginal_ce_only"])
        self.assertEqual(active_exp.run_tag, exp.run_tag)
        self.assertEqual(active_exp.paths(PAPER_DIR), exp.paths(PAPER_DIR))

        with self.assertRaises(AssertionError):
            exec(active_code, {**ns, "RESULTS": {}})  # noqa: S102
        with self.assertRaises(AssertionError):
            exec(active_code, {**ns, "RESULTS": {"not_a_regime": object()}})  # noqa: S102

        # Verify run_diag_regime fails fast with KeyError on an unknown regime name
        from src.pipelines.hints_diag import run_diag_regime

        with self.assertRaises(KeyError):
            run_diag_regime(exp, None, None, "nonexistent_regime")  # type: ignore[arg-type]


    def test_diag_experiment_train_datasets_validation(self) -> None:
        from src.losses.het_r2 import LOCKED_HET_R2_LOSS_CONFIG
        from src.pipelines.hints_diag import (
            ISSP_TRAIN_PERSONAS,
            SUPPORTED_TRAIN_DATASETS,
            DiagExperiment,
            RegimeSpec,
        )

        regime = RegimeSpec(name="r2", label="R2", short="R2", color="#257de0", loss_config=LOCKED_HET_R2_LOSS_CONFIG)
        default_exp = DiagExperiment(notebook_name="nb", k_schedule=(1, 2, 3, 4), regimes=(regime,))
        self.assertEqual(default_exp.train_datasets, ("hints7_train80",))

        multi = DiagExperiment(
            notebook_name="nb",
            k_schedule=(1, 2, 3, 4),
            regimes=(regime,),
            train_datasets=("hints7_train80", "issp2015"),
        )
        self.assertEqual(multi.train_datasets, ("hints7_train80", "issp2015"))
        self.assertEqual(multi.run_tag, default_exp.run_tag)
        self.assertEqual(
            SUPPORTED_TRAIN_DATASETS,
            ("hints7_train80", *(f"issp{year}" for year in range(2015, 2025))),
        )
        for excluded in ("ancestry", "occupation", "personal_income", "spouse_employment", "political_ideology"):
            self.assertNotIn(excluded, ISSP_TRAIN_PERSONAS)

        for bad in ((), ("hints7_train80", "hints7_train80"), ("issp2014",), ("hints7_val20",), ["hints7_train80"]):
            with self.subTest(bad=bad):
                with self.assertRaises(ValueError):
                    DiagExperiment(
                        notebook_name="nb",
                        k_schedule=(1, 2, 3, 4),
                        regimes=(regime,),
                        train_datasets=bad,  # type: ignore[arg-type]
                    )

    def test_data_scaling_notebook_setup_cell(self) -> None:
        import os

        import nbformat

        from src.losses.het_r2 import LOCKED_HET_R2_LOSS_CONFIG
        from src.pipelines.hints_diag import DiagExperiment

        nb_path = PAPER_DIR / "train" / "data-scaling" / "01-hints7-plus-issp2015-w20-k1234.ipynb"
        nb = nbformat.read(nb_path, as_version=4)
        nbformat.validate(nb)
        self.assertEqual((nb.nbformat, nb.nbformat_minor), (4, 5))
        self.assertEqual(len(nb.cells), 11)
        code_cells = [c for c in nb.cells if c.cell_type == "code"]
        for cell in code_cells:
            self.assertEqual(cell.outputs, [])
            compile(cell.source, f"{nb_path.name}:{cell.id}", "exec")

        config_cell = next(c for c in code_cells if c.id == "config")
        orig_cwd = os.getcwd()
        try:
            os.chdir(nb_path.parent)
            ns: dict[str, object] = {}
            exec(config_cell.source, ns)  # noqa: S102
        finally:
            os.chdir(orig_cwd)
        exp = ns["EXP"]
        assert isinstance(exp, DiagExperiment)
        self.assertEqual(exp.notebook_name, nb_path.stem)
        self.assertEqual(exp.run_group, "data-scaling")
        self.assertEqual(exp.train_datasets, ("hints7_train80", "issp2015"))
        self.assertIsNone(exp.rows_per_question)
        self.assertEqual(exp.k_schedule, (1, 2, 3, 4))
        self.assertEqual((exp.lr, exp.grad_clip, exp.epochs, exp.sample_size), (1e-5, 2.0, 1, 128))
        self.assertEqual((exp.best_metric, exp.best_mode), ("shed2025/R2_het_avg", "max"))
        self.assertEqual([r.name for r in exp.regimes], ["hints7_plus_issp2015_w20"])
        self.assertEqual(exp.regimes[0].loss_config, LOCKED_HET_R2_LOSS_CONFIG)
        self.assertEqual(exp.run_tag, "lr1e-05_ep1_full_k1-2-3-4_hints7_plus_issp2015_w20")

        train_cell = next(c for c in code_cells if c.id == "train-regime")
        self.assertIn('if regime_selected(EXP, "hints7_plus_issp2015_w20"):', train_cell.source)
        # Split A test set stays untouched: no code (outside comments) references Twin-2K-500
        for cell in code_cells:
            code_lines = [line for line in cell.source.splitlines() if not line.lstrip().startswith("#")]
            self.assertNotIn("twin", "\n".join(code_lines).lower(), f"cell {cell.id} references Twin-2K-500")


    def test_multi_dataset_epoch_steps_and_het_r2_dispatch_both_samplers(self) -> None:
        """`train_epoch_steps` + `make_het_r2_step_fn` over two surveys, for full-pass and mixed-question epochs."""
        from collections import Counter
        import random

        tests_dir = str(Path(__file__).resolve().parent)
        if tests_dir not in sys.path:
            sys.path.insert(0, tests_dir)
        from test_het_r2_loss import _make_alt_survey_df, _make_synthetic_survey_df

        from src.core.config import TrainConfig
        from src.datasets.batching import build_mixed_question_balanced_epoch_samples, build_question_grouped_epoch_samples
        from src.losses.het_r2 import HetR2LossConfig, build_het_r2_table, make_het_r2_step_fn
        from src.losses.het_r2.verify import _ToyLinearKevModel
        from src.pipelines.hints_diag import train_epoch_steps

        survey_dfs = {"syn": _make_synthetic_survey_df(), "alt": _make_alt_survey_df()}
        attributes = {"syn": ("gender", "age"), "alt": ("gender", "region")}
        tables = {
            name: build_het_r2_table(df, dataset_name=name, attributes=attributes[name], include_country=False, min_level_n=5)
            for name, df in survey_dfs.items()
        }
        # One minimal single-question item per (qid, respondent) row, as the samplers and het_r2 stubs expect
        items_by_dataset = {
            name: [
                {"dataset": name, "caseid": str(row.CASEID), "qids": [row.qid], "num_options": [len(row.option_codes)]}
                for row in df.itertuples(index=False)
            ]
            for name, df in survey_dfs.items()
        }
        config = TrainConfig(
            regime_name="test_multi_dataset",
            train_datasets=("syn", "alt"),
            sample_size_by_dataset={"syn": 32, "alt": 32},
            val_datasets=("hints7_val20",),
            eval_every_by_validator={"hints7_val20": 200},
            best_metric="hints7_val20/R2_het_avg",
            best_mode="max",
            persona_cols={**attributes, "hints7_val20": ("gender",)},
            include_country=False,
            epochs=1,
            lr=1e-5,
            lr_schedule="onecycle",
            weight_decay=0.01,
            grad_clip=2.0,
            micro_chunk=16,
            gradient_checkpointing=False,
            seed=0,
            lora_rank=128,
            lora_alpha=256,
        )
        loss_config = HetR2LossConfig(w_ce=0.0, w_r2=20.0, attrs_per_step=1)
        step_fn = make_het_r2_step_fn(loss_config, tables)

        for rows_per_question in (None, 40):
            with self.subTest(rows_per_question=rows_per_question):
                epoch_steps = train_epoch_steps(items_by_dataset, config, rows_per_question=rows_per_question)
                rng = random.Random(0)
                if rows_per_question is None:
                    epoch_samples = build_question_grouped_epoch_samples(rng, items_by_dataset, config)
                else:
                    epoch_samples = build_mixed_question_balanced_epoch_samples(
                        rng, items_by_dataset, config, rows_per_question=rows_per_question
                    )
                    realized = Counter(str(item["qids"][0]) for _, batch in epoch_samples for item in batch)
                    self.assertEqual(set(realized.values()), {rows_per_question})
                    self.assertTrue(any(len({str(it["qids"][0]) for it in batch}) > 1 for _, batch in epoch_samples))
                self.assertEqual(len(epoch_samples), epoch_steps)

                # Every batch stays within one survey and is dispatched to that survey's table
                seen_scales: dict[str, float] = {}
                for dataset_name, batch in epoch_samples[:12]:
                    self.assertEqual({item["dataset"] for item in batch}, {dataset_name})
                    max_options = max(int(item["num_options"][0]) for item in batch)
                    model = _ToyLinearKevModel(hidden_dim=4, num_options=max(max_options, 5), seed=2)
                    _, info = step_fn(model, batch, 8, "cpu", random.Random(1), step=1)
                    seen_scales[dataset_name] = info["r2_backward_scale"]
                for dataset_name, scale in seen_scales.items():
                    self.assertEqual(scale, tables[dataset_name].rms_human_shift())

        # A qid shared by two survey tables is rejected before training
        dup_table = build_het_r2_table(
            survey_dfs["syn"], dataset_name="alt", attributes=attributes["syn"], include_country=False, min_level_n=5
        )
        with self.assertRaisesRegex(ValueError, "appears in both"):
            make_het_r2_step_fn(loss_config, {"syn": tables["syn"], "alt": dup_table})

if __name__ == "__main__":
    unittest.main()
