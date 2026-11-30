"""Shared CPU helpers for Experiment 2 pilot-study Empirical Bayes notebooks across Study 1 test datasets."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
import sys
from typing import Any

from IPython.display import display
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


@dataclass(frozen=True)
class DatasetConfig:
    """Configuration for one Study 1 held-out test dataset."""

    key: str
    validator: str
    npw_key: str
    display_name: str
    strata_mode: str  # "none", "arm", or "group"
    n_grid: tuple[int, ...]
    y_top_mse: float
    y_top_red: float


DATASET_CONFIGS: dict[str, DatasetConfig] = {
    "food_labels": DatasetConfig(
        key="food_labels",
        validator="grummon2025",
        npw_key="grummon",
        display_name="Food labels",
        strata_mode="arm",
        n_grid=(18, 24, 36, 60, 120, 240),
        y_top_mse=0.20,
        y_top_red=85.0,
    ),
    "consumer_rights": DatasetConfig(
        key="consumer_rights",
        validator="kantorowicz2026",
        npw_key="kantorowicz",
        display_name="Consumer rights",
        strata_mode="none",
        n_grid=(15, 25, 50, 100, 200, 400),
        y_top_mse=0.24,
        y_top_red=85.0,
    ),
    "ai_offshoring": DatasetConfig(
        key="ai_offshoring",
        validator="magistro2025",
        npw_key="magistro",
        display_name="AI & offshoring",
        strata_mode="group",
        n_grid=(40, 60, 100, 200, 400),
        y_top_mse=0.30,
        y_top_red=90.0,
    ),
}


def resolve_project_dirs(cwd: Path | None = None) -> tuple[Path, Path, Path]:
    """Return (exp2_dir, study1_dir, v2_src_dir) with fail-fast directory checks."""
    start = (cwd or Path.cwd()).resolve()
    exp2_dir = start.parent if (start.parent / "src").is_dir() else start
    if not (exp2_dir / "src").is_dir():
        raise FileNotFoundError(f"Expected exp2/src under {exp2_dir}")
    study1_dir = exp2_dir.parents[1] / "sim-respondents"
    v2_src_dir = exp2_dir.parent / "src"
    if not (study1_dir / "src" / "beta_ols").is_dir():
        raise FileNotFoundError(f"Expected Study 1 beta_ols under {study1_dir}")
    if not (v2_src_dir / "normalized_partworths.py").is_file():
        raise FileNotFoundError(f"Expected normalized_partworths.py under {v2_src_dir}")
    return exp2_dir, study1_dir, v2_src_dir


def study1_test_dirs(study1_dir: Path) -> dict[str, dict[str, Path]]:
    """Return the Study 1 test_best directories for all 3 KEV model scales."""
    return {
        "kev-0.8b": {
            "ots": study1_dir / "runs-rorqual" / "kev-0.8b" / "row1_base_untrained" / "test_best",
            "trained": study1_dir / "runs-rorqual" / "kev-0.8b" / "row5_full_berke_wu_ce_oracle" / "test_best",
        },
        "kev-4b": {
            "ots": study1_dir / "runs-rorqual" / "kev-4b" / "row1_base_untrained" / "test_best",
            "trained": study1_dir / "runs-rorqual" / "kev-4b" / "row5_full_berke_wu_ce_oracle" / "test_best",
        },
        "kev-9b": {
            "ots": study1_dir / "runs-rorqual" / "kev-9b" / "row1_base_untrained" / "test_best",
            "trained": study1_dir / "runs-nibi" / "kev-9b" / "row5_full_berke_wu_ce_oracle" / "test_best",
        },
    }


def eb_blend_partworths(
    model_pw: np.ndarray,
    human_pw: np.ndarray,
    v_hat: float,
) -> tuple[np.ndarray, float]:
    """Closed-form Empirical Bayes shrinkage between a fixed model and a human pilot."""
    if not np.isfinite(v_hat) or v_hat < 0.0:
        raise ValueError(f"v_hat must be finite and non-negative, got {v_hat}")
    d2 = float(np.mean((human_pw - model_pw) ** 2))
    b2_hat = max(d2 - v_hat, 0.0)
    denom = b2_hat + v_hat
    alpha = 0.0 if denom <= 0.0 else float(b2_hat / denom)
    return (1.0 - alpha) * model_pw + alpha * human_pw, alpha


def _load_study1_ols_artifacts(
    exp2_dir: Path,
    study1_src: Path,
    v2_src: Path,
    validator: str,
    npw_key: str,
) -> tuple[pd.DataFrame, pd.DataFrame, dict[str, Any], dict[str, Any]]:
    """Load Study 1 choice_df, OLS rows/specs, and v2 AttributeSpecs without colliding with exp2's `data` package."""
    saved_path = list(sys.path)
    saved_mods = {
        name: mod
        for name, mod in list(sys.modules.items())
        if name in ("data", "beta_ols") or name.startswith(("data.", "beta_ols."))
    }
    try:
        for name in list(saved_mods):
            sys.modules.pop(name, None)
        exp2_resolved = exp2_dir.resolve()
        # Study 1's `data/` is a namespace package while `exp2/data/` has `__init__.py`
        # (a regular package always shadows a namespace package regardless of sys.path order).
        sys.path[:] = [p for p in sys.path if Path(p).resolve() != exp2_resolved]
        sys.path.insert(0, str(v2_src))
        sys.path.insert(0, str(study1_src))

        from beta_ols import grummon2025, kantorowicz2026, magistro2025
        import normalized_partworths as npw

        mod_by_validator = {
            "grummon2025": grummon2025,
            "kantorowicz2026": kantorowicz2026,
            "magistro2025": magistro2025,
        }
        mod = mod_by_validator[validator]
        reg_specs = npw.DATASET_SPECS[npw_key]
        choice_df = mod.load_choice_df()
        rows = mod.regression_rows(choice_df)
        specs = mod.regression_specs(rows)
        return choice_df, rows, specs, reg_specs
    finally:
        for name in [
            m for m in list(sys.modules)
            if m in ("data", "beta_ols") or m.startswith(("data.", "beta_ols."))
        ]:
            sys.modules.pop(name, None)
        sys.modules.update(saved_mods)
        sys.path[:] = saved_path


class Study1PilotEBRunner:
    """Precomputed respondent-level OLS + stratified delete-1 jackknife EB evaluator."""

    def __init__(
        self,
        dataset_key: str,
        *,
        n_draws: int = 200,
        seed: int = 42,
        cwd: Path | None = None,
    ) -> None:
        if dataset_key not in DATASET_CONFIGS:
            raise ValueError(f"Unknown dataset_key={dataset_key!r}; expected one of {tuple(DATASET_CONFIGS)}")
        self.cfg = DATASET_CONFIGS[dataset_key]
        self.n_draws = int(n_draws)
        self.seed = int(seed)
        self.exp2_dir, self.study1_dir, self.v2_src_dir = resolve_project_dirs(cwd)

        choice_df, rows, specs, reg_specs = _load_study1_ols_artifacts(
            self.exp2_dir,
            self.study1_dir / "src",
            self.v2_src_dir,
            self.cfg.validator,
            self.cfg.npw_key,
        )

        all_caseids = sorted(rows["CASEID"].unique())
        cid_to_idx = {cid: idx for idx, cid in enumerate(all_caseids)}
        self.n_total = len(all_caseids)

        if self.cfg.strata_mode == "none":
            self.strata: dict[Any, np.ndarray] = {0: np.arange(self.n_total, dtype=np.int64)}
        elif self.cfg.strata_mode == "arm":
            arm_by_cid = choice_df.groupby("CASEID")["arm"].first()
            self.strata = {
                arm: np.array([cid_to_idx[c] for c in grp.index], dtype=np.int64)
                for arm, grp in arm_by_cid.groupby(arm_by_cid)
            }
        elif self.cfg.strata_mode == "group":
            grp_by_cid = rows.groupby("CASEID")["group"].first()
            self.strata = {
                g: np.array([cid_to_idx[c] for c in grp.index], dtype=np.int64)
                for g, grp in grp_by_cid.groupby(grp_by_cid)
            }
        else:
            raise ValueError(f"Unsupported strata_mode={self.cfg.strata_mode!r}")

        # Precompute per-respondent sufficient statistics (X_i^T X_i, X_i^T y_i) per regression group
        self._group_data: dict[str, dict[str, Any]] = {}
        for g_name, attr_dict in reg_specs.items():
            sub = rows.loc[rows["group"] == g_name]
            spec = specs[g_name]
            x_mat = sub[spec.design_columns].to_numpy(dtype=np.float64)
            y_vec = sub["y"].to_numpy(dtype=np.float64)
            cids = np.array([cid_to_idx[c] for c in sub["CASEID"].to_numpy()], dtype=np.int64)
            dim = x_mat.shape[1]

            xtx = np.zeros((self.n_total, dim, dim), dtype=np.float64)
            xty = np.zeros((self.n_total, dim), dtype=np.float64)
            order = np.argsort(cids, kind="mergesort")
            c_sorted = cids[order]
            x_sorted = x_mat[order]
            y_sorted = y_vec[order]
            starts = np.flatnonzero(np.concatenate(([True], c_sorted[1:] != c_sorted[:-1])))
            ends = np.concatenate((starts[1:], [len(c_sorted)]))
            for s_i, e_i in zip(starts, ends, strict=True):
                ri = int(c_sorted[s_i])
                xi = x_sorted[s_i:e_i]
                yi = y_sorted[s_i:e_i]
                xtx[ri] = xi.T @ xi
                xty[ri] = xi.T @ yi

            term_to_col = {lbl: idx + 1 for idx, lbl in enumerate(spec.target_labels)}
            attr_col_indices = [
                [term_to_col[raw_term] for raw_term, _ in a_spec.non_ref_levels]
                for a_spec in attr_dict.values()
            ]
            self._group_data[g_name] = {
                "xtx": xtx,
                "xty": xty,
                "dim": dim,
                "attr_col_indices": attr_col_indices,
            }

        full_xtx = {g: gd["xtx"].sum(axis=0) for g, gd in self._group_data.items()}
        full_xty = {g: gd["xty"].sum(axis=0) for g, gd in self._group_data.items()}
        self.full_pw = self._solve_normalized_partworths(full_xtx, full_xty)
        self.n_partworths = len(self.full_pw)
        self.n_regressions = len(self._group_data)

        # Load Study 1 saved Off-the-shelf and Choice-trained normalized part-worths with strict human parity check
        self.model_pws: dict[str, dict[str, np.ndarray]] = {}
        for size, dirs in study1_test_dirs(self.study1_dir).items():
            self.model_pws[size] = {
                "ots": self._load_study1_partworths(dirs["ots"], reg_specs),
                "trained": self._load_study1_partworths(dirs["trained"], reg_specs),
            }

        self.pilot_draws = self._precompute_pilot_draws()

    def _solve_normalized_partworths(
        self,
        xtx_by_g: dict[str, np.ndarray],
        xty_by_g: dict[str, np.ndarray],
    ) -> np.ndarray:
        parts: list[np.ndarray] = []
        for g_name, gd in self._group_data.items():
            a_mat = xtx_by_g[g_name]
            b_vec = xty_by_g[g_name]
            if np.linalg.matrix_rank(a_mat) < gd["dim"]:
                raise np.linalg.LinAlgError(f"Rank-deficient OLS design in {g_name}")
            coef = np.linalg.solve(a_mat, b_vec)
            centered_blocks: list[np.ndarray] = []
            ranges: list[float] = []
            for cols in gd["attr_col_indices"]:
                vals = np.concatenate(([0.0], coef[cols]))
                centered = vals - vals.mean()
                centered_blocks.append(centered)
                ranges.append(float(centered.max() - centered.min()))
            mean_range = float(np.mean(ranges))
            if mean_range <= 1e-12:
                raise ValueError(f"Degenerate zero mean attribute range in {g_name}")
            parts.append(np.concatenate(centered_blocks) / mean_range)
        return np.concatenate(parts)

    def _load_study1_partworths(self, test_dir: Path, reg_specs: dict[str, Any]) -> np.ndarray:
        betas_csv = test_dir / "betas.csv"
        if not betas_csv.is_file():
            raise FileNotFoundError(f"Missing Study 1 betas.csv: {betas_csv}")
        b_df = pd.read_csv(betas_csv)
        sub = b_df.loc[b_df["validator"] == self.cfg.validator]
        if sub.empty:
            raise ValueError(f"No rows for validator={self.cfg.validator!r} in {betas_csv}")
        lookup_m = dict(zip(sub["term"], sub["model_pop_beta"], strict=True))
        lookup_h = dict(zip(sub["term"], sub["human_pop_beta"], strict=True))

        def _normalize_from_lookup(lookup: dict[str, float]) -> np.ndarray:
            parts: list[np.ndarray] = []
            for attr_dict in reg_specs.values():
                c_blocks: list[np.ndarray] = []
                ranges: list[float] = []
                for a_spec in attr_dict.values():
                    vals = np.array(
                        [0.0] + [float(lookup[rt]) for rt, _ in a_spec.non_ref_levels],
                        dtype=np.float64,
                    )
                    centered = vals - vals.mean()
                    c_blocks.append(centered)
                    ranges.append(float(centered.max() - centered.min()))
                parts.append(np.concatenate(c_blocks) / float(np.mean(ranges)))
            return np.concatenate(parts)

        human_check = _normalize_from_lookup(lookup_h)
        max_diff = float(np.max(np.abs(human_check - self.full_pw)))
        if max_diff >= 1e-9:
            raise AssertionError(
                f"Human benchmark mismatch for {self.cfg.validator} in {betas_csv}: max |diff|={max_diff:.3e}"
            )
        return _normalize_from_lookup(lookup_m)

    def _subset_pw_and_jackknife(self, strata_draws: dict[Any, np.ndarray]) -> tuple[np.ndarray, float]:
        all_idx = np.concatenate(list(strata_draws.values()))
        tot_xtx = {g: gd["xtx"][all_idx].sum(axis=0) for g, gd in self._group_data.items()}
        tot_xty = {g: gd["xty"][all_idx].sum(axis=0) for g, gd in self._group_data.items()}
        h_pw = self._solve_normalized_partworths(tot_xtx, tot_xty)

        v_hat = 0.0
        for s_key, idxs in strata_draws.items():
            n_h = len(idxs)
            if n_h < 2:
                raise ValueError(f"Stratum {s_key!r} needs >= 2 respondents for delete-1 jackknife, got {n_h}")
            n_pop_h = len(self.strata[s_key])
            loo = np.empty((n_h, self.n_partworths), dtype=np.float64)
            for j, ri in enumerate(idxs):
                loo_xtx = {g: tot_xtx[g] - gd["xtx"][ri] for g, gd in self._group_data.items()}
                loo_xty = {g: tot_xty[g] - gd["xty"][ri] for g, gd in self._group_data.items()}
                loo[j] = self._solve_normalized_partworths(loo_xtx, loo_xty)
            mean_loo = loo.mean(axis=0)
            fpc = 1.0 - n_h / n_pop_h
            v_hat += fpc * ((n_h - 1.0) / n_h) * float(np.sum(np.mean((loo - mean_loo) ** 2, axis=1)))
        return h_pw, float(v_hat)

    def _precompute_pilot_draws(self) -> dict[int, dict[str, Any]]:
        rng = np.random.default_rng(self.seed)
        s_keys = sorted(self.strata.keys())
        n_strata = len(s_keys)
        draws_by_n: dict[int, dict[str, Any]] = {}
        for n in self.cfg.n_grid:
            if n % n_strata != 0:
                raise ValueError(f"Pilot size n={n} must be divisible by {n_strata} strata for {self.cfg.key}")
            per_s = n // n_strata
            h_pws: list[np.ndarray] = []
            v_hats: list[float] = []
            h_mses: list[float] = []
            for draw_idx in range(self.n_draws):
                s_draws = {sk: rng.choice(self.strata[sk], size=per_s, replace=False) for sk in s_keys}
                try:
                    h_pw, v_hat = self._subset_pw_and_jackknife(s_draws)
                except (np.linalg.LinAlgError, ValueError) as exc:
                    raise RuntimeError(
                        f"Rank-deficient or degenerate pilot draw at n={n}, draw={draw_idx} for {self.cfg.key}"
                    ) from exc
                h_pws.append(h_pw)
                v_hats.append(v_hat)
                h_mses.append(float(np.mean((h_pw - self.full_pw) ** 2)))
            draws_by_n[n] = {
                "h_pws": h_pws,
                "v_hats": v_hats,
                "h_mses": np.asarray(h_mses, dtype=np.float64),
            }
        return draws_by_n

    def run_model_comparison(self, model_key: str, model_label: str) -> pd.DataFrame:
        pw_ots = self.model_pws[model_key]["ots"]
        pw_tr = self.model_pws[model_key]["trained"]
        mse_ots_alone = float(np.mean((pw_ots - self.full_pw) ** 2))
        mse_tr_alone = float(np.mean((pw_tr - self.full_pw) ** 2))

        rows: list[dict[str, Any]] = []
        for n in self.cfg.n_grid:
            draw = self.pilot_draws[n]
            h_arr = draw["h_mses"]
            ots_mses, tr_mses, a_ots_list, a_tr_list = [], [], [], []
            for h_pw, v_hat in zip(draw["h_pws"], draw["v_hats"], strict=True):
                blend_ots, a_ots = eb_blend_partworths(pw_ots, h_pw, v_hat)
                blend_tr, a_tr = eb_blend_partworths(pw_tr, h_pw, v_hat)
                ots_mses.append(float(np.mean((blend_ots - self.full_pw) ** 2)))
                tr_mses.append(float(np.mean((blend_tr - self.full_pw) ** 2)))
                a_ots_list.append(a_ots)
                a_tr_list.append(a_tr)

            ots_arr = np.asarray(ots_mses, dtype=np.float64)
            tr_arr = np.asarray(tr_mses, dtype=np.float64)
            hm = float(h_arr.mean())
            om = float(ots_arr.mean())
            tm = float(tr_arr.mean())

            rows.append(
                {
                    "n": n,
                    "Human-only": hm,
                    "Off-the-shelf + Pilot (EB)": om,
                    "OTS vs. Human (%)": (1.0 - om / hm) * 100.0,
                    "Choice-trained + Pilot (EB)": tm,
                    "Trained vs. Human (%)": (1.0 - tm / hm) * 100.0,
                    "Trained vs. OTS (%)": (1.0 - tm / om) * 100.0,
                    "Trained Win vs. OTS (%)": float(np.mean(tr_arr < ots_arr)) * 100.0,
                    "alpha_OTS": float(np.mean(a_ots_list)),
                    "alpha_Trained": float(np.mean(a_tr_list)),
                }
            )

        df = pd.DataFrame(rows)
        print(
            f"{model_label} standalone (n = 0): "
            f"Off-the-shelf MSE = {mse_ots_alone:.4f} | "
            f"Choice-trained MSE = {mse_tr_alone:.4f} "
            f"({(mse_tr_alone / mse_ots_alone - 1.0) * 100.0:+.1f}% MSE)"
        )

        styled = (
            df.style.hide(axis="index")
            .format(
                {
                    "n": "{:d}",
                    "Human-only": "{:.4f}",
                    "Off-the-shelf + Pilot (EB)": "{:.4f}",
                    "OTS vs. Human (%)": "{:+.1f}%",
                    "Choice-trained + Pilot (EB)": "{:.4f}",
                    "Trained vs. Human (%)": "{:+.1f}%",
                    "Trained vs. OTS (%)": "{:+.1f}%",
                    "Trained Win vs. OTS (%)": "{:.1f}%",
                    "alpha_OTS": "{:.2f}",
                    "alpha_Trained": "{:.2f}",
                }
            )
            .set_caption(
                f"{model_label} ({self.cfg.display_name}): "
                f"Pilot-Study EB Combination ({self.n_draws} draws per n)"
            )
        )
        display(styled)

        color_human = "#4A4A4A"
        color_ots = "#C47A3C"
        color_trained = "#1B365D"

        x = np.arange(len(self.cfg.n_grid), dtype=np.float64)
        fig, (ax_mse, ax_red) = plt.subplots(1, 2, figsize=(12.2, 4.3))

        ax_mse.plot(
            x, df["Human-only"], marker="o", linewidth=2.2, color=color_human,
            label="Human-only pilot",
        )
        ax_mse.plot(
            x, df["Off-the-shelf + Pilot (EB)"], marker="s", linewidth=2.2, color=color_ots,
            label=f"Off-the-shelf + pilot (EB)  [n=0: {mse_ots_alone:.3f}]",
        )
        ax_mse.plot(
            x, df["Choice-trained + Pilot (EB)"], marker="^", linewidth=2.4, color=color_trained,
            label=f"Choice-trained + pilot (EB)  [n=0: {mse_tr_alone:.3f}]",
        )

        if mse_ots_alone <= self.cfg.y_top_mse:
            ax_mse.axhline(mse_ots_alone, color=color_ots, linestyle=":", linewidth=1.3, alpha=0.85)
        if mse_tr_alone <= self.cfg.y_top_mse:
            ax_mse.axhline(mse_tr_alone, color=color_trained, linestyle=":", linewidth=1.3, alpha=0.85)

        ax_mse.set_xticks(x, [str(n) for n in self.cfg.n_grid])
        ax_mse.set_ylim(0.0, self.cfg.y_top_mse)
        ax_mse.set_xlabel("Human pilot sample size (n respondents)")
        ax_mse.set_ylabel("Expected normalized part-worth MSE (lower is better)")
        ax_mse.set_title(f"{model_label} ({self.cfg.display_name}): MSE vs. Pilot Size")
        ax_mse.grid(axis="y", linestyle="--", alpha=0.35)
        ax_mse.legend(frameon=True, fontsize=8.8, loc="upper right")

        width = 0.36
        bars_ots = ax_red.bar(
            x - width / 2, df["OTS vs. Human (%)"], width=width, color=color_ots, alpha=0.9,
            label="Off-the-shelf + pilot (EB)",
        )
        bars_tr = ax_red.bar(
            x + width / 2, df["Trained vs. Human (%)"], width=width, color=color_trained, alpha=0.95,
            label="Choice-trained + pilot (EB)",
        )
        for bar in bars_ots:
            h = bar.get_height()
            y_pos = h + 1.2 if h >= 0 else 1.2
            ax_red.text(
                bar.get_x() + bar.get_width() / 2, y_pos, f"{h:.0f}%",
                ha="center", va="bottom", fontsize=8.0, color=color_ots,
            )
        for bar in bars_tr:
            h = bar.get_height()
            y_pos = h + 1.2 if h >= 0 else 1.2
            ax_red.text(
                bar.get_x() + bar.get_width() / 2, y_pos, f"{h:.0f}%",
                ha="center", va="bottom", fontsize=8.0, fontweight="bold", color=color_trained,
            )

        ax_red.axhline(0.0, color="#666666", linewidth=0.9)
        ax_red.set_xticks(x, [str(n) for n in self.cfg.n_grid])
        y_min_red = min(0.0, float(df["OTS vs. Human (%)"].min()) - 5.0)
        ax_red.set_ylim(y_min_red, self.cfg.y_top_red)
        ax_red.set_xlabel("Human pilot sample size (n respondents)")
        ax_red.set_ylabel("MSE reduction vs. human-only pilot (%)")
        ax_red.set_title(f"{model_label} ({self.cfg.display_name}): Error Reduction vs. Human-Only")
        ax_red.grid(axis="y", linestyle="--", alpha=0.35)
        ax_red.legend(frameon=True, fontsize=8.8, loc="upper right")

        fig.tight_layout()
        plt.show()
        return df
