"""Fused benchmark inference, cached JMR het_metrics evaluation, plots, and checkpoint verification."""

from __future__ import annotations

import json
from pathlib import Path
import time

from IPython.display import Markdown, display
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
import numpy as np
import pandas as pd
import torch

from data.base import (
    EVAL_GRAPH_LIMITS,
    fused_eval_context,
    group_eval_views,
    predict_probs_grouped,
)
from src.core import runs
from src.core.config import METRIC_NAMES
from src.core.model_state import free_gpu, reset_trainable
from src.core.progress import HtmlProgress
from src.evaluation.het_metrics import compute_het_metrics
from src.evaluation.validation import check_training_mode_restored, validate_all
from src.losses.het_r2 import HetR2LossConfig
from src.pipelines.hints_diag.spec import (
    BEST_RELOAD_REL_TOL,
    EVAL_DISPLAY_NAMES,
    HET_EVAL_BENCHMARKS,
    ISSP_REFERENCE_SPECS,
    VAL_CROSS_SURVEY,
    VAL_IN_SURVEY,
    DiagData,
    DiagExperiment,
    EvalOutput,
    ModelContext,
)
from src.training.trainer import load_run


def _het_pred_path(data: DiagData, model_key: str, bench_name: str) -> Path:
    return data.paths["het_eval_dir"] / model_key / f"{bench_name}_preds.parquet"


def _het_model_cached(
    exp: DiagExperiment,
    data: DiagData,
    model_key: str,
    extra_meta: dict,
) -> bool:
    meta_path = data.paths["het_eval_dir"] / model_key / "meta.json"
    if exp.from_scratch or not meta_path.is_file():
        return False
    meta = json.loads(meta_path.read_text(encoding="utf-8"))
    if meta["manifest_sha256"] != data.eval_manifest_sha256:
        return False
    if meta["meta"] != extra_meta:
        return False
    return all(_het_pred_path(data, model_key, b).is_file() for b in HET_EVAL_BENCHMARKS)


@torch.no_grad()
def predict_het_benchmark_df(
    model,
    exp: DiagExperiment,
    data: DiagData,
    bench_name: str,
    progress_bar: HtmlProgress,
) -> tuple[pd.DataFrame, float]:
    """Run fused GPU inference for one benchmark and return validated full K-option probabilities."""
    bundle = data.eval_bundles[bench_name]
    marg_df = data.eval_marginals[bench_name]
    num_batches = len(
        group_eval_views(
            bundle["packed_views"],
            max_questions=exp.validation_max_questions,
            max_chars=exp.validation_max_chars,
        )
    )
    progress_bar.set_description(f"het_eval: {bench_name}")
    progress_bar.reset(total=num_batches)

    def on_batch_done(_done: int, total_batches: int) -> None:
        if total_batches != num_batches:
            raise ValueError(f"{bench_name}: inference made {total_batches} batches, expected {num_batches}")
        progress_bar.update(1)

    torch.cuda.synchronize()
    t0 = time.perf_counter()
    was_training = model.training
    model.eval()
    free_gpu()
    try:
        with torch.autocast("cuda", dtype=torch.bfloat16), fused_eval_context(
            model, eval_dtype=torch.bfloat16, graph_limits=EVAL_GRAPH_LIMITS
        ):
            predictions, _stats = predict_probs_grouped(
                model,
                bundle,
                max_questions=exp.validation_max_questions,
                max_chars=exp.validation_max_chars,
                show_progress=False,
                return_stats=True,
                progress_fn=on_batch_done,
            )
    finally:
        if was_training:
            model.train()
        free_gpu()
    check_training_mode_restored(model, was_training)
    wall_sec = time.perf_counter() - t0

    records = bundle["records"]
    if len(records) != len(predictions) or len(records) != len(marg_df):
        raise ValueError(f"{bench_name}: length mismatch records={len(records)}, preds={len(predictions)}, marg={len(marg_df)}")

    rows: list[dict[str, object]] = []
    for rec, pred in zip(records, predictions, strict=True):
        row_idx = int(rec["row_idx"])
        src_row = marg_df.iloc[row_idx]
        if str(rec["qid"]) != str(src_row["qid"]):
            raise AssertionError(f"{bench_name} row {row_idx}: qid mismatch {rec['qid']!r} != {src_row['qid']!r}")
        if len(rec["personas"]) != 1:
            raise AssertionError(f"{bench_name} row {row_idx}: expected 1-trait persona, got {rec['personas']}")
        attr, level = next(iter(rec["personas"].items()))
        if attr != str(src_row["attribute"]) or level != str(src_row["level"]):
            raise AssertionError(
                f"{bench_name} row {row_idx}: persona mismatch ({attr}={level}) vs ({src_row['attribute']}={src_row['level']})"
            )
        h_probs = np.asarray(src_row["target_probs"], dtype=np.float64)
        m_probs = np.asarray(pred, dtype=np.float64)
        if h_probs.shape != m_probs.shape:
            raise ValueError(f"{bench_name} {src_row['qid']}: shape mismatch human={h_probs.shape}, model={m_probs.shape}")
        rows.append(
            {
                "qid": str(src_row["qid"]),
                "v": str(src_row["v"]),
                "attribute": attr,
                "level": level,
                "type": str(src_row["type"]),
                "num_options": int(src_row["num_options"]),
                "n_respondents": int(src_row["n_respondents"]),
                "sigma_q": float(src_row["sigma_q"]),
                "human_probs": h_probs.tolist(),
                "model_probs": m_probs.tolist(),
            }
        )
    return pd.DataFrame(rows), wall_sec


def eval_and_cache_het(
    model,
    exp: DiagExperiment,
    data: DiagData,
    model_key: str,
    label: str,
    extra_meta: dict,
    progress_bar: HtmlProgress,
) -> None:
    """Run (or reuse cached) full K-option predictions across all evaluation benchmarks."""
    if _het_model_cached(exp, data, model_key, extra_meta):
        preview = []
        for b in HET_EVAL_BENCHMARKS:
            s, _ = compute_het_metrics(
                pd.read_parquet(_het_pred_path(data, model_key, b)),
                attributes=data.eval_attrs_by_bench[b],
            )
            preview.append(f"{b}={s['R2_het_avg']:+.3f}")
        print(f"[{model_key:20s}] (cached) | " + "  ".join(preview))
        return

    out_dir = data.paths["het_eval_dir"] / model_key
    out_dir.mkdir(parents=True, exist_ok=True)
    timings: dict[str, float] = {}
    preview: list[str] = []
    t_start = time.perf_counter()
    for b in HET_EVAL_BENCHMARKS:
        pred_df, wall_sec = predict_het_benchmark_df(model, exp, data, b, progress_bar)
        pred_df.to_parquet(_het_pred_path(data, model_key, b), index=False)
        timings[b] = round(wall_sec, 2)
        s, _ = compute_het_metrics(pred_df, attributes=data.eval_attrs_by_bench[b])
        preview.append(f"{b}={s['R2_het_avg']:+.3f}")

    meta_payload = {
        "model_key": model_key,
        "label": label,
        "manifest_sha256": data.eval_manifest_sha256,
        "meta": extra_meta,
        "wall_sec_by_benchmark": timings,
        "total_wall_sec": round(time.perf_counter() - t_start, 2),
    }
    runs.write_text_atomic(out_dir / "meta.json", json.dumps(meta_payload, indent=2) + "\n")
    print(f"[{model_key:20s}] ({meta_payload['total_wall_sec']:5.1f}s) | " + "  ".join(preview))


def evaluate_diag_results(
    exp: DiagExperiment,
    data: DiagData,
    ctx: ModelContext,
    results_by_regime: dict[str, object],
) -> EvalOutput:
    """Evaluate `best.pt` and `last.pt` on all 3 benchmarks, render tables, and write `diag_summary.json`."""
    het_bar = HtmlProgress(total=0, initial=0, description="het_eval trained", unit="batch")
    trained_specs: list[dict[str, object]] = [
        {"key": "shipped_kev", "label": "Off-the-shelf Kev-0.8B (r16)", "short": "Off-the-shelf", "color": "#666666", "source": "hints_run"},
        {"key": "step0_fresh", "label": "Step 0 (fresh r128)", "short": "Step 0", "color": "#999999", "source": "hints_run"},
    ]

    for regime in exp.regimes:
        res = results_by_regime[regime.name]
        best_step = int(res.best["step"])
        last_step = int(res.step_df["step"].max())
        for milestone, ckpt_step in (("best", best_step), ("last", last_step)):
            mkey = f"{regime.name}_{milestone}"
            mlabel = f"{regime.label} ({milestone} @{ckpt_step})"
            mshort = f"{regime.short} ({milestone})"
            extra_meta = {
                "regime": regime.name,
                "milestone": milestone,
                "step": ckpt_step,
                "best_metric": exp.best_metric,
                "best_mode": exp.best_mode,
            }
            if not _het_model_cached(exp, data, mkey, extra_meta):
                payload = runs.load_best(res.run_dir) if milestone == "best" else runs.load_last(res.run_dir)
                payload_step = int(payload["best"]["step"]) if milestone == "best" else int(payload["step"])
                if payload_step != ckpt_step:
                    raise AssertionError(
                        f"{mkey}: checkpoint step {payload_step} != logged step {ckpt_step}"
                    )
                reset_trainable(ctx.kev_model, payload["trainable"])
            eval_and_cache_het(
                ctx.kev_model,
                exp,
                data,
                mkey,
                mlabel,
                extra_meta,
                het_bar,
            )
            trained_specs.append(
                {
                    "key": mkey,
                    "label": mlabel,
                    "short": mshort,
                    "color": regime.color,
                    "source": "hints_run",
                }
            )
    het_bar.close()

    compare_specs: list[dict[str, object]] = list(trained_specs)
    issp_eval_dir = data.paths["issp_eval_dir"]
    for issp_spec in ISSP_REFERENCE_SPECS:
        ref_dir = issp_eval_dir / issp_spec["key"]
        needed = [ref_dir / f"{('hints7' if b == VAL_IN_SURVEY else b)}_preds.parquet" for b in HET_EVAL_BENCHMARKS]
        if all(p.is_file() for p in needed):
            compare_specs.append({**issp_spec, "source": "issp_ref"})

    def _load_pred_df(spec: dict[str, object], bench_name: str) -> pd.DataFrame:
        key = str(spec["key"])
        if spec["source"] == "issp_ref":
            src_bench = "hints7" if bench_name == VAL_IN_SURVEY else bench_name
            df = pd.read_parquet(issp_eval_dir / key / f"{src_bench}_preds.parquet")
            if bench_name == VAL_IN_SURVEY:
                df = df[df["v"].astype(str).isin(data.val_vs)].copy().reset_index(drop=True)
                if int(df["v"].nunique()) != len(data.val_vs):
                    raise AssertionError(
                        f"ISSP ref {key} matched {int(df['v'].nunique())} HINTS val Qs, expected {len(data.val_vs)}"
                    )
            return df
        return pd.read_parquet(_het_pred_path(data, key, bench_name))

    het_results: dict[str, dict[str, dict[str, object]]] = {}
    for spec in compare_specs:
        key = str(spec["key"])
        het_results[key] = {}
        for b in HET_EVAL_BENCHMARKS:
            pred_df = _load_pred_df(spec, b)
            sum_all, attr_all = compute_het_metrics(pred_df, attributes=data.eval_attrs_by_bench[b])
            sum_core, _ = compute_het_metrics(pred_df, attributes=data.eval_core_attrs_by_bench[b])
            bin_df = pred_df[pred_df["num_options"] == 2]
            ord_df = pred_df[pred_df["num_options"] > 2]
            bin_r2 = (
                compute_het_metrics(bin_df, attributes=data.eval_attrs_by_bench[b])[0]["R2_het_avg"]
                if len(bin_df) > 0
                else float("nan")
            )
            ord_r2 = (
                compute_het_metrics(ord_df, attributes=data.eval_attrs_by_bench[b])[0]["R2_het_avg"]
                if len(ord_df) > 0
                else float("nan")
            )
            het_results[key][b] = {
                "summary": sum_all,
                "core_summary": sum_core,
                "by_attr": attr_all,
                "R2_het_binary": float(bin_r2),
                "R2_het_ordinal": float(ord_r2),
            }

    # Headline cross-benchmark table
    headline_rows = [
        {
            "model": "Human split-half (20 splits)",
            **{f"{EVAL_DISPLAY_NAMES[b]} (all)": data.human_split_half[b]["R2_het_split_half_avg"] for b in HET_EVAL_BENCHMARKS},
            **{f"{EVAL_DISPLAY_NAMES[b]} (core)": data.human_split_half[b]["R2_het_split_half_core_avg"] for b in HET_EVAL_BENCHMARKS},
        }
    ]
    for spec in compare_specs:
        key = str(spec["key"])
        headline_rows.append(
            {
                "model": spec["label"],
                **{f"{EVAL_DISPLAY_NAMES[b]} (all)": het_results[key][b]["summary"]["R2_het_avg"] for b in HET_EVAL_BENCHMARKS},
                **{f"{EVAL_DISPLAY_NAMES[b]} (core)": het_results[key][b]["core_summary"]["R2_het_avg"] for b in HET_EVAL_BENCHMARKS},
            }
        )
    display(Markdown(f"### Headline comparison (`k_schedule={exp.k_schedule}`): $R^2_{{\\text{{het, avg}}}}$"))
    display(pd.DataFrame(headline_rows).set_index("model").round(3))

    # Detailed leaderboards + per-attribute breakdown for hints7_val20 and shed2025
    for b in (VAL_IN_SURVEY, VAL_CROSS_SURVEY):
        sh = data.human_split_half[b]
        board_rows = [
            {
                "model": "Human split-half (20 splits)",
                "R2_het_avg": sh["R2_het_split_half_avg"],
                "R2_het_core": sh["R2_het_split_half_core_avg"],
                "R2_binary": float("nan"),
                "R2_ordinal": float("nan"),
                "slope_s_avg": float("nan"),
                "corr_rho_avg": float("nan"),
                "disp_ratio_avg": 1.0,
            }
        ]
        model_rows = []
        for spec in compare_specs:
            key = str(spec["key"])
            entry = het_results[key][b]
            s = entry["summary"]
            model_rows.append(
                {
                    "model": spec["label"],
                    "R2_het_avg": s["R2_het_avg"],
                    "R2_het_core": entry["core_summary"]["R2_het_avg"],
                    "R2_binary": entry["R2_het_binary"],
                    "R2_ordinal": entry["R2_het_ordinal"],
                    "slope_s_avg": s["slope_s_avg"],
                    "corr_rho_avg": s["corr_rho_avg"],
                    "disp_ratio_avg": s["disp_ratio_avg"],
                }
            )
        model_rows.sort(key=lambda r: float(r["R2_het_avg"]), reverse=True)
        display(Markdown(f"### {EVAL_DISPLAY_NAMES[b]}: leaderboard + Binary vs. Ordinal"))
        display(pd.DataFrame([*board_rows, *model_rows]).set_index("model").round(3))

        attrs = data.eval_attrs_by_bench[b]
        attr_rows = [
            {
                "model": "Human split-half (20 splits)",
                **{a: sh["by_attr"][a]["R2_het_split_half"] for a in attrs},
                "attr_avg": sh["R2_het_split_half_avg"],
            }
        ]
        for spec in compare_specs:
            key = str(spec["key"])
            by_attr = het_results[key][b]["by_attr"]
            attr_rows.append(
                {
                    "model": spec["label"],
                    **{a: float(by_attr.loc[a, "R2_het"]) for a in attrs},
                    "attr_avg": float(het_results[key][b]["summary"]["R2_het_avg"]),
                }
            )
        display(Markdown(f"#### {EVAL_DISPLAY_NAMES[b]}: per-attribute $R^2_{{\\text{{het}}}}(d)$"))
        display(pd.DataFrame(attr_rows).set_index("model").round(3))

    summary_path = data.paths["het_eval_dir"] / "diag_summary.json"
    diag_summary = {
        "notebook": exp.notebook_name,
        "run_tag": exp.run_tag,
        "k_schedule": list(exp.k_schedule),
        "split": data.split_info,
        "manifest_sha256": data.eval_manifest_sha256,
        "human_split_half": data.human_split_half,
        "models": {
            str(spec["key"]): {
                "label": str(spec["label"]),
                "benchmarks": {
                    b: {
                        "summary": het_results[str(spec["key"])][b]["summary"],
                        "core_summary": het_results[str(spec["key"])][b]["core_summary"],
                        "R2_het_binary": het_results[str(spec["key"])][b]["R2_het_binary"],
                        "R2_het_ordinal": het_results[str(spec["key"])][b]["R2_het_ordinal"],
                        "by_attr": het_results[str(spec["key"])][b]["by_attr"].to_dict(orient="index"),
                    }
                    for b in HET_EVAL_BENCHMARKS
                },
            }
            for spec in compare_specs
        },
    }
    runs.write_text_atomic(summary_path, json.dumps(diag_summary, indent=2) + "\n")
    print(f"Saved summary JSON -> {summary_path}")
    return EvalOutput(compare_specs=compare_specs, het_results=het_results, summary_path=summary_path)


def plot_diag_results(
    exp: DiagExperiment,
    data: DiagData,
    ctx: ModelContext,
    results_by_regime: dict[str, object],
    eval_out: EvalOutput,
) -> None:
    """Plot live validation trajectories (Figure 1) and per-attribute R2_het heatmaps (Figure 2)."""
    rolling_steps = max(1, data.epoch_steps // 20)
    fig, axes = plt.subplots(2, 3, figsize=(18.5, 9.2))

    has_stream_b_only = False
    for regime in exp.regimes:
        res = results_by_regime[regime.name]
        val_df = res.val_history_df
        step_df = res.step_df
        post0 = val_df.loc[val_df["step"] > 0]
        best_step = int(res.best["step"])
        best_row = val_df.loc[val_df["step"] == best_step].iloc[0]
        is_stream_b_only = isinstance(regime.loss_config, HetR2LossConfig) and regime.loss_config.w_ce == 0.0
        if is_stream_b_only:
            has_stream_b_only = True

        axes[0, 0].plot(post0["step"], post0[f"{VAL_IN_SURVEY}/dist_kl"], marker="o", markersize=4, linewidth=2.1, color=regime.color, label=regime.short)
        axes[0, 0].scatter([best_step], [float(best_row[f"{VAL_IN_SURVEY}/dist_kl"])], s=80, color=regime.color, edgecolors="black", zorder=5)

        axes[0, 1].plot(post0["step"], post0[f"{VAL_IN_SURVEY}/R2_het_avg"], marker="o", markersize=4, linewidth=2.1, color=regime.color)
        axes[0, 1].scatter([best_step], [float(best_row[f"{VAL_IN_SURVEY}/R2_het_avg"])], s=80, color=regime.color, edgecolors="black", zorder=5)

        axes[0, 2].plot(post0["step"], post0[f"{VAL_IN_SURVEY}/slope_s_avg"], marker="o", markersize=4, linewidth=2.1, color=regime.color)

        axes[1, 0].plot(post0["step"], post0[f"{VAL_CROSS_SURVEY}/dist_kl"], marker="o", markersize=4, linewidth=2.1, color=regime.color)
        axes[1, 1].plot(post0["step"], post0[f"{VAL_CROSS_SURVEY}/R2_het_avg"], marker="o", markersize=4, linewidth=2.1, color=regime.color)
        axes[1, 2].plot(
            step_df["step"],
            step_df["train_kl"].rolling(rolling_steps, min_periods=1).mean(),
            linewidth=2.0,
            linestyle="--" if is_stream_b_only else "-",
            color=regime.color,
        )

    axes[0, 0].axhline(float(ctx.step0_validation[VAL_IN_SURVEY][0]["dist_kl"]), color="dimgray", linestyle=":", linewidth=1.2)
    axes[0, 0].set_title(f"{VAL_IN_SURVEY} dist_kl (bits, ring = best.pt by {exp.best_metric})")
    axes[0, 0].set_ylabel("Mean KL (bits)")

    axes[0, 1].axhline(0.0, color="#666666", linestyle="--", linewidth=1.0, alpha=0.6)
    axes[0, 1].axhline(float(ctx.step0_validation[VAL_IN_SURVEY][0]["R2_het_avg"]), color="dimgray", linestyle=":", linewidth=1.2)
    axes[0, 1].set_title(r"hints7_val20 $R^2_{\mathrm{het}}$ (in-survey, higher = better)")
    axes[0, 1].set_ylabel(r"$R^2_{\mathrm{het}}$")

    axes[0, 2].axhline(1.0, color="black", linestyle="--", linewidth=1.0, alpha=0.5)
    axes[0, 2].set_title("hints7_val20 slope s (1.0 = calibrated)")
    axes[0, 2].set_ylabel("Slope s")

    axes[1, 0].axhline(float(ctx.step0_validation[VAL_CROSS_SURVEY][0]["dist_kl"]), color="dimgray", linestyle=":", linewidth=1.2)
    axes[1, 0].set_title("shed2025 dist_kl (bits, zero-shot cross-survey)")
    axes[1, 0].set_ylabel("Mean KL (bits)")

    axes[1, 1].axhline(0.0, color="#666666", linestyle="--", linewidth=1.0, alpha=0.6)
    axes[1, 1].axhline(float(ctx.step0_validation[VAL_CROSS_SURVEY][0]["R2_het_avg"]), color="dimgray", linestyle=":", linewidth=1.2)
    axes[1, 1].set_title(r"shed2025 $R^2_{\mathrm{het}}$ (zero-shot, higher = better)")
    axes[1, 1].set_ylabel(r"$R^2_{\mathrm{het}}$")

    if has_stream_b_only:
        axes[1, 2].set_title(f"Rolling train KL ({rolling_steps}-step; solid=Stream A, dashed=1-trait)")
    else:
        axes[1, 2].set_title(f"Rolling training KL ({rolling_steps}-step window)")
    axes[1, 2].set_ylabel("Train KL (bits)")
    axes[1, 2].set_ylim(bottom=0.0)

    for ax in axes.flat:
        for ep in range(1, exp.epochs):
            ax.axvline(ep * data.epoch_steps, color="#aaaaaa", linestyle=":", linewidth=1.0)
        ax.set_xlabel("Training step")
        ax.grid(alpha=0.25)
        ax.spines[["top", "right"]].set_visible(False)

    handles = [
        Line2D([0], [0], color=r.color, marker="o", markersize=5, linewidth=2.2, label=r.label)
        for r in exp.regimes
    ] + [Line2D([0], [0], color="dimgray", linestyle=":", linewidth=1.4, label="Step-0 init")]
    legend_cols = min(len(handles), 4)
    legend_rows = (len(handles) + legend_cols - 1) // legend_cols
    top_rect = 0.925 if legend_rows == 1 else 0.89
    fig.suptitle(f"{exp.notebook_name}: live trajectories (k_schedule={exp.k_schedule})", fontsize=13, y=0.995)
    fig.legend(
        handles=handles,
        loc="upper center",
        ncol=legend_cols,
        frameon=False,
        fontsize=9.5,
        bbox_to_anchor=(0.5, 0.958),
    )
    fig.tight_layout(rect=(0.0, 0.0, 1.0, top_rect))
    plt.show()

    # Figure 2: per-attribute R2_het(d) heatmaps
    n_heatmap_rows = 1 + len(eval_out.compare_specs)
    fig2_height = max(5.8, 0.44 * n_heatmap_rows + 1.8)
    fig2, axes2 = plt.subplots(1, 2, figsize=(16.0, fig2_height), constrained_layout=True)
    for ax, b in zip(axes2, (VAL_IN_SURVEY, VAL_CROSS_SURVEY), strict=True):
        attrs = list(data.eval_attrs_by_bench[b])
        row_labels = ["Human split-half", *[str(s["short"]) for s in eval_out.compare_specs]]
        mat = np.zeros((len(row_labels), len(attrs)), dtype=np.float64)
        for j, a in enumerate(attrs):
            mat[0, j] = float(data.human_split_half[b]["by_attr"][a]["R2_het_split_half"])
        for i, spec in enumerate(eval_out.compare_specs, start=1):
            by_attr = eval_out.het_results[str(spec["key"])][b]["by_attr"]
            for j, a in enumerate(attrs):
                mat[i, j] = float(by_attr.loc[a, "R2_het"])
        im = ax.imshow(mat, cmap="RdYlGn", vmin=-0.5, vmax=1.0, aspect="auto")
        ax.set_xticks(np.arange(len(attrs)))
        ax.set_xticklabels([a.replace("_", "\n") for a in attrs], fontsize=9.0)
        ax.set_yticks(np.arange(len(row_labels)))
        ax.set_yticklabels(row_labels, fontsize=8.8)
        ax.set_title(f"{EVAL_DISPLAY_NAMES[b]}: per-attribute $R^2_{{\\text{{het}}}}(d)$", fontsize=11, fontweight="bold")
        for i in range(mat.shape[0]):
            for j in range(mat.shape[1]):
                val = mat[i, j]
                txt_color = "white" if (val < -0.25 or val > 0.78) else "#111111"
                ax.text(j, i, f"{val:+.2f}", ha="center", va="center", fontsize=8.2, color=txt_color)
        ax.axhline(0.5, color="#111111", linewidth=1.2)

    fig2.colorbar(im, ax=axes2.ravel().tolist(), shrink=0.84, label=r"$R^2_{\mathrm{het}}(d)$")
    fig2.suptitle(f"{exp.notebook_name}: within-survey vs. zero-shot consumer transfer", fontsize=12.5)
    plt.show()


def verify_diag_checkpoints(
    exp: DiagExperiment,
    data: DiagData,
    ctx: ModelContext,
    results_by_regime: dict[str, object],
) -> None:
    """Reload each regime's `best.pt` and assert metric parity on `hints7_val20`."""
    for regime in exp.regimes:
        res = results_by_regime[regime.name]
        reloaded = load_run(res.run_dir)
        assert reloaded.best["metric"] == res.best["metric"]
        assert reloaded.best["mode"] == res.best["mode"]
        assert int(reloaded.best["step"]) == int(res.best["step"])
        assert np.isclose(float(reloaded.best["value"]), float(res.best["value"]), rtol=0.0, atol=1e-12)
        assert len(reloaded.step_df) == len(res.step_df) == data.total_steps
        assert len(reloaded.val_history_df) == len(res.val_history_df)

        best_payload = runs.load_best(res.run_dir)
        stored_step = int(best_payload["best"]["step"])
        assert stored_step == int(res.best["step"])
        reset_trainable(ctx.kev_model, best_payload["trainable"])
        reverified = validate_all(ctx.kev_model, {VAL_IN_SURVEY: data.validators[VAL_IN_SURVEY]})[VAL_IN_SURVEY][0]
        for metric_name in (*METRIC_NAMES, "R2_het_avg", "slope_s_avg"):
            logged = float(res.best_row[f"{VAL_IN_SURVEY}/{metric_name}"])
            reloaded_val = float(reverified[metric_name])
            rel_diff = abs(reloaded_val - logged) / max(abs(logged), 1e-8)
            assert rel_diff < BEST_RELOAD_REL_TOL, (
                f"[{regime.name}] best.pt mismatch on {VAL_IN_SURVEY}/{metric_name}: "
                f"reloaded={reloaded_val:.6f} vs logged={logged:.6f} (rel_diff={rel_diff:.2e})"
            )
        print(
            f"[{regime.name}] load_run + best.pt verified @step {stored_step}: "
            f"hints7_val20 dist_kl={reverified['dist_kl']:.5f}, "
            f"R2_het={reverified['R2_het_avg']:+.4f}, slope_s={reverified['slope_s_avg']:.4f}"
        )
