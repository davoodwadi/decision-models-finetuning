"""CPU mathematical and end-to-end exactness checks for `src.losses.het_r2`."""

from __future__ import annotations

from collections.abc import Sequence
import math
import random

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F

from data.base import build_long_records
from src.evaluation.het_metrics import compute_het_metrics, option_score_vector
from src.losses.het_r2.config import HetR2LossConfig
from src.losses.het_r2.step import (
    _validate_q_batches,
    compute_block_het_r2_loss,
    het_r2_loss_step,
    make_het_r2_step_fn,
)
from src.losses.het_r2.table import build_het_r2_table


def verify_het_r2_loss_exact(
    *,
    num_questions: int = 4,
    num_levels_per_attr: tuple[int, ...] = (2, 5, 6),
    num_options: int = 4,
    w_r2: float = 1.5,
    w_marg_ce: float = 0.5,
    micro_chunk: int = 3,
    tol: float = 1e-11,
    seed: int = 0,
) -> dict[str, float]:
    """Verify on CPU: epoch-mean `L_r2 == 1 - R2_het_avg`, population-weighted `L_marg_ce`, and 1/2-pass parity."""
    gen = torch.Generator(device="cpu").manual_seed(seed)
    scores_np = option_score_vector(num_options)
    scores_t = torch.tensor(scores_np, dtype=torch.float64)
    attr_names = [f"attr_{i}" for i in range(len(num_levels_per_attr))]

    # 1. Generate synthetic multi-question, multi-attribute dataset with unequal B_q and partial coverage
    hidden_dim = 6
    x_by_block: dict[tuple[int, str], torch.Tensor] = {}
    meta_by_block: dict[tuple[int, str], tuple[np.ndarray, np.ndarray, np.ndarray, float]] = {}
    attrs_by_q: dict[int, list[str]] = {q_idx: [] for q_idx in range(num_questions)}
    attr_dens = {a: 0.0 for a in attr_names}
    attr_q_counts = {a: 0 for a in attr_names}
    q_batches = {q_idx: 1 + (2 * q_idx) % 5 for q_idx in range(num_questions)}
    total_epoch_batches = sum(q_batches.values())

    for q_idx in range(num_questions):
        sigma_q = float(0.2 + 0.1 * (q_idx % 3))
        for attr_idx, (attr, g_size) in enumerate(zip(attr_names, num_levels_per_attr, strict=True)):
            # Drop one attribute on q_idx=0 (when >= 2 questions and >= 2 attrs) to verify partial coverage |Q_d| < Q
            if q_idx == 0 and attr_idx == 0 and num_questions >= 2 and len(attr_names) >= 2:
                continue
            x = torch.randn((g_size, hidden_dim), generator=gen, dtype=torch.float64)
            counts = torch.randint(40, 250, (g_size,), generator=gen).numpy().astype(np.int64)
            weights = counts.astype(np.float64) / float(counts.sum())
            raw_t = torch.randn((g_size, num_options), generator=gen, dtype=torch.float64)
            targets = F.softmax(raw_t, dim=-1).numpy()
            mu_h = targets @ scores_np
            deltas = (mu_h - float(np.dot(weights, mu_h))) / sigma_q
            attr_dens[attr] += float(np.dot(weights, deltas ** 2))
            attr_q_counts[attr] += 1
            x_by_block[(q_idx, attr)] = x
            meta_by_block[(q_idx, attr)] = (counts, weights, targets, sigma_q)
            attrs_by_q[q_idx].append(attr)

    num_total_attrs = float(len(attr_names))
    rms_shift = math.sqrt(sum(attr_dens[a] / float(attr_q_counts[a]) for a in attr_names) / num_total_attrs)

    # 2. Naive full-epoch autograd reference across all T = sum_q B_q steps
    weight_ref = torch.randn((hidden_dim, num_options), generator=gen, dtype=torch.float64, requires_grad=True)
    bias_ref = torch.randn((num_options,), generator=gen, dtype=torch.float64, requires_grad=True)

    pred_rows: list[dict[str, object]] = []
    ref_r2_sum = torch.zeros((), dtype=torch.float64)
    ref_ce_sum = torch.zeros((), dtype=torch.float64)
    expected_full_table_ce = 0.0

    for q_idx in range(num_questions):
        b_q = q_batches[q_idx]
        step_attr_factor = float(total_epoch_batches) / (float(b_q) * num_total_attrs)
        for attr in attrs_by_q[q_idx]:
            counts, weights, targets, sigma_q = meta_by_block[(q_idx, attr)]
            logits = x_by_block[(q_idx, attr)] @ weight_ref + bias_ref
            probs = F.softmax(logits, dim=-1)
            log_probs = F.log_softmax(logits, dim=-1)

            w_t = torch.tensor(weights, dtype=torch.float64)
            t_t = torch.tensor(targets, dtype=torch.float64)
            mu_h = targets @ scores_np
            d_t = torch.tensor((mu_h - float(np.dot(weights, mu_h))) / sigma_q, dtype=torch.float64)

            scale = step_attr_factor / attr_dens[attr]
            ce_scale = step_attr_factor / float(attr_q_counts[attr])
            b_loss, _ = compute_block_het_r2_loss(
                logits,
                option_scores=scores_t,
                weights=w_t,
                human_deltas=d_t,
                sigma_q=sigma_q,
                block_scale=scale,
            )
            b_pop_ce = -(w_t.unsqueeze(-1) * t_t * log_probs).sum()
            step_weight = float(b_q) / float(total_epoch_batches)
            ref_r2_sum = ref_r2_sum + b_loss * step_weight
            ref_ce_sum = ref_ce_sum + (ce_scale * b_pop_ce) * step_weight
            expected_full_table_ce += float(b_pop_ce.detach().item()) / (num_total_attrs * float(attr_q_counts[attr]))

            p_np = probs.detach().numpy()
            for lvl_idx in range(len(counts)):
                pred_rows.append(
                    {
                        "qid": f"q{q_idx}",
                        "attribute": attr,
                        "level": f"lvl_{lvl_idx}",
                        "n_respondents": int(counts[lvl_idx]),
                        "sigma_q": sigma_q,
                        "human_probs": targets[lvl_idx],
                        "model_probs": p_np[lvl_idx],
                    }
                )

    het_summary, _ = compute_het_metrics(pd.DataFrame(pred_rows), attributes=attr_names)
    expected_one_minus_r2 = 1.0 - float(het_summary["R2_het_avg"])
    loss_parity_diff = abs(float(ref_r2_sum.item()) - expected_one_minus_r2)
    if loss_parity_diff > tol:
        raise AssertionError(
            f"epoch_mean(L_r2)={float(ref_r2_sum.item()):.12f} != 1 - R2_het_avg={expected_one_minus_r2:.12f}"
        )
    ce_parity_diff = abs(float(ref_ce_sum.item()) - expected_full_table_ce)
    if ce_parity_diff > tol:
        raise AssertionError(
            f"epoch_mean(L_marg_ce)={float(ref_ce_sum.item()):.12f} != expected={expected_full_table_ce:.12f}"
        )

    ref_total = (w_r2 * rms_shift) * ref_r2_sum + w_marg_ce * ref_ce_sum
    ref_total.backward()

    # 3. Micro-chunked 1-pass (G <= micro_chunk) + 2-pass surrogate (G > micro_chunk) check
    weight_mc = weight_ref.detach().clone().requires_grad_(True)
    bias_mc = bias_ref.detach().clone().requires_grad_(True)

    for q_idx in range(num_questions):
        b_q = q_batches[q_idx]
        step_attr_factor = float(total_epoch_batches) / (float(b_q) * num_total_attrs)
        step_weight = float(b_q) / float(total_epoch_batches)
        for attr in attrs_by_q[q_idx]:
            counts, weights, targets, sigma_q = meta_by_block[(q_idx, attr)]
            x = x_by_block[(q_idx, attr)]
            w_t = torch.tensor(weights, dtype=torch.float64)
            t_t = torch.tensor(targets, dtype=torch.float64)
            mu_h = targets @ scores_np
            d_t = torch.tensor((mu_h - float(np.dot(weights, mu_h))) / sigma_q, dtype=torch.float64)
            scale = (step_attr_factor / attr_dens[attr]) * step_weight
            ce_scale = (step_attr_factor / float(attr_q_counts[attr])) * step_weight

            g_size = len(counts)
            if g_size <= micro_chunk:
                logits = x @ weight_mc + bias_mc
                log_probs = F.log_softmax(logits, dim=-1)
                b_loss, _ = compute_block_het_r2_loss(
                    logits,
                    option_scores=scores_t,
                    weights=w_t,
                    human_deltas=d_t,
                    sigma_q=sigma_q,
                    block_scale=scale,
                )
                obj = (w_r2 * rms_shift) * b_loss + (w_marg_ce * ce_scale) * (
                    -(w_t.unsqueeze(-1) * t_t * log_probs).sum()
                )
                obj.backward()
            else:
                with torch.no_grad():
                    full_logits = x @ weight_mc + bias_mc
                    _, d_probs = compute_block_het_r2_loss(
                        full_logits,
                        option_scores=scores_t,
                        weights=w_t,
                        human_deltas=d_t,
                        sigma_q=sigma_q,
                        block_scale=scale,
                    )
                    g_probs = (w_r2 * rms_shift) * d_probs
                for start in range(0, g_size, micro_chunk):
                    end = min(start + micro_chunk, g_size)
                    sub_logits = x[start:end] @ weight_mc + bias_mc
                    sub_log_probs = F.log_softmax(sub_logits, dim=-1)
                    sub_probs = sub_log_probs.exp()
                    sub_obj = (sub_probs * g_probs[start:end]).sum() + (w_marg_ce * ce_scale) * (
                        -(w_t[start:end].unsqueeze(-1) * t_t[start:end] * sub_log_probs).sum()
                    )
                    sub_obj.backward()

    max_w_diff = float((weight_ref.grad - weight_mc.grad).abs().max().item())
    max_b_diff = float((bias_ref.grad - bias_mc.grad).abs().max().item())
    if max_w_diff > tol or max_b_diff > tol:
        raise AssertionError(
            f"Micro-chunked het_r2 gradient mismatch: max_w_diff={max_w_diff:.3e}, max_b_diff={max_b_diff:.3e}"
        )
    e2e = verify_het_r2_step_end_to_end(tol=tol, seed=seed)
    return {
        "loss_parity_diff": loss_parity_diff,
        "ce_parity_diff": ce_parity_diff,
        "max_weight_grad_diff": max_w_diff,
        "max_bias_grad_diff": max_b_diff,
        "end_to_end_max_grad_diff": e2e["max_grad_diff"],
    }


class _ToyLinearKevModel:
    """Deterministic CPU linear mock matching `encode_batch_views_soft` / `forward_encoded_chunk_logits`."""

    def __init__(self, hidden_dim: int, num_options: int, *, seed: int = 0) -> None:
        self._gen = torch.Generator(device="cpu").manual_seed(seed)
        self.hidden_dim = hidden_dim
        self.num_options = num_options
        self.weight = torch.randn((hidden_dim, num_options), generator=self._gen, dtype=torch.float64, requires_grad=True)
        self.bias = torch.randn((num_options,), generator=self._gen, dtype=torch.float64, requires_grad=True)
        self._features: dict[tuple[str, tuple[str, ...]], torch.Tensor] = {}

    def trainable_parameters(self) -> list[torch.Tensor]:
        return [self.weight, self.bias]

    def zero_grad(self) -> None:
        self.weight.grad = None
        self.bias.grad = None

    def _feature_for(self, qid: str, state: str) -> torch.Tensor:
        key = (qid, tuple(sorted(state.splitlines())))
        if key not in self._features:
            self._features[key] = torch.randn((self.hidden_dim,), generator=self._gen, dtype=torch.float64)
        return self._features[key]

    def prepare(self, view: dict) -> tuple[torch.Tensor, list[dict[str, torch.Tensor]]]:
        qids = list(view["questions"].keys())
        if len(qids) != 1:
            raise ValueError(f"Expected single-question view, got {qids!r}")
        qid = qids[0]
        q_spec = view["questions"][qid]
        n_opts = len(q_spec["criteria"])
        target = torch.tensor([float(q_spec["target"][str(i)]) for i in range(n_opts)], dtype=torch.float64)
        return self._feature_for(qid, str(view["state"])), [{"target": target}]

    def forward(self, encoded_chunk: Sequence[torch.Tensor], *, shared_prefix: bool = False) -> list[list[torch.Tensor]]:
        del shared_prefix
        return [[feat @ self.weight + self.bias] for feat in encoded_chunk]


def verify_het_r2_step_end_to_end(*, tol: float = 1e-11, seed: int = 0) -> dict[str, float]:
    """End-to-end CPU check of `build_het_r2_table`, `_validate_q_batches`, `make_het_r2_step_fn`, and `het_r2_loss_step`."""
    py_rng = random.Random(seed)
    np_rng = np.random.default_rng(seed)

    default_cfg = HetR2LossConfig()
    if default_cfg.min_attr_den_ratio != 1.0 or not default_cfg.normalize_r2_by_rms_shift:
        raise AssertionError(f"Unexpected HetR2LossConfig defaults: {default_cfg}")

    attributes = ("gender", "region", "age")
    genders = ("Male", "Female")
    regions = ("Northeast", "Midwest", "South", "West")
    ages = ("18-24", "25-34", "35-44", "45-54", "55-64", "65+")
    option_codes = [1, 2, 3, 4]
    option_texts = ["Strongly disagree", "Disagree", "Agree", "Strongly agree"]
    num_options = len(option_codes)

    rows: list[dict[str, object]] = []
    qids = ("toy:q0", "toy:q1", "toy:q2")
    for q_idx, qid in enumerate(qids):
        for r_idx in range(48):
            g_val = None if q_idx == 0 else genders[r_idx % len(genders)]
            reg_val = regions[(r_idx + q_idx) % len(regions)]
            age_val = ages[(r_idx + 2 * q_idx) % len(ages)]
            ans_idx = (
                (0 if g_val == "Male" else 1)
                + (1 if reg_val in ("South", "West") else 0)
                + (1 if age_val in ("55-64", "65+") else 0)
                + int(np_rng.integers(0, 2))
            ) % num_options
            rows.append(
                {
                    "CASEID": f"r{r_idx}",
                    "qid": qid,
                    "v": f"q{q_idx}",
                    "type": "score",
                    "question": f"Toy question {q_idx}",
                    "option_codes": option_codes,
                    "option_texts": option_texts,
                    "answer_code": option_codes[ans_idx],
                    "gender": g_val,
                    "region": reg_val,
                    "age": age_val,
                }
            )
    raw_df = pd.DataFrame(rows)

    # 1. Fail-fast table construction checks (metadata, option_descriptions, nominal type, include_country)
    bad_df = raw_df.copy()
    bad_df.loc[bad_df.index[0], "question"] = "Corrupted question text"
    try:
        build_het_r2_table(bad_df, dataset_name="toy", attributes=attributes, include_country=False, min_level_n=1)
    except ValueError:
        pass
    else:
        raise AssertionError("build_het_r2_table failed to reject inconsistent intra-qid question text")

    anchored_df = raw_df.copy()
    anchored_df["option_descriptions"] = [
        (["Lowest", None, None, "Highest"] if q == "toy:q0" else None) for q in anchored_df["qid"]
    ]
    build_het_r2_table(anchored_df, dataset_name="toy", attributes=attributes, include_country=False, min_level_n=1)

    bad_len_df = anchored_df.copy()
    bad_len_df["option_descriptions"] = [["Too", "short"] for _ in range(len(bad_len_df))]
    try:
        build_het_r2_table(bad_len_df, dataset_name="toy", attributes=attributes, include_country=False, min_level_n=1)
    except ValueError:
        pass
    else:
        raise AssertionError("build_het_r2_table failed to reject wrong-length option_descriptions")

    bad_str_df = anchored_df.copy()
    bad_str_df["option_descriptions"] = "not-a-list"
    try:
        build_het_r2_table(bad_str_df, dataset_name="toy", attributes=attributes, include_country=False, min_level_n=1)
    except TypeError:
        pass
    else:
        raise AssertionError("build_het_r2_table failed to reject bare-string option_descriptions")

    nominal_df = raw_df.copy()
    nominal_df.loc[nominal_df["qid"] == "toy:q0", "type"] = "choice"
    try:
        build_het_r2_table(nominal_df, dataset_name="toy", attributes=attributes, include_country=False, min_level_n=1)
    except ValueError:
        pass
    else:
        raise AssertionError("build_het_r2_table failed to reject multi-option nominal (type='choice') question")

    binary_choice_df = raw_df[raw_df["qid"] == "toy:q1"].copy()
    binary_choice_df["type"] = "choice"
    binary_choice_df["option_codes"] = [[1, 2] for _ in range(len(binary_choice_df))]
    binary_choice_df["option_texts"] = [["No", "Yes"] for _ in range(len(binary_choice_df))]
    binary_choice_df["answer_code"] = binary_choice_df["answer_code"].map(lambda c: 1 if int(c) <= 2 else 2)
    build_het_r2_table(binary_choice_df, dataset_name="toy", attributes=attributes, include_country=False, min_level_n=1)

    country_df = raw_df.copy()
    country_df["country"] = "United States"
    country_table = build_het_r2_table(
        country_df,
        dataset_name="toy_us",
        attributes=attributes,
        include_country=True,
        min_level_n=1,
    )
    sample_country_personas = country_table.blocks_by_qid["toy:q1"][0].items[0]["record"]["personas"]
    if sample_country_personas["country"] != "United States":
        raise AssertionError(f"Expected country in include_country=True personas, got {sample_country_personas!r}")
    try:
        build_het_r2_table(
            country_df,
            dataset_name="toy_us",
            attributes=("country", *attributes),
            include_country=True,
            min_level_n=1,
        )
    except ValueError:
        pass
    else:
        raise AssertionError("build_het_r2_table failed to reject country_col listed inside attributes")

    table = build_het_r2_table(raw_df, dataset_name="toy", attributes=attributes, include_country=False, min_level_n=1)

    # 2. Fail-fast `_validate_q_batches`: rejects None and asymmetric key sets
    q_batches = {"toy:q0": 1, "toy:q1": 3, "toy:q2": 2}
    try:
        _validate_q_batches(table, None)  # type: ignore[arg-type]
    except TypeError:
        pass
    else:
        raise AssertionError("_validate_q_batches failed to reject None")

    for bad_q_batches in (
        {"toy:q0": 1, "toy:q1": 3},
        {"toy:q0": 1, "toy:q1": 3, "toy:q2": 2, "toy:extra": 1},
    ):
        try:
            _validate_q_batches(table, bad_q_batches)
        except KeyError:
            pass
        else:
            raise AssertionError(f"_validate_q_batches failed to reject mismatched keys: {sorted(bad_q_batches)}")

    # Build Stream A same-question batches using real `build_long_records` items
    sample_batches: dict[str, list[dict]] = {}
    for qid in qids:
        sub_df = raw_df[raw_df["qid"] == qid].head(4).copy()
        probs_list = [np.asarray([0.1, 0.2, 0.3, 0.4], dtype=np.float64) for _ in range(len(sub_df))]
        sub_df["target_probs"] = probs_list
        recs = build_long_records(
            sub_df,
            persona_cols=list(attributes),
            include_country=False,
            year="toy",
            human_dist_col="target_probs",
        )
        sample_batches[qid] = [
            {
                "dataset": "toy",
                "caseid": str(rec["CASEID"]),
                "qids": [qid],
                "num_options": [num_options],
                "record": rec,
                "y_flat": torch.tensor(np.asarray(rec["human_dist"], dtype=np.float64), dtype=torch.float64),
            }
            for rec in recs
        ]

    model = _ToyLinearKevModel(hidden_dim=5, num_options=num_options, seed=seed + 17)
    max_grad_diff = 0.0
    target_qid = "toy:q1"
    stub_batch = [
        {"dataset": item["dataset"], "qids": item["qids"], "num_options": item["num_options"]}
        for item in sample_batches[target_qid]
    ]

    # 3. End-to-end exact gradient parity for Stream A+B, Stream B only (stripped stubs), and w_r2==0 1-pass oversized
    for w_ce, w_r2, w_marg_ce in ((1.0, 1.5, 0.5), (0.0, 1.2, 0.3), (0.0, 0.0, 1.0)):
        cfg = HetR2LossConfig(w_ce=w_ce, w_r2=w_r2, w_marginal_ce=w_marg_ce, den_mode="exact", attrs_per_step=None)
        step_fn = make_het_r2_step_fn(cfg, table, q_batches_by_qid=q_batches)
        step_batch = stub_batch if w_ce == 0.0 else sample_batches[target_qid]

        model.zero_grad()
        _, info = step_fn(model, step_batch, 3, "cpu", random.Random(seed))
        w_grad_step = model.weight.grad.detach().clone()
        b_grad_step = model.bias.grad.detach().clone()

        expected_unscaled = 1.0 - info["step_r2_num"] / info["step_r2_den"]
        if abs(info["step_r2_unscaled"] - expected_unscaled) > tol:
            raise AssertionError(
                f"step_r2_unscaled mismatch: {info['step_r2_unscaled']} != {expected_unscaled}"
            )
        expected_cells = sum(len(b.items) for b in table.blocks_by_qid[target_qid])
        if int(round(info["n_r2_cells"])) != expected_cells:
            raise AssertionError(f"n_r2_cells={info['n_r2_cells']} != {expected_cells}")
        if w_ce == 0.0:
            if not math.isnan(info["grad_norm_stream_a"]):
                raise AssertionError(f"Expected NaN grad_norm_stream_a when w_ce=0, got {info['grad_norm_stream_a']}")
        else:
            cfg_ce_only = HetR2LossConfig(w_ce=w_ce, w_r2=0.0, w_marginal_ce=0.0)
            model.zero_grad()
            het_r2_loss_step(
                model,
                sample_batches[target_qid],
                3,
                "cpu",
                random.Random(seed),
                loss_config=cfg_ce_only,
                het_r2_table=table,
                q_batches_by_qid=q_batches,
            )
            expected_a_norm = float(
                (model.weight.grad.pow(2).sum() + model.bias.grad.pow(2).sum()).sqrt().item()
            )
            if abs(info["grad_norm_stream_a"] - expected_a_norm) > tol:
                raise AssertionError(
                    f"grad_norm_stream_a mismatch: {info['grad_norm_stream_a']} != {expected_a_norm}"
                )

        model.zero_grad()
        _, ref_info = step_fn(model, step_batch, 64, "cpu", random.Random(seed))
        w_diff = float((w_grad_step - model.weight.grad).abs().max().item())
        b_diff = float((b_grad_step - model.bias.grad).abs().max().item())
        max_grad_diff = max(max_grad_diff, w_diff, b_diff)
        if w_diff > tol or b_diff > tol:
            raise AssertionError(
                f"End-to-end step grad mismatch (w_ce={w_ce}, w_r2={w_r2}): w_diff={w_diff:.3e}, b_diff={b_diff:.3e}"
            )
        if abs(info["r2_loss"] - ref_info["r2_loss"]) > tol:
            raise AssertionError(f"r2_loss mismatch across micro_chunk sizes: {info['r2_loss']} vs {ref_info['r2_loss']}")
        if abs(info["marginal_ce_loss"] - ref_info["marginal_ce_loss"]) > tol:
            raise AssertionError(
                f"marginal_ce_loss mismatch across micro_chunk sizes: {info['marginal_ce_loss']} vs {ref_info['marginal_ce_loss']}"
            )

    # Verify stripped stubs fail fast with KeyError when w_ce > 0
    cfg_ce = HetR2LossConfig(w_ce=1.0, w_r2=1.0)
    try:
        het_r2_loss_step(
            model,
            stub_batch,
            3,
            "cpu",
            random.Random(seed),
            loss_config=cfg_ce,
            het_r2_table=table,
            q_batches_by_qid=q_batches,
        )
    except KeyError:
        pass
    else:
        raise AssertionError("het_r2_loss_step failed to reject stripped stub batch when w_ce > 0")

    # 3b. Verify normalize_r2_by_rms_shift scales backward gradients by rms_human_shift while preserving raw r2_loss
    rms_shift = table.rms_human_shift()
    cfg_norm = HetR2LossConfig(w_ce=0.0, w_r2=1.0, den_mode="exact", normalize_r2_by_rms_shift=True)
    cfg_raw = HetR2LossConfig(w_ce=0.0, w_r2=1.0, den_mode="exact", normalize_r2_by_rms_shift=False)
    model.zero_grad()
    _, info_norm = het_r2_loss_step(
        model, stub_batch, 3, "cpu", random.Random(seed), loss_config=cfg_norm, het_r2_table=table, q_batches_by_qid=q_batches
    )
    w_grad_norm = model.weight.grad.detach().clone()
    model.zero_grad()
    _, info_raw = het_r2_loss_step(
        model, stub_batch, 3, "cpu", random.Random(seed), loss_config=cfg_raw, het_r2_table=table, q_batches_by_qid=q_batches
    )
    w_grad_raw = model.weight.grad.detach().clone()
    if abs(info_norm["r2_loss"] - info_raw["r2_loss"]) > tol:
        raise AssertionError(f"r2_loss must stay in raw 1-R2 units: {info_norm['r2_loss']} vs {info_raw['r2_loss']}")
    if abs(info_norm["r2_backward_scale"] - rms_shift) > tol or abs(info_raw["r2_backward_scale"] - 1.0) > tol:
        raise AssertionError(
            f"Unexpected r2_backward_scale: norm={info_norm['r2_backward_scale']} raw={info_raw['r2_backward_scale']}"
        )
    rms_grad_diff = float((w_grad_norm - rms_shift * w_grad_raw).abs().max().item())
    max_grad_diff = max(max_grad_diff, rms_grad_diff)
    if rms_grad_diff > tol:
        raise AssertionError(f"RMS shift gradient scaling mismatch: diff={rms_grad_diff:.3e}")

    # 4. Verify den_mode=("exact", "floored", "pooled") effective denominators and step scaling
    raw_dens = table.effective_denominators(den_mode="exact")
    floored_dens = table.effective_denominators(den_mode="floored", min_attr_den_ratio=0.95)
    pooled_dens = table.effective_denominators(den_mode="pooled")
    expected_floor = 0.95 * float(np.median(list(raw_dens.values())))
    expected_pooled = float(np.mean(list(raw_dens.values())))
    for attr in attributes:
        if abs(floored_dens[attr] - max(raw_dens[attr], expected_floor)) > tol:
            raise AssertionError(f"floored denominator mismatch for {attr}")
        if abs(pooled_dens[attr] - expected_pooled) > tol:
            raise AssertionError(f"pooled denominator mismatch for {attr}")
    for mode in ("floored", "pooled"):
        cfg_mode = HetR2LossConfig(w_ce=0.0, w_r2=1.0, den_mode=mode, min_attr_den_ratio=0.95)
        model.zero_grad()
        _, mode_info = het_r2_loss_step(
            model,
            stub_batch,
            3,
            "cpu",
            py_rng,
            loss_config=cfg_mode,
            het_r2_table=table,
            q_batches_by_qid=q_batches,
        )
        if not math.isfinite(mode_info["r2_loss"]) or mode_info["r2_loss"] < 0.0:
            raise AssertionError(f"Invalid r2_loss for den_mode={mode}: {mode_info['r2_loss']}")

    # 5. Verify attrs_per_step < len(all_blocks) is exactly unbiased in expectation over single-attribute subsets
    all_q1_blocks = table.blocks_by_qid[target_qid]
    cfg_full = HetR2LossConfig(w_ce=0.0, w_r2=1.0, w_marginal_ce=0.4, den_mode="exact", attrs_per_step=None)
    model.zero_grad()
    _, full_info = het_r2_loss_step(
        model,
        stub_batch,
        3,
        "cpu",
        random.Random(seed),
        loss_config=cfg_full,
        het_r2_table=table,
        q_batches_by_qid=q_batches,
    )
    full_w_grad = model.weight.grad.detach().clone()

    class _FixedIndexRng(random.Random):
        def __init__(self, idx: int, base_seed: int) -> None:
            super().__init__(base_seed)
            self._idx = idx

        def sample(self, population, k, *, counts=None):
            del counts
            if k != 1:
                raise AssertionError(f"Expected k=1, got {k}")
            return [population[self._idx]]

    cfg_sub = HetR2LossConfig(w_ce=0.0, w_r2=1.0, w_marginal_ce=0.4, den_mode="exact", attrs_per_step=1)
    sub_loss_sum = 0.0
    sub_ce_sum = 0.0
    sub_w_grad_sum = torch.zeros_like(full_w_grad)
    num_a_q = len(all_q1_blocks)
    for idx in range(num_a_q):
        model.zero_grad()
        _, one_info = het_r2_loss_step(
            model,
            stub_batch,
            3,
            "cpu",
            _FixedIndexRng(idx, seed),
            loss_config=cfg_sub,
            het_r2_table=table,
            q_batches_by_qid=q_batches,
        )
        if int(round(one_info["n_r2_blocks"])) != 1:
            raise AssertionError(f"Expected n_r2_blocks=1 for attrs_per_step=1, got {one_info['n_r2_blocks']}")
        sub_loss_sum += float(one_info["r2_loss"])
        sub_ce_sum += float(one_info["marginal_ce_loss"])
        sub_w_grad_sum += model.weight.grad.detach()
    mc_loss_diff = abs((sub_loss_sum / float(num_a_q)) - float(full_info["r2_loss"]))
    mc_ce_diff = abs((sub_ce_sum / float(num_a_q)) - float(full_info["marginal_ce_loss"]))
    mc_grad_diff = float(((sub_w_grad_sum / float(num_a_q)) - full_w_grad).abs().max().item())
    max_grad_diff = max(max_grad_diff, mc_grad_diff)
    if mc_loss_diff > tol or mc_ce_diff > tol or mc_grad_diff > tol:
        raise AssertionError(
            f"attrs_per_step expectation mismatch: loss_diff={mc_loss_diff:.3e}, "
            f"ce_diff={mc_ce_diff:.3e}, grad_diff={mc_grad_diff:.3e}"
        )

    # Also verify real `random.Random.sample` path executes cleanly with profile_chunks=True
    model.zero_grad()
    _, prof_info = het_r2_loss_step(
        model,
        stub_batch,
        3,
        "cpu",
        random.Random(seed),
        loss_config=cfg_sub,
        het_r2_table=table,
        q_batches_by_qid=q_batches,
        profile_chunks=True,
    )
    if not (math.isfinite(prof_info["fwd_ms"]) and math.isfinite(prof_info["bwd_ms"])):
        raise AssertionError(f"Non-finite timings with profile_chunks=True: {prof_info}")

    return {"max_grad_diff": max_grad_diff}
