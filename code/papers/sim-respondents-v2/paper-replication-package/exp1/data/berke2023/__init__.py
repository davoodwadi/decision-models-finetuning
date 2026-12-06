"""Builder and loaders for the drone-delivery and customer-privacy study of Berke et al. (2023).

The module exports every item marked `include=True` in `question_audit.csv` to `berke2023_US_long.parquet`.
In doing so, it applies the audit settings `drop_options`, `context_source`, and `context_sep`, together with
the wording corrections in `question_overrides.json`. Respondent attributes defined in `persona_spec.yaml`
are attached through `standardize_dataframe(load_raw_berke2023_personas(), dataset="berke2023")`.
"""

from __future__ import annotations

import functools
import json
from pathlib import Path

import pandas as pd

from data.base import (
    DEFAULT_CACHE_DIR,
    add_one_hot,
    build_eval_set,
    build_long_records,
    filter_by_qids,
    group_records_by_state,
    make_view,
)
from data.berke2023.stimulus import (
    BERKE_DIR,
    CHOICE_OPTIONS,
    FREQ_OPTIONS,
    N_RESPONDENTS,
    PRIVACY_EXPLAINER_TEXT,
    VENDOR_INTRO_TEXTS,
    YES_NO_DK_OPTIONS,
    build_survey_audit_artifacts,
    choice_stem,
    extract_choices_df,
    load_raw_df,
    option_descriptions,
)
from data.persona_loaders import get_persona_source_columns, load_raw_berke2023_personas
from data.persona_spec import load_persona_spec, standardize_dataframe

BERKE2023_PARQUET_PATH = BERKE_DIR / "berke2023_US_long.parquet"
BERKE2023_AUDIT_CSV_PATH = BERKE_DIR / "question_audit.csv"
BERKE2023_OVERRIDES_PATH = BERKE_DIR / "question_overrides.json"

BERKE2023_PERSONA_COLS = [
    "state",
    "gender",
    "age",
    "race",
    "family_income",
    "urban_rural",
    "residence_type",
    "online_shopping_frequency",
    "takeout_delivery_frequency",
    "online_grocery_frequency",
]

STUDY_DB_TEXTS = {
    "privacy_explainer": PRIVACY_EXPLAINER_TEXT,
    **{f"intro_v{v}": text for v, text in enumerate(VENDOR_INTRO_TEXTS)},
}

# Answer options of the single-column questions supported by the builder (codes as stored in the data).
SINGLE_QUESTION_OPTIONS: dict[str, list[tuple[int, str]]] = {
    "Q_online_shopping": FREQ_OPTIONS,
    "Q_takeout_food": FREQ_OPTIONS,
    "Q_online_groceries": FREQ_OPTIONS,
    "Q_v_1": YES_NO_DK_OPTIONS,
    "Q_v_2": YES_NO_DK_OPTIONS,
}


def build_berke2023_persona_df(raw_df: pd.DataFrame) -> pd.DataFrame:
    """Return the table of respondent attributes (N = 3,715) defined in `persona_spec.yaml`, in the row order of `raw_df`."""
    std = standardize_dataframe(load_raw_berke2023_personas(), dataset="berke2023")
    persona_cols = [c for c in std.columns if c not in ("CASEID", "country")]
    if persona_cols != BERKE2023_PERSONA_COLS:
        raise ValueError(f"berke2023 persona column drift: {persona_cols} != {BERKE2023_PERSONA_COLS}")
    case_ids = "berke2023_" + raw_df["ResponseId"].astype(str)
    if set(case_ids) != set(std["CASEID"].astype(str)):
        raise ValueError("berke2023: CASEID mismatch between raw_df and persona_loaders")
    std_by_case = std.set_index("CASEID")
    aligned = std_by_case.loc[case_ids.values].reset_index()
    aligned.insert(1, "ResponseId", raw_df["ResponseId"].astype(str).values)
    aligned.insert(2, "c_alphan", aligned["country"])
    out = aligned[["CASEID", "ResponseId", "c_alphan", "country", *BERKE2023_PERSONA_COLS]].reset_index(drop=True)
    if len(out) != N_RESPONDENTS or out["CASEID"].nunique() != N_RESPONDENTS:
        raise ValueError(f"Expected {N_RESPONDENTS} unique respondents in persona table, got {len(out)}")
    return out


def _resolve_context_text(context_source: str, in_block_ctx: str) -> str:
    cs = context_source.strip()
    if cs == "":
        return ""
    if cs == "in_block_db":
        if in_block_ctx == "":
            raise ValueError("context_source is in_block_db but the row has no in-block context")
        return in_block_ctx
    if cs.startswith("prefix:"):
        return cs[len("prefix:"):].strip()
    if cs.startswith("qid:"):
        parts = []
        for q in cs[len("qid:"):].split("+"):
            q = q.strip()
            if not q:
                continue
            if q not in STUDY_DB_TEXTS:
                raise KeyError(f"Unknown context_source qid {q!r} (available: {sorted(STUDY_DB_TEXTS)})")
            parts.append(STUDY_DB_TEXTS[q])
        return "\n\n".join(parts)
    raise ValueError(f"Unsupported context_source: {context_source!r}")


def _apply_option_edits(
    raw_pairs: list[tuple[int, str]], drop_set: set[str], opt_overrides: dict[str, str], v_name: str
) -> tuple[list[int], list[str], set[int]]:
    unknown = drop_set - {t for _, t in raw_pairs}
    if unknown:
        raise ValueError(f"{v_name}: drop_options not among the options: {unknown}")
    kept_codes, kept_texts, dropped = [], [], set()
    for code, raw_txt in raw_pairs:
        if raw_txt in drop_set:
            dropped.add(int(code))
            continue
        kept_codes.append(int(code))
        kept_texts.append(opt_overrides[raw_txt] if raw_txt in opt_overrides else raw_txt)
    if len(kept_codes) < 2:
        raise ValueError(f"{v_name}: fewer than 2 options remain after drop_options={drop_set}")
    return kept_codes, kept_texts, dropped


def build_berke2023_long_df(
    audit_csv_path: Path = BERKE2023_AUDIT_CSV_PATH,
    overrides_path: Path = BERKE2023_OVERRIDES_PATH,
) -> pd.DataFrame:
    """Build the long-format table for all items included in `question_audit.csv`."""
    if not audit_csv_path.exists():
        raise FileNotFoundError(f"Audit CSV not found: {audit_csv_path}")
    overrides: dict[str, dict] = (
        json.loads(overrides_path.read_text(encoding="utf-8")) if overrides_path.exists() else {}
    )

    raw_df = load_raw_df()
    resp_persona = build_berke2023_persona_df(raw_df)
    persona_by_resp = resp_persona.set_index("ResponseId")
    choices_df = extract_choices_df(raw_df)

    catalog_df, _, details = build_survey_audit_artifacts()
    catalog = catalog_df.set_index(catalog_df["catalog_idx"] + ":" + catalog_df["QuestionID"])

    audit_df = pd.read_csv(audit_csv_path, dtype=str, keep_default_na=False)
    inc_df = audit_df[audit_df["include"] == "True"].reset_index(drop=True)
    if len(inc_df) == 0:
        raise ValueError(f"No included questions found in {audit_csv_path}")

    persona_src_cols = get_persona_source_columns("berke2023")
    overlap = sorted(set(inc_df["QuestionID"]) & set(persona_src_cols))
    if overlap:
        raise ValueError(
            "berke2023: refusing to export questions that overlap with locked persona columns: "
            + ", ".join(f"{c} -> {persona_src_cols[c]}" for c in overlap)
        )

    frames: list[pd.DataFrame] = []
    for _, a_row in inc_df.iterrows():
        v_name = a_row["QuestionID"]
        row_key = f"{a_row['catalog_idx']}:{v_name}"
        if row_key not in catalog.index:
            raise KeyError(f"{row_key}: not in the current survey catalog (stimulus.py)")
        cat_row = catalog.loc[row_key]
        if a_row["QuestionText"] != cat_row["QuestionText"]:
            raise ValueError(f"{row_key}: QuestionText in the audit CSV differs from stimulus.py; use overrides instead")
        q_type = a_row["kev_type"].strip()
        if q_type not in {"choice", "score"}:
            raise ValueError(f"{v_name}: unexpected kev_type {q_type!r}")

        raw_sep = a_row["context_sep"]
        ctx_sep = "\n\n" if raw_sep == "" else raw_sep.replace("\\n", "\n")
        drop_set = {s.strip() for s in a_row["drop_options"].split("|") if s.strip()}
        ov = overrides[row_key] if row_key in overrides else {}
        stem_text = ov["stem"] if "stem" in ov else cat_row["QuestionText"]
        opt_overrides: dict[str, str] = ov["options"] if "options" in ov else {}
        ctx_text = _resolve_context_text(a_row["context_source"], details["items"][row_key]["in_block_db_text"])
        full_q = f"{ctx_text}{ctx_sep}{stem_text}" if ctx_text else stem_text

        if v_name.startswith("delivery_choice_v"):
            if q_type != "choice":
                raise ValueError(f"{v_name} must be exported as kev_type 'choice'")
            v = int(v_name[len("delivery_choice_v"):])
            if stem_text != choice_stem(v) and "stem" not in ov:
                raise ValueError(f"{v_name}: catalog stem differs from the generated choice stem")
            kept_codes, kept_texts, dropped = _apply_option_edits(CHOICE_OPTIONS, drop_set, opt_overrides, v_name)
            if dropped:
                raise ValueError(f"{v_name}: dropping Ground vehicle or Drone is not supported")
            sub_c = choices_df[choices_df["v"] == v].reset_index(drop=True)
            designs = [f"gc{r.gc}_gt{r.gt}_dc{r.dc}_dt{r.dt}_dp{r.dp}" for r in sub_c.itertuples(index=False)]
            sub = persona_by_resp.loc[sub_c["ResponseId"]].reset_index()
            sub = sub[["CASEID", "ResponseId", "c_alphan", "country", *BERKE2023_PERSONA_COLS]].copy()
            code_to_text = dict(zip(kept_codes, kept_texts, strict=True))
            sub["v"] = v_name
            sub["qid"] = [f"berke2023:{v_name}:{d}" for d in designs]
            sub["label"] = [f"{v_name} ({d})" for d in designs]
            sub["question"] = full_q
            sub["type"] = q_type
            sub["option_codes"] = [list(kept_codes) for _ in range(len(sub))]
            sub["option_texts"] = [list(kept_texts) for _ in range(len(sub))]
            sub["option_descriptions"] = [
                list(option_descriptions(v, r.gc, r.gt, r.dc, r.dt, r.dp)) for r in sub_c.itertuples(index=False)
            ]
            sub["answer_code"] = [int(a) for a in sub_c["answer"]]
            sub["answer_text"] = [code_to_text[int(a)] for a in sub_c["answer"]]
            frames.append(sub.reset_index(drop=True))
            continue

        if v_name not in SINGLE_QUESTION_OPTIONS:
            raise KeyError(f"{v_name}: export supports the delivery choices and {sorted(SINGLE_QUESTION_OPTIONS)} only")
        kept_codes, kept_texts, dropped = _apply_option_edits(
            SINGLE_QUESTION_OPTIONS[v_name], drop_set, opt_overrides, v_name
        )
        code_to_text = dict(zip(kept_codes, kept_texts, strict=True))
        ans = pd.to_numeric(raw_df[v_name], errors="raise")
        valid = ans.notna() & ~ans.isin(dropped)
        sub = resp_persona.loc[valid.values].reset_index(drop=True).copy()
        ans_codes = []
        for val in ans[valid]:
            ival = int(val)
            if float(ival) != float(val) or ival not in code_to_text:
                raise ValueError(f"{v_name}: unexpected answer value {val!r}")
            ans_codes.append(ival)
        sub["v"] = v_name
        sub["qid"] = f"berke2023:{v_name}"
        sub["label"] = v_name
        sub["question"] = full_q
        sub["type"] = q_type
        sub["option_codes"] = [list(kept_codes) for _ in range(len(sub))]
        sub["option_texts"] = [list(kept_texts) for _ in range(len(sub))]
        sub["option_descriptions"] = [None for _ in range(len(sub))]
        sub["answer_code"] = ans_codes
        sub["answer_text"] = [code_to_text[c] for c in ans_codes]
        frames.append(sub)

    return pd.concat(frames, ignore_index=True)


def export_berke2023_parquet(
    parquet_path: Path = BERKE2023_PARQUET_PATH,
    audit_csv_path: Path = BERKE2023_AUDIT_CSV_PATH,
    overrides_path: Path = BERKE2023_OVERRIDES_PATH,
) -> pd.DataFrame:
    """Build `berke2023_US_long.parquet` and write it to disk."""
    long_df = build_berke2023_long_df(audit_csv_path=audit_csv_path, overrides_path=overrides_path)
    long_df.to_parquet(parquet_path, index=False)
    return long_df


def load_berke2023_df(qids=None, parquet_path=BERKE2023_PARQUET_PATH) -> pd.DataFrame:
    """Load `berke2023_US_long.parquet`, add the columns `year` and `one_hot`, and optionally restrict it to `qids`."""
    path = Path(parquet_path)
    if not path.exists():
        raise FileNotFoundError(f"berke2023 parquet not found: {path} (build it with `python exp1/data/build_all.py`)")
    df = pd.read_parquet(path)
    for col in ("option_codes", "option_texts"):
        df[col] = df[col].map(list)
    df["option_descriptions"] = [list(x) if x is not None else None for x in df["option_descriptions"]]
    df["year"] = "berke2023"
    add_one_hot(df)
    return filter_by_qids(df, qids)


def load_berke2023_records(
    *,
    include_country: bool,
    qids=None,
    grouped: bool = False,
    persona_cols: list[str] | None = None,
    parquet_path=BERKE2023_PARQUET_PATH,
):
    """Return the respondent-level training records, one per row of the table, optionally grouped by respondent state."""
    df = load_berke2023_df(qids=qids, parquet_path=parquet_path)
    specs = load_persona_spec()
    persona_names = {"c_alphan": "Country", **{name: spec.prompt for name, spec in specs.items()}}
    if persona_cols is None:
        persona_cols = [c for c in specs if c in df.columns and c != "country"]
    records = build_long_records(
        df,
        persona_cols=persona_cols,
        include_country=include_country,
        year="berke2023",
        persona_names=persona_names,
    )
    if grouped:
        view_fn = functools.partial(make_view, persona_names=persona_names)
        return group_records_by_state(records, view_fn=view_fn, name="berke2023")
    return records


def load_berke2023_eval(
    parquet_path=BERKE2023_PARQUET_PATH,
    *,
    attr_sets=None,
    include_country: bool,
    min_n=None,
    qids=None,
    persona_cols: list[str] | None = None,
    grouped: bool = True,
    name: str = "berke2023",
    valid: bool = False,
    cache_dir=DEFAULT_CACHE_DIR,
):
    """Return the evaluation bundle, grouped by respondent state when `grouped=True`.

    No dataset-specific evaluation is defined (`eval_fn=None`), so only the generic metrics per record apply.
    The benchmark of the original study would be its mode-choice logit models estimated for each product type.
    """
    df = load_berke2023_df(qids=qids, parquet_path=parquet_path)
    specs = load_persona_spec()
    persona_names = {"c_alphan": "Country", **{name: spec.prompt for name, spec in specs.items()}}
    if persona_cols is None:
        persona_cols = [c for c in specs if c in df.columns and c != "country"]
    return build_eval_set(
        df,
        attr_sets=attr_sets,
        include_country=include_country,
        min_n=min_n,
        persona_cols=persona_cols,
        persona_names=persona_names,
        grouped=grouped,
        eval_fn=None,
        name=name,
        valid=valid,
        cache_dir=cache_dir,
    )
