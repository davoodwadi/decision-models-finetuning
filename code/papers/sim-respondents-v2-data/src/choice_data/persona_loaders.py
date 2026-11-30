"""Per-dataset raw respondent covariate extractors for the nine released choice datasets.

Every loader reads directly from `raw_dir / <dataset_key> / <raw_filename>` (reading zip archives in
memory or via temporary files that are deleted immediately) and strips any direct-identifier or
geolocation columns on load.
"""

from __future__ import annotations

import io
from pathlib import Path
import subprocess
import tempfile
import zipfile

import pandas as pd
from pandas.io.stata import StataReader

from choice_data.persona_spec import PersonaAttribute, load_persona_spec, standardize_dataframe
from choice_data.schema import resolve_raw_archive_path

# ---------------------------------------------------------------------------
# Strict helpers (zero silent fallbacks)
# ---------------------------------------------------------------------------


def _strict_map(series: pd.Series, mapping: dict, name: str) -> pd.Series:
    """Map non-null codes strictly through `mapping`, raising ValueError on any unexpected value."""
    out: list[object] = []
    for val in series:
        if pd.isna(val):
            out.append(float("nan"))
        elif val in mapping:
            out.append(mapping[val])
        else:
            raise ValueError(f"{name}: unexpected raw code {val!r}")
    return pd.Series(out, index=series.index, dtype=object)


def _checkbox_race(df: pd.DataFrame, col_labels: list[tuple[str, str]], dataset_key: str) -> pd.Series:
    """Combine raw select-all-that-apply 0/1 race checkboxes into a '; '-separated string."""
    out: list[object] = []
    for _, row in df.iterrows():
        vals = [row[col] for col, _ in col_labels]
        if all(pd.isna(v) for v in vals):
            out.append(float("nan"))
            continue
        chosen: list[str] = []
        for (col, label), val in zip(col_labels, vals, strict=True):
            if pd.isna(val) or val == 0:
                continue
            if val == 1:
                chosen.append(label)
            else:
                raise ValueError(f"{dataset_key}.{col}: expected 0/1/NaN, got {val!r}")
        out.append("; ".join(chosen) if chosen else float("nan"))
    return pd.Series(out, index=df.index, dtype=object)


def _read_stata_value_labels_from_bytes(dta_bytes: bytes) -> tuple[dict[str, dict], dict[str, str]]:
    with StataReader(io.BytesIO(dta_bytes)) as reader:
        value_labels = reader.value_labels()
        col_to_lblname = dict(zip(reader._varlist, reader._lbllist, strict=True))
    return value_labels, col_to_lblname


def _decode_stata_col(
    series: pd.Series,
    col: str,
    value_labels: dict[str, dict],
    col_to_lblname: dict[str, str],
) -> pd.Series:
    lbl_name = col_to_lblname[col]
    if lbl_name and lbl_name in value_labels:
        mapping = value_labels[lbl_name]
        return series.map(lambda x: mapping[x] if (pd.notna(x) and x in mapping) else x)
    return series


def _read_rds_bytes_via_rscript(rds_bytes: bytes) -> pd.DataFrame:
    """Read an `.RDS` byte payload through Rscript with exact string preservation."""
    r_expr = (
        "args <- commandArgs(trailingOnly = TRUE); "
        "df <- readRDS(args[1]); "
        "write.csv(df, stdout(), row.names = FALSE, na = '')"
    )
    with tempfile.TemporaryDirectory() as tmp_dir:
        tmp_path = Path(tmp_dir) / "table.RDS"
        tmp_path.write_bytes(rds_bytes)
        proc = subprocess.run(
            ["Rscript", "-e", r_expr, str(tmp_path)],
            capture_output=True,
            text=True,
            check=True,
        )
    return pd.read_csv(io.StringIO(proc.stdout), dtype=str, keep_default_na=False, na_values=[""])


# ---------------------------------------------------------------------------
# 1. wu2025 (Electricity, Wu et al. 2025)
# ---------------------------------------------------------------------------

WU2025_DTA_MEMBER = "data/Conjoint data.dta"
WU2025_PII_COLUMNS = frozenset({"IPAddress", "LocationLatitude", "LocationLongitude"})


def _build_wu2025_political_party(resp: pd.DataFrame) -> pd.Series:
    """Combine wu2025 partisan with ANES 7-point follow-up branches (fail-fast on unexpected combos)."""
    partisan = resp["partisan"].replace("", float("nan"))
    rep_str = resp["republicanstrength"].replace("", float("nan"))
    dem_str = resp["democratstrength"].replace("", float("nan"))
    leaner = resp["leaner"].replace("", float("nan"))

    out: list[object] = []
    for p, r, d, l in zip(partisan, rep_str, dem_str, leaner):
        if pd.isna(p):
            if pd.notna(r) or pd.notna(d) or pd.notna(l):
                raise ValueError(f"wu2025.political_party: missing partisan with branch ({r!r}, {d!r}, {l!r})")
            out.append(float("nan"))
        elif p == "Democrat":
            if pd.notna(r) or pd.notna(l):
                raise ValueError(f"wu2025.political_party: Democrat with unexpected branch ({r!r}, {l!r})")
            if d == "Strong":
                out.append("Strong Democrat")
            elif d == "Not very strong":
                out.append("Not very strong Democrat")
            else:
                raise ValueError(f"wu2025.political_party: unexpected democratstrength {d!r}")
        elif p == "Republican":
            if pd.notna(d) or pd.notna(l):
                raise ValueError(f"wu2025.political_party: Republican with unexpected branch ({d!r}, {l!r})")
            if r == "Strong":
                out.append("Strong Republican")
            elif r == "Not very strong":
                out.append("Not very strong Republican")
            else:
                raise ValueError(f"wu2025.political_party: unexpected republicanstrength {r!r}")
        elif p in ("Independent", "Something else"):
            if pd.notna(r) or pd.notna(d):
                raise ValueError(f"wu2025.political_party: {p!r} with unexpected strength ({r!r}, {d!r})")
            if l == "Closer to the Democratic Party":
                out.append("Lean Democrat")
            elif l == "Closer to the Republican Party":
                out.append("Lean Republican")
            elif l == "Neither":
                out.append(p)
            else:
                raise ValueError(f"wu2025.political_party: unexpected leaner {l!r} for {p!r}")
        else:
            raise ValueError(f"wu2025.political_party: unexpected partisan {p!r}")
    return pd.Series(out, index=resp.index, dtype=object)


def load_raw_wu2025_personas(raw_dir: Path, shared_only: bool = False) -> pd.DataFrame:
    """Load raw Wu et al. (2025) electricity-plan conjoint personas in memory from `dataverse_files.zip`."""
    zip_path = resolve_raw_archive_path("wu2025", raw_dir)
    with zipfile.ZipFile(zip_path) as zf:
        dta_bytes = zf.read(WU2025_DTA_MEMBER)

    with StataReader(io.BytesIO(dta_bytes)) as reader:
        safe_cols = [c for c in reader.variable_labels() if c not in WU2025_PII_COLUMNS]
    raw_df = pd.read_stata(io.BytesIO(dta_bytes), columns=safe_cols, convert_categoricals=False)
    resp = raw_df.drop_duplicates("CaseID").reset_index(drop=True)
    if len(resp) != 1_862:
        raise ValueError(f"wu2025: expected 1,862 unique respondents in raw .dta, got {len(resp)}")

    def _clean_str(col: str) -> pd.Series:
        return resp[col].replace("", float("nan"))

    cols: dict[str, object] = {
        "CASEID": "wu2025_" + resp["CaseID"].astype(int).astype(str),
        "country": "United States",
        "state": _clean_str("state"),
        "gender": _clean_str("sex"),
        "age": _clean_str("age"),
        "race": _clean_str("race").map(lambda x: "; ".join(x.split(",")) if pd.notna(x) else x),
        "hispanic": _clean_str("ethnicity"),
        "education": _clean_str("education"),
        "family_income": _clean_str("income"),
        "political_party": _build_wu2025_political_party(resp),
        "political_ideology": _clean_str("ideology"),
        "marital_status": _clean_str("marriage"),
        "employment_status": _clean_str("employment"),
        "residence_type": _clean_str("residence"),
        "sexual_orientation": _clean_str("orientation"),
    }
    if not shared_only:
        cols.update(
            {
                "political_label": _clean_str("ideology_original"),
                "owns_home": _clean_str("residenceownership"),
                "rents_home": _clean_str("residencerental"),
                "military_service": _clean_str("military"),
                "electric_heating": _clean_str("householdheat"),
                "political_interest": _clean_str("polint"),
                "electricity_included_in_rent": _clean_str("electricityinrent"),
                "knows_electricity_bill": _clean_str("billknowledge"),
                "uses_investor_owned_utility": _clean_str("currentiou"),
                "uses_community_choice_aggregation": _clean_str("currentcca"),
                "knows_community_choice_aggregation": _clean_str("ccaknowledge"),
            }
        )
    return pd.DataFrame(cols)


# ---------------------------------------------------------------------------
# 2. berke2023 (Drones, Berke et al. 2023)
# ---------------------------------------------------------------------------

BERKE_DATA_MEMBER = "drones-consumer-privacy-master/data/sample-preprocessed.csv"
BERKE_STATE_NAMES: tuple[str, ...] = (
    "Alabama",
    "Alaska",
    "Arizona",
    "Arkansas",
    "California",
    "Colorado",
    "Connecticut",
    "Delaware",
    "District of Columbia",
    "Florida",
    "Georgia",
    "Hawaii",
    "Idaho",
    "Illinois",
    "Indiana",
    "Iowa",
    "Kansas",
    "Kentucky",
    "Louisiana",
    "Maine",
    "Maryland",
    "Massachusetts",
    "Michigan",
    "Minnesota",
    "Mississippi",
    "Missouri",
    "Montana",
    "Nebraska",
    "Nevada",
    "New Hampshire",
    "New Jersey",
    "New Mexico",
    "New York",
    "North Carolina",
    "North Dakota",
    "Ohio",
    "Oklahoma",
    "Oregon",
    "Pennsylvania",
    "Puerto Rico",
    "Rhode Island",
    "South Carolina",
    "South Dakota",
    "Tennessee",
    "Texas",
    "Utah",
    "Vermont",
    "Virginia",
    "Washington",
    "West Virginia",
    "Wisconsin",
    "Wyoming",
    "I do not reside in the United States",
)
BERKE_FREQ_LABELS = {
    1: "More than once a week",
    2: "Multiple times a month",
    3: "About once a month",
    4: "Once in a few months or longer",
    5: "Never",
}
BERKE_GENDER_LABELS = {1: "Male", 2: "Female", 3: "Other", 4: "Prefer not to answer"}
BERKE_AGE_LABELS = {
    1: "18 - 24 years",
    2: "25 - 34 years",
    3: "35 - 44 years",
    4: "45 - 54 years",
    5: "55 - 64 years",
    6: "65 or older",
}
BERKE_INCOME_LABELS = {
    1: "Less than $25,000",
    2: "$25,000 to $49,999",
    3: "$50,000 to $74,999",
    4: "$75,000 to $99,999",
    5: "$100,000 to $149,999",
    6: "$150,000 to $199,999",
    7: "$200,000 or more",
}
BERKE_URBAN_LABELS = {1: "Urban", 2: "Suburban", 3: "Rural", 4: "I don't know"}
BERKE_RESTYPE_LABELS = {1: "Private home", 2: "Apartment", 3: "Other"}
BERKE_RACE_CODES = {
    1: "White",
    2: "Black or African American",
    3: "American Indian or Alaska Native",
    4: "Asian",
    5: "Native Hawaiian or Pacific Islander",
    6: "Hispanic or Latino",
    7: "Other",
}


def _decode_berke_race(series: pd.Series) -> pd.Series:
    out: list[object] = []
    for val in series:
        if pd.isna(val):
            out.append(float("nan"))
            continue
        codes = [int(x) for x in str(val).split(",")]
        for code in codes:
            if code not in BERKE_RACE_CODES:
                raise ValueError(f"berke2023.Q_race: unexpected code {code!r} in {val!r}")
        out.append("; ".join(BERKE_RACE_CODES[code] for code in codes))
    return pd.Series(out, index=series.index, dtype=object)


def load_raw_berke2023_personas(raw_dir: Path, shared_only: bool = False) -> pd.DataFrame:
    """Load raw Berke et al. (2023) drone-delivery conjoint personas from the GitHub replication zip."""
    zip_path = resolve_raw_archive_path("berke2023", raw_dir)
    with zipfile.ZipFile(zip_path) as zf:
        raw_df = pd.read_csv(io.BytesIO(zf.read(BERKE_DATA_MEMBER)), low_memory=False).reset_index(drop=True)
    if len(raw_df) != 3_715 or raw_df["ResponseId"].nunique() != 3_715:
        raise ValueError(f"berke2023: expected 3,715 unique respondents, got {len(raw_df)}")

    state_labels = {index: name for index, name in enumerate(BERKE_STATE_NAMES, start=1)}
    cols: dict[str, object] = {
        "CASEID": "berke2023_" + raw_df["ResponseId"].astype(str),
        "country": "United States",
        "state": _strict_map(raw_df["Q_state"], state_labels, "berke2023.Q_state"),
        "gender": _strict_map(raw_df["Q_gender"], BERKE_GENDER_LABELS, "berke2023.Q_gender"),
        "age": _strict_map(raw_df["Q_age"], BERKE_AGE_LABELS, "berke2023.Q_age"),
        "race": _decode_berke_race(raw_df["Q_race"]),
        "family_income": _strict_map(raw_df["Q_income"], BERKE_INCOME_LABELS, "berke2023.Q_income"),
        "urban_rural": _strict_map(raw_df["Q_urban_rural"], BERKE_URBAN_LABELS, "berke2023.Q_urban_rural"),
        "residence_type": _strict_map(raw_df["Q_residence_type"], BERKE_RESTYPE_LABELS, "berke2023.Q_residence_type"),
    }
    if not shared_only:
        cols.update(
            {
                "online_shopping_frequency": _strict_map(
                    raw_df["Q_online_shopping"], BERKE_FREQ_LABELS, "berke2023.Q_online_shopping"
                ),
                "takeout_delivery_frequency": _strict_map(
                    raw_df["Q_takeout_food"], BERKE_FREQ_LABELS, "berke2023.Q_takeout_food"
                ),
                "online_grocery_frequency": _strict_map(
                    raw_df["Q_online_groceries"], BERKE_FREQ_LABELS, "berke2023.Q_online_groceries"
                ),
            }
        )
    return pd.DataFrame(cols)


# ---------------------------------------------------------------------------
# 3. kriner2026 (Flights, Goldfarb, Kriner et al. 2026)
# ---------------------------------------------------------------------------

KRINER_RACE_COLS = [
    ("native_american", "American Indian"),
    ("asian", "Asian"),
    ("black", "Black or African American"),
    ("hispanic", "Hispanic"),
    ("white", "White"),
    ("race_6", "Other"),
]


def _build_kriner2026_political_party(resp: pd.DataFrame, value_labels: dict[str, dict[int, str]]) -> pd.Series:
    """Combine kriner2026 party with Independents-only party_lean follow-up (fail-fast)."""
    party = _strict_map(resp["party"], value_labels["party"], "kriner2026.party")
    lean = _strict_map(resp["party_lean"], value_labels["party_lean"], "kriner2026.party_lean")

    out: list[object] = []
    for p, l in zip(party, lean):
        if pd.isna(p):
            if pd.notna(l):
                raise ValueError(f"kriner2026.political_party: missing party with party_lean={l!r}")
            out.append(float("nan"))
        elif p in ("Democrat", "Republican", "Other/don't know"):
            if pd.notna(l):
                raise ValueError(f"kriner2026.political_party: {p!r} with unexpected party_lean={l!r}")
            out.append(p)
        elif p == "Independent":
            if l == "Democratic Party":
                out.append("Lean Democrat")
            elif l == "Republican Party":
                out.append("Lean Republican")
            elif pd.isna(l) or l == "Neither/don't know":
                out.append("Independent")
            else:
                raise ValueError(f"kriner2026.political_party: unexpected Independent party_lean={l!r}")
        else:
            raise ValueError(f"kriner2026.political_party: unexpected party={p!r}")
    return pd.Series(out, index=resp.index, dtype=object)


def load_raw_kriner2026_personas(raw_dir: Path, shared_only: bool = False) -> pd.DataFrame:
    """Load raw Goldfarb, Kriner et al. (2026) SAF flight conjoint personas from Stata `.dta`."""
    dta_path = resolve_raw_archive_path("kriner2026", raw_dir)
    with StataReader(dta_path) as reader:
        raw_df = reader.read(convert_categoricals=False)
        label_sets = reader.value_labels()
        col_value_labels: dict[str, dict[int, str]] = {}
        for col, lbl_name in zip(raw_df.columns, reader._lbllist, strict=True):
            if lbl_name and lbl_name in label_sets:
                col_value_labels[col] = {int(k): str(v) for k, v in label_sets[lbl_name].items()}

    raw_df = raw_df.copy()
    raw_df["respondent"] = raw_df["respondent"].astype(int)
    raw_df["choice_set"] = raw_df["choice_set"].astype(int)
    resp = raw_df.loc[raw_df["choice_set"] == 11].sort_values("respondent").reset_index(drop=True)
    if len(resp) != 1_000 or resp["respondent"].nunique() != 1_000:
        raise ValueError(f"kriner2026: expected 1,000 unique respondents at choice_set==11, got {len(resp)}")

    age_labels = col_value_labels["age"]
    age_codes = pd.to_numeric(resp["age"], errors="raise")
    if age_codes.isna().any():
        raise ValueError("kriner2026: missing age codes")
    age_years = pd.Series([int(age_labels[int(code)]) for code in age_codes], index=resp.index)

    cols: dict[str, object] = {
        "CASEID": "kriner2026_" + resp["respondent"].astype(str),
        "country": "United States",
        "state": _strict_map(resp["state"], col_value_labels["state"], "kriner2026.state"),
        "region": _strict_map(resp["vs_region"], col_value_labels["vs_region"], "kriner2026.vs_region"),
        "gender": _strict_map(resp["gender"], col_value_labels["gender"], "kriner2026.gender"),
        "age": age_years,
        "education": _strict_map(resp["education"], col_value_labels["education"], "kriner2026.education"),
        "religion": _strict_map(resp["relig"], col_value_labels["relig"], "kriner2026.relig"),
        "political_ideology": _strict_map(resp["ideology"], col_value_labels["ideology"], "kriner2026.ideology"),
        "political_party": _build_kriner2026_political_party(resp, col_value_labels),
        "income": _strict_map(resp["income"], col_value_labels["income"], "kriner2026.income"),
        "urban_rural": _strict_map(
            resp["urban_rural_best"], col_value_labels["urban_rural_best"], "kriner2026.urban_rural_best"
        ),
        "voted_last_election": _strict_map(
            resp["vs_vote_2024"], col_value_labels["vs_vote_2024"], "kriner2026.vs_vote_2024"
        ),
        "race": _checkbox_race(resp, KRINER_RACE_COLS, "kriner2026"),
    }
    if not shared_only:
        cols["vote_choice_2024"] = _strict_map(
            resp["vs_votechoice_2024"], col_value_labels["vs_votechoice_2024"], "kriner2026.vs_votechoice_2024"
        )
        cols["trump_approval"] = _strict_map(resp["approve"], col_value_labels["approve"], "kriner2026.approve")
    return pd.DataFrame(cols)


# ---------------------------------------------------------------------------
# 4. forsythe2023 (EV adoption, Forsythe et al. 2023)
# ---------------------------------------------------------------------------

FORSYTHE_XLSX_MEMBER = "crforsythe-DrivingElectrificationReplication-72b0e47/Estimation/Data/ChoiceData/Pooled/Pooled.xlsx"
FORSYTHE_INVALID_ZIPS = frozenset({0, 746})
US_ZIP_STATE_RANGES: tuple[tuple[int, int, str], ...] = (
    (1000, 2799, "Massachusetts"),
    (2800, 2999, "Rhode Island"),
    (3000, 3899, "New Hampshire"),
    (3900, 4999, "Maine"),
    (5000, 5499, "Vermont"),
    (5500, 5599, "Massachusetts"),
    (5600, 5999, "Vermont"),
    (6000, 6389, "Connecticut"),
    (6390, 6390, "New York"),
    (6400, 6999, "Connecticut"),
    (7000, 8999, "New Jersey"),
    (10000, 14999, "New York"),
    (15000, 19699, "Pennsylvania"),
    (19700, 19999, "Delaware"),
    (20000, 20099, "District of Columbia"),
    (20100, 20199, "Virginia"),
    (20200, 20599, "District of Columbia"),
    (20600, 21999, "Maryland"),
    (22000, 24699, "Virginia"),
    (24700, 26899, "West Virginia"),
    (27000, 28999, "North Carolina"),
    (29000, 29999, "South Carolina"),
    (30000, 31999, "Georgia"),
    (32000, 34999, "Florida"),
    (35000, 36999, "Alabama"),
    (37000, 38599, "Tennessee"),
    (38600, 39799, "Mississippi"),
    (39800, 39999, "Georgia"),
    (40000, 42799, "Kentucky"),
    (43000, 45999, "Ohio"),
    (46000, 47999, "Indiana"),
    (48000, 49999, "Michigan"),
    (50000, 52899, "Iowa"),
    (53000, 54999, "Wisconsin"),
    (55000, 56799, "Minnesota"),
    (56900, 56999, "District of Columbia"),
    (57000, 57799, "South Dakota"),
    (58000, 58899, "North Dakota"),
    (59000, 59999, "Montana"),
    (60000, 62999, "Illinois"),
    (63000, 65899, "Missouri"),
    (66000, 67999, "Kansas"),
    (68000, 69399, "Nebraska"),
    (70000, 71499, "Louisiana"),
    (71600, 72999, "Arkansas"),
    (73000, 73199, "Oklahoma"),
    (73300, 73399, "Texas"),
    (73400, 74999, "Oklahoma"),
    (75000, 79999, "Texas"),
    (80000, 81699, "Colorado"),
    (82000, 83199, "Wyoming"),
    (83200, 83899, "Idaho"),
    (84000, 84799, "Utah"),
    (85000, 86599, "Arizona"),
    (87000, 88499, "New Mexico"),
    (88500, 88599, "Texas"),
    (88900, 89899, "Nevada"),
    (90000, 96199, "California"),
    (96700, 96899, "Hawaii"),
    (97000, 97999, "Oregon"),
    (98000, 99499, "Washington"),
    (99500, 99999, "Alaska"),
)


def _us_zip_to_state(series: pd.Series, invalid_zips: frozenset[int], name: str) -> pd.Series:
    """Map numeric US 5-digit ZIP codes strictly to US state or DC names."""
    out: list[object] = []
    for val in series:
        if pd.isna(val):
            out.append(float("nan"))
            continue
        zip_code = int(val)
        if zip_code != val:
            raise ValueError(f"{name}: non-integer ZIP value {val!r}")
        if zip_code in invalid_zips:
            out.append(float("nan"))
            continue
        matched_state = None
        for low, high, state_name in US_ZIP_STATE_RANGES:
            if low <= zip_code <= high:
                matched_state = state_name
                break
        if matched_state is None:
            raise ValueError(f"{name}: unmapped US ZIP code {zip_code:05d}")
        out.append(matched_state)
    return pd.Series(out, index=series.index, dtype=object)


def _normalize_semicolon_multiselect(series: pd.Series) -> pd.Series:
    return series.map(lambda x: "; ".join(part.strip() for part in str(x).split(";")) if pd.notna(x) else x)


def load_raw_forsythe2023_personas(raw_dir: Path, shared_only: bool = False) -> pd.DataFrame:
    """Load raw Forsythe et al. (2023) EV conjoint personas from `Pooled.xlsx` inside the Zenodo zip."""
    zip_path = resolve_raw_archive_path("forsythe2023", raw_dir)
    with zipfile.ZipFile(zip_path) as zf:
        workbook = pd.ExcelFile(io.BytesIO(zf.read(FORSYTHE_XLSX_MEMBER)))
    demo = pd.concat([workbook.parse("demo-car"), workbook.parse("demo-suv")], ignore_index=True)
    if demo["id"].isna().any() or demo["id"].duplicated().any():
        raise ValueError("forsythe2023: expected unique non-null respondent ids across demo-car and demo-suv")

    zip_combined = demo["ZIP"].fillna(demo["Clean ZIP"])
    cols: dict[str, object] = {
        "CASEID": "forsythe2023_" + demo["id"].astype(int).astype(str),
        "country": "United States",
        "state": _us_zip_to_state(zip_combined, FORSYTHE_INVALID_ZIPS, "forsythe2023.ZIP_combined"),
        "gender": demo["Clean gender"],
        "age": demo["Clean Age"],
        "education": demo["Clean education"],
        "family_income": demo["Clean Income Entry"],
        "marital_status": demo["Clean livingSit"],
        "household_size": demo["Clean householdSize"].map(
            lambda x: str(int(x)) if pd.notna(x) and isinstance(x, (int, float)) else x
        ),
    }
    if not shared_only:
        cols.update(
            {
                "vehicle_powertrain_owned": _normalize_semicolon_multiselect(demo["Clean elecVehTypeOwned"]),
                "covid_employment_impact": _normalize_semicolon_multiselect(demo["Clean covid"]),
            }
        )
    return pd.DataFrame(cols)


# ---------------------------------------------------------------------------
# 5. grummon2025 (Food labels, Grummon et al. 2025)
# ---------------------------------------------------------------------------

GRUMMON_GENDER_LABELS = {1.0: "Woman", 2.0: "Man", 3.0: "Non-binary", 4.0: "Prefer to self-describe"}
GRUMMON_EDUC_LABELS = {
    1.0: "Less than high school",
    2.0: "High school graduate (or GED)",
    3.0: "Some college or technical school",
    4.0: "Associate's degree",
    5.0: "Bachelor's degree",
    6.0: "Graduate or professional degree",
}
GRUMMON_INCOME_LABELS = {
    1.0: "Less than $10,000",
    2.0: "$10,000 to $14,999",
    3.0: "$15,000 to $24,999",
    4.0: "$25,000 to $34,999",
    5.0: "$35,000 to $49,999",
    6.0: "$50,000 to $74,999",
    7.0: "$75,000 to $99,999",
    8.0: "$100,000 to $149,999",
    9.0: "$150,000 to $199,999",
    10.0: "$200,000 or more",
}
GRUMMON_HISPANIC_LABELS = {0.0: "No", 1.0: "Yes"}
GRUMMON_NFPUSE_LABELS = {1.0: "Never", 2.0: "Rarely", 3.0: "Sometimes", 4.0: "Most of the time", 5.0: "Always"}
GRUMMON2025_RACE_COLS = [
    ("race_1", "American Indian or Alaska Native"),
    ("race_2", "Asian"),
    ("race_3", "Black or African American"),
    ("race_4", "Native Hawaiian or Other Pacific Islander"),
    ("race_5", "White"),
    ("race_6", "Another race"),
]
GRUMMON2025_SNAP_LABELS = {0: "No", 1: "Yes", 2: "Don't know"}
GRUMMON2025_WIC_LABELS = {0: "No", 1: "Yes", 2: "Don't know"}
GRUMMON2025_ONLINE_LABELS = {1: "Less than 25%", 2: "25-49%", 3: "50-74%", 4: "75% or more"}
GRUMMON2025_HEALTHLIT_LABELS = {score: f"{score} out of 4" for score in range(5)}


def load_raw_grummon2025_personas(raw_dir: Path, shared_only: bool = False) -> pd.DataFrame:
    """Load raw Grummon et al. (2025) nutrition-label RCT personas from `ParentFile_wide.csv`."""
    csv_path = resolve_raw_archive_path("grummon2025", raw_dir)
    clean_df = pd.read_csv(csv_path).reset_index(drop=True)
    if len(clean_df) != 5_636 or clean_df["participantid"].nunique() != 5_636:
        raise ValueError(f"grummon2025: expected 5,636 unique participants, got {len(clean_df)}")

    cols: dict[str, object] = {
        "CASEID": "grummon2025_" + clean_df["participantid"].astype(str),
        "country": "United States",
        "gender": _strict_map(clean_df["gender"], GRUMMON_GENDER_LABELS, "grummon2025.gender"),
        "age": clean_df["age"],
        "education": _strict_map(clean_df["educ"], GRUMMON_EDUC_LABELS, "grummon2025.educ"),
        "family_income": _strict_map(clean_df["income"], GRUMMON_INCOME_LABELS, "grummon2025.income"),
        "hispanic": _strict_map(clean_df["latino"], GRUMMON_HISPANIC_LABELS, "grummon2025.latino"),
        "race": _checkbox_race(clean_df, GRUMMON2025_RACE_COLS, "grummon2025"),
        "household_size": clean_df["hhsize_num"],
        "children_in_household": clean_df["children_num"],
        "nutrition_label_use": _strict_map(clean_df["nfpuse"], GRUMMON_NFPUSE_LABELS, "grummon2025.nfpuse"),
    }
    if not shared_only:
        cols.update(
            {
                "snap_benefits": _strict_map(clean_df["snap"], GRUMMON2025_SNAP_LABELS, "grummon2025.snap"),
                "wic_benefits": _strict_map(clean_df["wic"], GRUMMON2025_WIC_LABELS, "grummon2025.wic"),
                "online_grocery_share": _strict_map(
                    clean_df["onlineamt"], GRUMMON2025_ONLINE_LABELS, "grummon2025.onlineamt"
                ),
                "nutrition_literacy_score": _strict_map(
                    clean_df["scr_litall"], GRUMMON2025_HEALTHLIT_LABELS, "grummon2025.scr_litall"
                ),
            }
        )
    return pd.DataFrame(cols)


# ---------------------------------------------------------------------------
# 6. covid (Vaccines 2020, Kreps et al. 2020)
# ---------------------------------------------------------------------------

COVID_DTA_MEMBER = "Kreps_etal_vax_replication_data.dta"
COVID_RACE_COLS = [
    ("race_1", "American Indian"),
    ("race_2", "Asian"),
    ("race_3", "Black or African American"),
    ("race_4", "Hispanic"),
    ("race_5", "White"),
    ("race_6", "Other"),
]


def load_raw_covid_personas(raw_dir: Path, shared_only: bool = False) -> pd.DataFrame:
    """Load raw Kreps et al. (2020) COVID vaccine conjoint personas from `dataverse_files.zip`."""
    zip_path = resolve_raw_archive_path("covid", raw_dir)
    with zipfile.ZipFile(zip_path) as zf:
        dta_bytes = zf.read(COVID_DTA_MEMBER)

    value_labels, col_to_lblname = _read_stata_value_labels_from_bytes(dta_bytes)
    raw_df = pd.read_stata(io.BytesIO(dta_bytes), convert_categoricals=False)
    raw_df["respondent"] = raw_df["respondent"].astype(int)
    raw_df["choice_set"] = raw_df["choice_set"].astype(int)
    resp = raw_df.loc[raw_df["choice_set"] == 11].sort_values("respondent").reset_index(drop=True)
    if len(resp) != 1_971 or resp["respondent"].nunique() != 1_971:
        raise ValueError(f"covid: expected 1,971 respondents at choice_set==11, got {len(resp)}")

    cols: dict[str, object] = {
        "CASEID": "covid_" + resp["respondent"].astype(str),
        "country": "United States",
        "state": _decode_stata_col(resp["state"], "state", value_labels, col_to_lblname),
        "gender": _decode_stata_col(resp["gender"], "gender", value_labels, col_to_lblname),
        "age": resp["age"],
        "education": _decode_stata_col(resp["education"], "education", value_labels, col_to_lblname),
        "religion": _decode_stata_col(resp["relig"], "relig", value_labels, col_to_lblname),
        "political_ideology": _decode_stata_col(resp["ideology"], "ideology", value_labels, col_to_lblname),
        "political_party": _decode_stata_col(resp["party3"], "party3", value_labels, col_to_lblname),
        "income": _decode_stata_col(resp["income"], "income", value_labels, col_to_lblname),
        "race": _checkbox_race(resp, COVID_RACE_COLS, "covid"),
    }
    if not shared_only:
        cols.update(
            {
                "health_insurance": _decode_stata_col(resp["insurance"], "insurance", value_labels, col_to_lblname),
                "evangelical_christian": _decode_stata_col(
                    resp["evangelical"], "evangelical", value_labels, col_to_lblname
                ),
                "recent_employment_change": _decode_stata_col(
                    resp["work_status"], "work_status", value_labels, col_to_lblname
                ),
                "able_to_work_from_home": _decode_stata_col(
                    resp["work_home"], "work_home", value_labels, col_to_lblname
                ),
                "flu_vaccination_frequency": _decode_stata_col(
                    resp["flu_vaccine"], "flu_vaccine", value_labels, col_to_lblname
                ),
                "knows_someone_tested_positive_covid": _decode_stata_col(
                    resp["personal_contact1"], "personal_contact1", value_labels, col_to_lblname
                ),
                "knows_someone_hospitalized_or_died_covid": _decode_stata_col(
                    resp["personal_contact2"], "personal_contact2", value_labels, col_to_lblname
                ),
            }
        )
    return pd.DataFrame(cols)


# ---------------------------------------------------------------------------
# 7. kantorowicz2026 (Consumer rights, Kantorowicz-Reznichenko et al. 2026)
# ---------------------------------------------------------------------------

KANTOROWICZ_RESP_COLS = ["gender_dummy", "age_dummy", "education_dummy", "income_dummy"]


def load_raw_kantorowicz2026_personas(raw_dir: Path, shared_only: bool = False) -> pd.DataFrame:
    """Load raw Kantorowicz-Reznichenko et al. (2026) conjoint personas from `dataverse_files.zip`."""
    zip_path = resolve_raw_archive_path("kantorowicz2026", raw_dir)
    with zipfile.ZipFile(zip_path) as zf:
        comp_df = _read_rds_bytes_via_rscript(zf.read("computers.RDS"))
        laundry_df = _read_rds_bytes_via_rscript(zf.read("laundry_machines.RDS"))

    keep_cols = ["Response.ID", *KANTOROWICZ_RESP_COLS]
    combined = pd.concat([comp_df[keep_cols], laundry_df[keep_cols]], ignore_index=True)
    if bool(combined["Response.ID"].isna().any()):
        raise ValueError("kantorowicz2026: missing Response.ID")

    nunique_per_resp = combined.groupby("Response.ID", sort=False)[KANTOROWICZ_RESP_COLS].nunique(dropna=False)
    inconsistent = [col for col in KANTOROWICZ_RESP_COLS if int(nunique_per_resp[col].max()) != 1]
    if inconsistent:
        raise ValueError(f"kantorowicz2026: respondent-level columns vary within Response.ID: {inconsistent}")

    resp = combined.drop_duplicates("Response.ID", keep="first").reset_index(drop=True)
    if len(resp) != 2_242:
        raise ValueError(f"kantorowicz2026: expected 2,242 unique respondents, got {len(resp)}")

    return pd.DataFrame(
        {
            "CASEID": "kantorowicz2026_" + resp["Response.ID"].astype(str),
            "country": "United States",
            "gender": resp["gender_dummy"],
            "age": resp["age_dummy"],
            "education": resp["education_dummy"],
            "income": resp["income_dummy"],
        }
    )


# ---------------------------------------------------------------------------
# 8. magistro2025 (AI & offshoring, Magistro et al. 2026)
# ---------------------------------------------------------------------------

MAGISTRO_CSV_MEMBER = "clean_AJPS.csv"
MAGISTRO_US_REGION_LABELS = {1.0: "Northeast", 2.0: "Midwest", 3.0: "South", 4.0: "West"}
MAGISTRO_CA_PROVINCE_LABELS = {
    1.0: "Alberta",
    2.0: "British Columbia",
    3.0: "Manitoba",
    4.0: "New Brunswick",
    5.0: "Newfoundland and Labrador",
    6.0: "Northwest Territories",
    7.0: "Nova Scotia",
    9.0: "Ontario",
    10.0: "Prince Edward Island",
    11.0: "Quebec",
    12.0: "Saskatchewan",
}


def _build_magistro2025_political_party(resp: pd.DataFrame) -> pd.Series:
    """Combine magistro2025 party and party2 to recover US Independent leaners (fail-fast)."""
    out: list[object] = []
    for country, p, p2 in zip(resp["countr"], resp["party"], resp["party2"], strict=True):
        if pd.isna(p) or pd.isna(p2):
            raise ValueError(f"magistro2025.political_party: unexpected missing value ({country!r}, {p!r}, {p2!r})")
        if country == "Canada":
            if p != p2 or p not in ("CPC", "LPC", "NDP", "Other"):
                raise ValueError(f"magistro2025.political_party: unexpected Canada combo ({p!r}, {p2!r})")
            out.append(p)
        elif country == "US":
            if p == p2 and p in ("Democratic", "Republican", "Other"):
                out.append(p)
            elif p == "Other" and p2 == "Democratic":
                out.append("Lean Democrat")
            elif p == "Other" and p2 == "Republican":
                out.append("Lean Republican")
            else:
                raise ValueError(f"magistro2025.political_party: unexpected US combo ({p!r}, {p2!r})")
        else:
            raise ValueError(f"magistro2025.political_party: unexpected country {country!r}")
    return pd.Series(out, index=resp.index, dtype=object)


def load_raw_magistro2025_personas(raw_dir: Path, shared_only: bool = False) -> pd.DataFrame:
    """Load raw Magistro et al. (2026) US + Canada conjoint personas from `dataverse_files.zip`."""
    zip_path = resolve_raw_archive_path("magistro2025", raw_dir)
    with zipfile.ZipFile(zip_path) as zf:
        resp = pd.read_csv(io.BytesIO(zf.read(MAGISTRO_CSV_MEMBER))).reset_index(drop=True)
    if len(resp) != 6_056 or resp["ID"].nunique() != 6_056:
        raise ValueError(f"magistro2025: expected 6,056 unique respondents, got {len(resp)}")

    us_mask = resp["countr"] == "US"
    ca_mask = resp["countr"] == "Canada"
    if not (us_mask | ca_mask).all():
        raise ValueError(f"magistro2025: unexpected countr values {resp.loc[~(us_mask | ca_mask), 'countr'].unique()}")

    region_series = _strict_map(resp["region"].where(us_mask), MAGISTRO_US_REGION_LABELS, "magistro2025.region")
    state_series = _strict_map(
        resp["GeoPC_Region1"].where(ca_mask), MAGISTRO_CA_PROVINCE_LABELS, "magistro2025.GeoPC_Region1"
    )

    return pd.DataFrame(
        {
            "CASEID": "magistro2025_" + resp["ID"].astype(int).astype(str),
            "country": resp["countr"],
            "region": region_series,
            "state": state_series,
            "gender": resp["gender"],
            "age": resp["age_group"],
            "education": resp["education"],
            "income": resp["income"],
            "political_party": _build_magistro2025_political_party(resp),
        }
    )


# ---------------------------------------------------------------------------
# 9. kreps2021 (Vaccines 2021, Kreps et al. 2021)
# ---------------------------------------------------------------------------

KREPS2021_DTA_MEMBER = "vax_misinfo_replication_data_raw.dta"


def load_raw_kreps2021_personas(raw_dir: Path, shared_only: bool = False) -> pd.DataFrame:
    """Load raw Kreps et al. (2021) COVID vaccine conjoint personas from `dataverse_files.zip`."""
    zip_path = resolve_raw_archive_path("kreps2021", raw_dir)
    with zipfile.ZipFile(zip_path) as zf:
        dta_bytes = zf.read(KREPS2021_DTA_MEMBER)

    value_labels, col_to_lblname = _read_stata_value_labels_from_bytes(dta_bytes)
    resp = pd.read_stata(io.BytesIO(dta_bytes), convert_categoricals=False).reset_index(drop=True)
    if resp["ResponseId"].isna().any() or resp["ResponseId"].nunique() != len(resp):
        raise ValueError("kreps2021: ResponseId must be non-null and unique per respondent")

    age_numeric = _decode_stata_col(resp["age"], "age", value_labels, col_to_lblname).astype(int)
    cols: dict[str, object] = {
        "CASEID": resp["ResponseId"].astype(str),
        "country": "United States",
        "state": _decode_stata_col(resp["state"], "state", value_labels, col_to_lblname),
        "gender": _decode_stata_col(resp["gender"], "gender", value_labels, col_to_lblname),
        "age": age_numeric,
        "education": _decode_stata_col(resp["education"], "education", value_labels, col_to_lblname),
        "religion": _decode_stata_col(resp["relig"], "relig", value_labels, col_to_lblname),
        "political_ideology": _decode_stata_col(resp["ideology"], "ideology", value_labels, col_to_lblname),
        "political_party": _decode_stata_col(resp["party3"], "party3", value_labels, col_to_lblname),
        "income": _decode_stata_col(resp["income"], "income", value_labels, col_to_lblname),
        "race": _checkbox_race(resp, COVID_RACE_COLS, "kreps2021"),
    }
    if not shared_only:
        cols.update(
            {
                "health_insurance": _decode_stata_col(resp["insurance"], "insurance", value_labels, col_to_lblname),
                "evangelical_christian": _decode_stata_col(
                    resp["evangelical"], "evangelical", value_labels, col_to_lblname
                ),
                "flu_vaccination_frequency": _decode_stata_col(
                    resp["flu_vaccine"], "flu_vaccine", value_labels, col_to_lblname
                ),
                "trump_approval": _decode_stata_col(
                    resp["pres_approval"], "pres_approval", value_labels, col_to_lblname
                ),
                "tv_news_consumption": _decode_stata_col(resp["tv_news"], "tv_news", value_labels, col_to_lblname),
                "newspaper_consumption": _decode_stata_col(
                    resp["paper_news"], "paper_news", value_labels, col_to_lblname
                ),
                "social_media_news_consumption": _decode_stata_col(
                    resp["social_news"], "social_news", value_labels, col_to_lblname
                ),
                "social_media_daily_use": _decode_stata_col(resp["sns1"], "sns1", value_labels, col_to_lblname),
                "social_media_shares_media": _decode_stata_col(resp["sns2"], "sns2", value_labels, col_to_lblname),
                "social_media_follows_accounts": _decode_stata_col(resp["sns3"], "sns3", value_labels, col_to_lblname),
                "social_media_multiple_accounts": _decode_stata_col(resp["sns4"], "sns4", value_labels, col_to_lblname),
                "social_media_perceived_usefulness": _decode_stata_col(
                    resp["sns5"], "sns5", value_labels, col_to_lblname
                ),
                "social_media_follows_friends_shares": _decode_stata_col(
                    resp["sns6"], "sns6", value_labels, col_to_lblname
                ),
                "social_media_checks_friends_activity": _decode_stata_col(
                    resp["sns7"], "sns7", value_labels, col_to_lblname
                ),
            }
        )
    return pd.DataFrame(cols)


# ---------------------------------------------------------------------------
# Dispatcher + standardized entry point
# ---------------------------------------------------------------------------

RAW_PERSONA_LOADERS = {
    "wu2025": load_raw_wu2025_personas,
    "berke2023": load_raw_berke2023_personas,
    "kriner2026": load_raw_kriner2026_personas,
    "forsythe2023": load_raw_forsythe2023_personas,
    "grummon2025": load_raw_grummon2025_personas,
    "covid": load_raw_covid_personas,
    "kantorowicz2026": load_raw_kantorowicz2026_personas,
    "magistro2025": load_raw_magistro2025_personas,
    "kreps2021": load_raw_kreps2021_personas,
}


def load_raw_personas(dataset_key: str, raw_dir: Path, *, shared_only: bool = False) -> pd.DataFrame:
    """Extract raw unstandardized respondent covariate columns for `dataset_key` from `raw_dir`."""
    loader = RAW_PERSONA_LOADERS[dataset_key]
    return loader(raw_dir=raw_dir, shared_only=shared_only)


def load_standardized_personas(
    dataset_key: str,
    raw_dir: Path,
    *,
    shared_only: bool = False,
    specs: dict[str, PersonaAttribute] | None = None,
) -> pd.DataFrame:
    """Load and standardize respondent covariates for `dataset_key` using `persona_spec.yaml`."""
    all_specs = specs if specs is not None else load_persona_spec()
    raw_df = load_raw_personas(dataset_key, raw_dir=raw_dir, shared_only=shared_only)
    return standardize_dataframe(raw_df, dataset_key=dataset_key, specs=all_specs)
