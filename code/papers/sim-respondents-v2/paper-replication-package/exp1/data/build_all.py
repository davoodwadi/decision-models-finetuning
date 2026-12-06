"""Build the ten standardized long-format tables from the original raw files.

The raw files are first placed as described in `exp1/data/SOURCES.md`. The script is then run from the package root:

    python exp1/data/build_all.py                 # build all ten datasets
    python exp1/data/build_all.py wu2025 covid    # build the named datasets only
    python exp1/data/build_all.py --check         # build, then compare row counts and content hashes with the paper's tables

The builder for `kantorowicz2026` reads `.RDS` files through `Rscript`, so R must be available on the system path.
"""

from __future__ import annotations

import argparse
import hashlib
import importlib
import json
from pathlib import Path
import sys

DATA_DIR = Path(__file__).resolve().parent
EXP1_DIR = DATA_DIR.parent
if str(EXP1_DIR) not in sys.path:
    sys.path.insert(0, str(EXP1_DIR))

import pandas as pd  # noqa: E402

# Dataset name mapped to (module, export function, parquet path relative to exp1/data)
BUILDERS = {
    "wu2025": ("data.wu2025", "export_wu2025_parquet", "wu2025/wu2025_US_long.parquet"),
    "berke2023": ("data.berke2023", "export_berke2023_parquet", "berke2023/berke2023_US_long.parquet"),
    "kriner2026": ("data.Kriner2026", "export_Kriner2026_parquet", "Kriner2026/kriner2026_US_long.parquet"),
    "forsythe2023": ("data.Forsythe2023", "export_Forsythe2023_parquet", "Forsythe2023/forsythe2023_US_long.parquet"),
    "kantorowicz2026": (
        "data.kantorowicz2026",
        "export_kantorowicz2026_parquet",
        "kantorowicz2026/kantorowicz2026_US_long.parquet",
    ),
    "magistro2025": ("data.magistro2025", "export_magistro2025_parquet", "magistro2025/magistro2025_long.parquet"),
    "kreps2021": ("data.kreps2021", "export_kreps2021_parquet", "kreps2021/kreps2021_US_long.parquet"),
    "covid": ("data.covid", "export_covid_parquet", "covid/covid_US_long.parquet"),
    "grummon2025": (
        "data.grummon2025",
        "export_grummon2025_parquet",
        "nutrition/grummon2025/grummon2025_US_long.parquet",
    ),
    "grummon2023": (
        "data.grummon2023",
        "export_grummon2023_parquet",
        "nutrition/grummon2023/grummon2023_US_long.parquet",
    ),
}

EXPECTED_PATH = DATA_DIR / "expected_parquets.json"


def content_sha256(df: pd.DataFrame) -> str:
    """Return the SHA-256 hash of the values of a table, which does not depend on the version of the parquet writer."""
    canonical = df.astype(str).to_csv(index=False)
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()


def build_one(name: str) -> dict:
    module_name, function_name, rel_path = BUILDERS[name]
    module = importlib.import_module(module_name)
    export = getattr(module, function_name)
    parquet_path = DATA_DIR / rel_path
    export(parquet_path=parquet_path)
    df = pd.read_parquet(parquet_path)
    return {"path": rel_path, "rows": len(df), "columns": len(df.columns), "content_sha256": content_sha256(df)}


def main(argv: list[str]) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("datasets", nargs="*", help=f"datasets to build (default: all of {', '.join(BUILDERS)})")
    parser.add_argument("--check", action="store_true", help="compare with expected_parquets.json")
    args = parser.parse_args(argv)

    unknown_names = [name for name in args.datasets if name not in BUILDERS]
    if unknown_names:
        raise ValueError(f"Unknown dataset(s) {unknown_names}; choose from {list(BUILDERS)}")
    names = args.datasets if args.datasets else list(BUILDERS)
    expected = json.loads(EXPECTED_PATH.read_text()) if args.check else {}

    mismatches = []
    for name in names:
        result = build_one(name)
        line = f"{name:16s} rows={result['rows']:>8,}  cols={result['columns']:>4}  sha256={result['content_sha256'][:16]}"
        if args.check:
            ok = result == expected[name]
            line += "  OK" if ok else "  MISMATCH"
            if not ok:
                mismatches.append(name)
        print(line, flush=True)

    if mismatches:
        print(f"\nMismatched datasets: {', '.join(mismatches)}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
