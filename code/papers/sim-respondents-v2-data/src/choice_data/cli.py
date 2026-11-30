"""Command-line interface for verifying raw archives, building Parquet datasets, and validating outputs."""

from __future__ import annotations

import argparse
from pathlib import Path


def build_argument_parser() -> argparse.ArgumentParser:
    """Create the top-level CLI parser for `choice-data` subcommands."""
    parser = argparse.ArgumentParser(
        prog="choice-data",
        description="Verify public choice archives, build standardized Parquet tables, and validate outputs.",
    )
    subparsers = parser.add_subparsers(dest="command", required=True)

    verify_raw = subparsers.add_parser("verify-raw", help="Verify downloaded raw archive SHA-256 checksums.")
    verify_raw.add_argument("--raw-dir", type=Path, required=True, help="Directory holding downloaded raw archives.")
    verify_raw.add_argument("--dataset", default="all", help="Dataset key or 'all'.")

    build_cmd = subparsers.add_parser("build", help="Build standardized Parquet files from raw archives.")
    build_cmd.add_argument("--raw-dir", type=Path, required=True, help="Directory holding downloaded raw archives.")
    build_cmd.add_argument("--out-dir", type=Path, required=True, help="Directory for generated Parquet outputs.")
    build_cmd.add_argument("--dataset", default="all", help="Dataset key or 'all'.")

    verify_out = subparsers.add_parser("verify-out", help="Validate generated Parquet schemas and expected counts.")
    verify_out.add_argument("--out-dir", type=Path, required=True, help="Directory holding generated Parquet outputs.")
    verify_out.add_argument("--dataset", default="all", help="Dataset key or 'all'.")

    return parser


def main(argv: list[str] | None = None) -> None:
    """Parse CLI arguments and dispatch to the requested pipeline subcommand."""
    args = build_argument_parser().parse_args(argv)
    raise NotImplementedError(f"CLI subcommand '{args.command}' is not yet implemented.")


if __name__ == "__main__":
    main()
