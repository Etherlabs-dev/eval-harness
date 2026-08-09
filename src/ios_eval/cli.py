"""Command-line entry point for reproducible benchmark execution."""

from __future__ import annotations

import argparse
from collections.abc import Sequence

from ios_eval.evaluation import load_config, run_benchmark
from ios_eval.report import format_comparison, write_json_report


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Run the IOS public fraud-model benchmark")
    parser.add_argument("--data", default="data/raw/creditcard.csv", help="Path to creditcard.csv")
    parser.add_argument("--config", default="configs/benchmark.json", help="Benchmark JSON configuration")
    parser.add_argument("--output", default="results/benchmark.json", help="Machine-readable result path")
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    report = run_benchmark(data_path=args.data, config=load_config(args.config))
    output_path = write_json_report(report, args.output)
    print(format_comparison(report))
    print(f"\nEvidence artifact: {output_path}")
    print("Evidence boundary: public dataset benchmark; not a production or client outcome.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
