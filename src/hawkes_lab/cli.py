"""Command-line interface for hawkes-lab."""

from __future__ import annotations

import argparse
from pathlib import Path

from .benchmark import run_benchmark
from .viz import generate_all_plots


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="hawkes-lab", description="Multivariate Hawkes & Neural Hawkes lab")
    sub = parser.add_subparsers(dest="cmd", required=True)

    p_bench = sub.add_parser("benchmark", help="Run verification + 4-regime point-process benchmark")
    p_bench.add_argument("--out-json", type=Path, default=Path("results/benchmark.json"))
    p_bench.add_argument("--seed", type=int, default=42)

    p_plot = sub.add_parser("plot", help="Render dark-slate PNGs and live cascade GIF")
    p_plot.add_argument("--report-json", type=Path, default=Path("results/benchmark.json"))
    p_plot.add_argument("--assets-dir", type=Path, default=Path("assets"))

    args = parser.parse_args(argv)
    if args.cmd == "benchmark":
        run_benchmark(out_json=args.out_json, seed=args.seed)
    elif args.cmd == "plot":
        generate_all_plots(report_json=args.report_json, assets_dir=args.assets_dir)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
