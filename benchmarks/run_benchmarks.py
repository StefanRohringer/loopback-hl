#!/usr/bin/env python3
"""Command-line runner for the multi-seed loopback-hl benchmark suite."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

_REPO_ROOT = Path(__file__).resolve().parents[1]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from loopback_hl.benchmarking import execute_benchmark_suite  # noqa: E402

__all__ = ["execute_benchmark_suite", "main"]


def main(argv: list[str] | None = None) -> int:
    """Run multi-seed benchmarks and emit JSON + SVG/PNG plot artifacts."""
    parser = argparse.ArgumentParser(description="Run loopback-hl multi-seed benchmarks.")
    parser.add_argument("--seeds", type=int, default=5, help="Number of seeds (>= 1).")
    parser.add_argument("--steps", type=int, default=5, help="Synthesis steps per run (>= 1).")
    parser.add_argument(
        "--out-json",
        type=str,
        default=str(_REPO_ROOT / "benchmarks" / "results" / "latest_benchmark.json"),
        help="Path for output benchmark JSON.",
    )
    parser.add_argument(
        "--plots-dir",
        type=str,
        default=str(_REPO_ROOT / "assets"),
        help="Directory for SVG and PNG charts.",
    )
    args = parser.parse_args(argv)
    execute_benchmark_suite(
        num_seeds=args.seeds,
        steps=args.steps,
        out_json=Path(args.out_json),
        plots_dir=Path(args.plots_dir),
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
