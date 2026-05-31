#!/usr/bin/env python3
"""Benchmark a small logical graph on ideal Pegasus and Zephyr topologies."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from paper1.datasets import RESULTS_DIR
from paper1.embedding import benchmark_ideal_pegasus_embedding, benchmark_ideal_zephyr_embedding
from paper1.formulations import QuboProblem


def _path_problem(size: int) -> QuboProblem:
    import numpy as np

    matrix = np.zeros((size, size), dtype=float)
    for left in range(size - 1):
        matrix[left, left + 1] = 1.0
        matrix[left + 1, left] = 1.0
    return QuboProblem(matrix=matrix)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--n", type=int, default=8, help="Logical path length.")
    parser.add_argument("--pegasus-m", type=int, default=4, help="Pegasus size parameter.")
    parser.add_argument("--zephyr-m", type=int, default=3, help="Zephyr size parameter.")
    parser.add_argument("--seed", type=int, default=7, help="Minorminer random seed.")
    parser.add_argument("--output", type=Path, default=RESULTS_DIR / "offline" / "embedding_benchmark.json")
    args = parser.parse_args()

    problem = _path_problem(args.n)
    pegasus = benchmark_ideal_pegasus_embedding(problem, topology_size=args.pegasus_m, random_seed=args.seed, tries=5)
    zephyr = benchmark_ideal_zephyr_embedding(problem, topology_size=args.zephyr_m, random_seed=args.seed, tries=5)

    payload = {
        "pegasus": pegasus.stats.__dict__,
        "zephyr": zephyr.stats.__dict__,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
