#!/usr/bin/env python3
"""Run a small live-QPU phase-6 smoke benchmark on one embedded sparse instance."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from paper1.datasets import RESULTS_DIR, ensure_standard_directories
from paper1.experiments import (
    ExperimentProblem,
    benchmark_embedding_frontier,
    run_direct_qpu_sampling,
    run_working_graph_robustness,
    topology_target_from_sampler,
)
from paper1.formulations import QuboProblem
from paper1.qpu import get_live_sampler, require_live_qpu_ready
from paper1.results_io import write_result_rows_csv, write_result_rows_jsonl


def _small_sparse_problem() -> ExperimentProblem:
    matrix = np.array(
        [
            [-1.2, 0.7, 0.0, 0.0],
            [0.7, -1.0, 0.6, 0.0],
            [0.0, 0.6, -0.9, 0.5],
            [0.0, 0.0, 0.5, -0.8],
        ],
        dtype=float,
    )
    return ExperimentProblem(
        instance_id="live_phase6_path4",
        case_study="synthetic",
        sparsifier="domain_prior",
        problem=QuboProblem(matrix=matrix),
        cardinality=2,
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--reads", type=int, default=100)
    parser.add_argument("--anneal-time", type=float, default=20.0)
    parser.add_argument("--chain-strength", type=float, nargs="*", default=[1.5, 2.5, 3.5])
    parser.add_argument("--seed", type=int, default=7)
    parser.add_argument("--tries", type=int, default=10)
    parser.add_argument("--output-dir", type=Path, default=RESULTS_DIR / "live")
    args = parser.parse_args()

    ensure_standard_directories()
    require_live_qpu_ready()
    sampler = get_live_sampler()
    target = topology_target_from_sampler(sampler)
    problem = _small_sparse_problem()

    embedding_runs = benchmark_embedding_frontier([problem], [target], random_seeds=(args.seed,), tries=args.tries)
    embedding_runs = [run for run in embedding_runs if run.result.stats.embeddable]
    qpu_rows = run_direct_qpu_sampling(
        embedding_runs,
        reads=args.reads,
        chain_strengths=tuple(args.chain_strength),
        anneal_time=args.anneal_time,
    )
    e6_rows = run_working_graph_robustness([problem], [sampler], random_seeds=(args.seed,), tries=args.tries)

    rows = [*qpu_rows, *e6_rows]
    args.output_dir.mkdir(parents=True, exist_ok=True)
    write_result_rows_jsonl(args.output_dir / "phase6_live_qpu_smoke.jsonl", rows)
    write_result_rows_csv(args.output_dir / "phase6_live_qpu_smoke.csv", rows)


if __name__ == "__main__":
    main()
