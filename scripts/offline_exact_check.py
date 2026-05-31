#!/usr/bin/env python3
"""Run a small dense-vs-sparse exact check on a synthetic portfolio instance."""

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
from paper1.formulations import build_exact_k_portfolio_qubo, solve_qubo_bruteforce
from paper1.metrics import compare_objectives, regret, support_jaccard
from paper1.results_io import ResultRow, write_result_rows_csv, write_result_rows_jsonl
from paper1.sparsify import threshold_sparsify


def _synthetic_instance(size: int, seed: int) -> tuple[np.ndarray, np.ndarray]:
    rng = np.random.default_rng(seed)
    mu = rng.normal(loc=0.04, scale=0.03, size=size)
    raw = rng.normal(size=(size, size))
    sigma = (raw @ raw.T) / max(1, size)
    return mu, sigma


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--n", type=int, default=10, help="Universe size.")
    parser.add_argument("--k", type=int, default=4, help="Portfolio cardinality.")
    parser.add_argument("--risk-aversion", type=float, default=0.5, help="Risk-aversion weight.")
    parser.add_argument("--penalty", type=float, default=8.0, help="Exact-K penalty weight.")
    parser.add_argument("--tau", type=float, default=0.2, help="Threshold sparsification value.")
    parser.add_argument("--seed", type=int, default=7, help="Random seed.")
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=RESULTS_DIR / "offline",
        help="Where to store CSV and JSONL outputs.",
    )
    args = parser.parse_args()

    ensure_standard_directories()
    mu, sigma = _synthetic_instance(args.n, args.seed)
    dense = build_exact_k_portfolio_qubo(mu, sigma, args.risk_aversion, args.k, args.penalty)
    sparse = threshold_sparsify(dense, args.tau)

    dense_best = solve_qubo_bruteforce(dense, args.k)
    sparse_best = solve_qubo_bruteforce(sparse, args.k)
    sparse_under_dense = compare_objectives(dense, sparse, sparse_best.sample)

    row = ResultRow(
        run_id=f"offline-exact-{args.seed}",
        phase="phase1",
        experiment="offline_exact_check",
        case_study="synthetic",
        instance_id=f"synthetic_n{args.n}_k{args.k}",
        sparsifier="threshold",
        logical_nodes=args.n,
        logical_edges=int(np.count_nonzero(np.triu(np.abs(sparse.matrix) > 0.0, k=1))),
        dense_energy=dense_best.energy,
        sparse_energy=sparse_best.energy,
        regret=regret(dense_best.energy, sparse_under_dense.dense_energy),
        support_jaccard=support_jaccard(dense_best.sample, sparse_best.sample),
        feasible=True,
        seed=args.seed,
        extras={
            "threshold_tau": args.tau,
            "dense_reference_energy_of_sparse_solution": sparse_under_dense.dense_energy,
            "sparse_solution_error": sparse_under_dense.signed_error,
        },
    )

    args.output_dir.mkdir(parents=True, exist_ok=True)
    write_result_rows_jsonl(args.output_dir / "offline_exact_check.jsonl", [row])
    write_result_rows_csv(args.output_dir / "offline_exact_check.csv", [row])


if __name__ == "__main__":
    main()
