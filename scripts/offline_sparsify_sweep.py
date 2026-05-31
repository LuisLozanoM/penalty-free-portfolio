#!/usr/bin/env python3
"""Compare the four phase-2 sparsifiers on a synthetic exact-solved instance."""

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
from paper1.graph_priors import clique_mask_from_groups
from paper1.metrics import regret, support_jaccard
from paper1.results_io import ResultRow, write_result_rows_csv, write_result_rows_jsonl
from paper1.sparsify import (
    domain_prior_mask_sparsify,
    domain_prior_plus_residual_sparsify,
    logical_edge_count,
    threshold_sparsify,
    top_k_degree_sparsify,
)


def _synthetic_instance(size: int, seed: int) -> tuple[np.ndarray, np.ndarray]:
    rng = np.random.default_rng(seed)
    mu = rng.normal(loc=0.05, scale=0.02, size=size)
    raw = rng.normal(size=(size, size))
    sigma = (raw @ raw.T) / max(1, size)
    return mu, sigma


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--n", type=int, default=12)
    parser.add_argument("--k", type=int, default=4)
    parser.add_argument("--risk-aversion", type=float, default=0.5)
    parser.add_argument("--penalty", type=float, default=8.0)
    parser.add_argument("--tau", type=float, default=0.2)
    parser.add_argument("--top-k", dest="top_k", type=int, default=3)
    parser.add_argument("--residual-edges", type=int, default=4)
    parser.add_argument("--seed", type=int, default=11)
    parser.add_argument("--output-dir", type=Path, default=RESULTS_DIR / "offline")
    args = parser.parse_args()

    ensure_standard_directories()
    mu, sigma = _synthetic_instance(args.n, args.seed)
    dense = build_exact_k_portfolio_qubo(mu, sigma, args.risk_aversion, args.k, args.penalty)
    dense_best = solve_qubo_bruteforce(dense, args.k)

    groups = [index % 3 for index in range(args.n)]
    prior_mask = clique_mask_from_groups(groups)
    sparsified = {
        "threshold": threshold_sparsify(dense, args.tau),
        "top_k": top_k_degree_sparsify(dense, args.top_k),
        "domain_prior": domain_prior_mask_sparsify(dense, prior_mask),
        "domain_prior_plus_residual": domain_prior_plus_residual_sparsify(
            dense,
            prior_mask,
            args.residual_edges,
        ),
    }

    rows: list[ResultRow] = []
    for name, sparse in sparsified.items():
        sparse_best = solve_qubo_bruteforce(sparse, args.k)
        dense_energy_of_sparse = dense.energy(sparse_best.sample)
        rows.append(
            ResultRow(
                run_id=f"offline-sweep-{args.seed}-{name}",
                phase="phase2",
                experiment="offline_sparsify_sweep",
                case_study="synthetic",
                instance_id=f"synthetic_n{args.n}_k{args.k}",
                sparsifier=name,
                logical_nodes=args.n,
                logical_edges=logical_edge_count(sparse),
                dense_energy=dense_energy_of_sparse,
                sparse_energy=sparse_best.energy,
                regret=regret(dense_best.energy, dense_energy_of_sparse),
                support_jaccard=support_jaccard(dense_best.sample, sparse_best.sample),
                feasible=True,
                seed=args.seed,
                extras={
                    "threshold_tau": args.tau,
                    "top_k": args.top_k,
                    "residual_edges": args.residual_edges,
                },
            )
        )

    args.output_dir.mkdir(parents=True, exist_ok=True)
    write_result_rows_jsonl(args.output_dir / "offline_sparsify_sweep.jsonl", rows)
    write_result_rows_csv(args.output_dir / "offline_sparsify_sweep.csv", rows)


if __name__ == "__main__":
    main()
