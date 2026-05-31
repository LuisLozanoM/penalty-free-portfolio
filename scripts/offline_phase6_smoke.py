#!/usr/bin/env python3
"""Run a small offline phase-6 smoke benchmark on synthetic instances."""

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
    SparsifierSpec,
    TopologyTarget,
    run_dense_vs_sparse_preservation,
    run_domain_prior_vs_naive,
    run_embedding_frontier,
    run_template_reuse_experiment,
    sparsify_record,
)
from paper1.formulations import QuboProblem, build_exact_k_portfolio_qubo
from paper1.graph_priors import clique_mask_from_groups
from paper1.results_io import write_result_rows_csv, write_result_rows_jsonl


def _synthetic_problem(size: int, cardinality: int, risk_aversion: float, penalty: float, seed: int) -> ExperimentProblem:
    rng = np.random.default_rng(seed)
    mu = rng.normal(loc=0.05, scale=0.02, size=size)
    raw = rng.normal(size=(size, size))
    sigma = (raw @ raw.T) / max(1, size)
    problem = build_exact_k_portfolio_qubo(mu, sigma, risk_aversion, cardinality, penalty)
    return ExperimentProblem(
        instance_id=f"synthetic_n{size}_k{cardinality}",
        case_study="synthetic",
        sparsifier="dense",
        problem=problem,
        cardinality=cardinality,
        seed=seed,
    )


def _reuse_records(base_record: ExperimentProblem) -> list[ExperimentProblem]:
    records: list[ExperimentProblem] = []
    for index, scale in enumerate((1.0, 1.05, 0.95), start=1):
        records.append(
            ExperimentProblem(
                instance_id=f"{base_record.instance_id}_reuse_{index}",
                case_study=base_record.case_study,
                sparsifier="domain_prior",
                problem=QuboProblem(matrix=base_record.problem.matrix * scale, offset=base_record.problem.offset),
                cardinality=base_record.cardinality,
                seed=base_record.seed,
            )
        )
    return records


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--n", type=int, default=8)
    parser.add_argument("--k", type=int, default=3)
    parser.add_argument("--risk-aversion", type=float, default=0.5)
    parser.add_argument("--penalty", type=float, default=4.0)
    parser.add_argument("--tau", type=float, default=0.18)
    parser.add_argument("--top-k", dest="top_k", type=int, default=2)
    parser.add_argument("--residual-edges", type=int, default=2)
    parser.add_argument("--pegasus-m", type=int, default=4)
    parser.add_argument("--zephyr-m", type=int, default=3)
    parser.add_argument("--seed", type=int, default=7)
    parser.add_argument("--output-dir", type=Path, default=RESULTS_DIR / "offline_smoke")
    args = parser.parse_args()

    ensure_standard_directories()
    dense_record = _synthetic_problem(args.n, args.k, args.risk_aversion, args.penalty, args.seed)
    prior_mask = clique_mask_from_groups([index // 2 for index in range(args.n)])

    e1_rows = run_dense_vs_sparse_preservation(
        dense_record,
        sparsifier_specs=[
            SparsifierSpec("threshold", {"tau": args.tau}),
            SparsifierSpec("top_k", {"degree_cap": args.top_k}),
            SparsifierSpec("domain_prior", {"prior_mask": prior_mask}),
            SparsifierSpec(
                "domain_prior_plus_residual",
                {"prior_mask": prior_mask, "residual_edges": args.residual_edges},
            ),
        ],
    )

    frontier_records = [
        sparsify_record(dense_record, SparsifierSpec("threshold", {"tau": args.tau})),
        sparsify_record(
            dense_record,
            SparsifierSpec("domain_prior_plus_residual", {"prior_mask": prior_mask, "residual_edges": args.residual_edges}),
        ),
    ]
    e2_rows = run_embedding_frontier(
        frontier_records,
        [
            TopologyTarget(name=f"pegasus_m{args.pegasus_m}", topology_family="pegasus", topology_size=args.pegasus_m),
            TopologyTarget(name=f"zephyr_m{args.zephyr_m}", topology_family="zephyr", topology_size=args.zephyr_m),
        ],
        random_seeds=(args.seed,),
        tries=5,
    )

    prior_edges = int(np.count_nonzero(np.triu(prior_mask, k=1)))
    e4_rows = run_domain_prior_vs_naive(
        dense_record,
        prior_mask=prior_mask,
        target_edge_counts=(prior_edges, prior_edges + args.residual_edges),
    )

    reuse_base = sparsify_record(dense_record, SparsifierSpec("domain_prior", {"prior_mask": prior_mask}))
    e5_rows = run_template_reuse_experiment(
        _reuse_records(reuse_base),
        TopologyTarget(name=f"pegasus_m{args.pegasus_m}", topology_family="pegasus", topology_size=args.pegasus_m),
        random_seed=args.seed,
        tries=5,
    )

    rows = [*e1_rows, *e2_rows, *e4_rows, *e5_rows]
    args.output_dir.mkdir(parents=True, exist_ok=True)
    write_result_rows_jsonl(args.output_dir / "phase6_smoke.jsonl", rows)
    write_result_rows_csv(args.output_dir / "phase6_smoke.csv", rows)


if __name__ == "__main__":
    main()
