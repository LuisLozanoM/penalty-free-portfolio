#!/usr/bin/env python3
"""Run real-data experiment grids for Paper 1."""

from __future__ import annotations

import argparse
import math
import sys
from pathlib import Path
from typing import Sequence

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from paper1.datasets import (
    RAW_BETTING_DIR,
    RAW_EQUITIES_DIR,
    RESULTS_DIR,
    PortfolioInstance,
    build_betting_slate_instances,
    build_equity_rolling_instances,
    ensure_standard_directories,
    load_football_data_directory,
    load_kenneth_french_49_daily,
    subset_betting_instance_by_matches,
    subset_portfolio_instance,
)
from paper1.experiments import (
    TopologyTarget,
    benchmark_embedding_frontier,
    build_betting_prior_mask_from_instance,
    build_equity_prior_mask_from_instance,
    build_random_exact_k_sample,
    build_sparsifier_grid,
    correlation_from_covariance,
    embedding_runs_to_rows,
    experiment_problem_key,
    evaluate_selection_out_of_sample,
    identify_frontier_embedding_rows,
    problem_record_from_instance,
    run_dense_vs_sparse_preservation,
    run_direct_qpu_sampling,
    run_domain_prior_vs_naive,
    run_embedding_frontier,
    sparsify_record,
    topology_target_from_sampler,
)
from paper1.figures import write_headline_figure_tables
from paper1.graph_priors import edge_count
from paper1.qpu import get_live_sampler, require_live_qpu_ready
from paper1.results_io import (
    ResultRow,
    build_plot_input_tables,
    write_json,
    write_plot_input_tables,
    write_result_rows_csv,
    write_result_rows_jsonl,
)
from paper1.sparsify import logical_edge_count


def _select_evenly_spaced(items: Sequence[PortfolioInstance], limit: int) -> list[PortfolioInstance]:
    if limit <= 0 or not items:
        return []
    if limit >= len(items):
        return list(items)

    positions = np.linspace(0, len(items) - 1, num=limit)
    chosen_indices: list[int] = []
    for value in positions:
        index = int(round(float(value)))
        if index not in chosen_indices:
            chosen_indices.append(index)
    for index in range(len(items)):
        if len(chosen_indices) >= limit:
            break
        if index not in chosen_indices:
            chosen_indices.append(index)
    return [items[index] for index in chosen_indices[:limit]]


def _best_sparse_row(rows: Sequence[ResultRow]) -> ResultRow:
    if not rows:
        raise ValueError("Cannot choose a best sparse row from an empty row set.")
    return min(
        rows,
        key=lambda row: (
            row.regret is None,
            math.inf if row.regret is None else float(row.regret),
            row.logical_edges,
            row.sparsifier,
        ),
    )


def _build_validation_rows(
    instance: PortfolioInstance,
    dense_record,
    e1_rows: Sequence[ResultRow],
    *,
    equity_returns=None,
    betting_matches=None,
    seed: int,
) -> list[ResultRow]:
    if not e1_rows:
        return []

    best_sparse = _best_sparse_row(e1_rows)
    dense_sample = np.asarray(e1_rows[0].extras["dense_solution"], dtype=int)
    sparse_sample = np.asarray(best_sparse.extras["sparse_solution"], dtype=int)
    random_sample = build_random_exact_k_sample(
        dense_record.problem.size,
        dense_record.cardinality,
        random_seed=seed,
    )
    dense_optimum_energy = float(e1_rows[0].extras["dense_reference_optimum_energy"])

    def _metrics(sample: np.ndarray, method_label: str) -> dict[str, object]:
        return evaluate_selection_out_of_sample(
            instance,
            sample,
            equity_returns=equity_returns,
            betting_matches=betting_matches,
            method_label=method_label,
        )

    dense_metrics = _metrics(dense_sample, "dense_reference")
    sparse_metrics = _metrics(sparse_sample, f"best_sparse:{best_sparse.sparsifier}")
    random_metrics = _metrics(random_sample, "random_baseline")

    dense_energy = float(dense_record.problem.energy(dense_sample))
    sparse_dense_energy = float(dense_record.problem.energy(sparse_sample))
    random_dense_energy = float(dense_record.problem.energy(random_sample))

    return [
        ResultRow(
            run_id=f"phase4:validation:{instance.instance_id}:dense_reference",
            phase="phase4",
            experiment="validation",
            case_study=instance.case_study,
            instance_id=instance.instance_id,
            sparsifier="dense_reference",
            logical_nodes=dense_record.problem.size,
            logical_edges=logical_edge_count(dense_record.problem),
            dense_energy=dense_energy,
            sparse_energy=dense_energy,
            regret=dense_energy - dense_optimum_energy,
            support_jaccard=1.0,
            feasible=bool(int(dense_sample.sum()) == dense_record.cardinality),
            seed=seed,
            extras=dense_metrics,
        ),
        ResultRow(
            run_id=f"phase4:validation:{instance.instance_id}:best_sparse",
            phase="phase4",
            experiment="validation",
            case_study=instance.case_study,
            instance_id=instance.instance_id,
            sparsifier=f"best_sparse:{best_sparse.sparsifier}",
            logical_nodes=dense_record.problem.size,
            logical_edges=best_sparse.logical_edges,
            dense_energy=sparse_dense_energy,
            sparse_energy=best_sparse.sparse_energy,
            regret=sparse_dense_energy - dense_optimum_energy,
            support_jaccard=best_sparse.support_jaccard,
            feasible=bool(int(sparse_sample.sum()) == dense_record.cardinality),
            seed=seed,
            extras={**sparse_metrics, "source_row_run_id": best_sparse.run_id},
        ),
        ResultRow(
            run_id=f"phase4:validation:{instance.instance_id}:random_baseline",
            phase="phase4",
            experiment="validation",
            case_study=instance.case_study,
            instance_id=instance.instance_id,
            sparsifier="random_baseline",
            logical_nodes=dense_record.problem.size,
            logical_edges=logical_edge_count(dense_record.problem),
            dense_energy=random_dense_energy,
            sparse_energy=None,
            regret=random_dense_energy - dense_optimum_energy,
            support_jaccard=float(
                np.count_nonzero((dense_sample == 1) & (random_sample == 1))
                / np.count_nonzero((dense_sample == 1) | (random_sample == 1))
            )
            if np.count_nonzero((dense_sample == 1) | (random_sample == 1)) > 0
            else 1.0,
            feasible=bool(int(random_sample.sum()) == dense_record.cardinality),
            seed=seed,
            extras=random_metrics,
        ),
    ]


def _write_rows(output_dir: Path, stem: str, rows: Sequence[ResultRow]) -> None:
    write_result_rows_jsonl(output_dir / f"{stem}.jsonl", rows)
    write_result_rows_csv(output_dir / f"{stem}.csv", rows)


def _resolve_output_dir(args) -> Path:
    if args.output_dir is not None:
        return args.output_dir
    if args.full_grid:
        return RESULTS_DIR / "real_data_full"
    return RESULTS_DIR / "real_data_offline"


def _store_candidate_records(
    lookup: dict[tuple[object, ...], object],
    records: Sequence[object],
) -> None:
    for record in records:
        lookup[experiment_problem_key(record)] = record


def _run_offline_bundle(
    *,
    instance: PortfolioInstance,
    dense_record,
    prior_mask: np.ndarray,
    importance_matrix: np.ndarray,
    targets: Sequence[TopologyTarget],
    threshold_quantiles: Sequence[float],
    top_k_grid: Sequence[int],
    residual_edges_grid: Sequence[int],
    exact_cutoff: int,
    heuristic_restarts: int,
    embedding_seeds: Sequence[int],
    embedding_tries: int,
    candidate_lookup: dict[tuple[object, ...], object],
    equity_returns=None,
    betting_matches=None,
) -> tuple[list[ResultRow], list[ResultRow], list[ResultRow], list[ResultRow]]:
    sparsifier_specs = build_sparsifier_grid(
        dense_record,
        prior_mask=prior_mask,
        threshold_quantiles=threshold_quantiles,
        top_k_grid=top_k_grid,
        residual_edges_grid=residual_edges_grid,
        importance_matrix=importance_matrix,
    )
    e1_rows = run_dense_vs_sparse_preservation(
        dense_record,
        sparsifier_specs=sparsifier_specs,
        phase="phase1",
        experiment="E1",
        exact_cutoff=exact_cutoff,
        heuristic_restarts=heuristic_restarts,
    )
    base_edge_count = edge_count(prior_mask)
    target_edge_counts = sorted(
        {
            base_edge_count,
            *(
                min(
                    dense_record.problem.size * (dense_record.problem.size - 1) // 2,
                    base_edge_count + int(residual_edges),
                )
                for residual_edges in residual_edges_grid
            ),
        }
    )
    e4_rows = run_domain_prior_vs_naive(
        dense_record,
        prior_mask=prior_mask,
        target_edge_counts=target_edge_counts,
        importance_matrix=importance_matrix,
        phase="phase1",
        experiment="E4",
        exact_cutoff=exact_cutoff,
        heuristic_restarts=heuristic_restarts,
    )
    embedding_records = [dense_record, *[sparsify_record(dense_record, spec) for spec in sparsifier_specs]]
    _store_candidate_records(candidate_lookup, embedding_records)
    e2_rows = run_embedding_frontier(
        embedding_records,
        targets,
        random_seeds=embedding_seeds,
        tries=embedding_tries,
        phase="phase2",
        experiment="E2",
    )
    validation_rows = _build_validation_rows(
        instance,
        dense_record,
        e1_rows,
        equity_returns=equity_returns,
        betting_matches=betting_matches,
        seed=int(dense_record.seed or 0),
    )
    return e1_rows, e2_rows, e4_rows, validation_rows


def _live_frontier_targets():
    require_live_qpu_ready()
    pegasus_sampler = get_live_sampler(solver={"topology__type": "pegasus"})
    zephyr_sampler = get_live_sampler(solver={"topology__type": "zephyr"})
    return [
        topology_target_from_sampler(pegasus_sampler, name="live_pegasus"),
        topology_target_from_sampler(zephyr_sampler, name="live_zephyr"),
    ]


def _run_live_frontier_stage(
    *,
    output_dir: Path,
    offline_embedding_rows: Sequence[ResultRow],
    candidate_lookup: dict[tuple[object, ...], object],
    embedding_seed: int,
    embedding_tries: int,
    live_reads: int,
    live_chain_strengths: Sequence[float],
    live_anneal_time: float | None,
) -> dict[str, object]:
    frontier_rows = identify_frontier_embedding_rows(offline_embedding_rows)
    if not frontier_rows:
        return {
            "selected_frontier_rows": [],
            "live_targets": [],
            "row_counts": {"E2_live_frontier": 0, "E3": 0},
            "reads": live_reads,
            "chain_strengths": list(live_chain_strengths),
            "anneal_time": live_anneal_time,
        }

    frontier_records = []
    seen_keys: set[tuple[object, ...]] = set()
    selection_manifest: list[dict[str, object]] = []
    for row in frontier_rows:
        key = experiment_problem_key(row)
        record = candidate_lookup.get(key)
        if record is None:
            continue
        if key not in seen_keys:
            frontier_records.append(record)
            seen_keys.add(key)
        selection_manifest.append(
            {
                "run_id": row.run_id,
                "instance_id": row.instance_id,
                "case_study": row.case_study,
                "sparsifier": row.sparsifier,
                "logical_nodes": row.logical_nodes,
                "logical_edges": row.logical_edges,
                "topology_target": row.extras.get("topology_target"),
                "risk_aversion": row.extras.get("risk_aversion"),
                "cardinality": row.extras.get("cardinality"),
            }
        )

    if not frontier_records:
        return {
            "selected_frontier_rows": selection_manifest,
            "live_targets": [],
            "row_counts": {"E2_live_frontier": 0, "E3": 0},
            "reads": live_reads,
            "chain_strengths": list(live_chain_strengths),
            "anneal_time": live_anneal_time,
        }

    live_targets = _live_frontier_targets()
    embedding_runs = benchmark_embedding_frontier(
        frontier_records,
        live_targets,
        random_seeds=(embedding_seed,),
        tries=embedding_tries,
    )
    live_embedding_rows = embedding_runs_to_rows(
        embedding_runs,
        phase="phase3",
        experiment="E2_live_frontier",
    )
    qpu_rows = run_direct_qpu_sampling(
        [run for run in embedding_runs if run.result.stats.embeddable],
        reads=live_reads,
        chain_strengths=tuple(live_chain_strengths),
        anneal_time=live_anneal_time,
        phase="phase3",
        experiment="E3",
    )

    live_dir = output_dir / "live"
    live_dir.mkdir(parents=True, exist_ok=True)
    _write_rows(live_dir, "frontier_live_embedding", live_embedding_rows)
    _write_rows(live_dir, "frontier_live_qpu_sampling", qpu_rows)
    manifest = {
        "selected_frontier_rows": selection_manifest,
        "live_targets": [
            {
                "name": target.name,
                "solver_name": target.solver_metadata.solver_name,
                "topology_family": target.solver_metadata.topology_family,
                "graph_id": target.solver_metadata.graph_id,
            }
            for target in live_targets
        ],
        "row_counts": {
            "E2_live_frontier": len(live_embedding_rows),
            "E3": len(qpu_rows),
        },
        "reads": live_reads,
        "chain_strengths": list(live_chain_strengths),
        "anneal_time": live_anneal_time,
        "paths": {
            "embedding_jsonl": str(live_dir / "frontier_live_embedding.jsonl"),
            "embedding_csv": str(live_dir / "frontier_live_embedding.csv"),
            "qpu_jsonl": str(live_dir / "frontier_live_qpu_sampling.jsonl"),
            "qpu_csv": str(live_dir / "frontier_live_qpu_sampling.csv"),
        },
    }
    write_json(live_dir / "frontier_manifest.json", manifest)
    return manifest


def _record_rows(
    destination: list[ResultRow],
    rows: Sequence[ResultRow],
) -> None:
    destination.extend(rows)


def _append_instance_manifest(
    entries: list[dict[str, object]],
    *,
    raw_instance_id: str,
    instance_id: str,
    size_label: str,
    size_value: int,
) -> None:
    entry = {
        "raw_instance_id": raw_instance_id,
        "instance_id": instance_id,
        size_label: int(size_value),
    }
    if entry not in entries:
        entries.append(entry)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--equity-source", type=Path, default=RAW_EQUITIES_DIR / "49_Industry_Portfolios_Daily.zip")
    parser.add_argument("--betting-source", type=Path, default=RAW_BETTING_DIR)
    parser.add_argument("--full-grid", action="store_true")
    parser.add_argument("--run-live-frontier", action="store_true")
    parser.add_argument("--equity-instances", type=int, default=1)
    parser.add_argument("--betting-instances", type=int, default=1)
    parser.add_argument("--equity-size", type=int, default=16)
    parser.add_argument("--betting-matches", type=int, default=4)
    parser.add_argument("--equity-k", type=int, default=4)
    parser.add_argument("--betting-k", type=int, default=3)
    parser.add_argument("--risk-aversion", type=float, default=0.5)
    parser.add_argument("--penalty", type=float, default=4.0)
    parser.add_argument("--estimation-days", type=int, default=252)
    parser.add_argument("--rebalance-frequency", default="M")
    parser.add_argument("--betting-window-days", type=int, default=3)
    parser.add_argument("--threshold-quantiles", type=float, nargs="*", default=(0.5, 0.75))
    parser.add_argument("--top-k-grid", type=int, nargs="*", default=(1, 2))
    parser.add_argument("--residual-edges-grid", type=int, nargs="*", default=(2, 4))
    parser.add_argument("--equity-neighbor-count", type=int, default=2)
    parser.add_argument("--embedding-seeds", type=int, nargs="*", default=(0, 1))
    parser.add_argument("--embedding-tries", type=int, default=10)
    parser.add_argument("--bootstrap-draws", type=int, default=1000)
    parser.add_argument("--exact-cutoff", type=int, default=16)
    parser.add_argument("--heuristic-restarts", type=int, default=128)
    parser.add_argument("--live-reads", type=int, default=1000)
    parser.add_argument("--live-chain-strengths", type=float, nargs="*", default=(0.5, 1.0, 2.0))
    parser.add_argument("--live-anneal-time", type=float, default=20.0)
    parser.add_argument("--seed", type=int, default=7)
    parser.add_argument("--output-dir", type=Path, default=None)
    args = parser.parse_args()

    ensure_standard_directories()
    output_dir = _resolve_output_dir(args)
    output_dir.mkdir(parents=True, exist_ok=True)

    targets = [
        TopologyTarget(name="pegasus_m16", topology_family="pegasus", topology_size=16),
        TopologyTarget(name="zephyr_m12", topology_family="zephyr", topology_size=12),
    ]

    all_e1_rows: list[ResultRow] = []
    all_e2_rows: list[ResultRow] = []
    all_e4_rows: list[ResultRow] = []
    all_validation_rows: list[ResultRow] = []
    candidate_lookup: dict[tuple[object, ...], object] = {}
    manifest_instances: dict[str, object] = {
        "equities_raw": [],
        "equities_subsets": [],
        "betting_raw_by_max_matches": {},
        "betting_subsets": [],
    }
    bundle_counter = 0

    if args.full_grid:
        equity_sizes = (12, 16, 20, 24)
        equity_cardinalities = (4, 6, 8)
        equity_lambdas = (0.5, 1.0, 2.0)
        equity_instance_count = 3
        betting_match_grid = (3, 5, 8)
        betting_cardinalities = (3, 5, 8)
        betting_instance_count = 3
    else:
        equity_sizes = (int(args.equity_size),)
        equity_cardinalities = (int(args.equity_k),)
        equity_lambdas = (float(args.risk_aversion),)
        equity_instance_count = int(args.equity_instances)
        betting_match_grid = (int(args.betting_matches),)
        betting_cardinalities = (int(args.betting_k),)
        betting_instance_count = int(args.betting_instances)

    if equity_instance_count > 0:
        equity_returns = load_kenneth_french_49_daily(args.equity_source)
        raw_equity_instances = _select_evenly_spaced(
            build_equity_rolling_instances(
                equity_returns,
                estimation_days=args.estimation_days,
                rebalance_frequency=args.rebalance_frequency,
            ),
            equity_instance_count,
        )
        manifest_instances["equities_raw"] = [instance.instance_id for instance in raw_equity_instances]
        for raw_index, raw_instance in enumerate(raw_equity_instances, start=1):
            for equity_size in equity_sizes:
                instance = subset_portfolio_instance(raw_instance, equity_size, method="top_abs_signal")
                _append_instance_manifest(
                    manifest_instances["equities_subsets"],
                    raw_instance_id=raw_instance.instance_id,
                    instance_id=instance.instance_id,
                    size_label="equity_size",
                    size_value=equity_size,
                )
                prior_mask = build_equity_prior_mask_from_instance(
                    instance,
                    neighbor_count=args.equity_neighbor_count,
                )
                importance_matrix = correlation_from_covariance(instance.sigma)
                for risk_aversion in equity_lambdas:
                    for equity_k in equity_cardinalities:
                        bundle_counter += 1
                        dense_record = problem_record_from_instance(
                            instance,
                            risk_aversion=risk_aversion,
                            cardinality=equity_k,
                            penalty=args.penalty,
                            seed=args.seed + bundle_counter + raw_index,
                            extras={"source_dataset": "ff49_daily"},
                        )
                        e1_rows, e2_rows, e4_rows, validation_rows = _run_offline_bundle(
                            instance=instance,
                            dense_record=dense_record,
                            prior_mask=prior_mask,
                            importance_matrix=importance_matrix,
                            targets=targets,
                            threshold_quantiles=args.threshold_quantiles,
                            top_k_grid=args.top_k_grid,
                            residual_edges_grid=args.residual_edges_grid,
                            exact_cutoff=args.exact_cutoff,
                            heuristic_restarts=args.heuristic_restarts,
                            embedding_seeds=args.embedding_seeds,
                            embedding_tries=args.embedding_tries,
                            candidate_lookup=candidate_lookup,
                            equity_returns=equity_returns,
                        )
                        _record_rows(all_e1_rows, e1_rows)
                        _record_rows(all_e2_rows, e2_rows)
                        _record_rows(all_e4_rows, e4_rows)
                        _record_rows(all_validation_rows, validation_rows)

    if betting_instance_count > 0:
        betting_matches = load_football_data_directory(args.betting_source)
        for max_matches in betting_match_grid:
            raw_betting_instances = _select_evenly_spaced(
                build_betting_slate_instances(
                    betting_matches,
                    window_days=args.betting_window_days,
                    min_matches=max_matches,
                ),
                betting_instance_count,
            )
            manifest_instances["betting_raw_by_max_matches"][str(max_matches)] = [
                instance.instance_id for instance in raw_betting_instances
            ]
            for raw_index, raw_instance in enumerate(raw_betting_instances, start=1):
                instance = subset_betting_instance_by_matches(raw_instance, max_matches, method="top_abs_signal")
                _append_instance_manifest(
                    manifest_instances["betting_subsets"],
                    raw_instance_id=raw_instance.instance_id,
                    instance_id=instance.instance_id,
                    size_label="max_matches",
                    size_value=max_matches,
                )
                prior_mask = build_betting_prior_mask_from_instance(instance)
                importance_matrix = instance.sigma
                for betting_k in betting_cardinalities:
                    bundle_counter += 1
                    dense_record = problem_record_from_instance(
                        instance,
                        risk_aversion=args.risk_aversion,
                        cardinality=betting_k,
                        penalty=args.penalty,
                        seed=args.seed + 10_000 + bundle_counter + raw_index,
                        extras={"source_dataset": "football_data_1x2"},
                    )
                    e1_rows, e2_rows, e4_rows, validation_rows = _run_offline_bundle(
                        instance=instance,
                        dense_record=dense_record,
                        prior_mask=prior_mask,
                        importance_matrix=importance_matrix,
                        targets=targets,
                        threshold_quantiles=args.threshold_quantiles,
                        top_k_grid=args.top_k_grid,
                        residual_edges_grid=args.residual_edges_grid,
                        exact_cutoff=args.exact_cutoff,
                        heuristic_restarts=args.heuristic_restarts,
                        embedding_seeds=args.embedding_seeds,
                        embedding_tries=args.embedding_tries,
                        candidate_lookup=candidate_lookup,
                        betting_matches=betting_matches,
                    )
                    _record_rows(all_e1_rows, e1_rows)
                    _record_rows(all_e2_rows, e2_rows)
                    _record_rows(all_e4_rows, e4_rows)
                    _record_rows(all_validation_rows, validation_rows)

    if not any((all_e1_rows, all_e2_rows, all_e4_rows, all_validation_rows)):
        raise ValueError("No experiment rows were generated. Increase the requested instance counts.")

    _write_rows(output_dir, "e1_real_data_preservation", all_e1_rows)
    _write_rows(output_dir, "e2_real_data_embedding", all_e2_rows)
    _write_rows(output_dir, "e4_real_data_prior_vs_naive", all_e4_rows)
    _write_rows(output_dir, "validation_real_data", all_validation_rows)
    plot_tables = build_plot_input_tables(
        [*all_e1_rows, *all_e2_rows, *all_e4_rows, *all_validation_rows],
        bootstrap_draws=args.bootstrap_draws,
        random_seed=args.seed,
    )
    write_plot_input_tables(
        output_dir / "plot_tables",
        plot_tables,
    )
    write_headline_figure_tables(output_dir / "figure_tables", plot_tables)
    live_manifest = None
    if args.run_live_frontier:
        live_manifest = _run_live_frontier_stage(
            output_dir=output_dir,
            offline_embedding_rows=all_e2_rows,
            candidate_lookup=candidate_lookup,
            embedding_seed=args.seed,
            embedding_tries=args.embedding_tries,
            live_reads=args.live_reads,
            live_chain_strengths=args.live_chain_strengths,
            live_anneal_time=args.live_anneal_time,
        )
    write_json(
        output_dir / "manifest.json",
        {
            "equity_source": str(args.equity_source),
            "betting_source": str(args.betting_source),
            "selected_instances": manifest_instances,
            "config": {
                "full_grid": bool(args.full_grid),
                "run_live_frontier": bool(args.run_live_frontier),
                "equity_instances": args.equity_instances,
                "betting_instances": args.betting_instances,
                "equity_size": args.equity_size,
                "betting_matches": args.betting_matches,
                "equity_k": args.equity_k,
                "betting_k": args.betting_k,
                "risk_aversion": args.risk_aversion,
                "penalty": args.penalty,
                "equity_grid": {
                    "sizes": list(equity_sizes),
                    "cardinalities": list(equity_cardinalities),
                    "risk_aversion": list(equity_lambdas),
                    "instances_per_setting": equity_instance_count,
                },
                "betting_grid": {
                    "max_matches": list(betting_match_grid),
                    "cardinalities": list(betting_cardinalities),
                    "instances_per_setting": betting_instance_count,
                },
                "threshold_quantiles": list(args.threshold_quantiles),
                "top_k_grid": list(args.top_k_grid),
                "residual_edges_grid": list(args.residual_edges_grid),
                "embedding_seeds": list(args.embedding_seeds),
                "embedding_tries": args.embedding_tries,
                "bootstrap_draws": args.bootstrap_draws,
                "exact_cutoff": args.exact_cutoff,
                "heuristic_restarts": args.heuristic_restarts,
                "live_reads": args.live_reads,
                "live_chain_strengths": list(args.live_chain_strengths),
                "live_anneal_time": args.live_anneal_time,
            },
            "row_counts": {
                "E1": len(all_e1_rows),
                "E2": len(all_e2_rows),
                "E4": len(all_e4_rows),
                "validation": len(all_validation_rows),
            },
            "exported_directories": {
                "plot_tables": str(output_dir / "plot_tables"),
                "figure_tables": str(output_dir / "figure_tables"),
                "live": str(output_dir / "live") if live_manifest is not None else None,
            },
            "live_stage": live_manifest,
        },
    )


if __name__ == "__main__":
    main()
