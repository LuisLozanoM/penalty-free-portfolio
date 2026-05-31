#!/usr/bin/env python3
"""Penalty-free Q_obj investigation for the real-data N=24 and N=48 instances.

This script mirrors the existing Paper 1 data-loading, embedding, and QPU
utilities, but builds the objective-only QUBO

    Q_obj = -diag(mu) + lambda * Sigma

instead of the penalty-encoded exact-K QUBO.

The output JSON is written next to this script. In this sandbox the repository
root `results/` tree is not writable, so the artifact is placed under
`manuscript/results/...` instead.
"""

from __future__ import annotations

import argparse
import json
import sys
import traceback
from collections import defaultdict
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from paper1.datasets import (  # noqa: E402
    RAW_BETTING_DIR,
    RAW_EQUITIES_DIR,
    PortfolioInstance,
    build_betting_slate_instances,
    build_equity_rolling_instances,
    load_football_data_directory,
    load_kenneth_french_49_daily,
    subset_betting_instance_by_matches,
    subset_portfolio_instance,
)
from paper1.experiments import (  # noqa: E402
    ExperimentProblem,
    TopologyTarget,
    benchmark_embedding_frontier,
    extract_raw_qpu_samples,
    greedy_construct_exact_k,
    run_direct_qpu_sampling,
    summarize_postprocessed_samples,
    topology_target_from_sampler,
    solve_experiment_problem,
)
from paper1.formulations import QuboProblem, build_exact_k_portfolio_qubo, solve_qubo_bruteforce  # noqa: E402
from paper1.metrics import (  # noqa: E402
    is_exact_k_feasible,
    project_to_exact_k_feasible,
    regret,
    support_jaccard,
)
from paper1.qpu import get_live_sampler  # noqa: E402
from paper1.results_io import write_json  # noqa: E402
from paper1.sparsify import logical_edge_count  # noqa: E402


IDEAL_TARGETS = (
    TopologyTarget(name="pegasus_m16", topology_family="pegasus", topology_size=16),
    TopologyTarget(name="zephyr_m12", topology_family="zephyr", topology_size=12),
)
DEFAULT_EMBEDDING_SEEDS = (0, 1, 2, 3, 4)
DEFAULT_CHAIN_STRENGTHS = (0.5, 1.0, 2.0)
DEFAULT_PENALTY = 4.0
LOCAL_SEARCH_RESTARTS = 256


def _utc_timestamp() -> str:
    return datetime.now(UTC).replace(microsecond=0).isoformat()


def _json_safe(value: Any) -> Any:
    if isinstance(value, dict):
        return {str(key): _json_safe(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_json_safe(item) for item in value]
    if isinstance(value, Path):
        return str(value)
    if isinstance(value, np.ndarray):
        return _json_safe(value.tolist())
    if isinstance(value, np.generic):
        return _json_safe(value.item())
    if isinstance(value, float):
        if np.isnan(value) or np.isinf(value):
            return None
    return value


def _problem_matrix(instance: PortfolioInstance, risk_aversion: float) -> np.ndarray:
    return (-np.diag(np.asarray(instance.mu, dtype=float))) + (float(risk_aversion) * np.asarray(instance.sigma, dtype=float))


def _objective_problem(instance: PortfolioInstance, risk_aversion: float) -> QuboProblem:
    return QuboProblem(matrix=_problem_matrix(instance, risk_aversion), labels=instance.labels)


def _instance_record(
    instance: PortfolioInstance,
    *,
    risk_aversion: float,
    cardinality: int,
    source_dataset: str,
) -> ExperimentProblem:
    problem = _objective_problem(instance, risk_aversion)
    return ExperimentProblem(
        instance_id=instance.instance_id,
        case_study=instance.case_study,
        sparsifier="penalty_free",
        problem=problem,
        cardinality=cardinality,
        seed=0,
        reference_problem=problem,
        extras={
            "risk_aversion": float(risk_aversion),
            "cardinality": int(cardinality),
            "penalty": 0.0,
            "source_dataset": source_dataset,
            "penalty_free": True,
        },
    )


def _matrix_stats(matrix: np.ndarray) -> dict[str, Any]:
    diag = np.diag(matrix)
    offdiag = np.abs(matrix[np.triu_indices(matrix.shape[0], k=1)])
    nonzero_offdiag = offdiag[offdiag > 0.0]
    return {
        "diag_min": float(diag.min()),
        "diag_max": float(diag.max()),
        "diag_abs_max": float(np.max(np.abs(diag))),
        "offdiag_abs_min_nonzero": None if nonzero_offdiag.size == 0 else float(nonzero_offdiag.min()),
        "offdiag_abs_max_nonzero": None if nonzero_offdiag.size == 0 else float(nonzero_offdiag.max()),
        "matrix_abs_max": float(np.max(np.abs(matrix))),
    }


def _problem_verification(problem: QuboProblem) -> dict[str, Any]:
    matrix = np.asarray(problem.matrix, dtype=float)
    return {
        "shape": [int(matrix.shape[0]), int(matrix.shape[1])],
        "is_square": bool(matrix.ndim == 2 and matrix.shape[0] == matrix.shape[1]),
        "is_symmetric": bool(np.allclose(matrix, matrix.T)),
        "all_finite": bool(np.isfinite(matrix).all()),
        "logical_nodes": int(problem.size),
        "nonzero_offdiag_edges": int(logical_edge_count(problem)),
        "density": float(logical_edge_count(problem) / max(1, (problem.size * (problem.size - 1) // 2))),
        "matrix_stats": _matrix_stats(matrix),
    }


def _betting_block_structure(problem: QuboProblem) -> dict[str, Any]:
    match_ids = [str(label).rsplit(":", 1)[0] for label in (problem.labels or tuple(range(problem.size)))]
    within = 0
    cross = 0
    for left in range(problem.size):
        for right in range(left + 1, problem.size):
            if problem.matrix[left, right] == 0.0:
                continue
            if match_ids[left] == match_ids[right]:
                within += 1
            else:
                cross += 1
    unique_match_counts = defaultdict(int)
    for match_id in match_ids:
        unique_match_counts[match_id] += 1
    return {
        "match_count": int(len(unique_match_counts)),
        "selection_count_per_match_set": sorted(int(value) for value in set(unique_match_counts.values())),
        "within_match_nonzero_edges": int(within),
        "cross_match_nonzero_edges": int(cross),
        "is_block_diagonal_by_match": bool(cross == 0),
    }


def _equity_density_structure(problem: QuboProblem) -> dict[str, Any]:
    complete_edges = problem.size * (problem.size - 1) // 2
    actual_edges = logical_edge_count(problem)
    return {
        "complete_graph_edge_count": int(complete_edges),
        "is_complete_graph": bool(actual_edges == complete_edges),
    }


def _penalized_comparison(
    instance: PortfolioInstance,
    *,
    risk_aversion: float,
    cardinality: int,
    penalty: float,
) -> dict[str, Any]:
    objective = _objective_problem(instance, risk_aversion)
    penalized = build_exact_k_portfolio_qubo(
        instance.mu,
        instance.sigma,
        risk_aversion,
        cardinality,
        penalty,
        labels=instance.labels,
    )
    return {
        "penalty": float(penalty),
        "objective_only_nonzero_offdiag_edges": int(logical_edge_count(objective)),
        "penalized_nonzero_offdiag_edges": int(logical_edge_count(penalized)),
        "objective_only_matrix_stats": _matrix_stats(objective.matrix),
        "penalized_matrix_stats": _matrix_stats(penalized.matrix),
    }


def _candidate_summary(
    problem: QuboProblem,
    sample: np.ndarray,
    *,
    cardinality: int,
    scaling_reference_sample: np.ndarray,
    scaling_reference_energy: float,
    primary_reference_sample: np.ndarray | None,
    primary_reference_energy: float | None,
) -> dict[str, Any]:
    sample = np.asarray(sample, dtype=int)
    energy = float(problem.energy(sample))
    summary = {
        "sample": [int(value) for value in sample.tolist()],
        "sample_sum": int(sample.sum()),
        "exact_k_feasible": bool(is_exact_k_feasible(sample, cardinality)),
        "energy": energy,
        "regret_vs_scaling_reference": float(regret(scaling_reference_energy, energy)),
        "support_jaccard_vs_scaling_reference": float(support_jaccard(sample, scaling_reference_sample)),
    }
    if primary_reference_energy is not None and primary_reference_sample is not None:
        summary["regret_vs_primary_reference"] = float(regret(primary_reference_energy, energy))
        summary["support_jaccard_vs_primary_reference"] = float(support_jaccard(sample, primary_reference_sample))
    else:
        summary["regret_vs_primary_reference"] = None
        summary["support_jaccard_vs_primary_reference"] = None
    return summary


def _reference_bundle(record: ExperimentProblem, *, exact_cutoff: int) -> tuple[dict[str, Any], dict[str, Any]]:
    problem = record.problem
    cardinality = int(record.cardinality or 0)

    greedy_sample = greedy_construct_exact_k(problem, cardinality)
    greedy_energy = float(problem.energy(greedy_sample))

    exact_entry: dict[str, Any] | None = None
    exact_sample: np.ndarray | None = None
    exact_energy: float | None = None
    if problem.size <= exact_cutoff:
        exact = solve_qubo_bruteforce(problem, cardinality)
        exact_sample = np.asarray(exact.sample, dtype=int)
        exact_energy = float(exact.energy)
        exact_entry = {
            "method": "exact_bruteforce",
            "energy": exact_energy,
            "sample": [int(value) for value in exact_sample.tolist()],
            "evaluated": int(exact.evaluated),
            "matches_greedy_reference": bool(np.array_equal(exact_sample, greedy_sample)),
            "greedy_regret_vs_exact": float(regret(exact_energy, greedy_energy)),
        }

    local_record = ExperimentProblem(
        instance_id=record.instance_id,
        case_study=record.case_study,
        sparsifier=record.sparsifier,
        problem=problem,
        cardinality=record.cardinality,
        seed=record.seed,
        reference_problem=problem,
        extras=dict(record.extras),
    )
    local = solve_experiment_problem(
        local_record,
        exact_cutoff=16,
        heuristic_restarts=LOCAL_SEARCH_RESTARTS,
        random_seed=0,
    )
    local_sample = np.asarray(local.sample, dtype=int)
    local_energy = float(local.energy)

    primary_method = "exact_bruteforce" if exact_entry is not None else "greedy_exact_k"
    primary_sample = exact_sample if exact_sample is not None else greedy_sample
    primary_energy = exact_energy if exact_energy is not None else greedy_energy

    references = {
        "primary_reference": {
            "method": primary_method,
            "energy": float(primary_energy),
            "sample": [int(value) for value in primary_sample.tolist()],
        },
        "scaling_reference": {
            "method": "greedy_exact_k",
            "energy": float(greedy_energy),
            "sample": [int(value) for value in greedy_sample.tolist()],
        },
        "exact_reference": exact_entry,
        "local_search_diagnostic": {
            "method": local.solver_method,
            "energy": local_energy,
            "sample": [int(value) for value in local_sample.tolist()],
            "exact": bool(local.exact),
            "evaluated": int(local.evaluated),
            "restarts": int(local.restarts),
            "regret_vs_scaling_reference": float(regret(greedy_energy, local_energy)),
            "support_jaccard_vs_scaling_reference": float(support_jaccard(local_sample, greedy_sample)),
        },
    }
    arrays = {
        "primary_sample": np.asarray(primary_sample, dtype=int),
        "primary_energy": float(primary_energy),
        "scaling_sample": np.asarray(greedy_sample, dtype=int),
        "scaling_energy": float(greedy_energy),
    }
    return references, arrays


def _baseline_bundle(record: ExperimentProblem, references: dict[str, Any]) -> dict[str, Any]:
    problem = record.problem
    cardinality = int(record.cardinality or 0)
    scaling_sample = references["scaling_sample"]
    scaling_energy = float(references["scaling_energy"])
    primary_sample = references["primary_sample"]
    primary_energy = float(references["primary_energy"])

    all_ones = np.ones(problem.size, dtype=int)
    projected = project_to_exact_k_feasible(problem, all_ones, cardinality)
    projected_summary = _candidate_summary(
        problem,
        projected,
        cardinality=cardinality,
        scaling_reference_sample=scaling_sample,
        scaling_reference_energy=scaling_energy,
        primary_reference_sample=primary_sample,
        primary_reference_energy=primary_energy,
    )
    projected_summary["pre_projection_sum"] = int(all_ones.sum())
    projected_summary["projection_verified_exact_k"] = bool(is_exact_k_feasible(projected, cardinality))

    greedy_sample = greedy_construct_exact_k(problem, cardinality)
    greedy_summary = _candidate_summary(
        problem,
        greedy_sample,
        cardinality=cardinality,
        scaling_reference_sample=scaling_sample,
        scaling_reference_energy=scaling_energy,
        primary_reference_sample=primary_sample,
        primary_reference_energy=primary_energy,
    )

    return {
        "all_ones_projection": projected_summary,
        "greedy_construct": greedy_summary,
    }


def _embedding_stats_dict(run) -> dict[str, Any]:
    stats = run.result.stats
    return {
        "seed": stats.seed,
        "embeddable": bool(stats.embeddable),
        "logical_nodes": int(stats.logical_nodes),
        "logical_edges": int(stats.logical_edges),
        "target_nodes": int(stats.target_nodes),
        "target_edges": int(stats.target_edges),
        "physical_qubits": None if stats.physical_qubits is None else int(stats.physical_qubits),
        "qubit_overhead_ratio": None if stats.qubit_overhead_ratio is None else float(stats.qubit_overhead_ratio),
        "mean_chain_length": None if stats.mean_chain_length is None else float(stats.mean_chain_length),
        "max_chain_length": None if stats.max_chain_length is None else int(stats.max_chain_length),
        "chain_length_distribution": [int(value) for value in stats.chain_length_distribution],
        "embedding_time_seconds": float(stats.embedding_time_seconds),
    }


def _choose_best_embedding_runs(runs: list[Any]) -> list[Any]:
    grouped: dict[str, list[Any]] = defaultdict(list)
    for run in runs:
        grouped[run.target.name].append(run)

    selected: list[Any] = []
    for group_runs in grouped.values():
        embeddable_runs = [run for run in group_runs if run.result.stats.embeddable]
        if not embeddable_runs:
            continue
        selected.append(
            min(
                embeddable_runs,
                key=lambda run: (
                    float(run.result.stats.mean_chain_length or float("inf")),
                    float(run.result.stats.qubit_overhead_ratio or float("inf")),
                    float(run.result.stats.embedding_time_seconds),
                    int(run.result.stats.seed) if run.result.stats.seed is not None else -1,
                ),
            )
        )
    return selected


def _ideal_embedding_bundle(
    record: ExperimentProblem,
    *,
    embedding_seeds: tuple[int, ...],
    embedding_tries: int,
) -> tuple[dict[str, Any], list[Any]]:
    runs = benchmark_embedding_frontier(
        [record],
        IDEAL_TARGETS,
        random_seeds=embedding_seeds,
        tries=embedding_tries,
    )
    selected = {run.target.name: _embedding_stats_dict(run) for run in _choose_best_embedding_runs(runs)}
    attempts: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for run in runs:
        attempts[run.target.name].append(_embedding_stats_dict(run))

    summary = {
        "attempts": dict(attempts),
        "selected_best": selected,
        "all_targets_embeddable": bool(all(target.name in selected for target in IDEAL_TARGETS)),
    }
    return summary, runs


def _exception_payload(exc: Exception) -> dict[str, Any]:
    return {
        "type": type(exc).__name__,
        "message": str(exc),
        "traceback": traceback.format_exc(),
    }


def _build_live_targets(
    *,
    pegasus_solver: str,
    zephyr_solver: str,
    request_timeout: float,
    http_retry_total: int,
) -> tuple[list[TopologyTarget], list[Any], dict[str, Any]]:
    targets: list[TopologyTarget] = []
    samplers: list[Any] = []
    status: dict[str, Any] = {}

    requested = {
        "live_pegasus": pegasus_solver,
        "live_zephyr": zephyr_solver,
    }
    for alias, solver_name in requested.items():
        try:
            sampler = get_live_sampler(
                solver={"name__eq": solver_name},
                config_file=str(ROOT / "dwave.conf"),
                cache_home="off",
                request_timeout=request_timeout,
                http_retry_total=http_retry_total,
            )
            samplers.append(sampler)
            target = topology_target_from_sampler(sampler, name=alias)
            targets.append(target)
            status[alias] = {
                "requested_solver_name": solver_name,
                "available": True,
                "actual_solver_name": target.solver_metadata.solver_name,
                "topology_family": target.solver_metadata.topology_family,
                "num_active_qubits": target.solver_metadata.num_active_qubits,
                "num_active_couplers": target.solver_metadata.num_active_couplers,
            }
        except Exception as exc:  # pragma: no cover - exercised in this sandbox
            status[alias] = {
                "requested_solver_name": solver_name,
                "available": False,
                "error": _exception_payload(exc),
            }
    return targets, samplers, status


def _live_qpu_bundle(
    record: ExperimentProblem,
    references_json: dict[str, Any],
    references_arrays: dict[str, Any],
    *,
    pegasus_solver: str,
    zephyr_solver: str,
    reads: int,
    chain_strengths: tuple[float, ...],
    anneal_time: float,
    embedding_seeds: tuple[int, ...],
    embedding_tries: int,
    request_timeout: float,
    http_retry_total: int,
) -> dict[str, Any]:
    result: dict[str, Any] = {
        "attempted": True,
        "reads": int(reads),
        "chain_strengths": [float(value) for value in chain_strengths],
        "anneal_time": float(anneal_time),
        "request_timeout": float(request_timeout),
        "http_retry_total": int(http_retry_total),
        "solver_status": {},
        "live_embedding": {},
        "selected_live_embeddings": {},
        "qpu_runs": [],
    }

    live_targets: list[TopologyTarget] = []
    samplers: list[Any] = []
    try:
        live_targets, samplers, solver_status = _build_live_targets(
            pegasus_solver=pegasus_solver,
            zephyr_solver=zephyr_solver,
            request_timeout=request_timeout,
            http_retry_total=http_retry_total,
        )
        result["solver_status"] = solver_status
        if not live_targets:
            return result

        live_runs = benchmark_embedding_frontier(
            [record],
            live_targets,
            random_seeds=embedding_seeds,
            tries=embedding_tries,
        )
        live_attempts: dict[str, list[dict[str, Any]]] = defaultdict(list)
        for run in live_runs:
            live_attempts[run.target.name].append(_embedding_stats_dict(run))
        result["live_embedding"] = dict(live_attempts)

        selected_runs = _choose_best_embedding_runs(live_runs)
        result["selected_live_embeddings"] = {
            run.target.name: _embedding_stats_dict(run) for run in selected_runs
        }
        if not selected_runs:
            return result

        raw_rows = run_direct_qpu_sampling(
            selected_runs,
            reads=reads,
            chain_strengths=chain_strengths,
            anneal_time=anneal_time,
            exact_reference_cutoff=0,
            phase="penalty_free",
            experiment="penalty_free_live",
            capture_raw_samples=True,
        )

        for row in raw_rows:
            raw_samples, _raw_energies, occurrences, _chain_breaks = extract_raw_qpu_samples(row)
            projected = np.asarray(
                [
                    project_to_exact_k_feasible(record.problem, sample, int(record.cardinality or 0))
                    for sample in raw_samples
                ],
                dtype=int,
            )
            post = summarize_postprocessed_samples(
                record,
                raw_samples,
                occurrences=occurrences,
                reference_problem=record.problem,
                reference_sample=np.asarray(references_arrays["scaling_sample"], dtype=int),
                reference_energy=float(references_arrays["scaling_energy"]),
            )
            best_post_sample = np.asarray(post["best_postprocessed_sample"], dtype=int)
            best_post_summary = _candidate_summary(
                record.problem,
                best_post_sample,
                cardinality=int(record.cardinality or 0),
                scaling_reference_sample=np.asarray(references_arrays["scaling_sample"], dtype=int),
                scaling_reference_energy=float(references_arrays["scaling_energy"]),
                primary_reference_sample=np.asarray(references_arrays["primary_sample"], dtype=int),
                primary_reference_energy=float(references_arrays["primary_energy"]),
            )
            result["qpu_runs"].append(
                {
                    "topology_target": row.extras.get("topology_target"),
                    "solver_name": row.solver.solver_name,
                    "topology_family": row.solver.topology_family,
                    "chain_strength": row.solver.chain_strength,
                    "reads": row.solver.reads,
                    "embedding_physical_qubits": row.extras.get("embedding_physical_qubits"),
                    "embedding_mean_chain_length": row.extras.get("embedding_mean_chain_length"),
                    "embedding_max_chain_length": row.extras.get("embedding_max_chain_length"),
                    "feasible_sample_rate_pre_projection": row.extras.get("feasible_sample_rate"),
                    "mean_chain_break_fraction": row.extras.get("mean_chain_break_fraction"),
                    "num_samples_returned": row.extras.get("num_samples_returned"),
                    "total_occurrences": row.extras.get("total_occurrences"),
                    "raw_best_sample": row.extras.get("best_sample"),
                    "raw_best_energy": row.extras.get("best_sparse_energy"),
                    "postprocessing_verified_all_exact_k": bool(
                        all(is_exact_k_feasible(sample, int(record.cardinality or 0)) for sample in projected)
                    ),
                    "postprocessed_summary": {
                        **post,
                        "best_candidate_summary": best_post_summary,
                    },
                }
            )
    except Exception as exc:  # pragma: no cover - network-dependent
        result["pipeline_error"] = _exception_payload(exc)
    finally:
        for sampler in samplers:
            try:
                sampler.close()
            except Exception:
                pass
    return result


def _load_equity_subset(equity_source: Path) -> tuple[PortfolioInstance, PortfolioInstance]:
    returns = load_kenneth_french_49_daily(equity_source)
    instances = build_equity_rolling_instances(
        returns,
        estimation_days=252,
        rebalance_frequency="M",
    )
    if not instances:
        raise RuntimeError("No equity rolling instances were constructed.")
    base = instances[-1]
    subset = subset_portfolio_instance(base, 24, method="top_abs_signal")
    return base, subset


def _load_betting_subset(betting_source: Path) -> tuple[PortfolioInstance, PortfolioInstance]:
    matches = load_football_data_directory(betting_source)
    instances = build_betting_slate_instances(
        matches,
        window_days=3,
        min_matches=1,
    )
    candidates = [instance for instance in instances if int(instance.metadata["num_matches"]) >= 16]
    if not candidates:
        raise RuntimeError("No betting slate with at least 16 matches was found.")
    base = max(
        candidates,
        key=lambda instance: (
            instance.as_of_date,
            int(instance.metadata["num_matches"]),
            instance.instance_id,
        ),
    )
    subset = subset_betting_instance_by_matches(base, 16, method="top_abs_signal")
    return base, subset


def _investigate_instance(
    *,
    instance: PortfolioInstance,
    base_instance: PortfolioInstance,
    risk_aversion: float,
    cardinality: int,
    penalty: float,
    source_dataset: str,
    exact_cutoff: int,
    embedding_seeds: tuple[int, ...],
    embedding_tries: int,
    pegasus_solver: str,
    zephyr_solver: str,
    reads: int,
    chain_strengths: tuple[float, ...],
    anneal_time: float,
    request_timeout: float,
    http_retry_total: int,
) -> dict[str, Any]:
    record = _instance_record(
        instance,
        risk_aversion=risk_aversion,
        cardinality=cardinality,
        source_dataset=source_dataset,
    )
    problem = record.problem

    references_json, references_arrays = _reference_bundle(record, exact_cutoff=exact_cutoff)
    ideal_embedding, _ideal_runs = _ideal_embedding_bundle(
        record,
        embedding_seeds=embedding_seeds,
        embedding_tries=embedding_tries,
    )
    baselines = _baseline_bundle(record, references_arrays)
    live_qpu = {}
    if ideal_embedding["all_targets_embeddable"]:
        live_qpu = _live_qpu_bundle(
            record,
            references_json,
            references_arrays,
            pegasus_solver=pegasus_solver,
            zephyr_solver=zephyr_solver,
            reads=reads,
            chain_strengths=chain_strengths,
            anneal_time=anneal_time,
            embedding_seeds=embedding_seeds,
            embedding_tries=embedding_tries,
            request_timeout=request_timeout,
            http_retry_total=http_retry_total,
        )
    else:
        live_qpu = {
            "attempted": False,
            "reason": "Ideal topology embedding was not successful on all requested targets.",
        }

    structure = (
        _betting_block_structure(problem)
        if instance.case_study == "betting"
        else _equity_density_structure(problem)
    )
    return {
        "case_study": instance.case_study,
        "base_instance_id": base_instance.instance_id,
        "instance_id": instance.instance_id,
        "as_of_date": str(instance.as_of_date),
        "logical_nodes": int(problem.size),
        "cardinality": int(cardinality),
        "risk_aversion": float(risk_aversion),
        "penalty_used_for_comparison_only": float(penalty),
        "labels_count": int(len(instance.labels)),
        "metadata": {
            "base_num_assets_or_selections": int(len(base_instance.labels)),
            "subset_method": str(instance.metadata.get("subset_method")),
            "subset_indices": [int(value) for value in instance.metadata.get("subset_indices", ())],
        },
        "verification": _problem_verification(problem),
        "structure": structure,
        "penalized_comparison": _penalized_comparison(
            instance,
            risk_aversion=risk_aversion,
            cardinality=cardinality,
            penalty=penalty,
        ),
        "references": references_json,
        "baselines": baselines,
        "ideal_embedding": ideal_embedding,
        "live_qpu": live_qpu,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--equity-source",
        type=Path,
        default=RAW_EQUITIES_DIR / "49_Industry_Portfolios_Daily.zip",
    )
    parser.add_argument(
        "--betting-source",
        type=Path,
        default=RAW_BETTING_DIR,
    )
    parser.add_argument(
        "--output-path",
        type=Path,
        default=Path(__file__).resolve().with_name("penalty_free_results.json"),
    )
    parser.add_argument("--embedding-seeds", type=int, nargs="+", default=list(DEFAULT_EMBEDDING_SEEDS))
    parser.add_argument("--embedding-tries", type=int, default=20)
    parser.add_argument("--reads", type=int, default=1000)
    parser.add_argument("--chain-strengths", type=float, nargs="+", default=list(DEFAULT_CHAIN_STRENGTHS))
    parser.add_argument("--anneal-time", type=float, default=20.0)
    parser.add_argument("--request-timeout", type=float, default=10.0)
    parser.add_argument("--http-retry-total", type=int, default=0)
    parser.add_argument("--equity-risk-aversion", type=float, default=2.0)
    parser.add_argument("--equity-cardinality", type=int, default=8)
    parser.add_argument("--betting-risk-aversion", type=float, default=0.5)
    parser.add_argument("--betting-cardinality", type=int, default=10)
    parser.add_argument("--penalty", type=float, default=DEFAULT_PENALTY)
    parser.add_argument("--equity-exact-cutoff", type=int, default=24)
    parser.add_argument("--pegasus-solver", default="Advantage_system4.1")
    parser.add_argument("--zephyr-solver", default="Advantage2_system1")  # was Advantage2_system1.13 (renamed 2026-04-10)
    args = parser.parse_args()

    equity_base, equity_subset = _load_equity_subset(args.equity_source)
    betting_base, betting_subset = _load_betting_subset(args.betting_source)

    payload = {
        "generated_at": _utc_timestamp(),
        "project_root": str(ROOT),
        "output_path": str(args.output_path),
        "requested_results_path": "results/real_data_full/penalty_free/penalty_free_results.json",
        "actual_results_path": str(args.output_path),
        "note": (
            "This sandbox can only write inside manuscript/, so the artifact lives "
            "under manuscript/results/... instead of the repository-root results/ tree."
        ),
        "config": {
            "embedding_seeds": [int(value) for value in args.embedding_seeds],
            "embedding_tries": int(args.embedding_tries),
            "reads": int(args.reads),
            "chain_strengths": [float(value) for value in args.chain_strengths],
            "anneal_time": float(args.anneal_time),
            "request_timeout": float(args.request_timeout),
            "http_retry_total": int(args.http_retry_total),
            "penalty_for_comparison_only": float(args.penalty),
            "live_solvers": {
                "pegasus": args.pegasus_solver,
                "zephyr": args.zephyr_solver,
            },
        },
        "instances": {
            "equities_n24": _investigate_instance(
                instance=equity_subset,
                base_instance=equity_base,
                risk_aversion=float(args.equity_risk_aversion),
                cardinality=int(args.equity_cardinality),
                penalty=float(args.penalty),
                source_dataset="ff49_daily",
                exact_cutoff=int(args.equity_exact_cutoff),
                embedding_seeds=tuple(int(value) for value in args.embedding_seeds),
                embedding_tries=int(args.embedding_tries),
                pegasus_solver=args.pegasus_solver,
                zephyr_solver=args.zephyr_solver,
                reads=int(args.reads),
                chain_strengths=tuple(float(value) for value in args.chain_strengths),
                anneal_time=float(args.anneal_time),
                request_timeout=float(args.request_timeout),
                http_retry_total=int(args.http_retry_total),
            ),
            "betting_n48": _investigate_instance(
                instance=betting_subset,
                base_instance=betting_base,
                risk_aversion=float(args.betting_risk_aversion),
                cardinality=int(args.betting_cardinality),
                penalty=float(args.penalty),
                source_dataset="football_data_1x2",
                exact_cutoff=0,
                embedding_seeds=tuple(int(value) for value in args.embedding_seeds),
                embedding_tries=int(args.embedding_tries),
                pegasus_solver=args.pegasus_solver,
                zephyr_solver=args.zephyr_solver,
                reads=int(args.reads),
                chain_strengths=tuple(float(value) for value in args.chain_strengths),
                anneal_time=float(args.anneal_time),
                request_timeout=float(args.request_timeout),
                http_retry_total=int(args.http_retry_total),
            ),
        },
    }

    args.output_path.parent.mkdir(parents=True, exist_ok=True)
    write_json(args.output_path, _json_safe(payload))
    print(json.dumps(_json_safe(payload), indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
