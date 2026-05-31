"""Phase-6 experiment runners for preservation, embedding, and QPU studies."""

from __future__ import annotations

from dataclasses import dataclass, field
from math import isfinite
from typing import Any, Iterable, Mapping, Sequence

import numpy as np
import pandas as pd

from paper1.datasets import (
    PortfolioInstance,
    betting_selection_frame_for_instance,
    equity_evaluation_returns_for_instance,
    subset_portfolio_instance,
    subset_portfolio_instance_by_labels,
)
from paper1.embedding import (
    EmbeddingResult,
    benchmark_embedding_on_target,
    build_ideal_topology_graph,
    embedding_reusable,
)
from paper1.formulations import (
    QuboProblem,
    build_exact_k_portfolio_qubo,
    solve_qubo_bruteforce,
    solve_qubo_exact_k_local_search,
)
from paper1.graph_priors import build_betting_prior_graph, build_knn_graph_from_similarity
from paper1.metrics import (
    dense_optimality_gap,
    evaluate_betting_selection,
    evaluate_equity_selection,
    is_exact_k_feasible,
    max_entry_perturbation_bound,
    project_to_exact_k_feasible,
    regret,
    spectral_perturbation_bound,
    support_jaccard,
)
from paper1.qpu import (
    capture_solver_metadata_from_sampler,
    sample_logical_qubo_on_qpu,
    sampler_working_graph,
)
from paper1.results_io import ResultRow, SolverMetadata
from paper1.sparsify import (
    domain_prior_mask_sparsify,
    domain_prior_plus_residual_sparsify,
    logical_edge_count,
    threshold_sparsify,
    top_k_degree_sparsify,
)


@dataclass(frozen=True)
class ExperimentProblem:
    instance_id: str
    case_study: str
    sparsifier: str
    problem: QuboProblem
    cardinality: int | None = None
    seed: int | None = None
    reference_problem: QuboProblem | None = None
    extras: dict[str, Any] = field(default_factory=dict)


@dataclass(frozen=True)
class SparsifierSpec:
    name: str
    params: Mapping[str, Any] = field(default_factory=dict)
    label: str | None = None


@dataclass(frozen=True)
class TopologyTarget:
    name: str
    topology_family: str
    topology_size: int
    target_graph: Any | None = None
    solver_metadata: SolverMetadata = field(default_factory=SolverMetadata)
    sampler: Any | None = None
    zephyr_tile: int = 4
    fabric_only: bool = True


@dataclass(frozen=True)
class EmbeddingRun:
    problem: ExperimentProblem
    target: TopologyTarget
    result: EmbeddingResult


@dataclass(frozen=True)
class SelectionSolveResult:
    sample: np.ndarray
    energy: float
    solver_method: str
    exact: bool
    evaluated: int
    restarts: int


def _canonical_sparsifier_name(name: str) -> str:
    normalized = name.strip().lower().replace(" ", "_").replace("-", "_")
    aliases = {
        "topk": "top_k",
        "domain_prior_plus_residual_edges": "domain_prior_plus_residual",
        "domain_prior_residual": "domain_prior_plus_residual",
        "prior": "domain_prior",
    }
    return aliases.get(normalized, normalized)


def _default_solver_metadata(target: TopologyTarget) -> SolverMetadata:
    metadata = target.solver_metadata
    if metadata.topology_family is not None:
        return metadata
    return SolverMetadata(topology_family=target.topology_family)


def _make_run_id(*parts: object) -> str:
    tokens = [str(part).strip().replace(" ", "-") for part in parts if part is not None and str(part).strip()]
    return ":".join(tokens)


def _plain_scalar(value: Any) -> Any:
    return value.item() if isinstance(value, np.generic) else value


def _problem_config_tag(record: "ExperimentProblem") -> str:
    tokens: list[str] = []
    if record.cardinality is not None:
        tokens.append(f"k{record.cardinality}")
    risk_aversion = record.extras.get("risk_aversion")
    if risk_aversion is not None:
        tokens.append(f"l{float(risk_aversion):g}")
    penalty = record.extras.get("penalty")
    if penalty is not None:
        tokens.append(f"p{float(penalty):g}")
    return "_".join(tokens)


def _sparsifier_param_tag(record: "ExperimentProblem") -> str:
    """Build a short suffix from sparsifier parameters for run_id uniqueness."""
    extras = record.extras
    if "tau_quantile" in extras:
        return f"q{extras['tau_quantile']:.2f}"
    if "tau" in extras:
        return f"t{extras['tau']:.4g}"
    if "degree_cap" in extras:
        return f"d{extras['degree_cap']}"
    if "residual_edges" in extras:
        return f"r{extras['residual_edges']}"
    if "prior_edge_count" in extras:
        return f"pe{extras['prior_edge_count']}"
    return ""


def _finite_or_none(value: float) -> float | None:
    return float(value) if isfinite(value) else None


def _resolve_target_graph(target: TopologyTarget):
    if target.target_graph is not None:
        return target.target_graph
    if target.sampler is not None:
        return sampler_working_graph(target.sampler)
    return build_ideal_topology_graph(
        target.topology_family,
        target.topology_size,
        zephyr_tile=target.zephyr_tile,
        fabric_only=target.fabric_only,
    )


def _sample_matrix(problem: QuboProblem) -> np.ndarray:
    return np.triu(np.abs(problem.matrix) > 0.0, k=1)


def _embedding_structure_key(problem: QuboProblem) -> tuple[int, tuple[int, ...]]:
    support = np.triu(np.abs(problem.matrix) > 0.0, k=1)
    return int(problem.size), tuple(int(index) for index in np.flatnonzero(support))


def _summarize_params(params: Mapping[str, Any]) -> dict[str, Any]:
    summarized: dict[str, Any] = {}
    for key, value in params.items():
        if key == "prior_mask" and value is not None:
            mask = np.asarray(value, dtype=bool)
            summarized["prior_edge_count"] = int(np.count_nonzero(np.triu(mask, k=1)))
            continue
        if key == "importance_matrix" and value is not None:
            matrix = np.asarray(value, dtype=float)
            summarized["importance_nonzero_edges"] = int(np.count_nonzero(np.triu(np.abs(matrix) > 0.0, k=1)))
            continue
        if isinstance(value, np.generic):
            summarized[key] = value.item()
            continue
        summarized[key] = value
    return summarized


def _threshold_candidates(problem: QuboProblem) -> list[float]:
    values = sorted(
        {
            float(abs(problem.matrix[left, right]))
            for left in range(problem.size)
            for right in range(left + 1, problem.size)
            if problem.matrix[left, right] != 0.0
        }
    )
    return [float("inf"), *values, 0.0]


def _budget_key(actual_edges: int, target_edges: int) -> tuple[int, int, int]:
    if actual_edges <= target_edges:
        return (0, target_edges - actual_edges, -actual_edges)
    return (1, actual_edges - target_edges, actual_edges)


def problem_record_from_instance(
    instance: PortfolioInstance,
    *,
    risk_aversion: float,
    cardinality: int,
    penalty: float,
    sparsifier: str = "dense",
    seed: int | None = None,
    reference_problem: QuboProblem | None = None,
    extras: Mapping[str, Any] | None = None,
) -> ExperimentProblem:
    metadata = dict(instance.metadata)
    metadata.update(
        {
            "risk_aversion": float(risk_aversion),
            "cardinality": int(cardinality),
            "penalty": float(penalty),
        }
    )
    if extras is not None:
        metadata.update(dict(extras))
    return ExperimentProblem(
        instance_id=instance.instance_id,
        case_study=instance.case_study,
        sparsifier=sparsifier,
        problem=build_exact_k_portfolio_qubo(
            instance.mu,
            instance.sigma,
            risk_aversion,
            cardinality,
            penalty,
            labels=instance.labels,
        ),
        cardinality=cardinality,
        seed=seed,
        reference_problem=reference_problem,
        extras=metadata,
    )


def experiment_problem_key(record: ExperimentProblem | ResultRow) -> tuple[Any, ...]:
    if isinstance(record, ResultRow):
        extras = dict(record.extras)
        logical_nodes = int(record.logical_nodes)
        logical_edges = int(record.logical_edges)
        cardinality = extras.get("cardinality")
        instance_id = record.instance_id
        sparsifier = record.sparsifier
    else:
        extras = dict(record.extras)
        logical_nodes = int(record.problem.size)
        logical_edges = int(logical_edge_count(record.problem))
        cardinality = record.cardinality if record.cardinality is not None else extras.get("cardinality")
        instance_id = record.instance_id
        sparsifier = record.sparsifier

    return (
        instance_id,
        sparsifier,
        logical_nodes,
        logical_edges,
        _plain_scalar(cardinality),
        _plain_scalar(extras.get("risk_aversion")),
        _plain_scalar(extras.get("penalty")),
        _plain_scalar(extras.get("tau_quantile")),
        _plain_scalar(extras.get("tau")),
        _plain_scalar(extras.get("degree_cap")),
        _plain_scalar(extras.get("residual_edges")),
        _plain_scalar(extras.get("prior_edge_count")),
    )


def correlation_from_covariance(covariance: np.ndarray) -> np.ndarray:
    """Convert a covariance matrix to a correlation matrix."""
    sigma = np.asarray(covariance, dtype=float)
    scale = np.sqrt(np.clip(np.diag(sigma), a_min=0.0, a_max=None))
    denom = np.outer(scale, scale)
    correlation = np.divide(sigma, denom, out=np.zeros_like(sigma, dtype=float), where=denom > 0.0)
    np.fill_diagonal(correlation, 1.0)
    return correlation


def build_equity_prior_mask_from_instance(
    instance: PortfolioInstance,
    *,
    neighbor_count: int = 2,
    absolute: bool = True,
    min_correlation: float = 0.0,
) -> np.ndarray:
    sigma = np.asarray(instance.sigma, dtype=float)
    if sigma.ndim != 2 or sigma.shape[0] != sigma.shape[1]:
        raise ValueError("instance.sigma must be a square covariance matrix.")
    correlation = correlation_from_covariance(sigma)
    return build_knn_graph_from_similarity(
        correlation,
        neighbor_count=neighbor_count,
        absolute=absolute,
        min_similarity=min_correlation,
    )


def build_betting_prior_mask_from_instance(instance: PortfolioInstance) -> np.ndarray:
    match_ids = [str(label).rsplit(":", 1)[0] for label in instance.labels]
    return build_betting_prior_graph(match_ids)


def threshold_value_from_quantile(problem: QuboProblem, quantile: float) -> float:
    if not 0.0 <= quantile <= 1.0:
        raise ValueError("quantile must lie in [0, 1].")
    weights = np.abs(problem.matrix[np.triu_indices(problem.size, k=1)])
    weights = weights[weights > 0.0]
    if weights.size == 0:
        return float("inf")
    return float(np.quantile(weights, quantile))


def build_sparsifier_grid(
    dense_record: ExperimentProblem,
    *,
    prior_mask: Sequence[Sequence[bool]] | np.ndarray,
    threshold_quantiles: Sequence[float] = (0.5, 0.75, 0.9),
    top_k_grid: Sequence[int] = (1, 2, 3),
    residual_edges_grid: Sequence[int] = (2, 4, 8),
    importance_matrix: Sequence[Sequence[float]] | np.ndarray | None = None,
) -> list[SparsifierSpec]:
    specs: list[SparsifierSpec] = []
    seen_thresholds: set[float] = set()
    for quantile in threshold_quantiles:
        tau = threshold_value_from_quantile(dense_record.problem, quantile)
        if tau in seen_thresholds:
            continue
        seen_thresholds.add(tau)
        specs.append(SparsifierSpec("threshold", {"tau": tau, "tau_quantile": float(quantile)}))

    for degree_cap in top_k_grid:
        specs.append(SparsifierSpec("top_k", {"degree_cap": int(degree_cap)}))

    specs.append(SparsifierSpec("domain_prior", {"prior_mask": prior_mask}))
    for residual_edges in residual_edges_grid:
        specs.append(
            SparsifierSpec(
                "domain_prior_plus_residual",
                {
                    "prior_mask": prior_mask,
                    "residual_edges": int(residual_edges),
                    "importance_matrix": importance_matrix,
                },
            )
        )
    return specs


def topology_target_from_sampler(sampler, *, name: str | None = None) -> TopologyTarget:
    metadata = capture_solver_metadata_from_sampler(sampler)
    graph = sampler_working_graph(sampler)
    topology_size = metadata.num_active_qubits or graph.number_of_nodes()
    target_name = name or metadata.solver_name or metadata.graph_id or "working_graph"
    topology_family = metadata.topology_family or "working_graph"
    return TopologyTarget(
        name=target_name,
        topology_family=topology_family,
        topology_size=int(topology_size),
        target_graph=graph,
        solver_metadata=metadata,
        sampler=sampler,
    )


def solve_experiment_problem(
    record: ExperimentProblem,
    *,
    exact_cutoff: int = 16,
    heuristic_restarts: int = 64,
    random_seed: int | None = None,
) -> SelectionSolveResult:
    if record.cardinality is None:
        raise ValueError("record.cardinality is required for exact-K experiment solves.")
    if exact_cutoff < 0:
        raise ValueError("exact_cutoff must be non-negative.")

    seed = record.seed if random_seed is None else random_seed
    if record.problem.size <= exact_cutoff:
        result = solve_qubo_bruteforce(record.problem, record.cardinality)
        return SelectionSolveResult(
            sample=result.sample,
            energy=float(result.energy),
            solver_method="bruteforce",
            exact=True,
            evaluated=int(result.evaluated),
            restarts=1,
        )

    result = solve_qubo_exact_k_local_search(
        record.problem,
        record.cardinality,
        restarts=heuristic_restarts,
        random_seed=seed,
    )
    return SelectionSolveResult(
        sample=result.sample,
        energy=float(result.energy),
        solver_method="local_search",
        exact=False,
        evaluated=int(result.evaluated),
        restarts=int(result.restarts),
    )


def sparsify_record(dense_record: ExperimentProblem, spec: SparsifierSpec) -> ExperimentProblem:
    canonical = _canonical_sparsifier_name(spec.name)
    params = dict(spec.params)

    if canonical == "threshold":
        if "tau" not in params:
            raise ValueError("threshold sparsifier requires tau.")
        sparse_problem = threshold_sparsify(dense_record.problem, float(params["tau"]))
    elif canonical == "top_k":
        degree_cap = params.get("degree_cap", params.get("top_k"))
        if degree_cap is None:
            raise ValueError("top_k sparsifier requires degree_cap.")
        sparse_problem = top_k_degree_sparsify(dense_record.problem, int(degree_cap))
        params = {**params, "degree_cap": int(degree_cap)}
    elif canonical == "domain_prior":
        prior_mask = params.get("prior_mask")
        if prior_mask is None:
            raise ValueError("domain_prior sparsifier requires prior_mask.")
        sparse_problem = domain_prior_mask_sparsify(dense_record.problem, prior_mask)
    elif canonical == "domain_prior_plus_residual":
        prior_mask = params.get("prior_mask")
        residual_edges = params.get("residual_edges")
        if prior_mask is None or residual_edges is None:
            raise ValueError("domain_prior_plus_residual requires prior_mask and residual_edges.")
        sparse_problem = domain_prior_plus_residual_sparsify(
            dense_record.problem,
            prior_mask,
            int(residual_edges),
            importance_matrix=params.get("importance_matrix"),
        )
        params = {**params, "residual_edges": int(residual_edges)}
    else:
        raise ValueError(f"Unsupported sparsifier: {spec.name}")

    extras = dict(dense_record.extras)
    extras.update(_summarize_params(params))
    return ExperimentProblem(
        instance_id=dense_record.instance_id,
        case_study=dense_record.case_study,
        sparsifier=spec.label or canonical,
        problem=sparse_problem,
        cardinality=dense_record.cardinality,
        seed=dense_record.seed,
        reference_problem=dense_record.problem,
        extras=extras,
    )


def sparsifier_spec_from_result_row(
    row: ResultRow,
    *,
    prior_mask: Sequence[Sequence[bool]] | np.ndarray | None = None,
    importance_matrix: Sequence[Sequence[float]] | np.ndarray | None = None,
) -> SparsifierSpec | None:
    if row.sparsifier == "dense":
        return None
    if row.sparsifier == "threshold":
        params = {"tau": float(row.extras["tau"])}
        if row.extras.get("tau_quantile") is not None:
            params["tau_quantile"] = float(row.extras["tau_quantile"])
        return SparsifierSpec("threshold", params)
    if row.sparsifier == "top_k":
        return SparsifierSpec("top_k", {"degree_cap": int(row.extras["degree_cap"])})
    if row.sparsifier == "domain_prior":
        if prior_mask is None:
            raise ValueError("prior_mask is required for domain_prior reconstruction.")
        return SparsifierSpec("domain_prior", {"prior_mask": prior_mask})
    if row.sparsifier == "domain_prior_plus_residual":
        if prior_mask is None:
            raise ValueError("prior_mask is required for domain_prior_plus_residual reconstruction.")
        return SparsifierSpec(
            "domain_prior_plus_residual",
            {
                "prior_mask": prior_mask,
                "residual_edges": int(row.extras["residual_edges"]),
                "importance_matrix": importance_matrix,
            },
        )
    raise ValueError(f"Unsupported sparsifier row: {row.sparsifier}")


def match_sparsifier_to_edge_budget(
    dense_problem: QuboProblem,
    name: str,
    *,
    target_edge_count: int,
    prior_mask: Sequence[Sequence[bool]] | np.ndarray | None = None,
    importance_matrix: Sequence[Sequence[float]] | np.ndarray | None = None,
) -> tuple[QuboProblem, dict[str, Any]]:
    if target_edge_count < 0:
        raise ValueError("target_edge_count must be non-negative.")

    canonical = _canonical_sparsifier_name(name)
    if canonical == "threshold":
        best_problem: QuboProblem | None = None
        best_tau: float | None = None
        best_key: tuple[int, int, int] | None = None
        for tau in _threshold_candidates(dense_problem):
            candidate = threshold_sparsify(dense_problem, tau)
            actual_edges = logical_edge_count(candidate)
            key = _budget_key(actual_edges, target_edge_count)
            if best_key is None or key < best_key:
                best_problem = candidate
                best_tau = float(tau)
                best_key = key
        if best_problem is None or best_tau is None:
            raise ValueError("No threshold candidate was generated.")
        return best_problem, {
            "tau": best_tau,
            "target_edge_count": int(target_edge_count),
            "matched_edge_gap": int(logical_edge_count(best_problem) - target_edge_count),
        }

    if canonical == "top_k":
        best_problem = None
        best_degree_cap: int | None = None
        best_key = None
        for degree_cap in range(max(0, dense_problem.size - 1) + 1):
            candidate = top_k_degree_sparsify(dense_problem, degree_cap)
            actual_edges = logical_edge_count(candidate)
            key = _budget_key(actual_edges, target_edge_count)
            if best_key is None or key < best_key:
                best_problem = candidate
                best_degree_cap = degree_cap
                best_key = key
        if best_problem is None or best_degree_cap is None:
            raise ValueError("No top-k candidate was generated.")
        return best_problem, {
            "degree_cap": int(best_degree_cap),
            "target_edge_count": int(target_edge_count),
            "matched_edge_gap": int(logical_edge_count(best_problem) - target_edge_count),
        }

    if canonical == "domain_prior":
        if prior_mask is None:
            raise ValueError("domain_prior requires prior_mask.")
        sparse_problem = domain_prior_mask_sparsify(dense_problem, prior_mask)
        return sparse_problem, {
            "target_edge_count": int(target_edge_count),
            "matched_edge_gap": int(logical_edge_count(sparse_problem) - target_edge_count),
        }

    if canonical == "domain_prior_plus_residual":
        if prior_mask is None:
            raise ValueError("domain_prior_plus_residual requires prior_mask.")
        base_problem = domain_prior_mask_sparsify(dense_problem, prior_mask)
        base_edges = logical_edge_count(base_problem)
        residual_edges = max(0, int(target_edge_count) - int(base_edges))
        sparse_problem = domain_prior_plus_residual_sparsify(
            dense_problem,
            prior_mask,
            residual_edges,
            importance_matrix=importance_matrix,
        )
        return sparse_problem, {
            "residual_edges": residual_edges,
            "target_edge_count": int(target_edge_count),
            "matched_edge_gap": int(logical_edge_count(sparse_problem) - target_edge_count),
        }

    raise ValueError(f"Unsupported sparsifier for edge-budget matching: {name}")


def _evaluate_sparse_records(
    dense_record: ExperimentProblem,
    sparse_records: Sequence[ExperimentProblem],
    *,
    phase: str,
    experiment: str,
    exact_cutoff: int = 16,
    heuristic_restarts: int = 64,
) -> list[ResultRow]:
    if dense_record.cardinality is None:
        raise ValueError("dense_record.cardinality is required for exact preservation experiments.")

    dense_best = solve_experiment_problem(
        dense_record,
        exact_cutoff=exact_cutoff,
        heuristic_restarts=heuristic_restarts,
    )
    gap_value = None
    if dense_best.exact:
        gap_value = _finite_or_none(dense_optimality_gap(dense_record.problem, dense_record.cardinality))

    rows: list[ResultRow] = []
    for record in sparse_records:
        sparse_best = solve_experiment_problem(
            record,
            exact_cutoff=exact_cutoff,
            heuristic_restarts=heuristic_restarts,
        )
        dense_energy_of_sparse = float(dense_record.problem.energy(sparse_best.sample))
        sparse_energy = float(sparse_best.energy)
        row_extras = dict(record.extras)
        row_extras.update(
            {
                "dense_reference_optimum_energy": float(dense_best.energy),
                "dense_reference_sparse_solution_energy": dense_energy_of_sparse,
                "dense_optimality_gap": gap_value,
                "spectral_perturbation_bound": float(
                    spectral_perturbation_bound(dense_record.problem, record.problem, dense_record.cardinality)
                ),
                "max_entry_perturbation_bound": float(
                    max_entry_perturbation_bound(dense_record.problem, record.problem, dense_record.cardinality)
                ),
                "optimizer_preserved": (
                    bool(np.array_equal(dense_best.sample, sparse_best.sample)) if dense_best.exact and sparse_best.exact else None
                ),
                "solution_match": bool(np.array_equal(dense_best.sample, sparse_best.sample)),
                "dense_solver_method": dense_best.solver_method,
                "dense_solver_exact": dense_best.exact,
                "dense_solver_evaluated": dense_best.evaluated,
                "dense_solver_restarts": dense_best.restarts,
                "sparse_solver_method": sparse_best.solver_method,
                "sparse_solver_exact": sparse_best.exact,
                "sparse_solver_evaluated": sparse_best.evaluated,
                "sparse_solver_restarts": sparse_best.restarts,
                "dense_solution": [int(value) for value in dense_best.sample.tolist()],
                "sparse_solution": [int(value) for value in sparse_best.sample.tolist()],
            }
        )
        rows.append(
            ResultRow(
                run_id=_make_run_id(
                    phase,
                    experiment,
                    record.instance_id,
                    _problem_config_tag(record),
                    record.sparsifier,
                    _sparsifier_param_tag(record),
                    record.seed,
                ),
                phase=phase,
                experiment=experiment,
                case_study=record.case_study,
                instance_id=record.instance_id,
                sparsifier=record.sparsifier,
                logical_nodes=record.problem.size,
                logical_edges=logical_edge_count(record.problem),
                dense_energy=dense_energy_of_sparse,
                sparse_energy=sparse_energy,
                regret=regret(float(dense_best.energy), dense_energy_of_sparse),
                support_jaccard=support_jaccard(dense_best.sample, sparse_best.sample),
                feasible=is_exact_k_feasible(sparse_best.sample, dense_record.cardinality),
                seed=record.seed,
                extras=row_extras,
            )
        )
    return rows


def run_dense_vs_sparse_preservation(
    dense_record: ExperimentProblem,
    *,
    sparsifier_specs: Sequence[SparsifierSpec],
    phase: str = "phase6",
    experiment: str = "E1",
    exact_cutoff: int = 16,
    heuristic_restarts: int = 64,
) -> list[ResultRow]:
    sparse_records = [sparsify_record(dense_record, spec) for spec in sparsifier_specs]
    return _evaluate_sparse_records(
        dense_record,
        sparse_records,
        phase=phase,
        experiment=experiment,
        exact_cutoff=exact_cutoff,
        heuristic_restarts=heuristic_restarts,
    )


def benchmark_embedding_frontier(
    problems: Sequence[ExperimentProblem],
    targets: Sequence[TopologyTarget],
    *,
    random_seeds: Sequence[int | None] = (0,),
    tries: int = 10,
    timeout: float | None = None,
) -> list[EmbeddingRun]:
    runs: list[EmbeddingRun] = []
    resolved_targets = [(target, _resolve_target_graph(target)) for target in targets]
    embedding_cache: dict[tuple[tuple[int, tuple[int, ...]], int, int | None], EmbeddingResult] = {}

    for problem in problems:
        logical_problem = QuboProblem(matrix=np.asarray(problem.problem.matrix, dtype=float))
        problem_key = _embedding_structure_key(logical_problem)
        for target_index, (target, target_graph) in enumerate(resolved_targets):
            for seed in random_seeds:
                cache_key = (problem_key, target_index, seed)
                result = embedding_cache.get(cache_key)
                if result is None:
                    result = benchmark_embedding_on_target(
                        logical_problem,
                        target_graph,
                        topology_family=target.topology_family,
                        topology_size=target.topology_size,
                        random_seed=seed,
                        tries=tries,
                        timeout=timeout,
                    )
                    embedding_cache[cache_key] = result
                runs.append(EmbeddingRun(problem=problem, target=target, result=result))
    return runs


def embedding_runs_to_rows(
    runs: Sequence[EmbeddingRun],
    *,
    phase: str = "phase6",
    experiment: str = "E2",
) -> list[ResultRow]:
    rows: list[ResultRow] = []
    for run in runs:
        stats = run.result.stats
        row_extras = dict(run.problem.extras)
        row_extras.update(
            {
                "topology_target": run.target.name,
                "embeddable": bool(stats.embeddable),
                "embedding_time_seconds": float(stats.embedding_time_seconds),
                "target_nodes": int(stats.target_nodes),
                "target_edges": int(stats.target_edges),
                "physical_qubits": int(stats.physical_qubits) if stats.physical_qubits is not None else None,
                "qubit_overhead_ratio": float(stats.qubit_overhead_ratio) if stats.qubit_overhead_ratio is not None else None,
                "mean_chain_length": float(stats.mean_chain_length) if stats.mean_chain_length is not None else None,
                "max_chain_length": int(stats.max_chain_length) if stats.max_chain_length is not None else None,
                "chain_length_distribution": [int(value) for value in stats.chain_length_distribution],
            }
        )
        rows.append(
            ResultRow(
                run_id=_make_run_id(
                    phase,
                    experiment,
                    run.problem.instance_id,
                    _problem_config_tag(run.problem),
                    run.problem.sparsifier,
                    _sparsifier_param_tag(run.problem),
                    run.target.name,
                    stats.seed,
                ),
                phase=phase,
                experiment=experiment,
                case_study=run.problem.case_study,
                instance_id=run.problem.instance_id,
                sparsifier=run.problem.sparsifier,
                logical_nodes=run.problem.problem.size,
                logical_edges=logical_edge_count(run.problem.problem),
                seed=stats.seed,
                solver=_default_solver_metadata(run.target),
                extras=row_extras,
            )
        )
    return rows


def run_embedding_frontier(
    problems: Sequence[ExperimentProblem],
    targets: Sequence[TopologyTarget],
    *,
    random_seeds: Sequence[int | None] = (0,),
    tries: int = 10,
    timeout: float | None = None,
    phase: str = "phase6",
    experiment: str = "E2",
) -> list[ResultRow]:
    runs = benchmark_embedding_frontier(
        problems,
        targets,
        random_seeds=random_seeds,
        tries=tries,
        timeout=timeout,
    )
    return embedding_runs_to_rows(runs, phase=phase, experiment=experiment)


def _sampleset_to_vectors(sampleset, size: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    variables = list(getattr(sampleset, "variables", list(range(size))))
    samples = np.asarray(sampleset.record.sample, dtype=int)
    energies = np.asarray(sampleset.record.energy, dtype=float)
    if "num_occurrences" in sampleset.record.dtype.names:
        occurrences = np.asarray(sampleset.record.num_occurrences, dtype=int)
    else:
        occurrences = np.ones(len(samples), dtype=int)

    vectors = np.zeros((len(samples), size), dtype=int)
    for column, variable in enumerate(variables):
        if not isinstance(variable, int) or not 0 <= variable < size:
            raise ValueError("SampleSet variables must be integer indices aligned with the QUBO dimension.")
        vectors[:, variable] = samples[:, column]
    return vectors, energies, occurrences


def _weighted_mean(values: np.ndarray | None, weights: np.ndarray) -> float | None:
    if values is None or len(values) == 0:
        return None
    return float(np.average(values, weights=weights))


def extract_raw_qpu_samples(
    row: ResultRow,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray | None]:
    raw_samples = row.extras.get("raw_samples")
    raw_energies = row.extras.get("raw_energies")
    raw_occurrences = row.extras.get("raw_occurrences")
    raw_chain_breaks = row.extras.get("raw_chain_break_fractions")

    if raw_samples is None or raw_energies is None or raw_occurrences is None:
        raise ValueError("row does not include captured raw QPU samples.")

    samples = np.asarray(raw_samples, dtype=int)
    energies = np.asarray(raw_energies, dtype=float)
    occurrences = np.asarray(raw_occurrences, dtype=int)
    if samples.ndim != 2:
        raise ValueError("raw_samples must be a 2D array-like payload.")
    if len(samples) != len(energies) or len(samples) != len(occurrences):
        raise ValueError("raw sample payload lengths must match.")

    chain_breaks = None if raw_chain_breaks is None else np.asarray(raw_chain_breaks, dtype=float)
    if chain_breaks is not None and len(chain_breaks) != len(samples):
        raise ValueError("raw_chain_break_fractions must align with raw_samples.")
    return samples, energies, occurrences, chain_breaks


def summarize_postprocessed_samples(
    problem: ExperimentProblem,
    sample_vectors: np.ndarray,
    *,
    occurrences: np.ndarray | None = None,
    reference_problem: QuboProblem | None = None,
    reference_sample: np.ndarray | None = None,
    reference_energy: float | None = None,
) -> dict[str, Any]:
    if problem.cardinality is None:
        raise ValueError("problem.cardinality is required for exact-K post-processing.")

    samples = np.asarray(sample_vectors, dtype=int)
    if samples.ndim != 2 or samples.shape[1] != problem.problem.size:
        raise ValueError("sample_vectors must be a 2D array with one column per QUBO variable.")
    weights = np.ones(len(samples), dtype=int) if occurrences is None else np.asarray(occurrences, dtype=int)
    if len(weights) != len(samples):
        raise ValueError("occurrences must align with sample_vectors.")

    projected = np.asarray(
        [project_to_exact_k_feasible(problem.problem, sample, problem.cardinality) for sample in samples],
        dtype=int,
    )
    sparse_energies = np.asarray([problem.problem.energy(sample) for sample in projected], dtype=float)
    if reference_problem is not None:
        reference_energies = np.asarray([reference_problem.energy(sample) for sample in projected], dtype=float)
        ranking_energies = reference_energies
    else:
        reference_energies = None
        ranking_energies = sparse_energies

    best_index = int(np.argmin(ranking_energies))
    best_sample = projected[best_index]
    objective_best_energy = float(ranking_energies[best_index])

    return {
        "postprocessed_feasible_rate": 1.0,
        "postprocessed_sample_diversity": float(len({tuple(sample.tolist()) for sample in projected}) / int(weights.sum())),
        "best_postprocessed_sample": [int(value) for value in best_sample.tolist()],
        "best_postprocessed_sample_sum": int(best_sample.sum()),
        "best_postprocessed_sparse_energy": float(sparse_energies[best_index]),
        "best_postprocessed_reference_energy": (
            float(reference_energies[best_index]) if reference_energies is not None else None
        ),
        "offline_reference_energy": float(reference_energy) if reference_energy is not None else None,
        "postprocessed_regret": (
            regret(float(reference_energy), objective_best_energy) if reference_energy is not None else None
        ),
        "postprocessed_support_jaccard": (
            support_jaccard(best_sample, reference_sample) if reference_sample is not None else None
        ),
        "postprocessed_exact_hit_reference": (
            bool(np.array_equal(best_sample, np.asarray(reference_sample, dtype=int)))
            if reference_sample is not None
            else None
        ),
    }


def run_direct_qpu_sampling(
    embedding_runs: Sequence[EmbeddingRun],
    *,
    reads: int = 1000,
    chain_strengths: Sequence[float | None] = (None,),
    anneal_time: float | None = None,
    exact_reference_cutoff: int = 16,
    phase: str = "phase6",
    experiment: str = "E3",
    capture_raw_samples: bool = False,
) -> list[ResultRow]:
    rows: list[ResultRow] = []
    for run in embedding_runs:
        if not run.result.stats.embeddable:
            continue
        sampler = run.target.sampler
        if sampler is None:
            raise ValueError("Embedding runs for direct-QPU sampling require target.sampler.")

        exact_sparse = None
        exact_reference = None
        if run.problem.cardinality is not None and run.problem.problem.size <= exact_reference_cutoff:
            exact_sparse = solve_qubo_bruteforce(run.problem.problem, run.problem.cardinality)
            if run.problem.reference_problem is not None:
                exact_reference = solve_qubo_bruteforce(run.problem.reference_problem, run.problem.cardinality)

        for chain_strength in chain_strengths:
            sample_result = sample_logical_qubo_on_qpu(
                run.problem.problem,
                run.result.embedding,
                sampler=sampler,
                reads=reads,
                chain_strength=chain_strength,
                anneal_time=anneal_time,
            )
            vectors, energies, occurrences = _sampleset_to_vectors(sample_result.sampleset, run.problem.problem.size)
            total_occurrences = int(occurrences.sum())
            best_index = int(np.argmin(energies))
            best_sample = vectors[best_index]
            best_sparse_energy = float(energies[best_index])
            best_reference_energy = (
                float(run.problem.reference_problem.energy(best_sample)) if run.problem.reference_problem is not None else None
            )
            chain_break_values = None
            if "chain_break_fraction" in sample_result.sampleset.record.dtype.names:
                chain_break_values = np.asarray(sample_result.sampleset.record.chain_break_fraction, dtype=float)

            feasible_rate = None
            best_feasible = None
            if run.problem.cardinality is not None:
                feasible_mask = np.array(
                    [is_exact_k_feasible(sample, run.problem.cardinality) for sample in vectors],
                    dtype=float,
                )
                feasible_rate = float(np.average(feasible_mask, weights=occurrences))
                best_feasible = bool(is_exact_k_feasible(best_sample, run.problem.cardinality))

            exact_hit_sparse = bool(exact_sparse is not None and np.array_equal(best_sample, exact_sparse.sample))
            exact_hit_reference = bool(
                exact_reference is not None and np.array_equal(best_sample, exact_reference.sample)
            )
            row_extras = dict(run.problem.extras)
            row_extras.update(
                {
                    "topology_target": run.target.name,
                    "embedding_physical_qubits": run.result.stats.physical_qubits,
                    "embedding_mean_chain_length": run.result.stats.mean_chain_length,
                    "embedding_max_chain_length": run.result.stats.max_chain_length,
                    "best_sample": [int(value) for value in best_sample.tolist()],
                    "best_sparse_energy": best_sparse_energy,
                    "best_reference_energy": best_reference_energy,
                    "exact_sparse_optimum_energy": float(exact_sparse.energy) if exact_sparse is not None else None,
                    "exact_reference_optimum_energy": float(exact_reference.energy) if exact_reference is not None else None,
                    "exact_hit_sparse": exact_hit_sparse,
                    "exact_hit_reference": exact_hit_reference,
                    "feasible_sample_rate": feasible_rate,
                    "sample_diversity": float(len({tuple(sample.tolist()) for sample in vectors}) / total_occurrences),
                    "mean_chain_break_fraction": _weighted_mean(chain_break_values, occurrences),
                    "num_samples_returned": int(len(vectors)),
                    "total_occurrences": total_occurrences,
                }
            )
            if capture_raw_samples:
                row_extras["raw_samples"] = [[int(value) for value in sample.tolist()] for sample in vectors]
                row_extras["raw_energies"] = [float(value) for value in energies.tolist()]
                row_extras["raw_occurrences"] = [int(value) for value in occurrences.tolist()]
                row_extras["raw_chain_break_fractions"] = (
                    None if chain_break_values is None else [float(value) for value in chain_break_values.tolist()]
                )
            if exact_reference is not None and best_reference_energy is not None:
                regret_value = regret(float(exact_reference.energy), best_reference_energy)
            elif exact_sparse is not None:
                regret_value = regret(float(exact_sparse.energy), best_sparse_energy)
            else:
                regret_value = None

            rows.append(
                ResultRow(
                run_id=_make_run_id(
                    phase,
                    experiment,
                    run.problem.instance_id,
                    _problem_config_tag(run.problem),
                    run.problem.sparsifier,
                    _sparsifier_param_tag(run.problem),
                    run.target.name,
                    chain_strength,
                ),
                    phase=phase,
                    experiment=experiment,
                    case_study=run.problem.case_study,
                    instance_id=run.problem.instance_id,
                    sparsifier=run.problem.sparsifier,
                    logical_nodes=run.problem.problem.size,
                    logical_edges=logical_edge_count(run.problem.problem),
                    dense_energy=best_reference_energy,
                    sparse_energy=best_sparse_energy,
                    regret=regret_value,
                    support_jaccard=(
                        support_jaccard(best_sample, exact_sparse.sample) if exact_sparse is not None else None
                    ),
                    feasible=best_feasible,
                    seed=run.problem.seed,
                    solver=sample_result.metadata,
                    extras=row_extras,
                )
            )
    return rows


def run_domain_prior_vs_naive(
    dense_record: ExperimentProblem,
    *,
    prior_mask: Sequence[Sequence[bool]] | np.ndarray,
    target_edge_counts: Sequence[int],
    importance_matrix: Sequence[Sequence[float]] | np.ndarray | None = None,
    phase: str = "phase6",
    experiment: str = "E4",
    exact_cutoff: int = 16,
    heuristic_restarts: int = 64,
) -> list[ResultRow]:
    sparse_records: list[ExperimentProblem] = []
    for target_edge_count in target_edge_counts:
        for name in ("threshold", "top_k", "domain_prior", "domain_prior_plus_residual"):
            sparse_problem, match_info = match_sparsifier_to_edge_budget(
                dense_record.problem,
                name,
                target_edge_count=target_edge_count,
                prior_mask=prior_mask,
                importance_matrix=importance_matrix,
            )
            extras = dict(dense_record.extras)
            extras.update(match_info)
            sparse_records.append(
                ExperimentProblem(
                    instance_id=dense_record.instance_id,
                    case_study=dense_record.case_study,
                    sparsifier=name,
                    problem=sparse_problem,
                    cardinality=dense_record.cardinality,
                    seed=dense_record.seed,
                    reference_problem=dense_record.problem,
                    extras=extras,
                )
            )
    return _evaluate_sparse_records(
        dense_record,
        sparse_records,
        phase=phase,
        experiment=experiment,
        exact_cutoff=exact_cutoff,
        heuristic_restarts=heuristic_restarts,
    )


def evaluate_selection_out_of_sample(
    instance: PortfolioInstance,
    sample: np.ndarray | Sequence[int],
    *,
    equity_returns: pd.DataFrame | None = None,
    betting_matches: pd.DataFrame | None = None,
    method_label: str = "",
) -> dict[str, Any]:
    if instance.case_study == "equities":
        if equity_returns is None:
            raise ValueError("equity_returns are required for equities evaluation.")
        evaluation = evaluate_equity_selection(
            sample,
            instance.labels,
            equity_evaluation_returns_for_instance(instance, equity_returns).to_numpy(dtype=float),
            method=method_label,
            instance_id=instance.instance_id,
        )
        return {
            "selected_labels": list(evaluation.selected_assets),
            "realized_return": float(evaluation.realized_return),
            "realized_volatility": float(evaluation.realized_volatility),
            "naive_sharpe": float(evaluation.naive_sharpe),
            "psr": float(evaluation.sharpe_inference.psr),
            "min_trl": evaluation.sharpe_inference.min_trl,
            "sr_hat": float(evaluation.sharpe_inference.sr_hat),
            "sr_std": float(evaluation.sharpe_inference.sr_std),
            "skewness": float(evaluation.sharpe_inference.skewness),
            "kurtosis": float(evaluation.sharpe_inference.kurtosis),
            "autocorrelation": float(evaluation.sharpe_inference.autocorrelation),
            "track_record_length": int(evaluation.sharpe_inference.T),
        }

    if instance.case_study == "betting":
        if betting_matches is None:
            raise ValueError("betting_matches are required for betting evaluation.")
        selection_frame = betting_selection_frame_for_instance(instance, betting_matches)
        evaluation = evaluate_betting_selection(
            sample,
            instance.labels,
            selection_frame["odds"].to_numpy(dtype=float),
            selection_frame["realized_win"].to_numpy(dtype=int),
            selection_frame["probability"].to_numpy(dtype=float),
            method=method_label,
            instance_id=instance.instance_id,
        )
        return {
            "selected_labels": list(evaluation.selected_bets),
            "num_wins": int(evaluation.num_wins),
            "realized_pnl": float(evaluation.realized_pnl),
            "realized_roi": float(evaluation.realized_roi),
            "hit_rate": float(evaluation.hit_rate),
            "mean_odds": float(evaluation.mean_odds),
            "mean_probability": evaluation.mean_probability,
            "expected_value_sum": evaluation.expected_value_sum,
            "expected_value_mean": evaluation.expected_value_mean,
            "brier_score": evaluation.brier_score,
            "log_loss": evaluation.log_loss,
        }

    raise ValueError(f"Unsupported case study: {instance.case_study}")


def build_random_exact_k_sample(size: int, cardinality: int, *, random_seed: int | None = None) -> np.ndarray:
    if not 0 <= cardinality <= size:
        raise ValueError("cardinality must be between 0 and size.")
    sample = np.zeros(size, dtype=int)
    if cardinality == 0:
        return sample
    rng = np.random.default_rng(random_seed)
    chosen = rng.choice(size, size=cardinality, replace=False)
    sample[chosen] = 1
    return sample


def greedy_construct_exact_k(problem: QuboProblem, cardinality: int) -> np.ndarray:
    """Build an exact-K sample greedily by repeated one-step energy improvement."""
    if not 0 <= cardinality <= problem.size:
        raise ValueError("cardinality must be between 0 and the QUBO size.")

    selected = np.zeros(problem.size, dtype=int)
    for _ in range(cardinality):
        best_index: int | None = None
        best_key: tuple[float, tuple[int, ...]] | None = None
        for index in range(problem.size):
            if selected[index] == 1:
                continue
            candidate = selected.copy()
            candidate[index] = 1
            candidate_key = (
                float(problem.energy(candidate)),
                tuple(int(value) for value in candidate.tolist()),
            )
            if best_key is None or candidate_key < best_key:
                best_key = candidate_key
                best_index = index
        if best_index is None:
            raise ValueError("Could not complete greedy exact-K construction.")
        selected[best_index] = 1
    return selected


def embedding_summary_frame(rows: Sequence[ResultRow]) -> pd.DataFrame:
    """Aggregate embedding rows across seeds into one row per problem and topology."""
    records: list[dict[str, Any]] = []
    for row in rows:
        topology_target = row.extras.get("topology_target")
        if topology_target is None:
            continue
        records.append(
            {
                "problem_key": experiment_problem_key(row),
                "instance_id": row.instance_id,
                "case_study": row.case_study,
                "sparsifier": row.sparsifier,
                "logical_nodes": int(row.logical_nodes),
                "logical_edges": int(row.logical_edges),
                "cardinality": _plain_scalar(row.extras.get("cardinality")),
                "risk_aversion": _plain_scalar(row.extras.get("risk_aversion")),
                "penalty": _plain_scalar(row.extras.get("penalty")),
                "tau_quantile": _plain_scalar(row.extras.get("tau_quantile")),
                "tau": _plain_scalar(row.extras.get("tau")),
                "degree_cap": _plain_scalar(row.extras.get("degree_cap")),
                "residual_edges": _plain_scalar(row.extras.get("residual_edges")),
                "prior_edge_count": _plain_scalar(row.extras.get("prior_edge_count")),
                "topology_target": str(topology_target),
                "embeddable": bool(row.extras.get("embeddable")),
                "physical_qubits": pd.to_numeric(row.extras.get("physical_qubits"), errors="coerce"),
                "qubit_overhead_ratio": pd.to_numeric(row.extras.get("qubit_overhead_ratio"), errors="coerce"),
                "mean_chain_length": pd.to_numeric(row.extras.get("mean_chain_length"), errors="coerce"),
                "max_chain_length": pd.to_numeric(row.extras.get("max_chain_length"), errors="coerce"),
                "embedding_time_seconds": pd.to_numeric(row.extras.get("embedding_time_seconds"), errors="coerce"),
            }
        )

    columns = [
        "problem_key",
        "instance_id",
        "case_study",
        "sparsifier",
        "logical_nodes",
        "logical_edges",
        "cardinality",
        "risk_aversion",
        "penalty",
        "tau_quantile",
        "tau",
        "degree_cap",
        "residual_edges",
        "prior_edge_count",
        "topology_target",
        "n_rows",
        "embeddable_rate",
        "physical_qubits_mean",
        "qubit_overhead_ratio_mean",
        "mean_chain_length_mean",
        "max_chain_length_mean",
        "embedding_time_seconds_mean",
    ]
    if not records:
        return pd.DataFrame(columns=columns)

    frame = pd.DataFrame(records)
    group_cols = [
        "problem_key",
        "instance_id",
        "case_study",
        "sparsifier",
        "logical_nodes",
        "logical_edges",
        "cardinality",
        "risk_aversion",
        "penalty",
        "tau_quantile",
        "tau",
        "degree_cap",
        "residual_edges",
        "prior_edge_count",
        "topology_target",
    ]
    summary = (
        frame.groupby(group_cols, dropna=False, sort=True)
        .agg(
            n_rows=("embeddable", "size"),
            embeddable_rate=("embeddable", "mean"),
            physical_qubits_mean=("physical_qubits", "mean"),
            qubit_overhead_ratio_mean=("qubit_overhead_ratio", "mean"),
            mean_chain_length_mean=("mean_chain_length", "mean"),
            max_chain_length_mean=("max_chain_length", "mean"),
            embedding_time_seconds_mean=("embedding_time_seconds", "mean"),
        )
        .reset_index()
    )
    return summary[columns]


def select_best_embedding_problem(
    rows: Sequence[ResultRow],
    *,
    topology_targets: Sequence[str] = ("pegasus_m16", "zephyr_m12"),
    allowed_sparsifiers: Sequence[str] | None = None,
) -> dict[str, Any] | None:
    """Select the best aggregated embedding candidate across the requested topologies.

    Candidates must be embeddable on every requested topology. They are ranked by
    embeddable rate, then mean chain length, then qubit overhead, then logical
    edge count.
    """
    summary = embedding_summary_frame(rows)
    if summary.empty:
        return None

    filtered = summary.copy()
    if allowed_sparsifiers is not None:
        allowed = {str(name) for name in allowed_sparsifiers}
        filtered = filtered[filtered["sparsifier"].isin(allowed)]
    if filtered.empty:
        return None

    required_targets = tuple(str(target) for target in topology_targets)
    candidates: list[dict[str, Any]] = []
    for _, group in filtered.groupby("problem_key", sort=False):
        topology_map = {str(row["topology_target"]): row for _, row in group.iterrows()}
        if any(target not in topology_map for target in required_targets):
            continue
        required_rows = [topology_map[target] for target in required_targets]
        if any(float(row["embeddable_rate"]) <= 0.0 for row in required_rows):
            continue

        representative = required_rows[0]
        topology_metrics = {
            str(row["topology_target"]): {
                "embeddable_rate": float(row["embeddable_rate"]),
                "physical_qubits_mean": (
                    None if pd.isna(row["physical_qubits_mean"]) else float(row["physical_qubits_mean"])
                ),
                "qubit_overhead_ratio_mean": (
                    None
                    if pd.isna(row["qubit_overhead_ratio_mean"])
                    else float(row["qubit_overhead_ratio_mean"])
                ),
                "mean_chain_length_mean": (
                    None if pd.isna(row["mean_chain_length_mean"]) else float(row["mean_chain_length_mean"])
                ),
                "max_chain_length_mean": (
                    None if pd.isna(row["max_chain_length_mean"]) else float(row["max_chain_length_mean"])
                ),
                "embedding_time_seconds_mean": (
                    None
                    if pd.isna(row["embedding_time_seconds_mean"])
                    else float(row["embedding_time_seconds_mean"])
                ),
                "n_rows": int(row["n_rows"]),
            }
            for row in required_rows
        }
        avg_embeddable_rate = float(np.mean([float(row["embeddable_rate"]) for row in required_rows]))
        avg_mean_chain_length = float(np.mean([float(row["mean_chain_length_mean"]) for row in required_rows]))
        avg_qubit_overhead_ratio = float(np.mean([float(row["qubit_overhead_ratio_mean"]) for row in required_rows]))
        candidates.append(
            {
                "problem_key": representative["problem_key"],
                "instance_id": str(representative["instance_id"]),
                "case_study": str(representative["case_study"]),
                "sparsifier": str(representative["sparsifier"]),
                "logical_nodes": int(representative["logical_nodes"]),
                "logical_edges": int(representative["logical_edges"]),
                "cardinality": _plain_scalar(representative["cardinality"]),
                "risk_aversion": _plain_scalar(representative["risk_aversion"]),
                "penalty": _plain_scalar(representative["penalty"]),
                "tau_quantile": _plain_scalar(representative["tau_quantile"]),
                "tau": _plain_scalar(representative["tau"]),
                "degree_cap": _plain_scalar(representative["degree_cap"]),
                "residual_edges": _plain_scalar(representative["residual_edges"]),
                "prior_edge_count": _plain_scalar(representative["prior_edge_count"]),
                "avg_embeddable_rate": avg_embeddable_rate,
                "avg_mean_chain_length": avg_mean_chain_length,
                "avg_qubit_overhead_ratio": avg_qubit_overhead_ratio,
                "topology_metrics": topology_metrics,
            }
        )

    if not candidates:
        return None

    return min(
        candidates,
        key=lambda candidate: (
            -float(candidate["avg_embeddable_rate"]),
            float(candidate["avg_mean_chain_length"]),
            float(candidate["avg_qubit_overhead_ratio"]),
            int(candidate["logical_edges"]),
            str(candidate["instance_id"]),
            str(candidate["sparsifier"]),
        ),
    )


def identify_frontier_embedding_rows(rows: Sequence[ResultRow]) -> list[ResultRow]:
    frontier: list[ResultRow] = []
    embeddable_rows = [
        row
        for row in rows
        if row.experiment == "E2" and bool(row.extras.get("embeddable"))
    ]
    if not embeddable_rows:
        return frontier

    grouped: dict[str, list[ResultRow]] = {}
    for row in embeddable_rows:
        grouped.setdefault(str(row.extras.get("topology_target", "unknown")), []).append(row)

    for topology_target, topology_rows in sorted(grouped.items()):
        best = max(
            topology_rows,
            key=lambda row: (
                int(row.logical_nodes),
                int(row.logical_edges),
                -float(row.extras.get("qubit_overhead_ratio") or float("inf")),
                row.run_id,
            ),
        )
        frontier.append(best)
    return frontier


def rank_embedding_frontier_rows(
    rows: Sequence[ResultRow],
    *,
    sparsifier: str | None = None,
    topology_target: str | None = None,
    prefer_fewer_edges: bool = True,
) -> list[ResultRow]:
    embeddable_rows = [
        row
        for row in rows
        if row.experiment == "E2" and bool(row.extras.get("embeddable"))
    ]
    if sparsifier is not None:
        embeddable_rows = [row for row in embeddable_rows if row.sparsifier == sparsifier]
    if topology_target is not None:
        embeddable_rows = [row for row in embeddable_rows if row.extras.get("topology_target") == topology_target]
    if not embeddable_rows:
        return []

    representatives: list[ResultRow] = []
    grouped: dict[tuple[Any, ...], list[ResultRow]] = {}
    for row in embeddable_rows:
        grouped.setdefault(experiment_problem_key(row), []).append(row)

    for group_rows in grouped.values():
        representatives.append(
            min(
                group_rows,
                key=lambda row: (
                    float(row.extras.get("qubit_overhead_ratio") or float("inf")),
                    row.run_id,
                ),
            )
        )

    return sorted(
        representatives,
        key=lambda row: (
            -int(row.logical_nodes),
            int(row.logical_edges) if prefer_fewer_edges else -int(row.logical_edges),
            float(row.extras.get("qubit_overhead_ratio") or float("inf")),
            row.run_id,
        ),
    )


def identify_sparsified_frontier_embedding_rows(
    rows: Sequence[ResultRow],
    *,
    sparsifiers: Sequence[str] = ("threshold", "top_k", "domain_prior", "domain_prior_plus_residual"),
    topology_targets: Sequence[str] = ("pegasus_m16", "zephyr_m12"),
    prefer_fewer_edges: bool = True,
) -> list[ResultRow]:
    selected: list[ResultRow] = []
    for topology_target in topology_targets:
        for sparsifier in sparsifiers:
            ranked = rank_embedding_frontier_rows(
                rows,
                sparsifier=sparsifier,
                topology_target=topology_target,
                prefer_fewer_edges=prefer_fewer_edges,
            )
            if ranked:
                selected.append(ranked[0])
    return selected


def find_equity_template_reuse_instances(
    instances: Sequence[PortfolioInstance],
    *,
    size_options: Sequence[int] = (20, 16),
    sequence_length: int = 3,
    neighbor_count: int = 2,
    subset_method: str = "top_abs_signal",
) -> list[PortfolioInstance]:
    if sequence_length < 2:
        raise ValueError("sequence_length must be at least 2.")

    for size in size_options:
        if size <= 0:
            raise ValueError("size_options must contain positive sizes.")
        for start in range(len(instances) - sequence_length + 1):
            window = list(instances[start : start + sequence_length])
            common_labels = set(window[0].labels)
            for instance in window[1:]:
                common_labels &= set(instance.labels)
            if len(common_labels) < size:
                continue

            common_order = [label for label in window[0].labels if label in common_labels]
            common_anchor = subset_portfolio_instance_by_labels(window[0], common_order)
            anchor = subset_portfolio_instance(common_anchor, size, method=subset_method)
            candidates = [subset_portfolio_instance_by_labels(instance, anchor.labels) for instance in window]
            masks = [build_equity_prior_mask_from_instance(instance, neighbor_count=neighbor_count) for instance in candidates]
            if all(np.array_equal(masks[0], mask) for mask in masks[1:]):
                return candidates
    return []


def run_template_reuse_experiment(
    problems: Sequence[ExperimentProblem],
    target: TopologyTarget,
    *,
    random_seed: int | None = 0,
    tries: int = 10,
    timeout: float | None = None,
    exact_cutoff: int = 16,
    heuristic_restarts: int = 64,
    phase: str = "phase6",
    experiment: str = "E5",
) -> list[ResultRow]:
    if not problems:
        return []

    target_graph = _resolve_target_graph(target)
    template_run = benchmark_embedding_on_target(
        problems[0].problem,
        target_graph,
        topology_family=target.topology_family,
        topology_size=target.topology_size,
        random_seed=random_seed,
        tries=tries,
        timeout=timeout,
    )
    template_embedding = template_run.embedding

    fresh_cumulative = 0.0
    reuse_cumulative = 0.0
    rows: list[ResultRow] = []
    for index, problem in enumerate(problems, start=1):
        fresh = benchmark_embedding_on_target(
            problem.problem,
            target_graph,
            topology_family=target.topology_family,
            topology_size=target.topology_size,
            random_seed=random_seed,
            tries=tries,
            timeout=timeout,
        )
        fresh_cumulative += float(fresh.stats.embedding_time_seconds)

        embedding_reused_flag = index > 1 and embedding_reusable(problem.problem, target_graph, template_embedding)
        reuse_time = 0.0 if embedding_reused_flag else float(fresh.stats.embedding_time_seconds)
        reuse_cumulative += reuse_time

        row_extras = dict(problem.extras)
        if problem.cardinality is not None:
            solve = solve_experiment_problem(
                problem,
                exact_cutoff=exact_cutoff,
                heuristic_restarts=heuristic_restarts,
                random_seed=random_seed,
            )
            row_extras.update(
                {
                    "sparse_solution_energy": float(solve.energy),
                    "solution_method": solve.solver_method,
                    "solution_exact": bool(solve.exact),
                    "solution_restarts": int(solve.restarts),
                    "solution_sample": [int(value) for value in solve.sample.tolist()],
                }
            )
            if problem.reference_problem is not None:
                row_extras["dense_reference_energy_of_sparse_solution"] = float(problem.reference_problem.energy(solve.sample))
        row_extras.update(
            {
                "topology_target": target.name,
                "template_instance_id": problems[0].instance_id,
                "template_embeddable": bool(template_run.stats.embeddable),
                "embedding_reused": embedding_reused_flag,
                "fresh_embeddable": bool(fresh.stats.embeddable),
                "fresh_embedding_time_seconds": float(fresh.stats.embedding_time_seconds),
                "reused_embedding_time_seconds": float(reuse_time),
                "reuse_saved_seconds": float(fresh.stats.embedding_time_seconds - reuse_time),
                "cumulative_fresh_embedding_time_seconds": float(fresh_cumulative),
                "cumulative_reuse_embedding_time_seconds": float(reuse_cumulative),
                "amortized_fresh_embedding_time_seconds": float(fresh_cumulative / index),
                "amortized_reuse_embedding_time_seconds": float(reuse_cumulative / index),
            }
        )
        rows.append(
            ResultRow(
                run_id=_make_run_id(
                    phase,
                    experiment,
                    problem.instance_id,
                    _problem_config_tag(problem),
                    problem.sparsifier,
                    target.name,
                    index,
                ),
                phase=phase,
                experiment=experiment,
                case_study=problem.case_study,
                instance_id=problem.instance_id,
                sparsifier=problem.sparsifier,
                logical_nodes=problem.problem.size,
                logical_edges=logical_edge_count(problem.problem),
                seed=random_seed,
                solver=_default_solver_metadata(target),
                extras=row_extras,
            )
        )
    return rows


def run_working_graph_robustness(
    problems: Sequence[ExperimentProblem],
    samplers: Sequence[Any],
    *,
    random_seeds: Sequence[int | None] = (0,),
    tries: int = 10,
    timeout: float | None = None,
    phase: str = "phase6",
    experiment: str = "E6",
) -> list[ResultRow]:
    targets = [topology_target_from_sampler(sampler) for sampler in samplers]
    runs = benchmark_embedding_frontier(
        problems,
        targets,
        random_seeds=random_seeds,
        tries=tries,
        timeout=timeout,
    )
    return embedding_runs_to_rows(runs, phase=phase, experiment=experiment)
