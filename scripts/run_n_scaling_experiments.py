#!/usr/bin/env python3
"""Run FF49 scaling experiments at N=32, 40, and 49."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from paper1.datasets import (  # noqa: E402
    RAW_EQUITIES_DIR,
    build_equity_rolling_instances,
    ensure_standard_directories,
    load_kenneth_french_49_daily,
    subset_portfolio_instance,
)
from paper1.experiments import (  # noqa: E402
    EmbeddingRun,
    ExperimentProblem,
    SparsifierSpec,
    TopologyTarget,
    benchmark_embedding_frontier,
    build_equity_prior_mask_from_instance,
    correlation_from_covariance,
    embedding_runs_to_rows,
    embedding_summary_frame,
    experiment_problem_key,
    extract_raw_qpu_samples,
    greedy_construct_exact_k,
    problem_record_from_instance,
    run_direct_qpu_sampling,
    select_best_embedding_problem,
    sparsify_record,
    summarize_postprocessed_samples,
    threshold_value_from_quantile,
    topology_target_from_sampler,
)
from paper1.metrics import project_to_exact_k_feasible, regret, support_jaccard  # noqa: E402
from paper1.qpu import get_live_sampler, require_live_qpu_ready  # noqa: E402
from paper1.results_io import (  # noqa: E402
    ResultRow,
    write_json,
    write_result_rows_csv,
    write_result_rows_jsonl,
)
from paper1.sparsify import logical_edge_count  # noqa: E402


DEFAULT_OUTPUT_DIR = ROOT / "results" / "real_data_full" / "n49_embedding"
IDEAL_TARGETS = [
    TopologyTarget(name="pegasus_m16", topology_family="pegasus", topology_size=16),
    TopologyTarget(name="zephyr_m12", topology_family="zephyr", topology_size=12),
]


def _write_rows(output_dir: Path, stem: str, rows: list[ResultRow]) -> None:
    write_result_rows_jsonl(output_dir / f"{stem}.jsonl", rows)
    write_result_rows_csv(output_dir / f"{stem}.csv", rows)


def _json_safe(value: Any) -> Any:
    if isinstance(value, dict):
        return {str(key): _json_safe(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_json_safe(item) for item in value]
    if isinstance(value, np.generic):
        return _json_safe(value.item())
    if isinstance(value, float) and np.isnan(value):
        return None
    return value


def _load_base_instance(equity_source: Path):
    returns = load_kenneth_french_49_daily(equity_source)
    instances = build_equity_rolling_instances(
        returns,
        estimation_days=252,
        rebalance_frequency="M",
    )
    if not instances:
        raise RuntimeError("No FF49 rolling-window instances were constructed.")
    return instances[-1]


def _build_dense_record(instance, *, risk_aversion: float, cardinality: int, penalty: float) -> ExperimentProblem:
    return problem_record_from_instance(
        instance,
        risk_aversion=risk_aversion,
        cardinality=cardinality,
        penalty=penalty,
        seed=0,
        extras={"source_dataset": "ff49_daily", "scaling_stage": "n_scaling"},
    )


def _build_n49_sparse_records(dense_record: ExperimentProblem, instance) -> list[ExperimentProblem]:
    prior_mask = build_equity_prior_mask_from_instance(instance, neighbor_count=2)
    importance = correlation_from_covariance(instance.sigma)
    specs = [
        SparsifierSpec(
            "threshold",
            {
                "tau": threshold_value_from_quantile(dense_record.problem, 0.50),
                "tau_quantile": 0.50,
            },
        ),
        SparsifierSpec(
            "threshold",
            {
                "tau": threshold_value_from_quantile(dense_record.problem, 0.75),
                "tau_quantile": 0.75,
            },
        ),
        SparsifierSpec("top_k", {"degree_cap": 1}),
        SparsifierSpec("top_k", {"degree_cap": 2}),
        SparsifierSpec("domain_prior", {"prior_mask": prior_mask}),
        SparsifierSpec(
            "domain_prior_plus_residual",
            {
                "prior_mask": prior_mask,
                "residual_edges": 4,
                "importance_matrix": importance,
            },
        ),
    ]
    return [sparsify_record(dense_record, spec) for spec in specs]


def _rows_by_problem_key(records: list[ExperimentProblem]) -> dict[tuple[Any, ...], ExperimentProblem]:
    return {experiment_problem_key(record): record for record in records}


def _choose_best_embedding_runs(runs: list[EmbeddingRun]) -> list[EmbeddingRun]:
    grouped: dict[tuple[tuple[Any, ...], str], list[EmbeddingRun]] = {}
    for run in runs:
        grouped.setdefault((experiment_problem_key(run.problem), run.target.name), []).append(run)

    selected: list[EmbeddingRun] = []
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


def _build_live_targets(*, pegasus_name: str, zephyr_name: str) -> list[TopologyTarget]:
    require_live_qpu_ready()
    pegasus_sampler = get_live_sampler(solver={"name__eq": pegasus_name})
    zephyr_sampler = get_live_sampler(solver={"name__eq": zephyr_name})
    return [
        topology_target_from_sampler(pegasus_sampler, name="live_pegasus"),
        topology_target_from_sampler(zephyr_sampler, name="live_zephyr"),
    ]


def _postprocessed_live_rows(
    raw_rows: list[ResultRow],
    *,
    record_lookup: dict[tuple[Any, ...], ExperimentProblem],
) -> list[ResultRow]:
    reference_cache: dict[tuple[Any, ...], tuple[np.ndarray, float, Any]] = {}
    postprocessed_rows: list[ResultRow] = []

    for raw_row in raw_rows:
        key = experiment_problem_key(raw_row)
        record = record_lookup[key]
        if record.cardinality is None:
            raise ValueError("Live scaling records require cardinality.")

        reference_entry = reference_cache.get(key)
        if reference_entry is None:
            reference_problem = record.reference_problem if record.reference_problem is not None else record.problem
            reference_sample = greedy_construct_exact_k(reference_problem, record.cardinality)
            reference_energy = float(reference_problem.energy(reference_sample))
            reference_entry = (reference_sample, reference_energy, reference_problem)
            reference_cache[key] = reference_entry
        reference_sample, reference_energy, reference_problem = reference_entry

        samples, _energies, occurrences, _chain_breaks = extract_raw_qpu_samples(raw_row)
        post = summarize_postprocessed_samples(
            record,
            samples,
            occurrences=occurrences,
            reference_problem=reference_problem,
            reference_sample=reference_sample,
            reference_energy=reference_energy,
        )
        extras = dict(raw_row.extras)
        extras.update(post)
        extras["reference_method"] = "greedy_exact_k"
        postprocessed_rows.append(
            ResultRow(
                run_id=f"{raw_row.run_id}:postprocessed",
                phase=raw_row.phase,
                experiment=f"{raw_row.experiment}_postprocessed",
                case_study=raw_row.case_study,
                instance_id=raw_row.instance_id,
                sparsifier=raw_row.sparsifier,
                logical_nodes=raw_row.logical_nodes,
                logical_edges=raw_row.logical_edges,
                dense_energy=post["best_postprocessed_reference_energy"],
                sparse_energy=post["best_postprocessed_sparse_energy"],
                regret=post["postprocessed_regret"],
                support_jaccard=post["postprocessed_support_jaccard"],
                feasible=True,
                seed=raw_row.seed,
                timestamp=raw_row.timestamp,
                solver=raw_row.solver,
                extras=extras,
            )
        )
    return postprocessed_rows


def _live_metric_lookup(rows: list[ResultRow]) -> dict[tuple[tuple[Any, ...], str], dict[str, Any]]:
    grouped: dict[tuple[tuple[Any, ...], str], list[ResultRow]] = {}
    for row in rows:
        topology_family = str(row.solver.topology_family or row.extras.get("topology_target") or "unknown")
        grouped.setdefault((experiment_problem_key(row), topology_family), []).append(row)

    summary: dict[tuple[tuple[Any, ...], str], dict[str, Any]] = {}
    for key, group_rows in grouped.items():
        chain_breaks = [float(row.extras["mean_chain_break_fraction"]) for row in group_rows if row.extras.get("mean_chain_break_fraction") is not None]
        feasible_rates = [float(row.extras["feasible_sample_rate"]) for row in group_rows if row.extras.get("feasible_sample_rate") is not None]
        post_regrets = [float(row.regret) for row in group_rows if row.regret is not None]
        summary[key] = {
            "rows": len(group_rows),
            "mean_chain_break_fraction": (float(np.mean(chain_breaks)) if chain_breaks else None),
            "mean_feasible_sample_rate": (float(np.mean(feasible_rates)) if feasible_rates else None),
            "mean_postprocessed_regret": (float(np.mean(post_regrets)) if post_regrets else None),
        }
    return summary


def _build_scaling_summary(
    *,
    embedding_rows: list[ResultRow],
    live_rows: list[ResultRow],
) -> list[dict[str, Any]]:
    embedding_summary = embedding_summary_frame(embedding_rows)
    live_summary = _live_metric_lookup(live_rows)
    if embedding_summary.empty:
        return []

    rows: list[dict[str, Any]] = []
    for problem_key, group in embedding_summary.groupby("problem_key", sort=False):
        first_row = group.iloc[0]

        def _maybe_float(value: Any) -> float | None:
            if value is None:
                return None
            try:
                if np.isnan(value):
                    return None
            except TypeError:
                pass
            return float(value)

        def _maybe_int(value: Any) -> int | None:
            converted = _maybe_float(value)
            return None if converted is None else int(converted)

        entry = {
            "instance_id": str(first_row["instance_id"]),
            "case_study": str(first_row["case_study"]),
            "sparsifier": str(first_row["sparsifier"]),
            "logical_nodes": int(first_row["logical_nodes"]),
            "logical_edges": int(first_row["logical_edges"]),
            "cardinality": _maybe_int(first_row["cardinality"]),
            "risk_aversion": _maybe_float(first_row["risk_aversion"]),
            "penalty": _maybe_float(first_row["penalty"]),
            "tau_quantile": _maybe_float(first_row["tau_quantile"]),
            "tau": _maybe_float(first_row["tau"]),
            "degree_cap": _maybe_int(first_row["degree_cap"]),
            "residual_edges": _maybe_int(first_row["residual_edges"]),
        }
        for topology_target in ("pegasus_m16", "zephyr_m12"):
            topology_rows = group[group["topology_target"] == topology_target]
            if topology_rows.empty:
                entry[f"{topology_target}_embeddable_rate"] = None
                entry[f"{topology_target}_mean_chain_length"] = None
                entry[f"{topology_target}_qubit_overhead_ratio"] = None
                entry[f"{topology_target}_physical_qubits"] = None
            else:
                topology_row = topology_rows.iloc[0]
                entry[f"{topology_target}_embeddable_rate"] = float(topology_row["embeddable_rate"])
                entry[f"{topology_target}_mean_chain_length"] = (
                    None if np.isnan(topology_row["mean_chain_length_mean"]) else float(topology_row["mean_chain_length_mean"])
                )
                entry[f"{topology_target}_qubit_overhead_ratio"] = (
                    None
                    if np.isnan(topology_row["qubit_overhead_ratio_mean"])
                    else float(topology_row["qubit_overhead_ratio_mean"])
                )
                entry[f"{topology_target}_physical_qubits"] = (
                    None if np.isnan(topology_row["physical_qubits_mean"]) else float(topology_row["physical_qubits_mean"])
                )
        for live_topology in ("pegasus", "zephyr"):
            live_metrics = live_summary.get((problem_key, live_topology))
            entry[f"live_{live_topology}_mean_chain_break_fraction"] = (
                None if live_metrics is None else live_metrics["mean_chain_break_fraction"]
            )
            entry[f"live_{live_topology}_mean_feasible_sample_rate"] = (
                None if live_metrics is None else live_metrics["mean_feasible_sample_rate"]
            )
            entry[f"live_{live_topology}_mean_postprocessed_regret"] = (
                None if live_metrics is None else live_metrics["mean_postprocessed_regret"]
            )
        rows.append(entry)

    return sorted(rows, key=lambda row: (int(row["logical_nodes"]), str(row["sparsifier"])))


def _run_n49_ablation(
    *,
    dense_record: ExperimentProblem,
    sparse_record: ExperimentProblem,
    n_random_projections: int,
    random_seed: int,
) -> dict[str, Any]:
    if dense_record.cardinality is None:
        raise ValueError("dense_record.cardinality is required.")

    reference_sample = greedy_construct_exact_k(dense_record.problem, dense_record.cardinality)
    reference_energy = float(dense_record.problem.energy(reference_sample))
    rng = np.random.default_rng(random_seed)

    def _summarize_problem(record: ExperimentProblem) -> dict[str, Any]:
        all_ones = np.ones(record.problem.size, dtype=int)
        projected_ones = project_to_exact_k_feasible(record.problem, all_ones, dense_record.cardinality)
        projected_ones_energy = float(dense_record.problem.energy(projected_ones))

        random_energies: list[float] = []
        random_jaccards: list[float] = []
        best_random_energy = float("inf")
        best_random_sample: np.ndarray | None = None
        for _ in range(n_random_projections):
            sample = rng.integers(0, 2, size=record.problem.size).astype(int)
            projected = project_to_exact_k_feasible(record.problem, sample, dense_record.cardinality)
            energy = float(dense_record.problem.energy(projected))
            random_energies.append(energy)
            random_jaccards.append(support_jaccard(reference_sample, projected))
            if energy < best_random_energy:
                best_random_energy = energy
                best_random_sample = projected.copy()

        greedy_sample = greedy_construct_exact_k(record.problem, dense_record.cardinality)
        greedy_energy = float(dense_record.problem.energy(greedy_sample))
        return {
            "logical_edges": logical_edge_count(record.problem),
            "all_ones_project": {
                "energy": projected_ones_energy,
                "regret": regret(reference_energy, projected_ones_energy),
                "support_jaccard": support_jaccard(reference_sample, projected_ones),
                "sample": [int(value) for value in projected_ones.tolist()],
            },
            "random_project_best": {
                "energy": best_random_energy,
                "regret": regret(reference_energy, best_random_energy),
                "support_jaccard": support_jaccard(reference_sample, best_random_sample if best_random_sample is not None else reference_sample),
                "n_samples": n_random_projections,
                "sample": None if best_random_sample is None else [int(value) for value in best_random_sample.tolist()],
            },
            "random_project_mean": {
                "energy": float(np.mean(random_energies)),
                "regret": regret(reference_energy, float(np.mean(random_energies))),
                "support_jaccard": float(np.mean(random_jaccards)),
                "n_samples": n_random_projections,
            },
            "greedy_construct": {
                "energy": greedy_energy,
                "regret": regret(reference_energy, greedy_energy),
                "support_jaccard": support_jaccard(reference_sample, greedy_sample),
                "sample": [int(value) for value in greedy_sample.tolist()],
            },
        }

    return {
        "instance_id": dense_record.instance_id,
        "logical_nodes": dense_record.problem.size,
        "cardinality": dense_record.cardinality,
        "risk_aversion": dense_record.extras.get("risk_aversion"),
        "penalty": dense_record.extras.get("penalty"),
        "reference_method": "greedy_exact_k",
        "reference_energy": reference_energy,
        "reference_sample": [int(value) for value in reference_sample.tolist()],
        "dense": _summarize_problem(dense_record),
        "sparse": {
            "sparsifier": sparse_record.sparsifier,
            **_summarize_problem(sparse_record),
        },
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--equity-source",
        type=Path,
        default=RAW_EQUITIES_DIR / "49_Industry_Portfolios_Daily.zip",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=DEFAULT_OUTPUT_DIR,
    )
    parser.add_argument(
        "--embedding-seeds",
        type=int,
        nargs="+",
        default=[0, 1, 2, 3, 4],
    )
    parser.add_argument("--embedding-tries", type=int, default=20)
    parser.add_argument("--reads", type=int, default=1000)
    parser.add_argument("--chain-strengths", type=float, nargs="+", default=[0.5, 1.0, 2.0])
    parser.add_argument("--anneal-time", type=float, default=20.0)
    parser.add_argument("--risk-aversion", type=float, default=1.0)
    parser.add_argument("--cardinality", type=int, default=12)
    parser.add_argument("--penalty", type=float, default=4.0)
    parser.add_argument("--random-projections", type=int, default=50)
    parser.add_argument("--random-seed", type=int, default=0)
    parser.add_argument("--live-pegasus-solver", default="Advantage_system4.1")
    parser.add_argument("--live-zephyr-solver", default="Advantage2_system1")  # was Advantage2_system1.13 (renamed 2026-04-10)
    parser.add_argument("--skip-live", action="store_true")
    args = parser.parse_args()

    ensure_standard_directories()
    output_dir = args.output_dir
    output_dir.mkdir(parents=True, exist_ok=True)
    ablation_dir = ROOT / "results" / "real_data_full" / "ablation"
    ablation_dir.mkdir(parents=True, exist_ok=True)

    base_instance = _load_base_instance(args.equity_source)
    sizes = (32, 40, 49)
    dense_records: list[ExperimentProblem] = []
    for size in sizes:
        instance = base_instance if size == len(base_instance.labels) else subset_portfolio_instance(base_instance, size, method="top_abs_signal")
        dense_records.append(
            _build_dense_record(
                instance,
                risk_aversion=args.risk_aversion,
                cardinality=args.cardinality,
                penalty=args.penalty,
            )
        )

    dense_49_record = next(record for record in dense_records if record.problem.size == 49)
    sparse_49_records = _build_n49_sparse_records(dense_49_record, base_instance)
    offline_records = [*dense_records, *sparse_49_records]
    record_lookup = _rows_by_problem_key(offline_records)

    offline_embedding_runs = benchmark_embedding_frontier(
        offline_records,
        IDEAL_TARGETS,
        random_seeds=tuple(args.embedding_seeds),
        tries=args.embedding_tries,
    )
    offline_embedding_rows = embedding_runs_to_rows(
        offline_embedding_runs,
        phase="phase8",
        experiment="E2_n_scaling",
    )
    _write_rows(output_dir, "n49_embedding_benchmark", offline_embedding_rows)

    best_sparse = select_best_embedding_problem(
        [row for row in offline_embedding_rows if row.logical_nodes == 49 and row.sparsifier != "dense"],
        topology_targets=("pegasus_m16", "zephyr_m12"),
        allowed_sparsifiers=("threshold", "top_k", "domain_prior", "domain_prior_plus_residual"),
    )
    if best_sparse is None:
        raise RuntimeError("Could not identify an embeddable sparse N=49 candidate.")
    best_sparse_record = record_lookup[best_sparse["problem_key"]]

    benchmark_summary = {
        "base_instance_id": base_instance.instance_id,
        "base_as_of_date": str(base_instance.as_of_date),
        "base_universe_size": len(base_instance.labels),
        "sizes": list(sizes),
        "risk_aversion": args.risk_aversion,
        "cardinality": args.cardinality,
        "penalty": args.penalty,
        "embedding_seeds": list(args.embedding_seeds),
        "embedding_tries": args.embedding_tries,
        "best_sparse_selection": best_sparse,
    }
    write_json(output_dir / "n49_embedding_summary.json", _json_safe(benchmark_summary))

    live_embedding_rows: list[ResultRow] = []
    live_qpu_raw_rows: list[ResultRow] = []
    live_qpu_postprocessed_rows: list[ResultRow] = []

    if not args.skip_live:
        live_targets = _build_live_targets(
            pegasus_name=args.live_pegasus_solver,
            zephyr_name=args.live_zephyr_solver,
        )
        live_problem_records = [
            next(record for record in dense_records if record.problem.size == 32),
            next(record for record in dense_records if record.problem.size == 40),
            dense_49_record,
            best_sparse_record,
        ]
        live_runs = benchmark_embedding_frontier(
            live_problem_records,
            live_targets,
            random_seeds=tuple(args.embedding_seeds),
            tries=args.embedding_tries,
        )
        live_embedding_rows = embedding_runs_to_rows(
            live_runs,
            phase="phase8",
            experiment="E3_n_scaling_embedding",
        )
        _write_rows(output_dir, "n49_live_embedding", live_embedding_rows)

        best_live_runs = _choose_best_embedding_runs(live_runs)
        live_qpu_raw_rows = run_direct_qpu_sampling(
            best_live_runs,
            reads=args.reads,
            chain_strengths=tuple(args.chain_strengths),
            anneal_time=args.anneal_time,
            exact_reference_cutoff=0,
            phase="phase8",
            experiment="E3_n_scaling",
            capture_raw_samples=True,
        )
        _write_rows(output_dir, "n49_live_qpu_raw", live_qpu_raw_rows)

        live_qpu_postprocessed_rows = _postprocessed_live_rows(
            live_qpu_raw_rows,
            record_lookup=record_lookup,
        )
        _write_rows(output_dir, "n49_live_qpu", live_qpu_postprocessed_rows)

    scaling_summary_rows = _build_scaling_summary(
        embedding_rows=offline_embedding_rows,
        live_rows=live_qpu_postprocessed_rows,
    )
    write_json(output_dir / "n_scaling_summary.json", _json_safe({"rows": scaling_summary_rows}))

    ablation_payload = _run_n49_ablation(
        dense_record=dense_49_record,
        sparse_record=best_sparse_record,
        n_random_projections=args.random_projections,
        random_seed=args.random_seed,
    )
    write_json(ablation_dir / "n49_ablation.json", _json_safe(ablation_payload))

    manifest = {
        "base_instance_id": base_instance.instance_id,
        "base_as_of_date": str(base_instance.as_of_date),
        "sizes": list(sizes),
        "risk_aversion": args.risk_aversion,
        "cardinality": args.cardinality,
        "penalty": args.penalty,
        "embedding_seeds": list(args.embedding_seeds),
        "embedding_tries": args.embedding_tries,
        "reads": args.reads,
        "chain_strengths": list(args.chain_strengths),
        "anneal_time": args.anneal_time,
        "best_sparse_selection": best_sparse,
        "offline_embedding_rows": len(offline_embedding_rows),
        "live_embedding_rows": len(live_embedding_rows),
        "live_qpu_raw_rows": len(live_qpu_raw_rows),
        "live_qpu_postprocessed_rows": len(live_qpu_postprocessed_rows),
        "output_files": {
            "offline_embedding_jsonl": str((output_dir / "n49_embedding_benchmark.jsonl").relative_to(ROOT)),
            "offline_embedding_summary": str((output_dir / "n49_embedding_summary.json").relative_to(ROOT)),
            "live_embedding_jsonl": str((output_dir / "n49_live_embedding.jsonl").relative_to(ROOT)),
            "live_qpu_raw_jsonl": str((output_dir / "n49_live_qpu_raw.jsonl").relative_to(ROOT)),
            "live_qpu_postprocessed_jsonl": str((output_dir / "n49_live_qpu.jsonl").relative_to(ROOT)),
            "scaling_summary": str((output_dir / "n_scaling_summary.json").relative_to(ROOT)),
            "n49_ablation": str((ablation_dir / "n49_ablation.json").relative_to(ROOT)),
        },
    }
    write_json(output_dir / "manifest.json", _json_safe(manifest))
    print(json.dumps(_json_safe(manifest), indent=2))


if __name__ == "__main__":
    main()
