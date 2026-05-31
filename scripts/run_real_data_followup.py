#!/usr/bin/env python3
"""Run real-data sparsified frontier, template-reuse, and robustness follow-ups."""

from __future__ import annotations

import argparse
import json
import re
import sys
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from paper1.datasets import (
    RAW_BETTING_DIR,
    RAW_EQUITIES_DIR,
    RESULTS_DIR,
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
    correlation_from_covariance,
    embedding_runs_to_rows,
    find_equity_template_reuse_instances,
    identify_sparsified_frontier_embedding_rows,
    problem_record_from_instance,
    rank_embedding_frontier_rows,
    run_direct_qpu_sampling,
    run_template_reuse_experiment,
    run_working_graph_robustness,
    SparsifierSpec,
    sparsifier_spec_from_result_row,
    sparsify_record,
    topology_target_from_sampler,
)
from paper1.qpu import get_live_sampler, require_live_qpu_ready
from paper1.results_io import (
    ResultRow,
    read_json,
    read_result_rows_jsonl,
    write_json,
    write_result_rows_csv,
    write_result_rows_jsonl,
)
from paper1.sparsify import logical_edge_count


def _write_rows(output_path: Path, stem: str, rows: list[ResultRow]) -> None:
    write_result_rows_jsonl(output_path / f"{stem}.jsonl", rows)
    write_result_rows_csv(output_path / f"{stem}.csv", rows)


def _build_live_targets(
    *,
    pegasus_name: str,
    zephyr_name: str,
):
    require_live_qpu_ready()
    pegasus_sampler = get_live_sampler(solver={"topology__type": "pegasus"})
    zephyr_sampler = get_live_sampler(solver={"topology__type": "zephyr"})
    pegasus_target = topology_target_from_sampler(pegasus_sampler, name="live_pegasus")
    zephyr_target = topology_target_from_sampler(zephyr_sampler, name="live_zephyr")

    if not str(pegasus_target.solver_metadata.solver_name or "").startswith(pegasus_name):
        raise RuntimeError(
            f"Expected Pegasus solver {pegasus_name}, got {pegasus_target.solver_metadata.solver_name!r}."
        )
    if not str(zephyr_target.solver_metadata.solver_name or "").startswith(zephyr_name):
        raise RuntimeError(
            f"Expected Zephyr solver {zephyr_name}, got {zephyr_target.solver_metadata.solver_name!r}."
        )
    return [pegasus_target, zephyr_target]


def _load_equity_instances(equity_source: Path) -> dict[str, Any]:
    returns = load_kenneth_french_49_daily(equity_source)
    return {
        instance.instance_id: instance
        for instance in build_equity_rolling_instances(
            returns,
            estimation_days=252,
            rebalance_frequency="M",
        )
    }


def _reconstruct_problem_from_embedding_row(
    row: ResultRow,
    *,
    equity_instances: dict[str, Any],
    betting_matches,
) -> Any:
    extras = dict(row.extras)
    if row.case_study == "equities":
        match = re.fullmatch(r"(.+)_n(\d+)", row.instance_id)
        if match is None:
            raise ValueError(f"Cannot parse equity instance_id: {row.instance_id}")
        raw_id, size_text = match.groups()
        raw_instance = equity_instances[raw_id]
        instance = subset_portfolio_instance(raw_instance, int(size_text), method="top_abs_signal")
        prior_mask = build_equity_prior_mask_from_instance(instance, neighbor_count=2)
        importance_matrix = correlation_from_covariance(instance.sigma)
        dataset_name = "ff49_daily"
    elif row.case_study == "betting":
        match = re.fullmatch(r"(.+)_m(\d+)", row.instance_id)
        if match is None:
            raise ValueError(f"Cannot parse betting instance_id: {row.instance_id}")
        raw_id, matches_text = match.groups()
        match_count = int(matches_text)
        raw_instances = {
            instance.instance_id: instance
            for instance in build_betting_slate_instances(
                betting_matches,
                window_days=3,
                min_matches=match_count,
            )
        }
        raw_instance = raw_instances[raw_id]
        instance = subset_betting_instance_by_matches(raw_instance, match_count, method="top_abs_signal")
        prior_mask = build_betting_prior_mask_from_instance(instance)
        importance_matrix = instance.sigma
        dataset_name = "football_data_1x2"
    else:
        raise ValueError(f"Unsupported case study: {row.case_study}")

    dense_record = problem_record_from_instance(
        instance,
        risk_aversion=float(extras["risk_aversion"]),
        cardinality=int(extras["cardinality"]),
        penalty=float(extras["penalty"]),
        seed=row.seed,
        extras={"source_dataset": dataset_name},
    )
    spec = sparsifier_spec_from_result_row(
        row,
        prior_mask=prior_mask,
        importance_matrix=importance_matrix,
    )
    if spec is None:
        return dense_record
    return sparsify_record(dense_record, spec)


def _row_summary(row: ResultRow) -> dict[str, Any]:
    return {
        "run_id": row.run_id,
        "case_study": row.case_study,
        "instance_id": row.instance_id,
        "sparsifier": row.sparsifier,
        "logical_nodes": int(row.logical_nodes),
        "logical_edges": int(row.logical_edges),
        "topology_target": row.extras.get("topology_target"),
        "risk_aversion": row.extras.get("risk_aversion"),
        "cardinality": row.extras.get("cardinality"),
        "qubit_overhead_ratio": row.extras.get("qubit_overhead_ratio"),
    }


def _instance_family_id(instance_id: str) -> str:
    equity_match = re.fullmatch(r"(.+)_n\d+(?:_fixed)?", instance_id)
    if equity_match is not None:
        return equity_match.group(1)
    betting_match = re.fullmatch(r"(.+)_m\d+", instance_id)
    if betting_match is not None:
        return betting_match.group(1)
    return instance_id


def _attempt_summary(
    *,
    candidate_row: ResultRow,
    attempt_rank: int,
    embedding_rows: list[ResultRow],
    qpu_rows: list[ResultRow],
) -> dict[str, Any]:
    feasible_rates = [float(row.extras.get("feasible_sample_rate") or 0.0) for row in qpu_rows]
    chain_breaks = [row.extras.get("mean_chain_break_fraction") for row in qpu_rows if row.extras.get("mean_chain_break_fraction") is not None]
    return {
        "attempt_rank": attempt_rank,
        "candidate": _row_summary(candidate_row),
        "max_feasible_sample_rate": max(feasible_rates) if feasible_rates else 0.0,
        "mean_chain_break_fraction": (sum(chain_breaks) / len(chain_breaks)) if chain_breaks else None,
        "embedding_rows": len(embedding_rows),
        "qpu_rows": len(qpu_rows),
    }


def _run_sparsified_frontiers(
    *,
    output_dir: Path,
    offline_embedding_rows: list[ResultRow],
    dense_reference_row: ResultRow,
    equity_instances: dict[str, Any],
    betting_matches,
    live_targets,
    embedding_seed: int,
    embedding_tries: int,
    live_reads: int,
    live_chain_strengths: tuple[float, ...],
    live_anneal_time: float,
    max_attempts: int,
) -> tuple[list[Any], dict[str, Any]]:
    live_dir = output_dir / "live"
    live_dir.mkdir(parents=True, exist_ok=True)

    all_embedding_rows: list[ResultRow] = []
    all_qpu_rows: list[ResultRow] = []
    selected_records: list[Any] = []
    selected_attempts: dict[str, dict[str, Any]] = {}

    reference_family = _instance_family_id(dense_reference_row.instance_id)
    reference_filters = {
        "case_study": dense_reference_row.case_study,
        "risk_aversion": dense_reference_row.extras.get("risk_aversion"),
        "cardinality": dense_reference_row.extras.get("cardinality"),
        "penalty": dense_reference_row.extras.get("penalty"),
    }

    exact_reference_rows = [
        row
        for row in offline_embedding_rows
        if row.case_study == reference_filters["case_study"]
        and row.instance_id == dense_reference_row.instance_id
        and row.extras.get("risk_aversion") == reference_filters["risk_aversion"]
        and row.extras.get("cardinality") == reference_filters["cardinality"]
        and row.extras.get("penalty") == reference_filters["penalty"]
    ]

    ideal_frontiers = identify_sparsified_frontier_embedding_rows(exact_reference_rows)
    ideal_frontier_map: dict[str, list[dict[str, Any]]] = {}
    for row in ideal_frontiers:
        ideal_frontier_map.setdefault(row.sparsifier, []).append(_row_summary(row))

    for sparsifier in ("threshold", "top_k", "domain_prior", "domain_prior_plus_residual"):
        reference_rank_pool = [
            row
            for row in offline_embedding_rows
            if row.case_study == reference_filters["case_study"]
            and _instance_family_id(row.instance_id) == reference_family
            and row.extras.get("risk_aversion") == reference_filters["risk_aversion"]
            and row.extras.get("cardinality") == reference_filters["cardinality"]
            and row.extras.get("penalty") == reference_filters["penalty"]
        ]
        ranked_rows = rank_embedding_frontier_rows(reference_rank_pool, sparsifier=sparsifier, prefer_fewer_edges=True)
        attempt_records: list[dict[str, Any]] = []
        best_attempt: dict[str, Any] | None = None
        for attempt_rank, candidate_row in enumerate(ranked_rows[:max_attempts], start=1):
            record = _reconstruct_problem_from_embedding_row(
                candidate_row,
                equity_instances=equity_instances,
                betting_matches=betting_matches,
            )
            embedding_runs = benchmark_embedding_frontier(
                [record],
                live_targets,
                random_seeds=(embedding_seed,),
                tries=embedding_tries,
            )
            embedding_rows = [
                ResultRow.from_dict(
                    {
                        **row.to_dict(),
                        "extras": {
                            **row.extras,
                            "candidate_sparsifier": sparsifier,
                            "candidate_attempt_rank": attempt_rank,
                        },
                    }
                )
                for row in [
                    row
                    for row in embedding_runs_to_rows(
                        embedding_runs,
                        phase="phase3",
                        experiment="E3_sparsified_frontier_embedding",
                    )
                ]
            ]
            qpu_rows = [
                ResultRow.from_dict(
                    {
                        **row.to_dict(),
                        "extras": {
                            **row.extras,
                            "candidate_sparsifier": sparsifier,
                            "candidate_attempt_rank": attempt_rank,
                        },
                    }
                )
                for row in run_direct_qpu_sampling(
                    [run for run in embedding_runs if run.result.stats.embeddable],
                    reads=live_reads,
                    chain_strengths=live_chain_strengths,
                    anneal_time=live_anneal_time,
                    phase="phase3",
                    experiment="E3_sparsified_frontier",
                )
            ]
            all_embedding_rows.extend(embedding_rows)
            all_qpu_rows.extend(qpu_rows)

            attempt = _attempt_summary(
                candidate_row=candidate_row,
                attempt_rank=attempt_rank,
                embedding_rows=embedding_rows,
                qpu_rows=qpu_rows,
            )
            attempt_records.append(attempt)
            if best_attempt is None or (
                float(attempt["max_feasible_sample_rate"]),
                -(attempt["mean_chain_break_fraction"] if attempt["mean_chain_break_fraction"] is not None else 1.0),
            ) > (
                float(best_attempt["max_feasible_sample_rate"]),
                -(best_attempt["mean_chain_break_fraction"] if best_attempt["mean_chain_break_fraction"] is not None else 1.0),
            ):
                best_attempt = attempt

            if float(attempt["max_feasible_sample_rate"]) > 0.0:
                selected_records.append(record)
                selected_attempts[sparsifier] = {
                    "selection_reason": "first_feasible_candidate",
                    "selected_attempt": attempt,
                    "attempts": attempt_records,
                }
                break
        else:
            if best_attempt is not None:
                fallback_row = ranked_rows[int(best_attempt["attempt_rank"]) - 1]
                selected_records.append(
                    _reconstruct_problem_from_embedding_row(
                        fallback_row,
                        equity_instances=equity_instances,
                        betting_matches=betting_matches,
                    )
                )
                selected_attempts[sparsifier] = {
                    "selection_reason": "best_available_after_failed_crossover_search",
                    "selected_attempt": best_attempt,
                    "attempts": attempt_records,
                }

    _write_rows(live_dir, "e3_sparsified_frontier_embedding", all_embedding_rows)
    _write_rows(live_dir, "e3_sparsified_frontier_qpu_sampling", all_qpu_rows)
    manifest = {
        "ideal_frontiers": ideal_frontier_map,
        "selected_attempts": selected_attempts,
        "reads": live_reads,
        "chain_strengths": list(live_chain_strengths),
        "anneal_time": live_anneal_time,
        "paths": {
            "embedding_jsonl": str(live_dir / "e3_sparsified_frontier_embedding.jsonl"),
            "embedding_csv": str(live_dir / "e3_sparsified_frontier_embedding.csv"),
            "qpu_jsonl": str(live_dir / "e3_sparsified_frontier_qpu_sampling.jsonl"),
            "qpu_csv": str(live_dir / "e3_sparsified_frontier_qpu_sampling.csv"),
        },
    }
    write_json(live_dir / "e3_sparsified_frontier_manifest.json", manifest)
    return selected_records, manifest


def _run_template_reuse(
    *,
    output_dir: Path,
    equity_instances: dict[str, Any],
    equity_returns_source: Path,
    reuse_risk_aversion: float,
    reuse_cardinality: int,
    penalty: float,
    embedding_seed: int,
    embedding_tries: int,
    neighbor_count: int,
) -> dict[str, Any]:
    raw_instances = list(equity_instances.values())
    reuse_instances = find_equity_template_reuse_instances(
        raw_instances,
        size_options=(20, 16),
        sequence_length=3,
        neighbor_count=neighbor_count,
    )
    if not reuse_instances:
        raise RuntimeError("No 3-window real-data equity template-reuse sequence was found at N=20 or N=16.")

    problems = []
    for offset, instance in enumerate(reuse_instances, start=1):
        dense = problem_record_from_instance(
            instance,
            risk_aversion=reuse_risk_aversion,
            cardinality=reuse_cardinality,
            penalty=penalty,
            seed=embedding_seed + 100 + offset,
            extras={"source_dataset": "ff49_daily"},
        )
        prior_mask = build_equity_prior_mask_from_instance(instance, neighbor_count=neighbor_count)
        problems.append(sparsify_record(dense, SparsifierSpec("domain_prior", {"prior_mask": prior_mask})))

    targets = [
        TopologyTarget(name="pegasus_m16", topology_family="pegasus", topology_size=16),
        TopologyTarget(name="zephyr_m12", topology_family="zephyr", topology_size=12),
    ]
    rows: list[ResultRow] = []
    for target in targets:
        rows.extend(
            run_template_reuse_experiment(
                problems,
                target,
                random_seed=embedding_seed,
                tries=embedding_tries,
                exact_cutoff=16,
                heuristic_restarts=128,
                phase="phase3",
                experiment="E5_real_data",
            )
        )

    _write_rows(output_dir, "e5_real_data_template_reuse", rows)
    manifest = {
        "equity_source": str(equity_returns_source),
        "selected_instances": [instance.instance_id for instance in reuse_instances],
        "labels": list(reuse_instances[0].labels),
        "logical_nodes": int(len(reuse_instances[0].labels)),
        "logical_edges": int(rows[0].logical_edges if rows else 0),
        "risk_aversion": reuse_risk_aversion,
        "cardinality": reuse_cardinality,
        "paths": {
            "jsonl": str(output_dir / "e5_real_data_template_reuse.jsonl"),
            "csv": str(output_dir / "e5_real_data_template_reuse.csv"),
        },
    }
    write_json(output_dir / "e5_real_data_template_reuse_manifest.json", manifest)
    return manifest


def _run_working_graph_robustness(
    *,
    output_dir: Path,
    selected_records: list[Any],
    live_targets,
    embedding_seed: int,
    embedding_tries: int,
    live_reads: int,
    live_anneal_time: float,
) -> dict[str, Any]:
    live_dir = output_dir / "live"
    live_dir.mkdir(parents=True, exist_ok=True)

    chosen: list[Any] = []
    for target_sparsifier in ("top_k", "domain_prior", "domain_prior_plus_residual", "threshold"):
        for record in selected_records:
            if record.sparsifier == target_sparsifier and record not in chosen:
                chosen.append(record)
                break
        if len(chosen) >= 3:
            break
    if not chosen:
        raise RuntimeError("No selected sparsified records available for E6 robustness.")

    samplers = [target.sampler for target in live_targets]
    embedding_rows = run_working_graph_robustness(
        chosen,
        samplers,
        random_seeds=(embedding_seed,),
        tries=embedding_tries,
        phase="phase3",
        experiment="E6",
    )
    embedding_runs = benchmark_embedding_frontier(
        chosen,
        live_targets,
        random_seeds=(embedding_seed,),
        tries=embedding_tries,
    )
    qpu_rows = run_direct_qpu_sampling(
        [run for run in embedding_runs if run.result.stats.embeddable],
        reads=live_reads,
        chain_strengths=(1.0,),
        anneal_time=live_anneal_time,
        phase="phase3",
        experiment="E6_qpu",
    )

    _write_rows(live_dir, "e6_working_graph_embedding", embedding_rows)
    _write_rows(live_dir, "e6_working_graph_qpu_sampling", qpu_rows)
    manifest = {
        "selected_records": [
            {
                "instance_id": record.instance_id,
                "sparsifier": record.sparsifier,
                "logical_nodes": int(record.problem.size),
                "logical_edges": int(logical_edge_count(record.problem)),
            }
            for record in chosen
        ],
        "paths": {
            "embedding_jsonl": str(live_dir / "e6_working_graph_embedding.jsonl"),
            "embedding_csv": str(live_dir / "e6_working_graph_embedding.csv"),
            "qpu_jsonl": str(live_dir / "e6_working_graph_qpu_sampling.jsonl"),
            "qpu_csv": str(live_dir / "e6_working_graph_qpu_sampling.csv"),
        },
        "chain_strength": 1.0,
        "reads": live_reads,
        "anneal_time": live_anneal_time,
    }
    write_json(live_dir / "e6_working_graph_manifest.json", manifest)
    return manifest


def _update_main_manifest(output_dir: Path, updates: dict[str, Any]) -> None:
    manifest_path = output_dir / "manifest.json"
    if not manifest_path.exists():
        return
    manifest = read_json(manifest_path)
    manifest.update(updates)
    write_json(manifest_path, manifest)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results-dir", type=Path, default=RESULTS_DIR / "real_data_full")
    parser.add_argument("--equity-source", type=Path, default=RAW_EQUITIES_DIR / "49_Industry_Portfolios_Daily.zip")
    parser.add_argument("--betting-source", type=Path, default=RAW_BETTING_DIR)
    parser.add_argument("--embedding-seed", type=int, default=7)
    parser.add_argument("--embedding-tries", type=int, default=10)
    parser.add_argument("--live-reads", type=int, default=1000)
    parser.add_argument("--live-chain-strengths", type=float, nargs="*", default=(0.5, 1.0, 2.0))
    parser.add_argument("--live-anneal-time", type=float, default=20.0)
    parser.add_argument("--max-live-attempts", type=int, default=4)
    parser.add_argument("--reuse-risk-aversion", type=float, default=1.0)
    parser.add_argument("--reuse-cardinality", type=int, default=6)
    parser.add_argument("--penalty", type=float, default=4.0)
    parser.add_argument("--equity-neighbor-count", type=int, default=2)
    parser.add_argument("--pegasus-solver-name", default="Advantage_system4.1")
    parser.add_argument("--zephyr-solver-name", default="Advantage2_system1")  # was Advantage2_system1.13 (renamed 2026-04-10)
    args = parser.parse_args()

    ensure_standard_directories()
    output_dir = args.results_dir
    output_dir.mkdir(parents=True, exist_ok=True)

    offline_embedding_rows = read_result_rows_jsonl(output_dir / "e2_real_data_embedding.jsonl")
    dense_manifest = read_json(output_dir / "live" / "frontier_manifest.json")
    dense_reference_run_id = dense_manifest["selected_frontier_rows"][0]["run_id"]
    dense_reference_row = next(row for row in offline_embedding_rows if row.run_id == dense_reference_run_id)
    equity_instances = _load_equity_instances(args.equity_source)
    betting_matches = load_football_data_directory(args.betting_source)
    live_targets = _build_live_targets(
        pegasus_name=args.pegasus_solver_name,
        zephyr_name=args.zephyr_solver_name,
    )

    selected_records, e3_manifest = _run_sparsified_frontiers(
        output_dir=output_dir,
        offline_embedding_rows=offline_embedding_rows,
        dense_reference_row=dense_reference_row,
        equity_instances=equity_instances,
        betting_matches=betting_matches,
        live_targets=live_targets,
        embedding_seed=args.embedding_seed,
        embedding_tries=args.embedding_tries,
        live_reads=args.live_reads,
        live_chain_strengths=tuple(args.live_chain_strengths),
        live_anneal_time=args.live_anneal_time,
        max_attempts=args.max_live_attempts,
    )
    e5_manifest = _run_template_reuse(
        output_dir=output_dir,
        equity_instances=equity_instances,
        equity_returns_source=args.equity_source,
        reuse_risk_aversion=args.reuse_risk_aversion,
        reuse_cardinality=args.reuse_cardinality,
        penalty=args.penalty,
        embedding_seed=args.embedding_seed,
        embedding_tries=args.embedding_tries,
        neighbor_count=args.equity_neighbor_count,
    )
    e6_manifest = _run_working_graph_robustness(
        output_dir=output_dir,
        selected_records=selected_records,
        live_targets=live_targets,
        embedding_seed=args.embedding_seed,
        embedding_tries=args.embedding_tries,
        live_reads=args.live_reads,
        live_anneal_time=args.live_anneal_time,
    )
    _update_main_manifest(
        output_dir,
        {
            "sparsified_frontier_live_stage": e3_manifest,
            "template_reuse_stage": e5_manifest,
            "working_graph_robustness_stage": e6_manifest,
        },
    )
    print(json.dumps({"E3": e3_manifest, "E5": e5_manifest, "E6": e6_manifest}, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
