#!/usr/bin/env python3
"""Run betting live-QPU comparisons and equity exact-K post-processing replays."""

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

from paper1.datasets import (  # noqa: E402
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
from paper1.experiments import (  # noqa: E402
    ExperimentProblem,
    TopologyTarget,
    benchmark_embedding_frontier,
    build_betting_prior_mask_from_instance,
    build_equity_prior_mask_from_instance,
    correlation_from_covariance,
    embedding_runs_to_rows,
    extract_raw_qpu_samples,
    problem_record_from_instance,
    run_direct_qpu_sampling,
    run_embedding_frontier,
    solve_experiment_problem,
    sparsifier_spec_from_result_row,
    sparsify_record,
    summarize_postprocessed_samples,
    topology_target_from_sampler,
)
from paper1.qpu import get_live_sampler, require_live_qpu_ready  # noqa: E402
from paper1.results_io import (  # noqa: E402
    ResultRow,
    read_json,
    read_result_rows_jsonl,
    write_json,
    write_result_rows_csv,
    write_result_rows_jsonl,
)
IDEAL_TARGETS = [
    TopologyTarget(name="pegasus_m16", topology_family="pegasus", topology_size=16),
    TopologyTarget(name="zephyr_m12", topology_family="zephyr", topology_size=12),
]


def _write_rows(output_path: Path, stem: str, rows: list[ResultRow]) -> None:
    write_result_rows_jsonl(output_path / f"{stem}.jsonl", rows)
    write_result_rows_csv(output_path / f"{stem}.csv", rows)


def _with_self_reference(record: ExperimentProblem) -> ExperimentProblem:
    if record.reference_problem is not None:
        return record
    return ExperimentProblem(
        instance_id=record.instance_id,
        case_study=record.case_study,
        sparsifier=record.sparsifier,
        problem=record.problem,
        cardinality=record.cardinality,
        seed=record.seed,
        reference_problem=record.problem,
        extras=dict(record.extras),
    )


def _instance_family_id(instance_id: str) -> str:
    betting_match = re.fullmatch(r"(.+)_m\d+", instance_id)
    if betting_match is not None:
        return betting_match.group(1)
    equity_match = re.fullmatch(r"(.+)_n\d+(?:_fixed)?", instance_id)
    if equity_match is not None:
        return equity_match.group(1)
    return instance_id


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


def _load_betting_raw_instances(betting_source: Path) -> dict[str, Any]:
    matches = load_football_data_directory(betting_source)
    return {
        instance.instance_id: instance
        for instance in build_betting_slate_instances(
            matches,
            window_days=3,
            min_matches=1,
        )
    }


def _build_live_targets(*, pegasus_name: str, zephyr_name: str) -> list[TopologyTarget]:
    require_live_qpu_ready()
    pegasus_sampler = get_live_sampler(solver={"name__eq": pegasus_name})
    zephyr_sampler = get_live_sampler(solver={"name__eq": zephyr_name})
    targets = [
        topology_target_from_sampler(pegasus_sampler, name="live_pegasus"),
        topology_target_from_sampler(zephyr_sampler, name="live_zephyr"),
    ]
    expected = {
        "live_pegasus": pegasus_name,
        "live_zephyr": zephyr_name,
    }
    for target in targets:
        solver_name = str(target.solver_metadata.solver_name or "")
        if not solver_name.startswith(expected[target.name]):
            raise RuntimeError(f"Expected solver {expected[target.name]}, got {solver_name!r}.")
    return targets


def _representative_problem_row(rows: list[ResultRow]) -> ResultRow:
    return min(
        rows,
        key=lambda row: (
            float(row.extras.get("qubit_overhead_ratio") or float("inf")),
            float(row.extras.get("mean_chain_length") or float("inf")),
            row.run_id,
        ),
    )


def _select_betting_representative_rows(
    offline_embedding_rows: list[ResultRow],
    *,
    match_counts: tuple[int, ...] = (3, 5, 8),
) -> list[ResultRow]:
    eligible = [
        row
        for row in offline_embedding_rows
        if row.case_study == "betting"
        and row.experiment == "E2"
        and row.sparsifier == "domain_prior"
        and bool(row.extras.get("embeddable"))
        and int(row.extras.get("cardinality") or -1) in match_counts
    ]
    families: dict[str, set[int]] = {}
    for row in eligible:
        families.setdefault(_instance_family_id(row.instance_id), set()).add(int(row.extras["cardinality"]))

    preferred_family = max(
        families.items(),
        key=lambda item: (len(item[1]), sum(item[1]), item[0]),
    )[0]

    selections: list[ResultRow] = []
    for match_count in match_counts:
        family_rows = [
            row
            for row in eligible
            if _instance_family_id(row.instance_id) == preferred_family
            and row.instance_id.endswith(f"_m{match_count}")
            and int(row.extras["cardinality"]) == match_count
        ]
        if not family_rows:
            family_rows = [
                row
                for row in eligible
                if row.instance_id.endswith(f"_m{match_count}")
                and int(row.extras["cardinality"]) == match_count
            ]
        if not family_rows:
            continue
        grouped: dict[str, list[ResultRow]] = {}
        for row in family_rows:
            grouped.setdefault(row.instance_id, []).append(row)
        best = min(
            grouped.values(),
            key=lambda rows: (
                float(sum(float(row.extras.get("qubit_overhead_ratio") or 0.0) for row in rows) / len(rows)),
                rows[0].instance_id,
            ),
        )
        selections.append(_representative_problem_row(best))
    return selections


def _matching_dense_row(reference_row: ResultRow, offline_embedding_rows: list[ResultRow]) -> ResultRow:
    matches = [
        row
        for row in offline_embedding_rows
        if row.case_study == reference_row.case_study
        and row.instance_id == reference_row.instance_id
        and row.sparsifier == "dense"
        and row.extras.get("cardinality") == reference_row.extras.get("cardinality")
        and row.extras.get("risk_aversion") == reference_row.extras.get("risk_aversion")
        and row.extras.get("penalty") == reference_row.extras.get("penalty")
        and row.experiment == "E2"
    ]
    if not matches:
        raise RuntimeError(f"No dense row found for {reference_row.instance_id}.")
    return _representative_problem_row(matches)


def _reconstruct_problem_from_row(
    row: ResultRow,
    *,
    equity_instances: dict[str, Any],
    betting_raw_instances: dict[str, Any],
    self_reference_dense: bool = False,
) -> ExperimentProblem:
    extras = dict(row.extras)
    if row.case_study == "equities":
        match = re.fullmatch(r"(.+)_n(\d+)(?:_fixed)?", row.instance_id)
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
        raw_instance = betting_raw_instances[raw_id]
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
    record = dense_record if spec is None else sparsify_record(dense_record, spec)
    if self_reference_dense and record.sparsifier == "dense":
        record = _with_self_reference(record)
    return record


def _reference_solve(record: ExperimentProblem) -> Any:
    reference_problem = record.reference_problem if record.reference_problem is not None else record.problem
    reference_record = ExperimentProblem(
        instance_id=record.instance_id,
        case_study=record.case_study,
        sparsifier="dense_reference",
        problem=reference_problem,
        cardinality=record.cardinality,
        seed=record.seed,
        extras=dict(record.extras),
    )
    return solve_experiment_problem(
        reference_record,
        exact_cutoff=16,
        heuristic_restarts=128,
        random_seed=record.seed,
    )


def _run_betting_live_stage(
    *,
    output_dir: Path,
    offline_embedding_rows: list[ResultRow],
    equity_instances: dict[str, Any],
    betting_raw_instances: dict[str, Any],
    live_targets: list[TopologyTarget],
    embedding_seed: int,
    embedding_tries: int,
    live_reads: int,
    live_chain_strengths: tuple[float, ...],
    live_anneal_time: float,
) -> dict[str, Any]:
    betting_dir = output_dir / "live" / "betting_qpu"
    betting_dir.mkdir(parents=True, exist_ok=True)

    domain_prior_rows = _select_betting_representative_rows(offline_embedding_rows)
    selected_rows: list[ResultRow] = []
    selected_records: list[ExperimentProblem] = []
    for row in domain_prior_rows:
        dense_row = _matching_dense_row(row, offline_embedding_rows)
        dense_record = _reconstruct_problem_from_row(
            dense_row,
            equity_instances=equity_instances,
            betting_raw_instances=betting_raw_instances,
            self_reference_dense=True,
        )
        sparse_record = _reconstruct_problem_from_row(
            row,
            equity_instances=equity_instances,
            betting_raw_instances=betting_raw_instances,
        )
        selected_rows.extend([dense_row, row])
        selected_records.extend([dense_record, sparse_record])

    ideal_embedding_rows = run_embedding_frontier(
        selected_records,
        IDEAL_TARGETS,
        random_seeds=(embedding_seed,),
        tries=embedding_tries,
        phase="phase3",
        experiment="E2_betting_selected",
    )

    live_embedding_runs = benchmark_embedding_frontier(
        selected_records,
        live_targets,
        random_seeds=(embedding_seed,),
        tries=embedding_tries,
    )
    live_embedding_rows = embedding_runs_to_rows(
        live_embedding_runs,
        phase="phase3",
        experiment="E3_betting_live_embedding",
    )
    live_qpu_rows = run_direct_qpu_sampling(
        [run for run in live_embedding_runs if run.result.stats.embeddable],
        reads=live_reads,
        chain_strengths=live_chain_strengths,
        anneal_time=live_anneal_time,
        phase="phase3",
        experiment="E3_betting_live",
    )

    _write_rows(betting_dir, "ideal_embedding", ideal_embedding_rows)
    _write_rows(betting_dir, "live_embedding", live_embedding_rows)
    _write_rows(betting_dir, "live_qpu_sampling", live_qpu_rows)

    summary: dict[str, Any] = {}
    for row in live_qpu_rows:
        key = f"{row.instance_id}:{row.sparsifier}:{row.solver.solver_name}:{row.solver.chain_strength}"
        summary[key] = {
            "logical_edges": int(row.logical_edges),
            "feasible_sample_rate": row.extras.get("feasible_sample_rate"),
            "mean_chain_break_fraction": row.extras.get("mean_chain_break_fraction"),
            "best_sparse_energy": row.extras.get("best_sparse_energy"),
            "exact_hit_sparse": row.extras.get("exact_hit_sparse"),
            "exact_hit_reference": row.extras.get("exact_hit_reference"),
        }

    manifest = {
        "selected_instances": [
            {
                "instance_id": row.instance_id,
                "sparsifier": row.sparsifier,
                "logical_nodes": int(row.logical_nodes),
                "logical_edges": int(row.logical_edges),
                "risk_aversion": row.extras.get("risk_aversion"),
                "cardinality": row.extras.get("cardinality"),
            }
            for row in selected_rows
        ],
        "reads": live_reads,
        "chain_strengths": list(live_chain_strengths),
        "anneal_time": live_anneal_time,
        "paths": {
            "ideal_embedding_jsonl": str(betting_dir / "ideal_embedding.jsonl"),
            "ideal_embedding_csv": str(betting_dir / "ideal_embedding.csv"),
            "live_embedding_jsonl": str(betting_dir / "live_embedding.jsonl"),
            "live_embedding_csv": str(betting_dir / "live_embedding.csv"),
            "qpu_jsonl": str(betting_dir / "live_qpu_sampling.jsonl"),
            "qpu_csv": str(betting_dir / "live_qpu_sampling.csv"),
        },
        "row_counts": {
            "E2_betting_selected": len(ideal_embedding_rows),
            "E3_betting_live_embedding": len(live_embedding_rows),
            "E3_betting_live": len(live_qpu_rows),
        },
        "qpu_summary": summary,
    }
    write_json(betting_dir / "manifest.json", manifest)
    return manifest


def _selected_sparse_equity_rows(
    offline_embedding_rows: list[ResultRow],
    output_dir: Path,
) -> tuple[ResultRow, list[ResultRow]]:
    by_run_id = {row.run_id: row for row in offline_embedding_rows}

    dense_manifest = read_json(output_dir / "live" / "frontier_manifest.json")
    dense_row = by_run_id[dense_manifest["selected_frontier_rows"][0]["run_id"]]

    sparse_manifest = read_json(output_dir / "live" / "e3_sparsified_frontier_manifest.json")
    sparse_rows: list[ResultRow] = []
    for entry in sparse_manifest["selected_attempts"].values():
        candidate_run_id = entry["selected_attempt"]["candidate"]["run_id"]
        sparse_rows.append(by_run_id[candidate_run_id])
    return dense_row, sparse_rows


def _run_equity_postprocessing_stage(
    *,
    output_dir: Path,
    offline_embedding_rows: list[ResultRow],
    equity_instances: dict[str, Any],
    betting_raw_instances: dict[str, Any],
    live_targets: list[TopologyTarget],
    embedding_seed: int,
    embedding_tries: int,
    live_reads: int,
    live_chain_strengths: tuple[float, ...],
    live_anneal_time: float,
) -> dict[str, Any]:
    post_dir = output_dir / "live" / "equity_postprocessed"
    post_dir.mkdir(parents=True, exist_ok=True)

    dense_row, sparse_rows = _selected_sparse_equity_rows(offline_embedding_rows, output_dir)
    records = [
        _reconstruct_problem_from_row(
            dense_row,
            equity_instances=equity_instances,
            betting_raw_instances=betting_raw_instances,
            self_reference_dense=True,
        )
    ]
    records.extend(
        _reconstruct_problem_from_row(
            row,
            equity_instances=equity_instances,
            betting_raw_instances=betting_raw_instances,
        )
        for row in sparse_rows
    )

    embedding_runs = benchmark_embedding_frontier(
        records,
        live_targets,
        random_seeds=(embedding_seed,),
        tries=embedding_tries,
    )
    replay_rows = run_direct_qpu_sampling(
        [run for run in embedding_runs if run.result.stats.embeddable],
        reads=live_reads,
        chain_strengths=live_chain_strengths,
        anneal_time=live_anneal_time,
        phase="phase3",
        experiment="E3_equity_replay",
        capture_raw_samples=True,
    )

    record_map: dict[tuple[str, str], ExperimentProblem] = {
        (record.instance_id, record.sparsifier): record for record in records
    }
    reference_cache: dict[tuple[Any, ...], Any] = {}
    postprocessed_rows: list[ResultRow] = []
    for row in replay_rows:
        record = record_map[(row.instance_id, row.sparsifier)]
        reference_problem = record.reference_problem if record.reference_problem is not None else record.problem
        cache_key = (
            row.instance_id,
            row.sparsifier,
            int(record.cardinality or 0),
            float(record.extras.get("risk_aversion") or 0.0),
            float(record.extras.get("penalty") or 0.0),
            reference_problem.offset,
            reference_problem.matrix.tobytes(),
        )
        if cache_key not in reference_cache:
            reference_cache[cache_key] = _reference_solve(record)
        reference_solve = reference_cache[cache_key]
        raw_samples, _, raw_occurrences, _ = extract_raw_qpu_samples(row)
        summary = summarize_postprocessed_samples(
            record,
            raw_samples,
            occurrences=raw_occurrences,
            reference_problem=reference_problem,
            reference_sample=reference_solve.sample,
            reference_energy=reference_solve.energy,
        )
        extras = {
            "source_run_id": row.run_id,
            "original_feasible_sample_rate": row.extras.get("feasible_sample_rate"),
            "original_mean_chain_break_fraction": row.extras.get("mean_chain_break_fraction"),
            "original_best_sparse_energy": row.extras.get("best_sparse_energy"),
            "original_best_reference_energy": row.extras.get("best_reference_energy"),
            "reference_solution_method": reference_solve.solver_method,
            "reference_solution_exact": reference_solve.exact,
            "reference_solution_restarts": reference_solve.restarts,
            **summary,
            **{
                key: value
                for key, value in row.extras.items()
                if key
                in {
                    "topology_target",
                    "risk_aversion",
                    "cardinality",
                    "penalty",
                    "candidate_sparsifier",
                    "candidate_attempt_rank",
                    "embedding_physical_qubits",
                    "embedding_mean_chain_length",
                    "embedding_max_chain_length",
                }
            },
        }
        postprocessed_rows.append(
            ResultRow(
                run_id=f"{row.run_id}:postprocessed",
                phase="phase3",
                experiment="E3_equity_postprocessed",
                case_study=row.case_study,
                instance_id=row.instance_id,
                sparsifier=row.sparsifier,
                logical_nodes=row.logical_nodes,
                logical_edges=row.logical_edges,
                dense_energy=summary["best_postprocessed_reference_energy"],
                sparse_energy=summary["best_postprocessed_sparse_energy"],
                regret=summary["postprocessed_regret"],
                support_jaccard=summary["postprocessed_support_jaccard"],
                feasible=True,
                seed=row.seed,
                solver=row.solver,
                extras=extras,
            )
        )

    _write_rows(post_dir, "equity_replay_raw", replay_rows)
    _write_rows(post_dir, "equity_postprocessed_summary", postprocessed_rows)

    comparison: dict[str, Any] = {}
    for sparsifier in sorted({row.sparsifier for row in postprocessed_rows}):
        subset = [row for row in postprocessed_rows if row.sparsifier == sparsifier]
        best = min(
            subset,
            key=lambda row: (
                float(row.regret if row.regret is not None else float("inf")),
                -float(row.support_jaccard if row.support_jaccard is not None else -1.0),
                row.run_id,
            ),
        )
        comparison[sparsifier] = {
            "instance_id": best.instance_id,
            "best_postprocessed_regret": best.regret,
            "best_postprocessed_support_jaccard": best.support_jaccard,
            "best_postprocessed_reference_energy": best.dense_energy,
            "solver_name": best.solver.solver_name,
            "chain_strength": best.solver.chain_strength,
            "original_feasible_sample_rate": best.extras.get("original_feasible_sample_rate"),
            "original_mean_chain_break_fraction": best.extras.get("original_mean_chain_break_fraction"),
        }

    manifest = {
        "selected_dense_row": {
            "run_id": dense_row.run_id,
            "instance_id": dense_row.instance_id,
            "logical_nodes": int(dense_row.logical_nodes),
            "logical_edges": int(dense_row.logical_edges),
        },
        "selected_sparse_rows": [
            {
                "run_id": row.run_id,
                "instance_id": row.instance_id,
                "sparsifier": row.sparsifier,
                "logical_nodes": int(row.logical_nodes),
                "logical_edges": int(row.logical_edges),
            }
            for row in sparse_rows
        ],
        "reads": live_reads,
        "chain_strengths": list(live_chain_strengths),
        "anneal_time": live_anneal_time,
        "paths": {
            "raw_jsonl": str(post_dir / "equity_replay_raw.jsonl"),
            "raw_csv": str(post_dir / "equity_replay_raw.csv"),
            "postprocessed_jsonl": str(post_dir / "equity_postprocessed_summary.jsonl"),
            "postprocessed_csv": str(post_dir / "equity_postprocessed_summary.csv"),
        },
        "row_counts": {
            "E3_equity_replay": len(replay_rows),
            "E3_equity_postprocessed": len(postprocessed_rows),
        },
        "comparison": comparison,
    }
    write_json(post_dir / "manifest.json", manifest)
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
    parser.add_argument("--pegasus-solver-name", default="Advantage_system4.1")
    parser.add_argument("--zephyr-solver-name", default="Advantage2_system1")  # was Advantage2_system1.13 (renamed 2026-04-10)
    args = parser.parse_args()

    ensure_standard_directories()
    output_dir = args.results_dir
    output_dir.mkdir(parents=True, exist_ok=True)

    offline_embedding_rows = read_result_rows_jsonl(output_dir / "e2_real_data_embedding.jsonl")
    equity_instances = _load_equity_instances(args.equity_source)
    betting_raw_instances = _load_betting_raw_instances(args.betting_source)
    live_targets = _build_live_targets(
        pegasus_name=args.pegasus_solver_name,
        zephyr_name=args.zephyr_solver_name,
    )

    betting_manifest = _run_betting_live_stage(
        output_dir=output_dir,
        offline_embedding_rows=offline_embedding_rows,
        equity_instances=equity_instances,
        betting_raw_instances=betting_raw_instances,
        live_targets=live_targets,
        embedding_seed=args.embedding_seed,
        embedding_tries=args.embedding_tries,
        live_reads=args.live_reads,
        live_chain_strengths=tuple(args.live_chain_strengths),
        live_anneal_time=args.live_anneal_time,
    )
    equity_postprocessed_manifest = _run_equity_postprocessing_stage(
        output_dir=output_dir,
        offline_embedding_rows=offline_embedding_rows,
        equity_instances=equity_instances,
        betting_raw_instances=betting_raw_instances,
        live_targets=live_targets,
        embedding_seed=args.embedding_seed,
        embedding_tries=args.embedding_tries,
        live_reads=args.live_reads,
        live_chain_strengths=tuple(args.live_chain_strengths),
        live_anneal_time=args.live_anneal_time,
    )
    _update_main_manifest(
        output_dir,
        {
            "betting_qpu_stage": betting_manifest,
            "equity_postprocessed_stage": equity_postprocessed_manifest,
        },
    )
    print(
        json.dumps(
            {
                "betting_qpu_stage": betting_manifest,
                "equity_postprocessed_stage": equity_postprocessed_manifest,
            },
            indent=2,
            sort_keys=True,
        )
    )


if __name__ == "__main__":
    main()
