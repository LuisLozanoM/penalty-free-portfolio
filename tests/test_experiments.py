from types import SimpleNamespace

import dimod
import numpy as np
import pandas as pd

from paper1.experiments import (
    ExperimentProblem,
    SparsifierSpec,
    TopologyTarget,
    benchmark_embedding_frontier,
    build_betting_prior_mask_from_instance,
    build_random_exact_k_sample,
    build_sparsifier_grid,
    embedding_summary_frame,
    experiment_problem_key,
    evaluate_selection_out_of_sample,
    extract_raw_qpu_samples,
    find_equity_template_reuse_instances,
    greedy_construct_exact_k,
    identify_frontier_embedding_rows,
    identify_sparsified_frontier_embedding_rows,
    problem_record_from_instance,
    rank_embedding_frontier_rows,
    run_dense_vs_sparse_preservation,
    run_direct_qpu_sampling,
    run_domain_prior_vs_naive,
    run_embedding_frontier,
    run_template_reuse_experiment,
    run_working_graph_robustness,
    select_best_embedding_problem,
    solve_experiment_problem,
    sparsifier_spec_from_result_row,
    sparsify_record,
    summarize_postprocessed_samples,
    threshold_value_from_quantile,
)
from paper1.datasets import PortfolioInstance, build_betting_slate_instances
from paper1.formulations import QuboProblem, solve_qubo_bruteforce
from paper1.graph_priors import mask_from_edge_list
from paper1.results_io import ResultRow, SolverMetadata


def _toy_instance() -> PortfolioInstance:
    return PortfolioInstance(
        instance_id="toy_equities",
        case_study="equities",
        as_of_date=np.datetime64("2026-03-01"),
        labels=("A", "B", "C", "D"),
        mu=np.array([0.08, 0.03, 0.06, 0.01], dtype=float),
        sigma=np.array(
            [
                [0.20, 0.06, 0.02, 0.01],
                [0.06, 0.18, 0.04, 0.00],
                [0.02, 0.04, 0.16, 0.05],
                [0.01, 0.00, 0.05, 0.15],
            ],
            dtype=float,
        ),
        metadata={"source": "unit-test"},
    )


def _dense_record() -> ExperimentProblem:
    return problem_record_from_instance(
        _toy_instance(),
        risk_aversion=0.5,
        cardinality=2,
        penalty=2.0,
        seed=7,
    )


def test_problem_record_from_instance_builds_qubo():
    record = _dense_record()

    assert record.problem.size == 4
    assert record.cardinality == 2
    assert record.problem.labels == ("A", "B", "C", "D")


def test_dense_vs_sparse_preservation_returns_regret_rows():
    dense = _dense_record()
    prior_mask = mask_from_edge_list(dense.problem.size, [(0, 1), (1, 2), (2, 3)])

    rows = run_dense_vs_sparse_preservation(
        dense,
        sparsifier_specs=[
            SparsifierSpec("threshold", {"tau": 2.15}),
            SparsifierSpec("domain_prior_plus_residual", {"prior_mask": prior_mask, "residual_edges": 1}),
        ],
    )

    assert len(rows) == 2
    assert all(row.experiment == "E1" for row in rows)
    assert all(row.regret is not None for row in rows)
    assert all("optimizer_preserved" in row.extras for row in rows)


def test_greedy_construct_exact_k_returns_feasible_low_energy_sample():
    problem = QuboProblem(
        matrix=np.array(
            [
                [-4.0, 0.0, 0.0],
                [0.0, -1.0, 0.0],
                [0.0, 0.0, -2.0],
            ],
            dtype=float,
        )
    )

    sample = greedy_construct_exact_k(problem, 2)

    assert sample.tolist() == [1, 0, 1]


def test_threshold_value_from_quantile_uses_nonzero_off_diagonal_weights():
    problem = QuboProblem(
        matrix=np.array(
            [
                [0.0, 0.2, 0.0, 0.9],
                [0.2, 0.0, 0.4, 0.0],
                [0.0, 0.4, 0.0, 0.7],
                [0.9, 0.0, 0.7, 0.0],
            ],
            dtype=float,
        )
    )

    tau = threshold_value_from_quantile(problem, 0.5)

    assert np.isclose(tau, 0.55)


def test_build_sparsifier_grid_includes_main_text_methods():
    dense = _dense_record()
    prior_mask = mask_from_edge_list(dense.problem.size, [(0, 1), (2, 3)])

    specs = build_sparsifier_grid(
        dense,
        prior_mask=prior_mask,
        threshold_quantiles=(0.5, 0.75),
        top_k_grid=(1, 2),
        residual_edges_grid=(1, 3),
    )

    names = [spec.name for spec in specs]
    assert names.count("threshold") == 2
    assert names.count("top_k") == 2
    assert names.count("domain_prior") == 1
    assert names.count("domain_prior_plus_residual") == 2


def test_embedding_frontier_rows_include_target_metrics():
    dense = _dense_record()
    sparse = sparsify_record(dense, SparsifierSpec("top_k", {"degree_cap": 1}))

    rows = run_embedding_frontier(
        [sparse],
        [
            TopologyTarget(name="pegasus_m4", topology_family="pegasus", topology_size=4),
            TopologyTarget(name="zephyr_m3", topology_family="zephyr", topology_size=3),
        ],
        random_seeds=(7,),
        tries=5,
    )

    assert len(rows) == 2
    assert all(row.experiment == "E2" for row in rows)
    assert all("physical_qubits" in row.extras for row in rows)
    assert {row.extras["topology_target"] for row in rows} == {"pegasus_m4", "zephyr_m3"}


def test_embedding_summary_frame_aggregates_seeded_rows_per_problem_and_topology():
    rows = [
        ResultRow(
            run_id="e2:a",
            phase="phase6",
            experiment="E2",
            case_study="equities",
            instance_id="equities_20251231_n49",
            sparsifier="threshold",
            logical_nodes=49,
            logical_edges=100,
            seed=0,
            extras={
                "cardinality": 12,
                "risk_aversion": 1.0,
                "penalty": 4.0,
                "tau_quantile": 0.5,
                "topology_target": "pegasus_m16",
                "embeddable": True,
                "physical_qubits": 80,
                "qubit_overhead_ratio": 80 / 49,
                "mean_chain_length": 1.6,
                "max_chain_length": 3,
                "embedding_time_seconds": 0.2,
            },
        ),
        ResultRow(
            run_id="e2:b",
            phase="phase6",
            experiment="E2",
            case_study="equities",
            instance_id="equities_20251231_n49",
            sparsifier="threshold",
            logical_nodes=49,
            logical_edges=100,
            seed=1,
            extras={
                "cardinality": 12,
                "risk_aversion": 1.0,
                "penalty": 4.0,
                "tau_quantile": 0.5,
                "topology_target": "pegasus_m16",
                "embeddable": True,
                "physical_qubits": 90,
                "qubit_overhead_ratio": 90 / 49,
                "mean_chain_length": 1.8,
                "max_chain_length": 4,
                "embedding_time_seconds": 0.3,
            },
        ),
    ]

    summary = embedding_summary_frame(rows)

    assert len(summary) == 1
    row = summary.iloc[0]
    assert row["topology_target"] == "pegasus_m16"
    assert row["n_rows"] == 2
    assert np.isclose(row["physical_qubits_mean"], 85.0)
    assert np.isclose(row["mean_chain_length_mean"], 1.7)


def test_select_best_embedding_problem_prefers_low_chain_sparse_candidate():
    rows = [
        ResultRow(
            run_id="dense-peg",
            phase="phase6",
            experiment="E2",
            case_study="equities",
            instance_id="equities_20251231_n49",
            sparsifier="dense",
            logical_nodes=49,
            logical_edges=1176,
            seed=0,
            extras={
                "cardinality": 12,
                "risk_aversion": 1.0,
                "penalty": 4.0,
                "topology_target": "pegasus_m16",
                "embeddable": True,
                "physical_qubits": 180,
                "qubit_overhead_ratio": 180 / 49,
                "mean_chain_length": 5.0,
                "max_chain_length": 9,
                "embedding_time_seconds": 1.0,
            },
        ),
        ResultRow(
            run_id="dense-zeph",
            phase="phase6",
            experiment="E2",
            case_study="equities",
            instance_id="equities_20251231_n49",
            sparsifier="dense",
            logical_nodes=49,
            logical_edges=1176,
            seed=0,
            extras={
                "cardinality": 12,
                "risk_aversion": 1.0,
                "penalty": 4.0,
                "topology_target": "zephyr_m12",
                "embeddable": True,
                "physical_qubits": 140,
                "qubit_overhead_ratio": 140 / 49,
                "mean_chain_length": 4.0,
                "max_chain_length": 8,
                "embedding_time_seconds": 0.8,
            },
        ),
        ResultRow(
            run_id="threshold-peg",
            phase="phase6",
            experiment="E2",
            case_study="equities",
            instance_id="equities_20251231_n49",
            sparsifier="threshold",
            logical_nodes=49,
            logical_edges=120,
            seed=0,
            extras={
                "cardinality": 12,
                "risk_aversion": 1.0,
                "penalty": 4.0,
                "tau_quantile": 0.5,
                "topology_target": "pegasus_m16",
                "embeddable": True,
                "physical_qubits": 75,
                "qubit_overhead_ratio": 75 / 49,
                "mean_chain_length": 1.5,
                "max_chain_length": 3,
                "embedding_time_seconds": 0.2,
            },
        ),
        ResultRow(
            run_id="threshold-zeph",
            phase="phase6",
            experiment="E2",
            case_study="equities",
            instance_id="equities_20251231_n49",
            sparsifier="threshold",
            logical_nodes=49,
            logical_edges=120,
            seed=0,
            extras={
                "cardinality": 12,
                "risk_aversion": 1.0,
                "penalty": 4.0,
                "tau_quantile": 0.5,
                "topology_target": "zephyr_m12",
                "embeddable": True,
                "physical_qubits": 68,
                "qubit_overhead_ratio": 68 / 49,
                "mean_chain_length": 1.3,
                "max_chain_length": 3,
                "embedding_time_seconds": 0.2,
            },
        ),
        ResultRow(
            run_id="prior-peg",
            phase="phase6",
            experiment="E2",
            case_study="equities",
            instance_id="equities_20251231_n49",
            sparsifier="domain_prior",
            logical_nodes=49,
            logical_edges=96,
            seed=0,
            extras={
                "cardinality": 12,
                "risk_aversion": 1.0,
                "penalty": 4.0,
                "topology_target": "pegasus_m16",
                "embeddable": True,
                "physical_qubits": 60,
                "qubit_overhead_ratio": 60 / 49,
                "mean_chain_length": 1.1,
                "max_chain_length": 2,
                "embedding_time_seconds": 0.15,
            },
        ),
        ResultRow(
            run_id="prior-zeph",
            phase="phase6",
            experiment="E2",
            case_study="equities",
            instance_id="equities_20251231_n49",
            sparsifier="domain_prior",
            logical_nodes=49,
            logical_edges=96,
            seed=0,
            extras={
                "cardinality": 12,
                "risk_aversion": 1.0,
                "penalty": 4.0,
                "topology_target": "zephyr_m12",
                "embeddable": True,
                "physical_qubits": 55,
                "qubit_overhead_ratio": 55 / 49,
                "mean_chain_length": 1.0,
                "max_chain_length": 2,
                "embedding_time_seconds": 0.15,
            },
        ),
    ]

    best = select_best_embedding_problem(
        rows,
        topology_targets=("pegasus_m16", "zephyr_m12"),
        allowed_sparsifiers=("threshold", "domain_prior"),
    )

    assert best is not None
    assert best["sparsifier"] == "domain_prior"
    assert best["logical_edges"] == 96
    assert set(best["topology_metrics"]) == {"pegasus_m16", "zephyr_m12"}


def test_benchmark_embedding_frontier_uses_integer_variable_embeddings():
    dense = _dense_record()
    target = TopologyTarget(name="pegasus_m4", topology_family="pegasus", topology_size=4)

    runs = benchmark_embedding_frontier([dense], [target], random_seeds=(7,), tries=5)

    assert len(runs) == 1
    assert set(runs[0].result.embedding) == {0, 1, 2, 3}


def test_benchmark_embedding_frontier_reuses_results_for_duplicate_graphs():
    base = _dense_record()
    duplicate = ExperimentProblem(
        instance_id="toy_equities_alt",
        case_study=base.case_study,
        sparsifier=base.sparsifier,
        problem=QuboProblem(matrix=np.array(base.problem.matrix, copy=True), labels=("W", "X", "Y", "Z")),
        cardinality=3,
        seed=19,
        extras={"risk_aversion": 0.5, "cardinality": 3, "penalty": 2.0},
    )
    target = TopologyTarget(name="pegasus_m4", topology_family="pegasus", topology_size=4)

    runs = benchmark_embedding_frontier([base, duplicate], [target], random_seeds=(7,), tries=5)

    assert len(runs) == 2
    assert runs[0].result is runs[1].result


def test_direct_qpu_sampling_runner_works_with_offline_sampler():
    problem = QuboProblem(matrix=np.array([[-1.0, 0.5], [0.5, -0.8]], dtype=float))
    record = ExperimentProblem(
        instance_id="toy_qpu",
        case_study="equities",
        sparsifier="threshold",
        problem=problem,
        cardinality=1,
        seed=11,
    )
    sampler = dimod.StructureComposite(dimod.ExactSolver(), [0, 1, 2], [(0, 1), (1, 2)])
    target = TopologyTarget(
        name="offline_structure",
        topology_family="pegasus",
        topology_size=3,
        target_graph=None,
        sampler=sampler,
    )

    runs = benchmark_embedding_frontier([record], [target], random_seeds=(7,), tries=5)
    rows = run_direct_qpu_sampling(runs, reads=4, chain_strengths=(1.25,))

    assert len(rows) == 1
    assert rows[0].experiment == "E3"
    assert rows[0].sparse_energy is not None
    assert rows[0].solver.reads == 4
    assert rows[0].extras["sample_diversity"] > 0.0


def test_direct_qpu_sampling_can_capture_raw_samples():
    problem = QuboProblem(matrix=np.array([[-1.0, 0.5], [0.5, -0.8]], dtype=float))
    record = ExperimentProblem(
        instance_id="toy_qpu_raw",
        case_study="equities",
        sparsifier="dense",
        problem=problem,
        cardinality=1,
        seed=13,
        reference_problem=problem,
    )
    sampler = dimod.StructureComposite(dimod.ExactSolver(), [0, 1, 2], [(0, 1), (1, 2)])
    target = TopologyTarget(
        name="offline_structure",
        topology_family="pegasus",
        topology_size=3,
        target_graph=None,
        sampler=sampler,
    )

    runs = benchmark_embedding_frontier([record], [target], random_seeds=(7,), tries=5)
    rows = run_direct_qpu_sampling(runs, reads=4, chain_strengths=(1.25,), capture_raw_samples=True)
    samples, energies, occurrences, chain_breaks = extract_raw_qpu_samples(rows[0])

    assert samples.shape[1] == 2
    assert len(samples) == len(energies) == len(occurrences)
    assert int(occurrences.sum()) == rows[0].extras["total_occurrences"]
    assert chain_breaks is None or np.allclose(chain_breaks, 0.0)


def test_summarize_postprocessed_samples_projects_to_reference_metrics():
    sparse_problem = QuboProblem(
        matrix=np.array(
            [
                [-3.0, 0.0, 0.0],
                [0.0, -1.0, 0.0],
                [0.0, 0.0, -2.0],
            ],
            dtype=float,
        )
    )
    reference_problem = QuboProblem(
        matrix=np.array(
            [
                [-4.0, 0.0, 0.0],
                [0.0, -1.0, 0.0],
                [0.0, 0.0, -2.0],
            ],
            dtype=float,
        )
    )
    record = ExperimentProblem(
        instance_id="postprocess_case",
        case_study="equities",
        sparsifier="domain_prior",
        problem=sparse_problem,
        cardinality=2,
        reference_problem=reference_problem,
    )
    raw_samples = np.array([[1, 1, 1], [1, 0, 0]], dtype=int)
    occurrences = np.array([3, 1], dtype=int)
    reference_optimum = np.array([1, 0, 1], dtype=int)

    summary = summarize_postprocessed_samples(
        record,
        raw_samples,
        occurrences=occurrences,
        reference_problem=reference_problem,
        reference_sample=reference_optimum,
        reference_energy=reference_problem.energy(reference_optimum),
    )

    assert summary["postprocessed_feasible_rate"] == 1.0
    assert summary["best_postprocessed_sample"] == [1, 0, 1]
    assert np.isclose(summary["postprocessed_regret"], 0.0)
    assert np.isclose(summary["postprocessed_support_jaccard"], 1.0)


def test_domain_prior_vs_naive_matches_budget_for_naive_methods():
    dense = _dense_record()
    prior_mask = mask_from_edge_list(dense.problem.size, [(0, 1), (2, 3)])

    rows = run_domain_prior_vs_naive(dense, prior_mask=prior_mask, target_edge_counts=(2,))

    threshold_rows = [row for row in rows if row.sparsifier == "threshold"]
    top_k_rows = [row for row in rows if row.sparsifier == "top_k"]
    residual_rows = [row for row in rows if row.sparsifier == "domain_prior_plus_residual"]

    assert len(rows) == 4
    assert threshold_rows[0].logical_edges <= 2
    assert top_k_rows[0].logical_edges <= 2
    assert residual_rows[0].logical_edges == 2


def test_solve_experiment_problem_uses_local_search_above_cutoff():
    dense = _dense_record()

    result = solve_experiment_problem(dense, exact_cutoff=2, heuristic_restarts=10, random_seed=7)

    assert result.solver_method == "local_search"
    assert result.exact is False
    assert int(result.sample.sum()) == 2
    assert result.restarts == 10


def test_solve_experiment_problem_uses_bruteforce_within_cutoff():
    dense = _dense_record()
    exact = solve_qubo_bruteforce(dense.problem, dense.cardinality)

    result = solve_experiment_problem(dense, exact_cutoff=4)

    assert result.solver_method == "bruteforce"
    assert result.exact is True
    assert np.array_equal(result.sample, exact.sample)
    assert np.isclose(result.energy, exact.energy)


def test_evaluate_selection_out_of_sample_for_equities_returns_psr_fields():
    dates = pd.bdate_range("2024-03-01", periods=8)
    returns = pd.DataFrame(
        {
            "A": [0.01, 0.00, 0.02, 0.01, 0.03, 0.01, 0.00, 0.02],
            "B": [-0.01, 0.01, 0.00, 0.02, -0.01, 0.01, 0.01, 0.00],
            "C": [0.00, 0.01, 0.01, 0.00, 0.02, -0.01, 0.01, 0.01],
            "D": [0.02, 0.00, -0.01, 0.01, 0.01, 0.00, 0.02, 0.01],
        },
        index=dates,
    )
    instance = PortfolioInstance(
        instance_id="equity_eval",
        case_study="equities",
        as_of_date=dates[3],
        labels=("A", "C", "D"),
        mu=np.array([0.1, 0.2, 0.3]),
        sigma=np.eye(3),
        evaluation_window_start=dates[4],
        evaluation_window_end=dates[7],
    )

    metrics = evaluate_selection_out_of_sample(
        instance,
        np.array([1, 0, 1]),
        equity_returns=returns,
        method_label="dense",
    )

    assert metrics["selected_labels"] == ["A", "D"]
    assert metrics["track_record_length"] == 4
    assert "psr" in metrics
    assert "min_trl" in metrics


def test_evaluate_selection_out_of_sample_for_betting_returns_roi_fields():
    matches = pd.DataFrame(
        {
            "date": pd.to_datetime(["2024-01-05", "2024-01-06"]),
            "league": ["E0", "E0"],
            "home_team": ["A", "C"],
            "away_team": ["B", "D"],
            "result": ["H", "D"],
            "odds_home": [2.0, 2.1],
            "odds_draw": [3.4, 3.2],
            "odds_away": [4.1, 3.9],
            "consensus_home": [0.50, 0.45],
            "consensus_draw": [0.27, 0.29],
            "consensus_away": [0.23, 0.26],
            "match_id": ["m1", "m2"],
        }
    )
    instance = build_betting_slate_instances(matches, window_days=3, min_matches=1)[0]

    metrics = evaluate_selection_out_of_sample(
        instance,
        np.array([1, 0, 0, 0, 1, 0]),
        betting_matches=matches,
        method_label="sparse",
    )

    assert metrics["selected_labels"] == ["m1:H", "m2:D"]
    assert metrics["num_wins"] == 2
    assert np.isclose(metrics["realized_roi"], 1.6)
    assert np.isclose(metrics["expected_value_mean"], ((2.0 * 0.50 - 1.0) + (3.2 * 0.29 - 1.0)) / 2.0)
    # Both selected bets won: m1:H (p=0.50) and m2:D (p=0.29)
    assert np.isclose(metrics["brier_score"], 0.37705, atol=1e-4)
    assert np.isclose(metrics["log_loss"], 0.9655, atol=1e-3)


def test_build_random_exact_k_sample_is_seed_reproducible():
    left = build_random_exact_k_sample(6, 2, random_seed=9)
    right = build_random_exact_k_sample(6, 2, random_seed=9)

    assert np.array_equal(left, right)
    assert int(left.sum()) == 2


def test_experiment_problem_key_matches_between_record_and_result_row():
    dense = _dense_record()
    sparse = sparsify_record(dense, SparsifierSpec("threshold", {"tau": 2.15, "tau_quantile": 0.5}))
    row = run_dense_vs_sparse_preservation(
        dense,
        sparsifier_specs=[SparsifierSpec("threshold", {"tau": 2.15, "tau_quantile": 0.5})],
    )[0]

    assert experiment_problem_key(sparse) == experiment_problem_key(row)


def test_identify_frontier_embedding_rows_picks_largest_per_topology():
    rows = [
        ResultRow(
            run_id="r1",
            phase="phase2",
            experiment="E2",
            case_study="equities",
            instance_id="a",
            sparsifier="threshold",
            logical_nodes=12,
            logical_edges=20,
            extras={"topology_target": "pegasus_m16", "embeddable": True, "qubit_overhead_ratio": 2.0},
        ),
        ResultRow(
            run_id="r2",
            phase="phase2",
            experiment="E2",
            case_study="equities",
            instance_id="b",
            sparsifier="threshold",
            logical_nodes=16,
            logical_edges=18,
            extras={"topology_target": "pegasus_m16", "embeddable": True, "qubit_overhead_ratio": 2.5},
        ),
        ResultRow(
            run_id="r3",
            phase="phase2",
            experiment="E2",
            case_study="equities",
            instance_id="c",
            sparsifier="domain_prior",
            logical_nodes=14,
            logical_edges=10,
            extras={"topology_target": "zephyr_m12", "embeddable": True, "qubit_overhead_ratio": 1.2},
        ),
    ]

    frontier = identify_frontier_embedding_rows(rows)

    assert len(frontier) == 2
    assert {row.run_id for row in frontier} == {"r2", "r3"}


def test_rank_embedding_frontier_rows_prefers_sparser_candidate_at_same_size():
    rows = [
        ResultRow(
            run_id="dense_like",
            phase="phase2",
            experiment="E2",
            case_study="equities",
            instance_id="a",
            sparsifier="threshold",
            logical_nodes=24,
            logical_edges=180,
            extras={"topology_target": "pegasus_m16", "embeddable": True, "qubit_overhead_ratio": 2.5},
        ),
        ResultRow(
            run_id="sparser",
            phase="phase2",
            experiment="E2",
            case_study="equities",
            instance_id="b",
            sparsifier="threshold",
            logical_nodes=24,
            logical_edges=120,
            extras={"topology_target": "pegasus_m16", "embeddable": True, "qubit_overhead_ratio": 1.8},
        ),
    ]

    ranked = rank_embedding_frontier_rows(rows, sparsifier="threshold", topology_target="pegasus_m16")

    assert [row.run_id for row in ranked] == ["sparser", "dense_like"]


def test_identify_sparsified_frontier_embedding_rows_groups_by_topology_and_sparsifier():
    rows = [
        ResultRow(
            run_id="threshold_p",
            phase="phase2",
            experiment="E2",
            case_study="equities",
            instance_id="a",
            sparsifier="threshold",
            logical_nodes=24,
            logical_edges=120,
            extras={"topology_target": "pegasus_m16", "embeddable": True, "qubit_overhead_ratio": 1.8},
        ),
        ResultRow(
            run_id="topk_p",
            phase="phase2",
            experiment="E2",
            case_study="equities",
            instance_id="b",
            sparsifier="top_k",
            logical_nodes=24,
            logical_edges=24,
            extras={"topology_target": "pegasus_m16", "embeddable": True, "qubit_overhead_ratio": 1.0},
        ),
        ResultRow(
            run_id="threshold_z",
            phase="phase2",
            experiment="E2",
            case_study="equities",
            instance_id="c",
            sparsifier="threshold",
            logical_nodes=24,
            logical_edges=118,
            extras={"topology_target": "zephyr_m12", "embeddable": True, "qubit_overhead_ratio": 1.7},
        ),
    ]

    selected = identify_sparsified_frontier_embedding_rows(
        rows,
        sparsifiers=("threshold", "top_k"),
        topology_targets=("pegasus_m16", "zephyr_m12"),
    )

    assert [row.run_id for row in selected] == ["threshold_p", "topk_p", "threshold_z"]


def test_find_equity_template_reuse_instances_finds_fixed_label_consecutive_sequence():
    shared_labels = tuple(f"L{i}" for i in range(20))
    same_graph_sigma = np.eye(20)
    varied_mu = [
        np.linspace(0.01, 0.20, 20),
        np.linspace(0.02, 0.21, 20),
        np.linspace(0.03, 0.22, 20),
    ]
    instances = [
        PortfolioInstance(
            instance_id=f"reuse_{index}",
            case_study="equities",
            as_of_date=np.datetime64(f"2024-0{index+1}-29"),
            labels=shared_labels,
            mu=mu,
            sigma=same_graph_sigma,
        )
        for index, mu in enumerate(varied_mu, start=1)
    ]

    found = find_equity_template_reuse_instances(instances, size_options=(16,), sequence_length=3, neighbor_count=2)

    assert len(found) == 3
    assert [instance.instance_id for instance in found] == [
        "reuse_1_n16_fixed",
        "reuse_2_n16_fixed",
        "reuse_3_n16_fixed",
    ]
    assert found[0].labels == found[1].labels == found[2].labels


def test_sparsifier_spec_from_result_row_reconstructs_threshold_and_prior_rows():
    threshold_row = ResultRow(
        run_id="threshold_row",
        phase="phase2",
        experiment="E2",
        case_study="equities",
        instance_id="toy",
        sparsifier="threshold",
        logical_nodes=4,
        logical_edges=3,
        extras={"tau": 2.15, "tau_quantile": 0.5},
    )
    prior_row = ResultRow(
        run_id="prior_row",
        phase="phase2",
        experiment="E2",
        case_study="equities",
        instance_id="toy",
        sparsifier="domain_prior_plus_residual",
        logical_nodes=4,
        logical_edges=3,
        extras={"residual_edges": 2},
    )
    prior_mask = mask_from_edge_list(4, [(0, 1), (1, 2)])
    importance = np.ones((4, 4), dtype=float)

    threshold_spec = sparsifier_spec_from_result_row(threshold_row)
    prior_spec = sparsifier_spec_from_result_row(prior_row, prior_mask=prior_mask, importance_matrix=importance)

    assert threshold_spec == SparsifierSpec("threshold", {"tau": 2.15, "tau_quantile": 0.5})
    assert prior_spec.name == "domain_prior_plus_residual"
    assert prior_spec.params["prior_mask"] is prior_mask
    assert prior_spec.params["residual_edges"] == 2
    assert prior_spec.params["importance_matrix"] is importance


def test_betting_prior_mask_from_instance_forms_same_match_cliques():
    instance = PortfolioInstance(
        instance_id="betting_prior",
        case_study="betting",
        as_of_date=np.datetime64("2026-03-01"),
        labels=("m1:H", "m1:D", "m2:A"),
        mu=np.array([0.1, 0.2, 0.3]),
        sigma=np.eye(3),
    )

    prior_mask = build_betting_prior_mask_from_instance(instance)

    assert prior_mask[0, 1]
    assert not prior_mask[0, 2]
    assert not prior_mask[1, 2]


def test_template_reuse_marks_reusable_windows():
    base = np.array(
        [
            [-1.0, 0.9, 0.0, 0.0],
            [0.9, -0.8, 0.7, 0.0],
            [0.0, 0.7, -0.6, 0.6],
            [0.0, 0.0, 0.6, -0.5],
        ],
        dtype=float,
    )
    problems = [
        ExperimentProblem(
            instance_id=f"reuse_{index}",
            case_study="equities",
            sparsifier="domain_prior",
            problem=QuboProblem(matrix=base * scale),
            cardinality=2,
        )
        for index, scale in enumerate((1.0, 1.1, 0.95), start=1)
    ]

    rows = run_template_reuse_experiment(
        problems,
        TopologyTarget(name="pegasus_m4", topology_family="pegasus", topology_size=4),
        random_seed=7,
        tries=5,
    )

    assert len(rows) == 3
    assert rows[0].extras["embedding_reused"] is False
    assert rows[1].extras["embedding_reused"] is True
    assert rows[2].extras["embedding_reused"] is True
    assert "sparse_solution_energy" in rows[0].extras
    assert rows[0].extras["solution_method"] in {"bruteforce", "local_search"}


class _WorkingGraphSampler:
    def __init__(self, graph_id: str):
        self.nodelist = [0, 1, 2]
        self.edgelist = [(0, 1), (1, 2)]
        self.properties = {
            "graph_id": graph_id,
            "num_active_qubits": 3,
            "num_active_couplers": 2,
            "topology": {"type": "pegasus"},
        }
        self.solver = SimpleNamespace(id=f"solver_{graph_id}")


def test_working_graph_robustness_captures_solver_graph_ids():
    problem = ExperimentProblem(
        instance_id="robustness_case",
        case_study="equities",
        sparsifier="domain_prior",
        problem=QuboProblem(
            matrix=np.array(
                [
                    [0.0, 1.0, 0.0],
                    [1.0, 0.0, 1.0],
                    [0.0, 1.0, 0.0],
                ],
                dtype=float,
            )
        ),
    )

    rows = run_working_graph_robustness(
        [problem],
        [_WorkingGraphSampler("graph_a"), _WorkingGraphSampler("graph_b")],
        random_seeds=(7,),
        tries=5,
    )

    assert len(rows) == 2
    assert {row.solver.graph_id for row in rows} == {"graph_a", "graph_b"}
