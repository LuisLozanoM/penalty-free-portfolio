import numpy as np

from paper1.results_io import (
    ResultRow,
    SolverMetadata,
    bootstrap_mean_interval,
    build_plot_input_tables,
    embedding_plot_table,
    preservation_plot_table,
    read_json,
    read_result_rows_jsonl,
    required_solver_metadata_fields,
    result_rows_to_frame,
    validation_plot_table,
    write_json,
    write_plot_input_tables,
    write_result_rows_jsonl,
)


def test_result_row_serialization_roundtrip(tmp_path):
    row = ResultRow(
        run_id="run-1",
        phase="phase2",
        experiment="offline_sparsify_sweep",
        case_study="equities",
        instance_id="inst-001",
        sparsifier="threshold",
        logical_nodes=12,
        logical_edges=24,
        dense_energy=-1.3,
        sparse_energy=-1.1,
        regret=0.2,
        support_jaccard=0.5,
        feasible=True,
        seed=9,
        solver=SolverMetadata(solver_name="offline", topology_family="ideal"),
        extras={"tau": 0.3},
    )
    path = tmp_path / "rows.jsonl"

    write_result_rows_jsonl(path, [row])
    loaded = read_result_rows_jsonl(path)

    assert loaded == [row]


def test_metadata_json_contains_required_solver_fields(tmp_path):
    metadata = SolverMetadata(solver_name="Advantage", topology_family="zephyr")
    path = tmp_path / "metadata.json"

    write_json(path, metadata)
    payload = read_json(path)

    assert set(required_solver_metadata_fields()).issubset(payload.keys())
    assert payload["solver_name"] == "Advantage"
    assert payload["topology_family"] == "zephyr"


def test_plot_input_tables_have_required_columns():
    row = ResultRow(
        run_id="run-2",
        phase="phase1",
        experiment="offline_exact_check",
        case_study="betting",
        instance_id="inst-002",
        sparsifier="domain_prior",
        logical_nodes=9,
        logical_edges=11,
    )

    frame = result_rows_to_frame([row])

    required_columns = {
        "run_id",
        "phase",
        "experiment",
        "case_study",
        "instance_id",
        "sparsifier",
        "logical_nodes",
        "logical_edges",
        "solver_solver_name",
    }
    assert required_columns.issubset(set(frame.columns))


def test_bootstrap_mean_interval_returns_finite_bounds():
    low, high = bootstrap_mean_interval([1.0, 2.0, 3.0, 4.0], draws=200, random_seed=7)

    assert low is not None and high is not None
    assert low <= 2.5 <= high


def test_preservation_plot_table_aggregates_core_metrics():
    rows = [
        ResultRow(
            run_id="e1_a",
            phase="phase1",
            experiment="E1",
            case_study="equities",
            instance_id="inst_a",
            sparsifier="threshold",
            logical_nodes=12,
            logical_edges=20,
            regret=0.1,
            support_jaccard=0.5,
            feasible=True,
            extras={"optimizer_preserved": True},
        ),
        ResultRow(
            run_id="e1_b",
            phase="phase1",
            experiment="E1",
            case_study="equities",
            instance_id="inst_b",
            sparsifier="threshold",
            logical_nodes=12,
            logical_edges=20,
            regret=0.3,
            support_jaccard=0.7,
            feasible=False,
            extras={"optimizer_preserved": False},
        ),
    ]

    table = preservation_plot_table(rows, bootstrap_draws=200, random_seed=3)

    assert len(table) == 1
    assert np.isclose(table.loc[0, "regret_mean"], 0.2)
    assert np.isclose(table.loc[0, "support_jaccard_mean"], 0.6)
    assert np.isclose(table.loc[0, "feasible_rate_mean"], 0.5)
    assert np.isclose(table.loc[0, "optimizer_preserved_rate_mean"], 0.5)


def test_embedding_and_validation_plot_tables_include_relevant_columns(tmp_path):
    rows = [
        ResultRow(
            run_id="e2_a",
            phase="phase2",
            experiment="E2",
            case_study="betting",
            instance_id="embed_1",
            sparsifier="domain_prior",
            logical_nodes=9,
            logical_edges=9,
            extras={
                "topology_target": "zephyr_m12",
                "embeddable": True,
                "qubit_overhead_ratio": 2.0,
                "mean_chain_length": 1.5,
                "embedding_time_seconds": 0.05,
            },
        ),
        ResultRow(
            run_id="val_a",
            phase="phase4",
            experiment="validation",
            case_study="betting",
            instance_id="bet_1",
            sparsifier="best_sparse:domain_prior",
            logical_nodes=9,
            logical_edges=9,
            extras={
                "realized_roi": 0.2,
                "hit_rate": 0.5,
                "expected_value_mean": 0.1,
                "brier_score": 0.18,
                "log_loss": 0.62,
            },
        ),
        ResultRow(
            run_id="val_b",
            phase="phase4",
            experiment="validation",
            case_study="betting",
            instance_id="bet_2",
            sparsifier="best_sparse:domain_prior",
            logical_nodes=9,
            logical_edges=9,
            extras={
                "realized_roi": 0.0,
                "hit_rate": 0.33,
                "expected_value_mean": 0.04,
                "brier_score": 0.22,
                "log_loss": 0.74,
            },
        ),
    ]

    embedding_table = embedding_plot_table(rows, bootstrap_draws=200, random_seed=5)
    validation_table = validation_plot_table(rows, bootstrap_draws=200, random_seed=6)
    tables = build_plot_input_tables(rows, bootstrap_draws=200, random_seed=7)
    written = write_plot_input_tables(tmp_path, tables)

    assert "embeddable_rate_mean" in embedding_table.columns
    assert np.isclose(embedding_table.loc[0, "embeddable_rate_mean"], 1.0)
    assert "realized_roi_mean" in validation_table.columns
    assert "brier_score_mean" in validation_table.columns
    assert "preservation_detail" in tables
    assert "embedding_detail" in tables
    assert "validation_detail" in tables
    assert len(written) == 6
    assert all(path.exists() for path in written)
