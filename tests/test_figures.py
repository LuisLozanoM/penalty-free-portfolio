import numpy as np

from paper1.figures import (
    build_headline_figure_tables,
    figure1_dense_vs_sparse_graphs,
    figure4_regret_vs_qubit_overhead,
    figure5_chain_length_distribution,
    figure6_support_overlap_heatmap,
    figure7_validation_summary,
)
from paper1.results_io import ResultRow, build_plot_input_tables


def _sample_rows() -> list[ResultRow]:
    return [
        ResultRow(
            run_id="e1_threshold",
            phase="phase1",
            experiment="E1",
            case_study="equities",
            instance_id="inst_1",
            sparsifier="threshold",
            logical_nodes=4,
            logical_edges=3,
            regret=0.2,
            support_jaccard=0.5,
            feasible=True,
            extras={
                "optimizer_preserved": False,
                "sparse_solution": [1, 1, 0, 0],
            },
        ),
        ResultRow(
            run_id="e1_prior",
            phase="phase1",
            experiment="E1",
            case_study="equities",
            instance_id="inst_1",
            sparsifier="domain_prior",
            logical_nodes=4,
            logical_edges=2,
            regret=0.1,
            support_jaccard=0.75,
            feasible=True,
            extras={
                "optimizer_preserved": True,
                "sparse_solution": [1, 0, 1, 0],
            },
        ),
        ResultRow(
            run_id="e2_threshold_pegasus",
            phase="phase2",
            experiment="E2",
            case_study="equities",
            instance_id="inst_1",
            sparsifier="threshold",
            logical_nodes=4,
            logical_edges=3,
            extras={
                "topology_target": "pegasus_m16",
                "embeddable": True,
                "physical_qubits": 8,
                "qubit_overhead_ratio": 2.0,
                "mean_chain_length": 2.0,
                "max_chain_length": 3,
                "chain_length_distribution": [1, 2, 3],
                "embedding_time_seconds": 0.05,
            },
        ),
        ResultRow(
            run_id="e2_prior_zephyr",
            phase="phase2",
            experiment="E2",
            case_study="equities",
            instance_id="inst_1",
            sparsifier="domain_prior",
            logical_nodes=4,
            logical_edges=2,
            extras={
                "topology_target": "zephyr_m12",
                "embeddable": True,
                "physical_qubits": 4,
                "qubit_overhead_ratio": 1.0,
                "mean_chain_length": 1.0,
                "max_chain_length": 1,
                "chain_length_distribution": [1, 1],
                "embedding_time_seconds": 0.03,
            },
        ),
        ResultRow(
            run_id="val_equities",
            phase="phase4",
            experiment="validation",
            case_study="equities",
            instance_id="inst_1",
            sparsifier="dense_reference",
            logical_nodes=4,
            logical_edges=6,
            extras={
                "realized_return": 0.02,
                "naive_sharpe": 0.4,
                "psr": 0.7,
            },
        ),
        ResultRow(
            run_id="val_betting",
            phase="phase4",
            experiment="validation",
            case_study="betting",
            instance_id="slate_1",
            sparsifier="best_sparse:threshold",
            logical_nodes=9,
            logical_edges=9,
            extras={
                "realized_roi": 0.15,
                "hit_rate": 0.5,
                "expected_value_mean": 0.07,
                "brier_score": 0.18,
                "log_loss": 0.61,
            },
        ),
    ]


def test_headline_figure_tables_return_expected_keys():
    tables = build_plot_input_tables(_sample_rows(), bootstrap_draws=100, random_seed=5)
    figure_tables = build_headline_figure_tables(tables)

    assert set(figure_tables) == {
        "figure1_dense_vs_sparse_graphs",
        "figure2_embedding_topology_comparison",
        "figure3_embedding_frontier",
        "figure4_regret_vs_qubit_overhead",
        "figure5_chain_length_distribution",
        "figure6_support_overlap_heatmap",
        "figure7_validation_summary",
    }


def test_figure_tables_produce_tidy_outputs():
    tables = build_plot_input_tables(_sample_rows(), bootstrap_draws=100, random_seed=7)

    fig1 = figure1_dense_vs_sparse_graphs(tables)
    fig4 = figure4_regret_vs_qubit_overhead(tables)
    fig5 = figure5_chain_length_distribution(tables)
    fig6 = figure6_support_overlap_heatmap(tables)
    fig7 = figure7_validation_summary(tables)

    assert {"case_study", "sparsifier", "logical_edges", "logical_density"}.issubset(fig1.columns)
    assert {"topology_target", "regret_mean", "qubit_overhead_ratio_mean"}.issubset(fig4.columns)
    assert len(fig5) == 5
    assert np.isclose(fig5["chain_length"].mean(), 1.6)
    overlap_row = fig6[(fig6["sparsifier_left"] == "threshold") & (fig6["sparsifier_right"] == "domain_prior")]
    assert len(overlap_row) == 1
    assert np.isclose(overlap_row.iloc[0]["mean_support_jaccard"], 1.0 / 3.0)
    assert {"metric", "value", "ci_low", "ci_high"}.issubset(fig7.columns)
    assert set(fig7["metric"]) == {"realized_sharpe", "realized_roi"}
