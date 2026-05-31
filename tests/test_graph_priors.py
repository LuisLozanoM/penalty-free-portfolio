import numpy as np
import pandas as pd

from paper1.datasets import (
    build_betting_selection_table,
    load_football_data_1x2,
)
from paper1.graph_priors import (
    build_betting_prior_graph,
    build_betting_settlement_graph,
    build_equity_correlation_graph,
    build_group_graph,
    build_knn_graph_from_similarity,
    build_residual_graph_from_similarity,
)


def test_equity_cluster_graph_is_symmetric():
    returns = pd.DataFrame(
        {
            "A": [0.01, 0.02, 0.03, 0.02, 0.01],
            "B": [0.011, 0.019, 0.031, 0.021, 0.009],
            "C": [0.02, 0.01, -0.01, 0.00, 0.02],
            "D": [0.019, 0.011, -0.009, 0.001, 0.019],
        }
    )

    graph = build_equity_correlation_graph(returns, neighbor_count=1, absolute=False, min_correlation=0.5)

    assert np.array_equal(graph, graph.T)


def test_equity_prior_builder_respects_requested_degree_or_neighbor_count():
    returns = pd.DataFrame(
        {
            "A": [0.01, 0.02, 0.03, 0.02, 0.01],
            "B": [0.011, 0.019, 0.031, 0.021, 0.009],
            "C": [0.02, 0.01, -0.01, 0.00, 0.02],
            "D": [0.019, 0.011, -0.009, 0.001, 0.019],
        }
    )

    graph = build_equity_correlation_graph(returns, neighbor_count=1, absolute=False, min_correlation=0.5)
    expected = np.array(
        [
            [False, True, False, False],
            [True, False, False, False],
            [False, False, False, True],
            [False, False, True, False],
        ]
    )

    assert np.array_equal(graph, expected)


def test_equity_supersector_hook_adds_group_edges():
    labels = ["A", "B", "C", "D"]
    group_mapping = {"A": "g1", "C": "g1", "B": "g2", "D": "g2"}

    graph = build_group_graph(labels, group_mapping)

    assert graph[0, 2]
    assert graph[1, 3]
    assert not graph[0, 1]


def test_same_match_1x2_outcomes_form_clique():
    match_ids = ["m1", "m1", "m1", "m2", "m2", "m2"]

    graph = build_betting_settlement_graph(match_ids)

    assert graph[0, 1] and graph[0, 2] and graph[1, 2]
    assert graph[3, 4] and graph[3, 5] and graph[4, 5]


def test_betting_prior_excludes_cross_match_edges_before_residuals():
    match_ids = ["m1", "m1", "m1", "m2", "m2", "m2"]

    graph = build_betting_prior_graph(match_ids)

    assert not graph[0, 3]
    assert not graph[1, 4]
    assert not graph[2, 5]


def test_residual_edge_builder_adds_top_similarity_edges():
    similarity = np.array(
        [
            [0.0, 0.9, 0.2, 0.7],
            [0.9, 0.0, 0.6, 0.1],
            [0.2, 0.6, 0.0, 0.8],
            [0.7, 0.1, 0.8, 0.0],
        ]
    )
    base = np.array(
        [
            [False, True, False, False],
            [True, False, False, False],
            [False, False, False, False],
            [False, False, False, False],
        ]
    )

    graph = build_residual_graph_from_similarity(similarity, residual_edges=2, base_mask=base)

    assert graph[2, 3]
    assert graph[0, 3]


def test_knn_builder_does_not_add_zero_similarity_edges():
    similarity = np.zeros((4, 4))

    graph = build_knn_graph_from_similarity(similarity, neighbor_count=2)

    assert not graph.any()


def test_residual_edge_builder_skips_zero_similarity_edges():
    similarity = np.zeros((4, 4))

    graph = build_residual_graph_from_similarity(similarity, residual_edges=3)

    assert not graph.any()


def test_knn_degree_can_exceed_neighbor_count_after_symmetrization():
    """Verify that symmetric kNN can produce degrees > neighbor_count.

    Node B is in the top-1 of both A and C but nominates only A itself,
    so after symmetrization B ends up with degree 2 despite neighbor_count=1.
    """
    similarity = np.array(
        [
            [0.0, 0.9, 0.1],
            [0.9, 0.0, 0.8],
            [0.1, 0.8, 0.0],
        ]
    )
    graph = build_knn_graph_from_similarity(similarity, neighbor_count=1)

    # B (index 1) is nominated by both A and C
    degree_b = graph[1].sum()
    assert degree_b == 2, "symmetric kNN should allow degree > neighbor_count"


def test_betting_loader_to_settlement_graph_pipeline(tmp_path):
    """Integration: load CSV -> selection table -> settlement graph -> verify cliques."""
    csv_path = tmp_path / "epl.csv"
    csv_path.write_text(
        "\n".join(
            [
                "Div,Date,HomeTeam,AwayTeam,FTR,B365H,B365D,B365A",
                "E0,05/01/2024,Arsenal,Chelsea,H,2.00,3.40,4.10",
                "E0,05/01/2024,Liverpool,Everton,D,1.80,3.60,4.60",
                "E0,06/01/2024,Spurs,ManCity,A,3.20,3.30,2.10",
            ]
        ),
        encoding="utf-8",
    )

    matches = load_football_data_1x2(csv_path, season="2023/2024")
    selections = build_betting_selection_table(matches)
    match_ids = selections["match_id"].tolist()
    graph = build_betting_settlement_graph(match_ids)

    n_matches = matches["match_id"].nunique()
    assert len(selections) == n_matches * 3  # 3 outcomes per match

    # Each match's 3 outcomes form a clique (3 edges), no cross-match edges
    for m_id in matches["match_id"].unique():
        indices = [i for i, mid in enumerate(match_ids) if mid == m_id]
        assert len(indices) == 3
        # all pairs within the match are connected
        assert graph[indices[0], indices[1]]
        assert graph[indices[0], indices[2]]
        assert graph[indices[1], indices[2]]

    # cross-match edges are absent
    match_id_list = matches["match_id"].unique().tolist()
    for i, m1 in enumerate(match_id_list):
        for m2 in match_id_list[i + 1:]:
            idx1 = [j for j, mid in enumerate(match_ids) if mid == m1]
            idx2 = [j for j, mid in enumerate(match_ids) if mid == m2]
            for a in idx1:
                for b in idx2:
                    assert not graph[a, b]
