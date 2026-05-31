import numpy as np

from paper1.formulations import QuboProblem
from paper1.sparsify import (
    domain_prior_mask_sparsify,
    domain_prior_plus_residual_sparsify,
    logical_edge_count,
    threshold_sparsify,
    top_k_degree_sparsify,
)


def _dense_problem() -> QuboProblem:
    matrix = np.array(
        [
            [-1.0, 0.9, 0.8, 0.1, 0.2],
            [0.9, -1.2, 0.4, 0.7, 0.3],
            [0.8, 0.4, -0.7, 0.6, 0.5],
            [0.1, 0.7, 0.6, -0.5, 0.9],
            [0.2, 0.3, 0.5, 0.9, -0.4],
        ]
    )
    return QuboProblem(matrix=matrix)


def _degrees(problem: QuboProblem) -> np.ndarray:
    adjacency = np.abs(problem.matrix) > 0.0
    np.fill_diagonal(adjacency, False)
    return adjacency.sum(axis=1)


def test_threshold_sparsifier_monotone_in_tau():
    dense = _dense_problem()
    sparse_low = threshold_sparsify(dense, tau=0.25)
    sparse_high = threshold_sparsify(dense, tau=0.75)

    assert logical_edge_count(sparse_low) >= logical_edge_count(sparse_high)


def test_topk_sparsifier_respects_degree_cap():
    dense = _dense_problem()
    sparse = top_k_degree_sparsify(dense, degree_cap=2)

    assert np.all(_degrees(sparse) <= 2)


def test_domain_prior_mask_never_adds_forbidden_edges():
    dense = _dense_problem()
    prior_mask = np.array(
        [
            [False, True, False, False, False],
            [True, False, True, False, False],
            [False, True, False, True, False],
            [False, False, True, False, True],
            [False, False, False, True, False],
        ]
    )

    sparse = domain_prior_mask_sparsify(dense, prior_mask)
    sparse_edges = np.abs(sparse.matrix) > 0.0
    np.fill_diagonal(sparse_edges, False)

    assert not np.any(sparse_edges & ~prior_mask)


def test_residual_edge_adder_adds_at_most_r_edges():
    dense = _dense_problem()
    prior_mask = np.array(
        [
            [False, True, False, False, False],
            [True, False, True, False, False],
            [False, True, False, False, False],
            [False, False, False, False, True],
            [False, False, False, True, False],
        ]
    )

    sparse = domain_prior_plus_residual_sparsify(dense, prior_mask, residual_edges=2)
    sparse_edges = np.triu(np.abs(sparse.matrix) > 0.0, k=1)
    prior_edges = np.triu(prior_mask, k=1)
    added_edges = sparse_edges & ~prior_edges

    assert int(np.count_nonzero(added_edges)) <= 2


def test_sparsifiers_keep_diagonal_terms_unchanged():
    dense = _dense_problem()
    prior_mask = np.array(
        [
            [False, True, False, False, False],
            [True, False, True, False, False],
            [False, True, False, True, False],
            [False, False, True, False, True],
            [False, False, False, True, False],
        ]
    )
    sparsified = [
        threshold_sparsify(dense, tau=0.3),
        top_k_degree_sparsify(dense, degree_cap=2),
        domain_prior_mask_sparsify(dense, prior_mask),
        domain_prior_plus_residual_sparsify(dense, prior_mask, residual_edges=2),
    ]

    for sparse in sparsified:
        np.testing.assert_allclose(np.diag(sparse.matrix), np.diag(dense.matrix))
