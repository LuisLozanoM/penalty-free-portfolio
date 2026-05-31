import numpy as np

from paper1.formulations import (
    QuboProblem,
    build_exact_k_portfolio_qubo,
    evaluate_upper_triangular_qubo,
    solve_qubo_bruteforce,
    solve_qubo_exact_k_local_search,
    to_upper_triangular_qubo,
)
from paper1.metrics import compare_objectives
from paper1.sparsify import threshold_sparsify


def test_exact_k_penalty_prefers_correct_cardinality_small_case():
    mu = np.array([1.2, 0.9, 0.7])
    sigma = np.zeros((3, 3))
    problem = build_exact_k_portfolio_qubo(mu, sigma, risk_aversion=0.0, cardinality=1, penalty=10.0)

    result = solve_qubo_bruteforce(problem)

    assert int(result.sample.sum()) == 1
    assert np.array_equal(result.sample, np.array([1, 0, 0]))


def test_qubo_builder_matches_manual_two_asset_case():
    mu = np.array([1.0, 2.0])
    sigma = np.array([[0.1, 0.05], [0.05, 0.2]])
    problem = build_exact_k_portfolio_qubo(mu, sigma, risk_aversion=2.0, cardinality=1, penalty=5.0)

    expected = np.array([
        [-1.0 + (2.0 * 0.1) - 5.0, (2.0 * 0.05) + 5.0],
        [(2.0 * 0.05) + 5.0, -2.0 + (2.0 * 0.2) - 5.0],
    ])

    np.testing.assert_allclose(problem.matrix, expected)
    assert problem.offset == 5.0


def test_small_instance_bruteforce_solution_is_reproducible():
    mu = np.array([0.5, 0.3, 0.2, 0.1])
    sigma = np.array(
        [
            [0.2, 0.1, 0.0, 0.0],
            [0.1, 0.3, 0.1, 0.0],
            [0.0, 0.1, 0.4, 0.2],
            [0.0, 0.0, 0.2, 0.5],
        ]
    )
    problem = build_exact_k_portfolio_qubo(mu, sigma, risk_aversion=0.5, cardinality=2, penalty=6.0)

    left = solve_qubo_bruteforce(problem, cardinality=2)
    right = solve_qubo_bruteforce(problem, cardinality=2)

    assert left.energy == right.energy
    assert np.array_equal(left.sample, right.sample)
    assert left.evaluated == right.evaluated == 6


def test_exact_k_local_search_is_seed_reproducible():
    problem = QuboProblem(
        matrix=np.array(
            [
                [-1.8, 0.1, 0.0, 0.0],
                [0.1, -1.5, 0.2, 0.0],
                [0.0, 0.2, -0.7, 0.4],
                [0.0, 0.0, 0.4, -0.4],
            ]
        )
    )

    left = solve_qubo_exact_k_local_search(problem, cardinality=2, restarts=12, random_seed=7)
    right = solve_qubo_exact_k_local_search(problem, cardinality=2, restarts=12, random_seed=7)

    assert np.array_equal(left.sample, right.sample)
    assert np.isclose(left.energy, right.energy)
    assert int(left.sample.sum()) == 2
    assert left.restarts == right.restarts == 12


def test_exact_k_local_search_matches_bruteforce_on_easy_instance():
    problem = QuboProblem(
        matrix=np.array(
            [
                [-2.0, 0.1, 0.0, 0.0],
                [0.1, -1.7, 0.2, 0.0],
                [0.0, 0.2, -0.6, 0.3],
                [0.0, 0.0, 0.3, -0.2],
            ]
        )
    )

    exact = solve_qubo_bruteforce(problem, cardinality=2)
    heuristic = solve_qubo_exact_k_local_search(problem, cardinality=2, restarts=16, random_seed=3)

    assert np.array_equal(heuristic.sample, exact.sample)
    assert np.isclose(heuristic.energy, exact.energy)
    assert int(heuristic.sample.sum()) == 2


def test_dense_and_sparse_objective_functions_are_evaluated_consistently():
    dense = QuboProblem(
        matrix=np.array(
            [
                [-1.0, 0.4, 0.1],
                [0.4, -0.8, 0.3],
                [0.1, 0.3, -0.2],
            ]
        )
    )
    sparse = threshold_sparsify(dense, tau=0.25)
    sample = np.array([1, 0, 1])

    comparison = compare_objectives(dense, sparse, sample)

    assert comparison.dense_energy == dense.energy(sample)
    assert comparison.sparse_energy == sparse.energy(sample)
    assert comparison.signed_error == sparse.energy(sample) - dense.energy(sample)
    assert comparison.signed_error != 0.0


def test_upper_triangular_qubo_export_preserves_binary_energies():
    problem = QuboProblem(
        matrix=np.array(
            [
                [-1.0, 0.4, 0.1],
                [0.4, -0.8, 0.3],
                [0.1, 0.3, -0.2],
            ]
        ),
        offset=1.5,
    )

    upper, offset = to_upper_triangular_qubo(problem)
    sample = np.array([1, 0, 1])

    assert np.isclose(evaluate_upper_triangular_qubo(upper, sample, offset=offset), problem.energy(sample))
    np.testing.assert_allclose(
        upper,
        [
            [-1.0, 0.8, 0.2],
            [0.0, -0.8, 0.6],
            [0.0, 0.0, -0.2],
        ],
    )
