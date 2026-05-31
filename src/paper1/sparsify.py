"""Main-text sparsifiers for Paper 1."""

from __future__ import annotations

from typing import Sequence

import numpy as np

from paper1.formulations import QuboProblem


def _off_diagonal_mask(size: int) -> np.ndarray:
    mask = np.ones((size, size), dtype=bool)
    np.fill_diagonal(mask, False)
    return mask


def _coerce_symmetric_mask(mask: Sequence[Sequence[bool]] | np.ndarray, size: int) -> np.ndarray:
    mask_array = np.asarray(mask, dtype=bool)
    if mask_array.shape != (size, size):
        raise ValueError("mask must match the QUBO shape.")
    if not np.array_equal(mask_array, mask_array.T):
        raise ValueError("mask must be symmetric.")
    mask_array = mask_array.copy()
    np.fill_diagonal(mask_array, False)
    return mask_array


def apply_edge_mask(problem: QuboProblem, keep_edges: Sequence[Sequence[bool]] | np.ndarray) -> QuboProblem:
    mask = _coerce_symmetric_mask(keep_edges, problem.size)
    sparse_matrix = np.diag(np.diag(problem.matrix))
    sparse_matrix[mask] = problem.matrix[mask]
    sparse_matrix = 0.5 * (sparse_matrix + sparse_matrix.T)
    return problem.with_matrix(sparse_matrix)


def logical_edge_count(problem: QuboProblem) -> int:
    off_diagonal = np.triu(np.abs(problem.matrix) > 0.0, k=1)
    return int(np.count_nonzero(off_diagonal))


def threshold_sparsify(problem: QuboProblem, tau: float) -> QuboProblem:
    if tau < 0:
        raise ValueError("tau must be non-negative.")
    size = problem.size
    keep_mask = _off_diagonal_mask(size) & (np.abs(problem.matrix) >= float(tau))
    return apply_edge_mask(problem, keep_mask)


def top_k_degree_sparsify(problem: QuboProblem, degree_cap: int) -> QuboProblem:
    if degree_cap < 0:
        raise ValueError("degree_cap must be non-negative.")
    size = problem.size
    if degree_cap >= max(0, size - 1):
        keep_mask = _off_diagonal_mask(size)
        return apply_edge_mask(problem, keep_mask)

    degrees = np.zeros(size, dtype=int)
    keep_mask = np.zeros((size, size), dtype=bool)
    weighted_edges: list[tuple[float, int, int]] = []

    for left in range(size):
        for right in range(left + 1, size):
            weight = float(abs(problem.matrix[left, right]))
            weighted_edges.append((-weight, left, right))

    # Ties fall back to (left, right) order via tuple sorting. That biases the selection
    # toward lower-index edges, but keeps the degree-capped graph deterministic.
    for _, left, right in sorted(weighted_edges):
        if degrees[left] >= degree_cap or degrees[right] >= degree_cap:
            continue
        if problem.matrix[left, right] == 0.0:
            continue
        keep_mask[left, right] = True
        keep_mask[right, left] = True
        degrees[left] += 1
        degrees[right] += 1

    return apply_edge_mask(problem, keep_mask)


def domain_prior_mask_sparsify(
    problem: QuboProblem,
    prior_mask: Sequence[Sequence[bool]] | np.ndarray,
) -> QuboProblem:
    keep_mask = _coerce_symmetric_mask(prior_mask, problem.size)
    return apply_edge_mask(problem, keep_mask)


def domain_prior_plus_residual_sparsify(
    problem: QuboProblem,
    prior_mask: Sequence[Sequence[bool]] | np.ndarray,
    residual_edges: int,
    *,
    importance_matrix: Sequence[Sequence[float]] | np.ndarray | None = None,
) -> QuboProblem:
    if residual_edges < 0:
        raise ValueError("residual_edges must be non-negative.")

    keep_mask = _coerce_symmetric_mask(prior_mask, problem.size)
    importance = problem.matrix if importance_matrix is None else np.asarray(importance_matrix, dtype=float)
    if importance.shape != problem.matrix.shape:
        raise ValueError("importance_matrix must match the QUBO shape.")

    candidates: list[tuple[float, int, int]] = []
    for left in range(problem.size):
        for right in range(left + 1, problem.size):
            if keep_mask[left, right]:
                continue
            score = float(abs(importance[left, right]))
            if score == 0.0 and problem.matrix[left, right] == 0.0:
                continue
            candidates.append((-score, left, right))

    for _, left, right in sorted(candidates)[:residual_edges]:
        keep_mask[left, right] = True
        keep_mask[right, left] = True

    return apply_edge_mask(problem, keep_mask)
