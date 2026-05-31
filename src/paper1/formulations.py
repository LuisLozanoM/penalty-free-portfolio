"""Portfolio QUBO formulations and exact small-instance solvers."""

from __future__ import annotations

from dataclasses import dataclass
from itertools import combinations
from typing import Iterator, Sequence

import numpy as np


def _as_vector(values: Sequence[float] | np.ndarray, *, name: str) -> np.ndarray:
    vector = np.asarray(values, dtype=float)
    if vector.ndim != 1:
        raise ValueError(f"{name} must be a one-dimensional vector.")
    return vector


def _as_square_matrix(values: Sequence[Sequence[float]] | np.ndarray, *, name: str) -> np.ndarray:
    matrix = np.asarray(values, dtype=float)
    if matrix.ndim != 2 or matrix.shape[0] != matrix.shape[1]:
        raise ValueError(f"{name} must be a square matrix.")
    return 0.5 * (matrix + matrix.T)


@dataclass(frozen=True, eq=False)
class QuboProblem:
    """Symmetric QUBO matrix with an explicit constant offset."""

    matrix: np.ndarray
    offset: float = 0.0
    labels: tuple[str, ...] | None = None

    def __post_init__(self) -> None:
        matrix = _as_square_matrix(self.matrix, name="matrix")
        if self.labels is not None and len(self.labels) != matrix.shape[0]:
            raise ValueError("labels must match the QUBO dimension.")
        object.__setattr__(self, "matrix", matrix)
        object.__setattr__(self, "offset", float(self.offset))

    @property
    def size(self) -> int:
        return int(self.matrix.shape[0])

    def energy(self, sample: Sequence[int] | np.ndarray) -> float:
        return evaluate_qubo(self, sample)

    def with_matrix(self, matrix: Sequence[Sequence[float]] | np.ndarray) -> "QuboProblem":
        return QuboProblem(matrix=np.asarray(matrix, dtype=float), offset=self.offset, labels=self.labels)


@dataclass(frozen=True, eq=False)
class BruteforceResult:
    sample: np.ndarray
    energy: float
    evaluated: int
    cardinality: int | None


@dataclass(frozen=True, eq=False)
class HeuristicResult:
    sample: np.ndarray
    energy: float
    evaluated: int
    cardinality: int
    restarts: int
    moves: int


def build_exact_k_portfolio_qubo(
    mu: Sequence[float] | np.ndarray,
    sigma: Sequence[Sequence[float]] | np.ndarray,
    risk_aversion: float,
    cardinality: int,
    penalty: float,
    *,
    labels: Sequence[str] | None = None,
) -> QuboProblem:
    """Build the binary exact-K portfolio QUBO.

    The objective is:
        -mu^T x + lambda x^T Sigma x + A (1^T x - K)^2
    represented as:
        offset + x^T Q x
    """

    mu_vec = _as_vector(mu, name="mu")
    sigma_mat = _as_square_matrix(sigma, name="sigma")
    if sigma_mat.shape[0] != mu_vec.shape[0]:
        raise ValueError("mu and sigma must agree on the universe size.")
    if not 0 <= cardinality <= mu_vec.shape[0]:
        raise ValueError("cardinality must be between 0 and the universe size.")
    if penalty < 0:
        raise ValueError("penalty must be non-negative.")

    size = mu_vec.shape[0]
    matrix = (-np.diag(mu_vec)) + (float(risk_aversion) * sigma_mat)
    matrix = matrix + (float(penalty) * np.ones((size, size), dtype=float))
    matrix = matrix - (2.0 * float(penalty) * cardinality * np.eye(size, dtype=float))
    offset = float(penalty) * float(cardinality**2)
    tuple_labels = tuple(labels) if labels is not None else None
    return QuboProblem(matrix=matrix, offset=offset, labels=tuple_labels)


def evaluate_qubo(problem: QuboProblem, sample: Sequence[int] | np.ndarray) -> float:
    sample_vec = np.asarray(sample, dtype=float)
    if sample_vec.ndim != 1 or sample_vec.shape[0] != problem.size:
        raise ValueError("sample must be a one-dimensional vector matching the QUBO size.")
    return float(problem.offset + sample_vec @ problem.matrix @ sample_vec)


def to_upper_triangular_qubo(problem: QuboProblem) -> tuple[np.ndarray, float]:
    """Convert the full symmetric x^T Q x form into D-Wave's upper-triangular QUBO.

    For binary variables, a symmetric full matrix contributes each off-diagonal term twice:
        x^T Q x = sum_i Q_ii x_i + 2 sum_{i < j} Q_ij x_i x_j
    The exported upper-triangular form therefore doubles the strict upper triangle.
    """

    upper = np.triu(problem.matrix, k=1) * 2.0
    upper = upper + np.diag(np.diag(problem.matrix))
    return upper, problem.offset


def evaluate_upper_triangular_qubo(
    upper_qubo: Sequence[Sequence[float]] | np.ndarray,
    sample: Sequence[int] | np.ndarray,
    *,
    offset: float = 0.0,
) -> float:
    upper = np.asarray(upper_qubo, dtype=float)
    if upper.ndim != 2 or upper.shape[0] != upper.shape[1]:
        raise ValueError("upper_qubo must be a square matrix.")
    sample_vec = np.asarray(sample, dtype=float)
    if sample_vec.ndim != 1 or sample_vec.shape[0] != upper.shape[0]:
        raise ValueError("sample must be a one-dimensional vector matching the QUBO size.")
    total = float(offset)
    for left in range(upper.shape[0]):
        total += float(upper[left, left] * sample_vec[left])
        for right in range(left + 1, upper.shape[0]):
            total += float(upper[left, right] * sample_vec[left] * sample_vec[right])
    return total


def to_qubo_dict(problem: QuboProblem) -> tuple[dict[tuple[int, int], float], float]:
    upper, offset = to_upper_triangular_qubo(problem)
    coefficients: dict[tuple[int, int], float] = {}
    for left in range(problem.size):
        diagonal = float(upper[left, left])
        if diagonal != 0.0:
            coefficients[(left, left)] = diagonal
        for right in range(left + 1, problem.size):
            value = float(upper[left, right])
            if value != 0.0:
                coefficients[(left, right)] = value
    return coefficients, offset


def to_dimod_bqm(problem: QuboProblem):
    try:
        import dimod
    except ImportError as exc:
        raise ImportError("dimod is required to convert QuboProblem to a D-Wave BQM.") from exc

    qubo, offset = to_qubo_dict(problem)
    return dimod.BinaryQuadraticModel.from_qubo(qubo, offset=offset)


def iter_binary_samples(size: int, cardinality: int | None = None) -> Iterator[np.ndarray]:
    if size < 0:
        raise ValueError("size must be non-negative.")
    if cardinality is not None and not 0 <= cardinality <= size:
        raise ValueError("cardinality must be between 0 and size.")

    if cardinality is None:
        for encoded in range(1 << size):
            yield np.array([(encoded >> index) & 1 for index in range(size)], dtype=int)
        return

    for chosen in combinations(range(size), cardinality):
        sample = np.zeros(size, dtype=int)
        sample[list(chosen)] = 1
        yield sample


def solve_qubo_bruteforce(problem: QuboProblem, cardinality: int | None = None) -> BruteforceResult:
    best_sample: np.ndarray | None = None
    best_energy: float | None = None
    best_key: tuple[float, tuple[int, ...]] | None = None
    evaluated = 0

    for sample in iter_binary_samples(problem.size, cardinality):
        evaluated += 1
        energy = evaluate_qubo(problem, sample)
        key = (energy, tuple(int(value) for value in sample.tolist()))
        if best_key is None or key < best_key:
            best_sample = sample.copy()
            best_energy = energy
            best_key = key

    if best_sample is None or best_energy is None:
        raise ValueError("No candidate samples were evaluated.")

    return BruteforceResult(
        sample=best_sample,
        energy=float(best_energy),
        evaluated=evaluated,
        cardinality=cardinality,
    )


def _greedy_exact_k_start(problem: QuboProblem, cardinality: int) -> tuple[np.ndarray, int]:
    sample = np.zeros(problem.size, dtype=int)
    evaluated = 0
    for _ in range(cardinality):
        best_index: int | None = None
        best_key: tuple[float, tuple[int, ...]] | None = None
        for candidate in range(problem.size):
            if sample[candidate]:
                continue
            proposal = sample.copy()
            proposal[candidate] = 1
            evaluated += 1
            key = (evaluate_qubo(problem, proposal), tuple(int(value) for value in proposal.tolist()))
            if best_key is None or key < best_key:
                best_index = candidate
                best_key = key
        if best_index is None:
            raise ValueError("Could not construct a greedy exact-K start.")
        sample[best_index] = 1
    return sample, evaluated


def _descending_swap_search(problem: QuboProblem, sample: np.ndarray) -> tuple[np.ndarray, float, int, int]:
    current = np.asarray(sample, dtype=int).copy()
    current_energy = evaluate_qubo(problem, current)
    evaluated = 1
    moves = 0

    while True:
        selected = np.flatnonzero(current)
        unselected = np.flatnonzero(1 - current)
        current_tuple = tuple(int(value) for value in current.tolist())

        best_candidate: np.ndarray | None = None
        best_energy = current_energy
        best_tuple = current_tuple

        for left in selected:
            for right in unselected:
                proposal = current.copy()
                proposal[left] = 0
                proposal[right] = 1
                proposal_energy = evaluate_qubo(problem, proposal)
                evaluated += 1
                proposal_tuple = tuple(int(value) for value in proposal.tolist())
                if proposal_energy < (best_energy - 1e-12) or (
                    abs(proposal_energy - best_energy) <= 1e-12 and proposal_tuple < best_tuple
                ):
                    best_candidate = proposal
                    best_energy = proposal_energy
                    best_tuple = proposal_tuple

        if best_candidate is None or (
            best_energy >= current_energy - 1e-12 and best_tuple >= current_tuple
        ):
            break

        current = best_candidate
        current_energy = best_energy
        moves += 1

    return current, float(current_energy), evaluated, moves


def solve_qubo_exact_k_local_search(
    problem: QuboProblem,
    cardinality: int,
    *,
    restarts: int = 32,
    random_seed: int | None = None,
) -> HeuristicResult:
    if not 0 <= cardinality <= problem.size:
        raise ValueError("cardinality must be between 0 and the universe size.")
    if restarts <= 0:
        raise ValueError("restarts must be positive.")

    if cardinality == 0:
        sample = np.zeros(problem.size, dtype=int)
        return HeuristicResult(
            sample=sample,
            energy=evaluate_qubo(problem, sample),
            evaluated=1,
            cardinality=0,
            restarts=1,
            moves=0,
        )

    if cardinality == problem.size:
        sample = np.ones(problem.size, dtype=int)
        return HeuristicResult(
            sample=sample,
            energy=evaluate_qubo(problem, sample),
            evaluated=1,
            cardinality=cardinality,
            restarts=1,
            moves=0,
        )

    rng = np.random.default_rng(random_seed)
    best_sample: np.ndarray | None = None
    best_energy: float | None = None
    best_key: tuple[float, tuple[int, ...]] | None = None
    total_evaluated = 0
    total_moves = 0

    greedy_start, greedy_evaluated = _greedy_exact_k_start(problem, cardinality)
    candidate_sample, candidate_energy, evaluated, moves = _descending_swap_search(problem, greedy_start)
    total_evaluated += greedy_evaluated + evaluated
    total_moves += moves
    candidate_key = (candidate_energy, tuple(int(value) for value in candidate_sample.tolist()))
    best_sample = candidate_sample
    best_energy = candidate_energy
    best_key = candidate_key

    for _ in range(restarts - 1):
        proposal = np.zeros(problem.size, dtype=int)
        chosen = rng.choice(problem.size, size=cardinality, replace=False)
        proposal[chosen] = 1
        candidate_sample, candidate_energy, evaluated, moves = _descending_swap_search(problem, proposal)
        total_evaluated += evaluated
        total_moves += moves
        candidate_key = (candidate_energy, tuple(int(value) for value in candidate_sample.tolist()))
        if best_key is None or candidate_key < best_key:
            best_sample = candidate_sample
            best_energy = candidate_energy
            best_key = candidate_key

    if best_sample is None or best_energy is None:
        raise ValueError("Local search failed to produce a candidate sample.")

    return HeuristicResult(
        sample=best_sample,
        energy=float(best_energy),
        evaluated=total_evaluated,
        cardinality=cardinality,
        restarts=restarts,
        moves=total_moves,
    )
