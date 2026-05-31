"""Metrics and dense-vs-sparse comparison utilities."""

from __future__ import annotations

from dataclasses import dataclass
from math import inf
from typing import Iterable, Sequence

import numpy as np

from paper1.formulations import QuboProblem, evaluate_qubo, iter_binary_samples, solve_qubo_bruteforce


@dataclass(frozen=True)
class ObjectiveComparison:
    dense_energy: float
    sparse_energy: float
    signed_error: float
    absolute_error: float


def regret(reference_energy: float, candidate_energy: float) -> float:
    return float(candidate_energy - reference_energy)


def support_jaccard(left: Sequence[int] | np.ndarray, right: Sequence[int] | np.ndarray) -> float:
    left_mask = np.asarray(left, dtype=bool)
    right_mask = np.asarray(right, dtype=bool)
    if left_mask.shape != right_mask.shape:
        raise ValueError("support vectors must have the same shape.")

    union = np.count_nonzero(left_mask | right_mask)
    if union == 0:
        return 1.0
    intersection = np.count_nonzero(left_mask & right_mask)
    return float(intersection / union)


def is_exact_k_feasible(sample: Sequence[int] | np.ndarray, cardinality: int) -> bool:
    sample_vec = np.asarray(sample, dtype=int)
    return int(sample_vec.sum()) == int(cardinality)


def feasible_cardinality_rate(samples: Iterable[Sequence[int] | np.ndarray], cardinality: int) -> float:
    total = 0
    feasible = 0
    for sample in samples:
        total += 1
        feasible += int(is_exact_k_feasible(sample, cardinality))
    if total == 0:
        raise ValueError("samples must be non-empty.")
    return float(feasible / total)


def project_to_exact_k_feasible(
    problem: QuboProblem,
    sample: Sequence[int] | np.ndarray,
    cardinality: int,
) -> np.ndarray:
    """Greedily project a binary sample to exact-K feasibility.

    The projection preserves Hamming minimality by only flipping the number of
    bits required to reach ``cardinality``. At each step it chooses the single
    flip with the best one-step QUBO energy delta. Ties break toward the lower
    variable index so replay analyses remain deterministic.
    """

    if not 0 <= cardinality <= problem.size:
        raise ValueError("cardinality must be between 0 and the QUBO size.")

    projected = np.asarray(sample, dtype=int).copy()
    if projected.ndim != 1 or projected.shape[0] != problem.size:
        raise ValueError("sample must be a one-dimensional vector matching the QUBO size.")
    if np.any((projected != 0) & (projected != 1)):
        raise ValueError("sample must be binary.")

    if int(projected.sum()) == int(cardinality):
        return projected

    matrix = np.asarray(problem.matrix, dtype=float)
    diagonal = np.diag(matrix)
    interaction = matrix @ projected.astype(float)

    while int(projected.sum()) > int(cardinality):
        selected = np.flatnonzero(projected)
        if len(selected) == 0:
            break
        # Turning off i changes the energy by -(2(Qx)_i - Q_ii).
        deltas = [float(-(2.0 * interaction[index] - diagonal[index])) for index in selected]
        best_position = min(range(len(selected)), key=lambda pos: (deltas[pos], int(selected[pos])))
        best_index = int(selected[best_position])
        projected[best_index] = 0
        interaction -= matrix[:, best_index]

    while int(projected.sum()) < int(cardinality):
        unselected = np.flatnonzero(1 - projected)
        if len(unselected) == 0:
            break
        # Turning on i changes the energy by Q_ii + 2(Qx)_i.
        deltas = [float(diagonal[index] + 2.0 * interaction[index]) for index in unselected]
        best_position = min(range(len(unselected)), key=lambda pos: (deltas[pos], int(unselected[pos])))
        best_index = int(unselected[best_position])
        projected[best_index] = 1
        interaction += matrix[:, best_index]

    return projected


def perturbation_matrix(dense: QuboProblem, sparse: QuboProblem) -> np.ndarray:
    if dense.size != sparse.size:
        raise ValueError("dense and sparse QUBOs must have the same size.")
    return dense.matrix - sparse.matrix


def compare_objectives(dense: QuboProblem, sparse: QuboProblem, sample: Sequence[int] | np.ndarray) -> ObjectiveComparison:
    dense_energy = evaluate_qubo(dense, sample)
    sparse_energy = evaluate_qubo(sparse, sample)
    signed_error = sparse_energy - dense_energy
    return ObjectiveComparison(
        dense_energy=float(dense_energy),
        sparse_energy=float(sparse_energy),
        signed_error=float(signed_error),
        absolute_error=float(abs(signed_error)),
    )


def spectral_perturbation_bound(dense: QuboProblem, sparse: QuboProblem, cardinality: int) -> float:
    error = perturbation_matrix(dense, sparse)
    spectral_norm = float(np.linalg.norm(error, ord=2))
    return float(cardinality * spectral_norm)


def max_entry_perturbation_bound(dense: QuboProblem, sparse: QuboProblem, cardinality: int) -> float:
    error = perturbation_matrix(dense, sparse)
    max_entry = float(np.max(np.abs(error)))
    return float((cardinality**2) * max_entry)


def dense_optimality_gap(problem: QuboProblem, cardinality: int | None = None) -> float:
    best_energy: float | None = None
    second_best: float | None = None

    for sample in iter_binary_samples(problem.size, cardinality):
        energy = evaluate_qubo(problem, sample)
        if best_energy is None or energy < best_energy:
            second_best = best_energy
            best_energy = energy
        elif energy != best_energy and (second_best is None or energy < second_best):
            second_best = energy

    if best_energy is None:
        raise ValueError("No samples were evaluated while computing the optimality gap.")
    if second_best is None:
        return inf
    return float(second_best - best_energy)


def satisfies_optimizer_preservation_condition(
    dense: QuboProblem,
    sparse: QuboProblem,
    cardinality: int,
    *,
    gap: float | None = None,
    use_max_bound: bool = False,
) -> bool:
    dense_gap = dense_optimality_gap(dense, cardinality) if gap is None else float(gap)
    bound = (
        max_entry_perturbation_bound(dense, sparse, cardinality)
        if use_max_bound
        else spectral_perturbation_bound(dense, sparse, cardinality)
    )
    return bool(bound < (dense_gap / 2.0))


def optimizer_preserved(dense: QuboProblem, sparse: QuboProblem, cardinality: int | None = None) -> bool:
    dense_best = solve_qubo_bruteforce(dense, cardinality)
    sparse_best = solve_qubo_bruteforce(sparse, cardinality)
    return bool(np.array_equal(dense_best.sample, sparse_best.sample))


# ---------------------------------------------------------------------------
# Probabilistic Sharpe Ratio (PSR) following López de Prado, Lipton &
# Zoonekynd (2026) "How to Use the Sharpe Ratio", ADIA Lab Research Paper
# Series No. 19.  Equations referenced below match that paper.
# ---------------------------------------------------------------------------

from scipy.stats import norm as _norm


@dataclass(frozen=True)
class SharpeInference:
    """Collects all corrected Sharpe ratio statistics for a return series."""
    sr_hat: float
    sr_variance: float
    sr_std: float
    psr: float
    min_trl: float | None
    T: int
    skewness: float
    kurtosis: float
    autocorrelation: float


def _first_order_autocorrelation(returns: np.ndarray) -> float:
    """Estimate first-order (lag-1) autocorrelation of a return series."""
    if len(returns) < 3:
        return 0.0
    demeaned = returns - returns.mean()
    c0 = float(np.dot(demeaned, demeaned))
    if c0 == 0.0:
        return 0.0
    c1 = float(np.dot(demeaned[:-1], demeaned[1:]))
    rho = c1 / c0
    return max(min(rho, 0.999), -0.999)  # clamp away from ±1


def sharpe_ratio_variance(
    sr: float,
    T: int,
    skewness: float = 0.0,
    kurtosis: float = 3.0,
    rho: float = 0.0,
) -> float:
    """Generalized variance of the SR estimator (paper eq. 5).

    Accounts for non-Normality (skewness, kurtosis) and first-order serial
    correlation (rho).  When rho=0 and kurtosis=3 this reduces to the
    Bailey & López de Prado (2012) i.i.d. non-Normal formula, and further
    to Lo (2002) under Normality.
    """
    if T <= 1:
        return float("inf")
    rho2 = rho ** 2
    denom_rho = max(1.0 - rho, 1e-12)
    denom_rho2 = max(1.0 - rho2, 1e-12)

    term1 = (1.0 + rho) / denom_rho
    term2 = -((1.0 + rho + rho2) / denom_rho2) * skewness * sr
    term3 = ((1.0 + rho2) / denom_rho2) * ((kurtosis - 1.0) / 4.0) * sr ** 2

    return float((1.0 / T) * (term1 + term2 + term3))


def probabilistic_sharpe_ratio(
    sr_hat: float,
    T: int,
    skewness: float = 0.0,
    kurtosis: float = 3.0,
    rho: float = 0.0,
    sr_benchmark: float = 0.0,
) -> float:
    """Probabilistic Sharpe Ratio (paper eq. 9).

    Returns PSR = P[SR < SR_hat | H_0: SR = sr_benchmark], i.e. the
    probability that a strategy with true SR = sr_benchmark would produce
    an estimated SR below the observed value.
    """
    var = sharpe_ratio_variance(sr_benchmark, T, skewness, kurtosis, rho)
    if var <= 0.0 or not np.isfinite(var):
        return float("nan")
    z = (sr_hat - sr_benchmark) / np.sqrt(var)
    return float(_norm.cdf(z))


def minimum_track_record_length(
    sr_hat: float,
    skewness: float = 0.0,
    kurtosis: float = 3.0,
    rho: float = 0.0,
    sr_benchmark: float = 0.0,
    alpha: float = 0.05,
) -> float | None:
    """Minimum track record length (paper eq. 11).

    Returns the minimum T such that PSR >= (1 - alpha) for the observed SR.
    Returns None if SR_hat <= sr_benchmark (can never reject).
    """
    if sr_hat <= sr_benchmark:
        return None
    z_alpha = float(_norm.ppf(1.0 - alpha))
    rho2 = rho ** 2
    denom_rho = max(1.0 - rho, 1e-12)
    denom_rho2 = max(1.0 - rho2, 1e-12)

    term1 = (1.0 + rho) / denom_rho
    term2 = -((1.0 + rho + rho2) / denom_rho2) * skewness * sr_benchmark
    term3 = ((1.0 + rho2) / denom_rho2) * ((kurtosis - 1.0) / 4.0) * sr_benchmark ** 2

    variance_factor = term1 + term2 + term3
    sr_diff = sr_hat - sr_benchmark
    if sr_diff == 0.0:
        return None
    return float(variance_factor * (z_alpha / sr_diff) ** 2)


def compute_sharpe_inference(
    returns: np.ndarray | Sequence[float],
    *,
    sr_benchmark: float = 0.0,
    alpha: float = 0.05,
) -> SharpeInference:
    """Compute PSR-corrected Sharpe inference from a return series.

    This is the main entry point: give it daily (or periodic) excess returns
    and it returns the corrected SR, PSR, MinTRL, and all intermediate stats.
    """
    r = np.asarray(returns, dtype=float)
    r = r[np.isfinite(r)]
    T = len(r)
    if T < 3:
        return SharpeInference(
            sr_hat=float("nan"), sr_variance=float("nan"),
            sr_std=float("nan"), psr=float("nan"),
            min_trl=None, T=T,
            skewness=float("nan"), kurtosis=float("nan"),
            autocorrelation=float("nan"),
        )

    mu = float(r.mean())
    sigma = float(r.std(ddof=1))
    sr_hat = mu / sigma if sigma > 0.0 else 0.0

    from scipy.stats import skew, kurtosis as scipy_kurtosis
    gamma3 = float(skew(r, bias=False))
    # scipy kurtosis(fisher=True) gives excess kurtosis; paper uses Pearson's
    gamma4 = float(scipy_kurtosis(r, fisher=False, bias=False))
    rho = _first_order_autocorrelation(r)

    var = sharpe_ratio_variance(sr_hat, T, gamma3, gamma4, rho)
    std = np.sqrt(var) if var > 0 and np.isfinite(var) else float("nan")
    psr = probabilistic_sharpe_ratio(sr_hat, T, gamma3, gamma4, rho, sr_benchmark)
    min_trl = minimum_track_record_length(sr_hat, gamma3, gamma4, rho, sr_benchmark, alpha)

    return SharpeInference(
        sr_hat=sr_hat, sr_variance=var, sr_std=std, psr=psr,
        min_trl=min_trl, T=T,
        skewness=gamma3, kurtosis=gamma4, autocorrelation=rho,
    )


# ---------------------------------------------------------------------------
# Out-of-sample evaluation helpers
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class EquityEvaluation:
    """Out-of-sample evaluation for an equity portfolio selection."""
    method: str
    instance_id: str
    selected_assets: tuple[str, ...]
    K: int
    realized_return: float
    realized_volatility: float
    naive_sharpe: float
    sharpe_inference: SharpeInference


@dataclass(frozen=True)
class BettingEvaluation:
    """Out-of-sample evaluation for a betting slate selection.

    ROI remains the core financial outcome metric, but it is not treated as a
    standalone proxy for predictive quality. Following the betting references
    in ``docs/references.md`` we also keep simple selection-level probability
    diagnostics so the betting case study does not over-interpret profitable
    samples as evidence of forecast superiority.
    """
    method: str
    instance_id: str
    selected_bets: tuple[str, ...]
    K: int
    num_wins: int
    realized_pnl: float
    realized_roi: float
    hit_rate: float
    mean_odds: float
    mean_probability: float | None
    expected_value_sum: float | None
    expected_value_mean: float | None
    brier_score: float | None
    log_loss: float | None


def evaluate_equity_selection(
    selected: np.ndarray | Sequence[int],
    labels: Sequence[str],
    evaluation_returns: np.ndarray,
    *,
    method: str = "",
    instance_id: str = "",
) -> EquityEvaluation:
    """Evaluate a binary portfolio selection on out-of-sample returns.

    Parameters
    ----------
    selected : binary vector (1 = held)
    labels : asset names
    evaluation_returns : (T_eval, N) array of daily returns for the eval window
    """
    sel = np.asarray(selected, dtype=int)
    held_mask = sel.astype(bool)
    held_labels = tuple(l for l, h in zip(labels, held_mask) if h)
    K = int(sel.sum())

    eval_r = np.asarray(evaluation_returns, dtype=float)
    # equal-weight daily returns of selected assets
    if K > 0:
        portfolio_daily = eval_r[:, held_mask].mean(axis=1)
    else:
        portfolio_daily = np.zeros(eval_r.shape[0])

    realized_return = float(np.prod(1.0 + portfolio_daily) - 1.0)
    realized_vol = float(portfolio_daily.std(ddof=1)) if len(portfolio_daily) > 1 else 0.0
    naive_sr = float(portfolio_daily.mean() / realized_vol) if realized_vol > 0 else 0.0
    inference = compute_sharpe_inference(portfolio_daily)

    return EquityEvaluation(
        method=method,
        instance_id=instance_id,
        selected_assets=held_labels,
        K=K,
        realized_return=realized_return,
        realized_volatility=realized_vol,
        naive_sharpe=naive_sr,
        sharpe_inference=inference,
    )


def evaluate_betting_selection(
    selected: np.ndarray | Sequence[int],
    labels: Sequence[str],
    odds: np.ndarray | Sequence[float],
    realized_wins: np.ndarray | Sequence[int],
    probabilities: np.ndarray | Sequence[float] | None = None,
    *,
    method: str = "",
    instance_id: str = "",
) -> BettingEvaluation:
    """Evaluate a binary bet selection on realized outcomes.

    Parameters
    ----------
    selected : binary vector (1 = bet placed)
    labels : selection IDs
    odds : decimal odds for each selection
    realized_wins : 1 if the outcome won, 0 otherwise
    """
    sel = np.asarray(selected, dtype=int)
    odds_arr = np.asarray(odds, dtype=float)
    wins_arr = np.asarray(realized_wins, dtype=int)
    probability_arr = None if probabilities is None else np.asarray(probabilities, dtype=float)
    if probability_arr is not None and probability_arr.shape != odds_arr.shape:
        raise ValueError("probabilities must align with odds when provided.")

    held_mask = sel.astype(bool)
    held_labels = tuple(l for l, h in zip(labels, held_mask) if h)
    K = int(sel.sum())

    if K > 0:
        held_odds = odds_arr[held_mask]
        held_wins = wins_arr[held_mask]
        # PnL per unit stake: win pays (odds - 1), loss pays -1
        pnl_per_bet = held_wins * (held_odds - 1.0) - (1 - held_wins) * 1.0
        realized_pnl = float(pnl_per_bet.sum())
        realized_roi = float(realized_pnl / K)
        num_wins = int(held_wins.sum())
        hit_rate = float(num_wins / K)
        mean_odds = float(held_odds.mean())
        if probability_arr is not None:
            held_probabilities = np.clip(probability_arr[held_mask], 1e-9, 1.0 - 1e-9)
            expected_value_per_bet = (held_odds * held_probabilities) - 1.0
            mean_probability = float(held_probabilities.mean())
            expected_value_sum = float(expected_value_per_bet.sum())
            expected_value_mean = float(expected_value_per_bet.mean())
            brier_score = float(np.mean((held_wins - held_probabilities) ** 2))
            log_loss = float(
                np.mean(
                    -(
                        held_wins * np.log(held_probabilities)
                        + (1 - held_wins) * np.log(1.0 - held_probabilities)
                    )
                )
            )
        else:
            mean_probability = None
            expected_value_sum = None
            expected_value_mean = None
            brier_score = None
            log_loss = None
    else:
        realized_pnl = 0.0
        realized_roi = 0.0
        num_wins = 0
        hit_rate = 0.0
        mean_odds = 0.0
        mean_probability = None
        expected_value_sum = None
        expected_value_mean = None
        brier_score = None
        log_loss = None

    return BettingEvaluation(
        method=method,
        instance_id=instance_id,
        selected_bets=held_labels,
        K=K,
        num_wins=num_wins,
        realized_pnl=realized_pnl,
        realized_roi=realized_roi,
        hit_rate=hit_rate,
        mean_odds=mean_odds,
        mean_probability=mean_probability,
        expected_value_sum=expected_value_sum,
        expected_value_mean=expected_value_mean,
        brier_score=brier_score,
        log_loss=log_loss,
    )
