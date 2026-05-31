import numpy as np

from paper1.formulations import QuboProblem
from paper1.metrics import (
    compare_objectives,
    compute_sharpe_inference,
    dense_optimality_gap,
    evaluate_betting_selection,
    evaluate_equity_selection,
    max_entry_perturbation_bound,
    minimum_track_record_length,
    optimizer_preserved,
    probabilistic_sharpe_ratio,
    project_to_exact_k_feasible,
    satisfies_optimizer_preservation_condition,
    sharpe_ratio_variance,
    spectral_perturbation_bound,
    support_jaccard,
)
from paper1.sparsify import threshold_sparsify


def test_regret_bound_upper_bounds_small_instance_error():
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
    actual_error = comparison.absolute_error

    assert actual_error > 0.0
    assert actual_error <= spectral_perturbation_bound(dense, sparse, cardinality=2) + 1e-9
    assert actual_error <= max_entry_perturbation_bound(dense, sparse, cardinality=2) + 1e-9


def test_optimizer_preservation_condition_holds_on_constructed_example():
    dense = QuboProblem(matrix=np.diag([-3.0, -1.0, -0.5]))
    sparse = QuboProblem(matrix=np.diag([-2.8, -1.0, -0.5]))

    gap = dense_optimality_gap(dense, cardinality=1)

    assert gap == 2.0
    assert satisfies_optimizer_preservation_condition(dense, sparse, cardinality=1, gap=gap)
    assert optimizer_preserved(dense, sparse, cardinality=1)


def test_support_overlap_metric_basic_cases():
    assert support_jaccard([1, 0, 1], [1, 0, 1]) == 1.0
    assert support_jaccard([1, 0, 0], [0, 1, 0]) == 0.0
    assert support_jaccard([0, 0, 0], [0, 0, 0]) == 1.0
    assert support_jaccard([1, 1, 0], [1, 0, 1]) == 1.0 / 3.0


def test_project_to_exact_k_feasible_returns_feasible_sample_unchanged():
    problem = QuboProblem(matrix=np.diag([-3.0, -2.0, -1.0]))
    sample = np.array([1, 0, 1], dtype=int)

    projected = project_to_exact_k_feasible(problem, sample, cardinality=2)

    assert np.array_equal(projected, sample)


def test_project_to_exact_k_feasible_trims_oversized_sample():
    problem = QuboProblem(matrix=np.diag([-4.0, -3.0, -1.0, 0.0]))
    sample = np.array([1, 1, 1, 0], dtype=int)

    projected = project_to_exact_k_feasible(problem, sample, cardinality=2)

    assert int(projected.sum()) == 2
    assert np.array_equal(projected, np.array([1, 1, 0, 0], dtype=int))


def test_project_to_exact_k_feasible_pads_undersized_sample():
    problem = QuboProblem(matrix=np.diag([-3.0, -2.0, -1.0, 0.0]))
    sample = np.array([1, 0, 0, 0], dtype=int)

    projected = project_to_exact_k_feasible(problem, sample, cardinality=2)

    assert int(projected.sum()) == 2
    assert np.array_equal(projected, np.array([1, 1, 0, 0], dtype=int))


def test_project_to_exact_k_feasible_prefers_larger_objective_contribution():
    problem = QuboProblem(
        matrix=np.array(
            [
                [-1.0, -2.0, -0.5],
                [-2.0, 0.0, 0.0],
                [-0.5, 0.0, 0.0],
            ],
            dtype=float,
        )
    )
    sample = np.array([1, 0, 0], dtype=int)

    projected = project_to_exact_k_feasible(problem, sample, cardinality=2)

    assert np.array_equal(projected, np.array([1, 1, 0], dtype=int))


# ---------- PSR tests (López de Prado et al. 2026) ----------


def test_sharpe_variance_reduces_to_lo_2002_under_iid_normal():
    """Under iid Normal (rho=0, skew=0, kurt=3), variance = 1/T."""
    var = sharpe_ratio_variance(sr=0.0, T=60, skewness=0.0, kurtosis=3.0, rho=0.0)
    assert np.isclose(var, 1.0 / 60.0, rtol=1e-10)


def test_sharpe_variance_increases_with_autocorrelation():
    """Paper shows serial correlation inflates the variance (Exhibit 2)."""
    var_iid = sharpe_ratio_variance(sr=0.3, T=60, skewness=0.0, kurtosis=3.0, rho=0.0)
    var_ac = sharpe_ratio_variance(sr=0.3, T=60, skewness=0.0, kurtosis=3.0, rho=0.3)
    assert var_ac > var_iid


def test_sharpe_variance_increases_with_kurtosis():
    """Fat tails inflate variance (paper eq. 5, last term)."""
    var_normal = sharpe_ratio_variance(sr=0.3, T=60, skewness=0.0, kurtosis=3.0, rho=0.0)
    var_fat = sharpe_ratio_variance(sr=0.3, T=60, skewness=0.0, kurtosis=10.0, rho=0.0)
    assert var_fat > var_normal


def test_psr_is_half_when_sr_equals_benchmark():
    """When SR_hat = SR_0, PSR should be 0.5 (symmetric around null)."""
    psr = probabilistic_sharpe_ratio(sr_hat=0.1, T=100, sr_benchmark=0.1)
    assert np.isclose(psr, 0.5, atol=1e-6)


def test_psr_increases_with_sample_size():
    """Longer track record → higher PSR for the same observed SR."""
    psr_short = probabilistic_sharpe_ratio(sr_hat=0.15, T=30)
    psr_long = probabilistic_sharpe_ratio(sr_hat=0.15, T=250)
    assert psr_long > psr_short


def test_min_trl_paper_example():
    """Paper example with non-Normal serially correlated returns:
    SR*=0.456, skew=-2.448, kurt=10.164, rho=0.2, SR_0=0 → MinTRL ≈ 19.5.
    """
    min_trl = minimum_track_record_length(
        sr_hat=0.456, skewness=-2.448, kurtosis=10.164, rho=0.2,
        sr_benchmark=0.0, alpha=0.05,
    )
    assert min_trl is not None
    assert 18.5 < min_trl < 20.5  # paper says ~19.543


def test_min_trl_returns_none_when_sr_below_benchmark():
    assert minimum_track_record_length(sr_hat=0.0, sr_benchmark=0.1) is None


def test_compute_sharpe_inference_on_known_returns():
    """End-to-end: positive returns should yield positive SR and PSR > 0.5."""
    rng = np.random.default_rng(42)
    returns = rng.normal(loc=0.001, scale=0.01, size=252)

    result = compute_sharpe_inference(returns)

    assert result.sr_hat > 0
    assert result.psr > 0.5
    assert result.T == 252
    assert np.isfinite(result.skewness)
    assert np.isfinite(result.kurtosis)
    assert np.isfinite(result.autocorrelation)


# ---------- Out-of-sample evaluation tests ----------


def test_evaluate_equity_selection_basic():
    """Equal-weight portfolio of 2 assets over 5 days."""
    selected = np.array([1, 0, 1])
    labels = ["A", "B", "C"]
    # 5 days of returns for 3 assets
    eval_returns = np.array([
        [0.01, -0.02, 0.015],
        [0.005, 0.01, -0.005],
        [-0.01, 0.005, 0.02],
        [0.008, -0.01, 0.01],
        [0.002, 0.003, 0.001],
    ])

    result = evaluate_equity_selection(
        selected, labels, eval_returns, method="test", instance_id="test_1"
    )

    assert result.K == 2
    assert result.selected_assets == ("A", "C")
    assert result.method == "test"
    assert np.isfinite(result.realized_return)
    assert np.isfinite(result.naive_sharpe)
    assert result.sharpe_inference.T == 5


def test_evaluate_betting_selection_basic():
    """3 bets placed, 1 wins."""
    selected = np.array([1, 1, 1, 0])
    labels = ["m1:H", "m1:D", "m1:A", "m2:H"]
    odds = np.array([2.0, 3.5, 4.0, 1.8])
    wins = np.array([1, 0, 0, 1])

    result = evaluate_betting_selection(
        selected,
        labels,
        odds,
        wins,
        probabilities=np.array([0.52, 0.27, 0.21, 0.58]),
        method="sparse",
        instance_id="slate_1",
    )

    assert result.K == 3
    assert result.num_wins == 1
    # PnL: win on m1:H = (2.0-1) = 1.0, lose m1:D = -1, lose m1:A = -1 → total = -1.0
    assert np.isclose(result.realized_pnl, -1.0)
    assert np.isclose(result.realized_roi, -1.0 / 3.0)
    assert np.isclose(result.hit_rate, 1.0 / 3.0)
    assert np.isclose(result.mean_odds, (2.0 + 3.5 + 4.0) / 3.0)
    assert np.isclose(result.expected_value_mean, -0.05833, atol=1e-4)
    assert np.isclose(result.brier_score, 0.1158, atol=1e-4)
    assert np.isclose(result.log_loss, 0.4015, atol=1e-3)
