#!/usr/bin/env python3
"""Run hybrid solver on representative instances for appendix comparison."""

from __future__ import annotations

import json
import sys
from pathlib import Path
from time import perf_counter

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from paper1.datasets import (
    RAW_BETTING_DIR,
    RAW_EQUITIES_DIR,
    build_betting_slate_instances,
    build_equity_rolling_instances,
    load_football_data_directory,
    load_kenneth_french_49_daily,
    subset_betting_instance_by_matches,
    subset_portfolio_instance,
)
from paper1.formulations import build_exact_k_portfolio_qubo, solve_qubo_bruteforce, to_qubo_dict
from paper1.metrics import is_exact_k_feasible, regret, support_jaccard


OUTPUT_DIR = ROOT / "results" / "real_data_full" / "hybrid_appendix"


def _run_hybrid_cqm(mu, sigma, risk_aversion, cardinality, penalty, labels, time_limit=5):
    """Run hybrid CQM solver on the portfolio problem."""
    import dimod
    from dwave.system import LeapHybridCQMSampler

    n = len(mu)
    cqm = dimod.ConstrainedQuadraticModel()
    x = [dimod.Binary(f"x_{i}") for i in range(n)]

    # Objective: -mu^T x + lambda x^T Sigma x
    objective = dimod.BinaryQuadraticModel(vartype="BINARY")
    for i in range(n):
        objective.add_variable(f"x_{i}", -float(mu[i]))
    for i in range(n):
        for j in range(i + 1, n):
            coeff = 2.0 * risk_aversion * float(sigma[i, j])
            if abs(coeff) > 1e-15:
                objective.add_interaction(f"x_{i}", f"x_{j}", coeff)
        objective.add_variable(f"x_{i}", risk_aversion * float(sigma[i, i]))

    cqm.set_objective(objective)

    # Exact-K constraint (native, not penalty-encoded)
    cardinality_expr = sum(x)
    cqm.add_constraint(cardinality_expr == cardinality, label="exact_k")

    sampler = LeapHybridCQMSampler()
    started = perf_counter()
    sampleset = sampler.sample_cqm(cqm, time_limit=time_limit)
    elapsed = perf_counter() - started

    # Extract best feasible solution
    feasible = sampleset.filter(lambda s: s.is_feasible)
    if len(feasible) == 0:
        return None

    best = feasible.first
    solution = np.array([int(best.sample[f"x_{i}"]) for i in range(n)])
    energy = float(best.energy)

    return {
        "solution": solution.tolist(),
        "energy": energy,
        "num_feasible": len(feasible),
        "num_total": len(sampleset),
        "wall_time_seconds": elapsed,
        "time_limit": time_limit,
    }


def main():
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    results = []

    # Load data
    print("Loading data...")
    ff49 = load_kenneth_french_49_daily(RAW_EQUITIES_DIR / "49_Industry_Portfolios_Daily.zip")
    betting = load_football_data_directory(RAW_BETTING_DIR)

    # Equity instances
    print("Building equity instances...")
    equity_instances = build_equity_rolling_instances(ff49, estimation_days=252)
    if not equity_instances:
        print("No equity instances available")
        return

    # Pick representative instances
    test_configs = [
        {"N": 12, "K": 4, "lam": 0.5},
        {"N": 16, "K": 6, "lam": 1.0},
        {"N": 20, "K": 8, "lam": 1.0},
        {"N": 24, "K": 8, "lam": 2.0},
    ]

    base_instance = equity_instances[-1]  # most recent

    for config in test_configs:
        N, K, lam = config["N"], config["K"], config["lam"]
        penalty = 4.0
        instance = subset_portfolio_instance(base_instance, N)

        # Build QUBO for reference
        qubo = build_exact_k_portfolio_qubo(instance.mu, instance.sigma, lam, K, penalty)

        # Brute force reference (only for small N)
        ref_energy = None
        ref_solution = None
        if N <= 16:
            bf = solve_qubo_bruteforce(qubo, K)
            ref_energy = float(bf.energy)
            ref_solution = bf.sample.tolist()

        print(f"  Running hybrid CQM: N={N}, K={K}, lambda={lam}...")
        try:
            hybrid_result = _run_hybrid_cqm(instance.mu, instance.sigma, lam, K, penalty, instance.labels)
        except Exception as e:
            print(f"    FAILED: {e}")
            hybrid_result = None

        row = {
            "case_study": "equities",
            "instance_id": instance.instance_id,
            "N": N,
            "K": K,
            "risk_aversion": lam,
            "penalty": penalty,
            "reference_energy": ref_energy,
            "reference_solution": ref_solution,
        }

        if hybrid_result is not None:
            row.update({
                "hybrid_energy": hybrid_result["energy"],
                "hybrid_solution": hybrid_result["solution"],
                "hybrid_feasible_count": hybrid_result["num_feasible"],
                "hybrid_total_count": hybrid_result["num_total"],
                "hybrid_wall_time": hybrid_result["wall_time_seconds"],
                "hybrid_is_feasible": bool(is_exact_k_feasible(hybrid_result["solution"], K)),
            })
            if ref_energy is not None:
                # Evaluate hybrid solution under the QUBO
                hybrid_qubo_energy = float(qubo.energy(np.array(hybrid_result["solution"])))
                row["hybrid_qubo_energy"] = hybrid_qubo_energy
                row["hybrid_regret"] = regret(ref_energy, hybrid_qubo_energy)
                if ref_solution is not None:
                    row["hybrid_support_jaccard"] = support_jaccard(ref_solution, hybrid_result["solution"])
        else:
            row["hybrid_error"] = "failed"

        results.append(row)
        print(f"    Done. Feasible: {row.get('hybrid_is_feasible', 'N/A')}")

    # Betting instances
    print("Building betting instances...")
    betting_instances = build_betting_slate_instances(betting, window_days=3, min_matches=3)

    for n_matches in [3, 5]:
        if not betting_instances:
            break
        inst = betting_instances[0]
        inst = subset_betting_instance_by_matches(inst, n_matches)
        N = len(inst.labels)
        K = min(3, N)
        lam = 0.5
        penalty = 4.0

        qubo = build_exact_k_portfolio_qubo(inst.mu, inst.sigma, lam, K, penalty)
        ref_energy = None
        ref_solution = None
        if N <= 16:
            bf = solve_qubo_bruteforce(qubo, K)
            ref_energy = float(bf.energy)
            ref_solution = bf.sample.tolist()

        print(f"  Running hybrid CQM: betting N={N} ({n_matches} matches), K={K}...")
        try:
            hybrid_result = _run_hybrid_cqm(inst.mu, inst.sigma, lam, K, penalty, inst.labels)
        except Exception as e:
            print(f"    FAILED: {e}")
            hybrid_result = None

        row = {
            "case_study": "betting",
            "instance_id": inst.instance_id,
            "N": N,
            "K": K,
            "n_matches": n_matches,
            "risk_aversion": lam,
            "penalty": penalty,
            "reference_energy": ref_energy,
        }
        if hybrid_result is not None:
            row.update({
                "hybrid_energy": hybrid_result["energy"],
                "hybrid_feasible_count": hybrid_result["num_feasible"],
                "hybrid_wall_time": hybrid_result["wall_time_seconds"],
                "hybrid_is_feasible": bool(is_exact_k_feasible(hybrid_result["solution"], K)),
            })
            if ref_energy is not None:
                hybrid_qubo_energy = float(qubo.energy(np.array(hybrid_result["solution"])))
                row["hybrid_qubo_energy"] = hybrid_qubo_energy
                row["hybrid_regret"] = regret(ref_energy, hybrid_qubo_energy)
        else:
            row["hybrid_error"] = "failed"

        results.append(row)
        print(f"    Done. Feasible: {row.get('hybrid_is_feasible', 'N/A')}")

    # Save
    output_path = OUTPUT_DIR / "hybrid_results.json"
    with open(output_path, "w") as f:
        json.dump(results, f, indent=2, default=str)
    print(f"\nSaved {len(results)} results to {output_path}")


if __name__ == "__main__":
    main()
