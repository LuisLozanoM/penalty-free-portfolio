#!/usr/bin/env python3
"""QPU-vs-projector ablation: does the QPU add value beyond greedy projection?

Three baselines:
1. All-ones: start from x = [1,1,...,1], project to K
2. Random Bernoulli: start from random binary vectors, project to K
3. Greedy construction: build K-subset greedily from scratch using QUBO diagonal

Compare all three against QPU + projection results from the live experiments.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from paper1.datasets import (
    RAW_EQUITIES_DIR,
    build_equity_rolling_instances,
    load_kenneth_french_49_daily,
    subset_portfolio_instance,
)
from paper1.formulations import build_exact_k_portfolio_qubo, evaluate_qubo
from paper1.metrics import project_to_exact_k_feasible, regret, support_jaccard
from paper1.sparsify import (
    threshold_sparsify,
    top_k_degree_sparsify,
    domain_prior_mask_sparsify,
    domain_prior_plus_residual_sparsify,
)
from paper1.experiments import (
    build_equity_prior_mask_from_instance,
    correlation_from_covariance,
    threshold_value_from_quantile,
)


OUTPUT_DIR = ROOT / "results" / "real_data_full" / "ablation"


def _greedy_construct(problem, cardinality):
    """Build a K-subset greedily using QUBO diagonal (marginal return proxy)."""
    matrix = np.asarray(problem.matrix, dtype=float)
    n = problem.size
    selected = np.zeros(n, dtype=int)

    for _ in range(cardinality):
        best_idx = None
        best_energy = float("inf")
        for i in range(n):
            if selected[i] == 1:
                continue
            candidate = selected.copy()
            candidate[i] = 1
            e = evaluate_qubo(problem, candidate)
            if e < best_energy:
                best_energy = e
                best_idx = i
        if best_idx is not None:
            selected[best_idx] = 1
    return selected


def run_ablation():
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    # Load data and build the same frontier instance used in live QPU experiments
    ff49 = load_kenneth_french_49_daily(RAW_EQUITIES_DIR / "49_Industry_Portfolios_Daily.zip")
    instances = build_equity_rolling_instances(ff49, estimation_days=252)
    base = instances[-1]  # most recent window

    configs = [
        {"N": 12, "K": 4, "lam": 0.5},
        {"N": 16, "K": 6, "lam": 1.0},
        {"N": 20, "K": 8, "lam": 1.0},
        {"N": 24, "K": 8, "lam": 2.0},
    ]

    n_random_seeds = 50  # 50 random starting points per instance
    penalty = 4.0
    results = []

    for config in configs:
        N, K, lam = config["N"], config["K"], config["lam"]
        instance = subset_portfolio_instance(base, N)
        dense_qubo = build_exact_k_portfolio_qubo(instance.mu, instance.sigma, lam, K, penalty)

        # Build sparsified versions
        tau_50 = threshold_value_from_quantile(dense_qubo, 0.50)
        tau_75 = threshold_value_from_quantile(dense_qubo, 0.75)
        prior_mask = build_equity_prior_mask_from_instance(instance, neighbor_count=2)
        corr = correlation_from_covariance(instance.sigma)

        sparsified = {
            "dense": dense_qubo,
            "threshold_q50": threshold_sparsify(dense_qubo, tau_50),
            "threshold_q75": threshold_sparsify(dense_qubo, tau_75),
            "top_k_1": top_k_degree_sparsify(dense_qubo, 1),
            "domain_prior": domain_prior_mask_sparsify(dense_qubo, prior_mask),
            "domain_prior_res4": domain_prior_plus_residual_sparsify(dense_qubo, prior_mask, 4, importance_matrix=corr),
        }

        # Reference optimum (brute force for small N, greedy for larger)
        if N <= 16:
            from paper1.formulations import solve_qubo_bruteforce
            ref = solve_qubo_bruteforce(dense_qubo, K)
            ref_energy = float(ref.energy)
            ref_solution = ref.sample
        else:
            # Use greedy on dense as reference
            ref_solution = _greedy_construct(dense_qubo, K)
            ref_energy = float(evaluate_qubo(dense_qubo, ref_solution))

        print(f"\nN={N}, K={K}, lambda={lam}, ref_energy={ref_energy:.6f}")

        for sparsifier_name, qubo in sparsified.items():
            row_base = {
                "N": N, "K": K, "risk_aversion": lam,
                "sparsifier": sparsifier_name,
                "reference_energy": ref_energy,
            }

            # Baseline 1: all-ones -> project
            all_ones = np.ones(N, dtype=int)
            proj_ones = project_to_exact_k_feasible(qubo, all_ones, K)
            energy_ones = float(evaluate_qubo(dense_qubo, proj_ones))
            results.append({
                **row_base,
                "method": "all_ones_project",
                "energy": energy_ones,
                "regret": regret(ref_energy, energy_ones),
                "jaccard": support_jaccard(ref_solution, proj_ones),
                "solution": proj_ones.tolist(),
            })

            # Baseline 2: random Bernoulli -> project (average over seeds)
            random_energies = []
            random_jaccards = []
            best_random_energy = float("inf")
            best_random_solution = None
            rng = np.random.default_rng(42)
            for seed in range(n_random_seeds):
                rand_vec = rng.integers(0, 2, size=N).astype(int)
                proj_rand = project_to_exact_k_feasible(qubo, rand_vec, K)
                e = float(evaluate_qubo(dense_qubo, proj_rand))
                random_energies.append(e)
                random_jaccards.append(support_jaccard(ref_solution, proj_rand))
                if e < best_random_energy:
                    best_random_energy = e
                    best_random_solution = proj_rand

            results.append({
                **row_base,
                "method": "random_project_best",
                "energy": best_random_energy,
                "regret": regret(ref_energy, best_random_energy),
                "jaccard": support_jaccard(ref_solution, best_random_solution),
                "n_samples": n_random_seeds,
            })
            results.append({
                **row_base,
                "method": "random_project_mean",
                "energy": float(np.mean(random_energies)),
                "regret": regret(ref_energy, float(np.mean(random_energies))),
                "jaccard": float(np.mean(random_jaccards)),
                "n_samples": n_random_seeds,
            })

            # Baseline 3: greedy construction on the (possibly sparse) QUBO
            greedy_sol = _greedy_construct(qubo, K)
            energy_greedy = float(evaluate_qubo(dense_qubo, greedy_sol))
            results.append({
                **row_base,
                "method": "greedy_construct",
                "energy": energy_greedy,
                "regret": regret(ref_energy, energy_greedy),
                "jaccard": support_jaccard(ref_solution, greedy_sol),
                "solution": greedy_sol.tolist(),
            })

            print(f"  {sparsifier_name:25s} | ones={regret(ref_energy, energy_ones):.6f} "
                  f"| rand_best={regret(ref_energy, best_random_energy):.6f} "
                  f"| rand_mean={regret(ref_energy, float(np.mean(random_energies))):.6f} "
                  f"| greedy={regret(ref_energy, energy_greedy):.6f}")

    # Save
    output_path = OUTPUT_DIR / "ablation_results.json"
    with open(output_path, "w") as f:
        json.dump(results, f, indent=2, default=str)
    print(f"\nSaved {len(results)} rows to {output_path}")

    # Summary table
    print("\n=== ABLATION SUMMARY ===")
    print(f"{'N':>3} {'K':>2} {'Sparsifier':>25} {'Method':>22} {'Regret':>12} {'Jaccard':>8}")
    print("-" * 80)
    for r in results:
        if r["method"] == "random_project_mean":
            continue  # skip mean, show best
        print(f"{r['N']:>3} {r['K']:>2} {r['sparsifier']:>25} {r['method']:>22} "
              f"{r['regret']:>12.6f} {r['jaccard']:>8.3f}")


if __name__ == "__main__":
    run_ablation()
