#!/usr/bin/env python3
"""Penalty-free QUBO scaling experiment.

Runs the same penalty-free pipeline as run_penalty_free_investigation.py,
but loops over multiple scales:
    - Equities N in {32, 40, 49} with K=12, lambda=1.0
    - Betting with 10 matches (N=30, K=5) and 13 matches (N=39, K=8), lambda=0.5

Output: results/real_data_full/penalty_free/penalty_free_scaling.json
"""

from __future__ import annotations

import json
import sys
from datetime import UTC, datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

# Import the working investigation pipeline from the sister script
_WORKING_SCRIPT = ROOT / "scripts" / "run_penalty_free_investigation.py"
sys.path.insert(0, str(_WORKING_SCRIPT.parent))
import run_penalty_free_investigation as rpf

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
from paper1.results_io import write_json


def main() -> None:
    output_path = ROOT / "results" / "real_data_full" / "penalty_free" / "penalty_free_scaling.json"
    output_path.parent.mkdir(parents=True, exist_ok=True)

    print("Loading equity data...")
    returns = load_kenneth_french_49_daily(RAW_EQUITIES_DIR / "49_Industry_Portfolios_Daily.zip")
    equity_instances = build_equity_rolling_instances(returns, estimation_days=252, rebalance_frequency="M")
    equity_base = equity_instances[-1]

    print("Loading betting data...")
    matches = load_football_data_directory(RAW_BETTING_DIR)
    betting_slates = build_betting_slate_instances(matches, window_days=3, min_matches=1)
    betting_candidates = [s for s in betting_slates if int(s.metadata["num_matches"]) >= 16]
    betting_base = max(
        betting_candidates,
        key=lambda s: (s.as_of_date, int(s.metadata["num_matches"]), s.instance_id),
    )

    embedding_seeds = (0, 1, 2, 3, 4)
    chain_strengths = (0.5, 1.0, 2.0)
    reads = 1000
    anneal_time = 20.0
    embedding_tries = 20
    penalty_for_comparison = 4.0
    pegasus_solver = "Advantage_system4.1"
    zephyr_solver = "Advantage2_system1"  # was Advantage2_system1.13 (renamed 2026-04-10)

    results = {}

    # Equities at N = 32, 40, 49
    for N in [32, 40, 49]:
        K = 12
        lam = 1.0
        print(f"\n{'='*60}\n  EQUITIES N={N} K={K} lambda={lam}\n{'='*60}")
        if N < 49:
            subset = subset_portfolio_instance(equity_base, N, method="top_abs_signal")
        else:
            subset = equity_base
        results[f"equities_n{N}"] = rpf._investigate_instance(
            instance=subset,
            base_instance=equity_base,
            risk_aversion=lam,
            cardinality=K,
            penalty=penalty_for_comparison,
            source_dataset="ff49_daily",
            exact_cutoff=24,
            embedding_seeds=embedding_seeds,
            embedding_tries=embedding_tries,
            pegasus_solver=pegasus_solver,
            zephyr_solver=zephyr_solver,
            reads=reads,
            chain_strengths=chain_strengths,
            anneal_time=anneal_time,
            request_timeout=30.0,
            http_retry_total=0,
        )

    # Betting at 10 matches (N=30, K=5) and 13 matches (N=39, K=8)
    for n_matches, K in [(10, 5), (13, 8)]:
        lam = 0.5
        print(f"\n{'='*60}\n  BETTING {n_matches}m K={K} lambda={lam}\n{'='*60}")
        subset = subset_betting_instance_by_matches(betting_base, n_matches, method="top_abs_signal")
        N = len(subset.labels)
        results[f"betting_m{n_matches}_n{N}"] = rpf._investigate_instance(
            instance=subset,
            base_instance=betting_base,
            risk_aversion=lam,
            cardinality=K,
            penalty=penalty_for_comparison,
            source_dataset="football_data_1x2",
            exact_cutoff=0,
            embedding_seeds=embedding_seeds,
            embedding_tries=embedding_tries,
            pegasus_solver=pegasus_solver,
            zephyr_solver=zephyr_solver,
            reads=reads,
            chain_strengths=chain_strengths,
            anneal_time=anneal_time,
            request_timeout=30.0,
            http_retry_total=0,
        )

    payload = {
        "experiment": "penalty_free_scaling",
        "generated_at": datetime.now(UTC).replace(microsecond=0).isoformat(),
        "config": {
            "embedding_seeds": list(embedding_seeds),
            "embedding_tries": embedding_tries,
            "reads": reads,
            "chain_strengths": list(chain_strengths),
            "anneal_time": anneal_time,
            "live_solvers": {"pegasus": pegasus_solver, "zephyr": zephyr_solver},
        },
        "instances": results,
    }
    write_json(output_path, rpf._json_safe(payload))
    print(f"\nSaved to {output_path}")


if __name__ == "__main__":
    main()
