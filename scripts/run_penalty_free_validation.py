#!/usr/bin/env python3
"""Penalty-free live-QPU validation matching the existing validation set.

Reconstructs the 21 validation instances (12 equity + 9 betting) used in
results/real_data_full/validation_real_data.csv, builds the penalty-free
objective QUBO for each, submits to live QPU (Pegasus + Zephyr, 3 chain
strengths), post-processes to exact-K, and evaluates out-of-sample using
the same metrics as the existing validation rows (Sharpe/PSR/MinTRL for
equities, ROI/Brier/log-loss for betting).

Output: appended to results/real_data_full/validation_real_data.jsonl with
sparsifier="penalty_free" so the existing plot-table pipeline picks them up
automatically.
"""

from __future__ import annotations

import json
import sys
from math import comb as _comb
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from paper1.datasets import (
    RAW_BETTING_DIR,
    RAW_EQUITIES_DIR,
    PortfolioInstance,
    build_betting_slate_instances,
    build_equity_rolling_instances,
    load_football_data_directory,
    load_kenneth_french_49_daily,
    subset_betting_instance_by_matches,
    subset_portfolio_instance,
)
from paper1.embedding import (
    benchmark_ideal_pegasus_embedding,
    find_embedding_for_graph,
    logical_graph_from_qubo,
)
from paper1.experiments import evaluate_selection_out_of_sample
from paper1.formulations import QuboProblem
from paper1.metrics import project_to_exact_k_feasible
from paper1.qpu import get_live_sampler, sample_logical_qubo_on_qpu, sampler_working_graph
from paper1.results_io import ResultRow, read_result_rows_jsonl, write_result_rows_csv, write_result_rows_jsonl
from paper1.sparsify import logical_edge_count


PENALTY = 4.0
EMBEDDING_SEEDS = (0, 1, 2, 3, 4)
EMBEDDING_TRIES = 20
READS = 1000
ANNEAL_TIME = 20.0
CHAIN_STRENGTHS = (0.5, 1.0, 2.0)
PEGASUS_SOLVER = "Advantage_system4.1"
ZEPHYR_SOLVER = "Advantage2_system1"  # was Advantage2_system1.13 at time of original runs (renamed 2026-04-10)


def build_qobj(instance: PortfolioInstance, risk_aversion: float) -> QuboProblem:
    """Build the penalty-free objective QUBO. Note: no labels — variables are
    integer-indexed 0..N-1 to match what sample_logical_qubo_on_qpu expects."""
    matrix = (-np.diag(np.asarray(instance.mu, dtype=float))) + (
        risk_aversion * np.asarray(instance.sigma, dtype=float)
    )
    return QuboProblem(matrix=matrix)


def reconstruct_equity_instances(equity_returns: pd.DataFrame) -> list[tuple[PortfolioInstance, int, float]]:
    """Rebuild the 12 equity validation instances in the same order as the original runner.

    The original runner selects evenly spaced rolling instances (3 total) and then
    creates subsets at N in {12, 16, 20, 24}. K=4, lambda=0.5.
    """
    all_rolling = build_equity_rolling_instances(
        equity_returns, estimation_days=252, rebalance_frequency="M"
    )
    # _select_evenly_spaced with limit=3
    positions = np.linspace(0, len(all_rolling) - 1, num=3)
    chosen_indices: list[int] = []
    for value in positions:
        idx = int(round(float(value)))
        if idx not in chosen_indices:
            chosen_indices.append(idx)
    raw_instances = [all_rolling[i] for i in chosen_indices[:3]]

    instances: list[tuple[PortfolioInstance, int, float]] = []
    for raw in raw_instances:
        for N in (12, 16, 20, 24):
            subset = subset_portfolio_instance(raw, N, method="top_abs_signal")
            instances.append((subset, 4, 0.5))  # K=4, lambda=0.5
    return instances


def reconstruct_betting_instances(betting_matches: pd.DataFrame) -> list[tuple[PortfolioInstance, int, float]]:
    """Rebuild the 9 betting validation instances.

    For each max_matches in {3, 5, 8}, select 3 evenly spaced slates with at least
    max_matches games, then build the subset. K=3, lambda=0.5.
    """
    instances: list[tuple[PortfolioInstance, int, float]] = []
    for max_matches in (3, 5, 8):
        all_slates = build_betting_slate_instances(
            betting_matches, window_days=3, min_matches=max_matches
        )
        positions = np.linspace(0, len(all_slates) - 1, num=3)
        chosen_indices: list[int] = []
        for value in positions:
            idx = int(round(float(value)))
            if idx not in chosen_indices:
                chosen_indices.append(idx)
        raw_slates = [all_slates[i] for i in chosen_indices[:3]]
        for raw in raw_slates:
            subset = subset_betting_instance_by_matches(raw, max_matches, method="top_abs_signal")
            instances.append((subset, 3, 0.5))  # K=3, lambda=0.5
    return instances


def find_best_live_embedding(problem: QuboProblem, sampler) -> dict | None:
    """Find the best live-QPU embedding across multiple seeds."""
    logical_graph = logical_graph_from_qubo(problem)
    live_graph = sampler_working_graph(sampler)
    best = None
    best_mean_chain = float("inf")
    for seed in EMBEDDING_SEEDS:
        try:
            embedding = find_embedding_for_graph(
                logical_graph, live_graph, random_seed=seed, tries=EMBEDDING_TRIES
            )
            if not embedding:
                continue
            chain_lens = [len(v) for v in embedding.values()]
            mean_chain = float(np.mean(chain_lens))
            if mean_chain < best_mean_chain:
                best_mean_chain = mean_chain
                best = embedding
        except Exception as exc:
            print(f"    seed {seed} embedding failed: {exc}")
    return best


def run_qpu_and_postprocess(
    instance: PortfolioInstance,
    K: int,
    risk_aversion: float,
    equity_returns: pd.DataFrame | None,
    betting_matches: pd.DataFrame | None,
    pegasus_sampler,
    zephyr_sampler,
    pegasus_embedding: dict,
    zephyr_embedding: dict,
) -> list[dict]:
    """For one instance, run all (solver, chain-strength) combos and return a list
    of per-run summaries (to be combined into a single 'best' ResultRow later)."""
    problem = build_qobj(instance, risk_aversion)
    runs: list[dict] = []
    for sampler, embedding, topo_label in [
        (pegasus_sampler, pegasus_embedding, "pegasus"),
        (zephyr_sampler, zephyr_embedding, "zephyr"),
    ]:
        if embedding is None:
            continue
        for cs in CHAIN_STRENGTHS:
            try:
                result = sample_logical_qubo_on_qpu(
                    problem,
                    embedding,
                    sampler=sampler,
                    reads=READS,
                    chain_strength=cs,
                    anneal_time=ANNEAL_TIME,
                )
                sampleset = result.sampleset
                samples = []
                energies = []
                chain_breaks = []
                for record in sampleset.record:
                    sample_dict = {}
                    for idx, var in enumerate(sampleset.variables):
                        sample_dict[var] = int(record.sample[idx])
                    sample = np.array([sample_dict.get(i, 0) for i in range(problem.size)], dtype=int)
                    samples.append(sample)
                    energies.append(float(record.energy))
                    cbf = getattr(record, "chain_break_fraction", 0.0)
                    chain_breaks.append(float(cbf))

                # Post-process all samples to exact-K
                projected_energies = []
                projected_samples = []
                for s in samples:
                    proj = project_to_exact_k_feasible(problem, s, K)
                    projected_samples.append(proj)
                    projected_energies.append(float(proj @ problem.matrix @ proj))

                best_idx = int(np.argmin(projected_energies))
                best_sample = projected_samples[best_idx]
                best_energy = float(projected_energies[best_idx])

                runs.append({
                    "topology": topo_label,
                    "chain_strength": cs,
                    "mean_chain_break_fraction": float(np.mean(chain_breaks)),
                    "best_sample": best_sample,
                    "best_energy": best_energy,
                    "num_samples": len(samples),
                })
            except Exception as exc:
                print(f"    {topo_label} cs={cs} FAILED: {exc}")

    return runs


def main() -> None:
    output_jsonl = ROOT / "results" / "real_data_full" / "penalty_free_validation.jsonl"
    output_csv = ROOT / "results" / "real_data_full" / "penalty_free_validation.csv"
    output_jsonl.parent.mkdir(parents=True, exist_ok=True)

    print("Loading data...")
    equity_returns = load_kenneth_french_49_daily(
        RAW_EQUITIES_DIR / "49_Industry_Portfolios_Daily.zip"
    )
    betting_matches = load_football_data_directory(RAW_BETTING_DIR)

    print("Reconstructing equity instances...")
    equity_instances = reconstruct_equity_instances(equity_returns)
    print(f"  Got {len(equity_instances)} equity instances")
    for inst, K, lam in equity_instances:
        print(f"    {inst.instance_id} N={len(inst.labels)} K={K} lambda={lam}")

    print("Reconstructing betting instances...")
    betting_instance_tuples = reconstruct_betting_instances(betting_matches)
    print(f"  Got {len(betting_instance_tuples)} betting instances")
    for inst, K, lam in betting_instance_tuples:
        print(f"    {inst.instance_id} N={len(inst.labels)} K={K} lambda={lam}")

    print("\nGetting live samplers...")
    pegasus_sampler = get_live_sampler(solver=PEGASUS_SOLVER)
    zephyr_sampler = get_live_sampler(solver=ZEPHYR_SOLVER)

    all_rows: list[ResultRow] = []

    def _process(instances_list, equity_returns_arg, betting_matches_arg):
        for inst, K, lam in instances_list:
            print(f"\n--- {inst.instance_id} N={len(inst.labels)} K={K} ---")
            problem = build_qobj(inst, lam)
            n_edges = logical_edge_count(problem)
            print(f"  penalty-free edges: {n_edges}")

            # Find live embeddings for each solver
            print("  Finding live Pegasus embedding...")
            peg_emb = find_best_live_embedding(problem, pegasus_sampler)
            print("  Finding live Zephyr embedding...")
            zep_emb = find_best_live_embedding(problem, zephyr_sampler)

            if peg_emb is None and zep_emb is None:
                print(f"  SKIP: no embedding found on either solver")
                continue

            runs = run_qpu_and_postprocess(
                inst, K, lam,
                equity_returns_arg, betting_matches_arg,
                pegasus_sampler, zephyr_sampler,
                peg_emb, zep_emb,
            )
            if not runs:
                print(f"  SKIP: no successful QPU runs")
                continue

            # Pick the best run across all (solver, cs) by lowest post-processed energy
            best_run = min(runs, key=lambda r: r["best_energy"])
            best_sample = best_run["best_sample"]

            # Evaluate out-of-sample using the same pipeline as the original validation
            metrics = evaluate_selection_out_of_sample(
                inst,
                best_sample,
                equity_returns=equity_returns_arg,
                betting_matches=betting_matches_arg,
                method_label="penalty_free",
            )
            # Enrich with QPU-specific info
            metrics["best_qpu_topology"] = best_run["topology"]
            metrics["best_qpu_chain_strength"] = best_run["chain_strength"]
            metrics["best_qpu_mean_chain_break_fraction"] = best_run["mean_chain_break_fraction"]
            metrics["best_qpu_energy"] = best_run["best_energy"]
            metrics["num_qpu_runs_evaluated"] = len(runs)

            row = ResultRow(
                run_id=f"phase4:penalty_free_validation:{inst.instance_id}",
                phase="phase4",
                experiment="validation",
                case_study=inst.case_study,
                instance_id=inst.instance_id,
                sparsifier="penalty_free",
                logical_nodes=problem.size,
                logical_edges=n_edges,
                dense_energy=None,
                sparse_energy=best_run["best_energy"],
                regret=None,  # regret against greedy/exact was already reported in Table 1
                support_jaccard=None,
                feasible=True,  # post-processed to exact-K
                seed=0,
                extras=metrics,
            )
            all_rows.append(row)
            if inst.case_study == "equities":
                print(f"  Sharpe={metrics.get('naive_sharpe'):.4f} PSR={metrics.get('psr'):.4f}")
            else:
                print(f"  ROI={metrics.get('realized_roi'):.4f} Brier={metrics.get('brier_score')}")

    _process(equity_instances, equity_returns, None)
    _process(betting_instance_tuples, None, betting_matches)

    # Save
    write_result_rows_jsonl(output_jsonl, all_rows)
    write_result_rows_csv(output_csv, all_rows)
    print(f"\nSaved {len(all_rows)} penalty-free validation rows to {output_jsonl}")


if __name__ == "__main__":
    main()
