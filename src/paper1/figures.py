"""Manuscript-facing figure table helpers."""

from __future__ import annotations

import ast
from pathlib import Path
from typing import Any, Mapping

import numpy as np
import pandas as pd

from paper1.metrics import support_jaccard


def _require_table(tables: Mapping[str, pd.DataFrame], name: str) -> pd.DataFrame:
    if name not in tables:
        raise KeyError(f"Missing required plot table: {name}")
    return tables[name].copy()


def _coerce_list(value: Any) -> list[Any]:
    if isinstance(value, list):
        return value
    if isinstance(value, tuple):
        return list(value)
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, str):
        stripped = value.strip()
        if not stripped:
            return []
        try:
            parsed = ast.literal_eval(stripped)
        except (ValueError, SyntaxError):
            return [stripped]
        if isinstance(parsed, list):
            return parsed
        if isinstance(parsed, tuple):
            return list(parsed)
        return [parsed]
    if value is None or (isinstance(value, float) and not np.isfinite(value)):
        return []
    return [value]


def _logical_density(nodes: pd.Series, edges: pd.Series) -> pd.Series:
    max_edges = nodes * (nodes - 1) / 2.0
    return np.divide(edges, max_edges, out=np.zeros_like(edges, dtype=float), where=max_edges > 0)


def figure1_dense_vs_sparse_graphs(tables: Mapping[str, pd.DataFrame]) -> pd.DataFrame:
    detail = _require_table(tables, "preservation_detail")
    if detail.empty:
        return pd.DataFrame(columns=["case_study", "experiment", "instance_id", "sparsifier", "logical_nodes", "logical_edges", "logical_density"])
    output = detail.loc[:, ["case_study", "experiment", "instance_id", "sparsifier", "logical_nodes", "logical_edges"]].copy()
    output["logical_density"] = _logical_density(output["logical_nodes"], output["logical_edges"])
    return output.sort_values(["case_study", "experiment", "instance_id", "logical_nodes", "sparsifier"]).reset_index(drop=True)


def figure2_embedding_topology_comparison(tables: Mapping[str, pd.DataFrame]) -> pd.DataFrame:
    detail = _require_table(tables, "embedding_detail")
    if detail.empty:
        return pd.DataFrame(columns=["case_study", "instance_id", "sparsifier", "topology_target", "logical_nodes", "logical_edges", "physical_qubits", "qubit_overhead_ratio", "mean_chain_length", "max_chain_length"])
    if "extras_embeddable" in detail.columns:
        detail = detail[detail["extras_embeddable"].astype(bool)].copy()
    output = detail.loc[
        :,
        [
            "case_study",
            "instance_id",
            "sparsifier",
            "extras_topology_target",
            "logical_nodes",
            "logical_edges",
            "extras_physical_qubits",
            "extras_qubit_overhead_ratio",
            "extras_mean_chain_length",
            "extras_max_chain_length",
        ],
    ].copy()
    output = output.rename(
        columns={
            "extras_topology_target": "topology_target",
            "extras_physical_qubits": "physical_qubits",
            "extras_qubit_overhead_ratio": "qubit_overhead_ratio",
            "extras_mean_chain_length": "mean_chain_length",
            "extras_max_chain_length": "max_chain_length",
        }
    )
    return output.sort_values(["case_study", "topology_target", "logical_nodes", "logical_edges", "sparsifier"]).reset_index(drop=True)


def figure3_embedding_frontier(tables: Mapping[str, pd.DataFrame]) -> pd.DataFrame:
    summary = _require_table(tables, "embedding_summary")
    if summary.empty:
        return pd.DataFrame(columns=["case_study", "sparsifier", "topology_target", "logical_nodes", "logical_edges", "logical_density", "embeddable_rate_mean", "embeddable_rate_ci_low", "embeddable_rate_ci_high"])
    output = summary.loc[
        :,
        [
            "case_study",
            "sparsifier",
            "extras_topology_target",
            "logical_nodes",
            "logical_edges",
            "embeddable_rate_mean",
            "embeddable_rate_ci_low",
            "embeddable_rate_ci_high",
        ],
    ].copy()
    output = output.rename(columns={"extras_topology_target": "topology_target"})
    output["logical_density"] = _logical_density(output["logical_nodes"], output["logical_edges"])
    return output.sort_values(["case_study", "topology_target", "logical_nodes", "logical_edges", "sparsifier"]).reset_index(drop=True)


def figure4_regret_vs_qubit_overhead(tables: Mapping[str, pd.DataFrame]) -> pd.DataFrame:
    preservation = _require_table(tables, "preservation_summary")
    embedding = _require_table(tables, "embedding_summary")
    if preservation.empty or embedding.empty:
        return pd.DataFrame(columns=["case_study", "experiment", "sparsifier", "topology_target", "logical_nodes", "logical_edges", "logical_density", "regret_mean", "regret_ci_low", "regret_ci_high", "qubit_overhead_ratio_mean", "qubit_overhead_ratio_ci_low", "qubit_overhead_ratio_ci_high", "embeddable_rate_mean"])
    merged = preservation.merge(
        embedding,
        on=["case_study", "sparsifier", "logical_nodes", "logical_edges"],
        how="inner",
        suffixes=("_preservation", "_embedding"),
    )
    if merged.empty:
        return pd.DataFrame(columns=["case_study", "experiment", "sparsifier", "topology_target", "logical_nodes", "logical_edges", "logical_density", "regret_mean", "regret_ci_low", "regret_ci_high", "qubit_overhead_ratio_mean", "qubit_overhead_ratio_ci_low", "qubit_overhead_ratio_ci_high", "embeddable_rate_mean"])
    output = merged.loc[
        :,
        [
            "case_study",
            "experiment",
            "sparsifier",
            "extras_topology_target",
            "logical_nodes",
            "logical_edges",
            "regret_mean",
            "regret_ci_low",
            "regret_ci_high",
            "qubit_overhead_ratio_mean",
            "qubit_overhead_ratio_ci_low",
            "qubit_overhead_ratio_ci_high",
            "embeddable_rate_mean",
        ],
    ].copy()
    output = output.rename(columns={"extras_topology_target": "topology_target"})
    output["logical_density"] = _logical_density(output["logical_nodes"], output["logical_edges"])
    return output.sort_values(["case_study", "experiment", "topology_target", "logical_nodes", "logical_edges", "sparsifier"]).reset_index(drop=True)


def figure5_chain_length_distribution(tables: Mapping[str, pd.DataFrame]) -> pd.DataFrame:
    detail = _require_table(tables, "embedding_detail")
    if detail.empty:
        return pd.DataFrame(columns=["case_study", "instance_id", "sparsifier", "topology_target", "logical_nodes", "logical_edges", "chain_length"])
    rows: list[dict[str, Any]] = []
    for record in detail.itertuples(index=False):
        if hasattr(record, "extras_embeddable") and not bool(getattr(record, "extras_embeddable")):
            continue
        chain_lengths = _coerce_list(getattr(record, "extras_chain_length_distribution", []))
        for chain_length in chain_lengths:
            rows.append(
                {
                    "case_study": record.case_study,
                    "instance_id": record.instance_id,
                    "sparsifier": record.sparsifier,
                    "topology_target": getattr(record, "extras_topology_target"),
                    "logical_nodes": record.logical_nodes,
                    "logical_edges": record.logical_edges,
                    "chain_length": int(chain_length),
                }
            )
    return pd.DataFrame(rows).sort_values(["case_study", "topology_target", "logical_nodes", "logical_edges", "sparsifier", "chain_length"]).reset_index(drop=True) if rows else pd.DataFrame(columns=["case_study", "instance_id", "sparsifier", "topology_target", "logical_nodes", "logical_edges", "chain_length"])


def figure6_support_overlap_heatmap(tables: Mapping[str, pd.DataFrame]) -> pd.DataFrame:
    detail = _require_table(tables, "preservation_detail")
    if detail.empty:
        return pd.DataFrame(columns=["case_study", "experiment", "sparsifier_left", "sparsifier_right", "mean_support_jaccard", "pair_count"])

    pair_rows: list[dict[str, Any]] = []
    grouped = detail.groupby(["case_study", "experiment", "instance_id"], dropna=False, sort=True)
    for (case_study, experiment, _instance_id), group in grouped:
        records = list(group.itertuples(index=False))
        for left in records:
            left_solution = np.asarray(_coerce_list(getattr(left, "extras_sparse_solution", [])), dtype=int)
            if left_solution.size == 0:
                continue
            for right in records:
                right_solution = np.asarray(_coerce_list(getattr(right, "extras_sparse_solution", [])), dtype=int)
                if right_solution.size == 0 or left_solution.shape != right_solution.shape:
                    continue
                pair_rows.append(
                    {
                        "case_study": case_study,
                        "experiment": experiment,
                        "sparsifier_left": left.sparsifier,
                        "sparsifier_right": right.sparsifier,
                        "support_jaccard": support_jaccard(left_solution, right_solution),
                    }
                )

    if not pair_rows:
        return pd.DataFrame(columns=["case_study", "experiment", "sparsifier_left", "sparsifier_right", "mean_support_jaccard", "pair_count"])

    frame = pd.DataFrame(pair_rows)
    summary = (
        frame.groupby(["case_study", "experiment", "sparsifier_left", "sparsifier_right"], dropna=False)["support_jaccard"]
        .agg(mean_support_jaccard="mean", pair_count="count")
        .reset_index()
    )
    return summary.sort_values(["case_study", "experiment", "sparsifier_left", "sparsifier_right"]).reset_index(drop=True)


def figure7_validation_summary(tables: Mapping[str, pd.DataFrame]) -> pd.DataFrame:
    summary = _require_table(tables, "validation_summary")
    if summary.empty:
        return pd.DataFrame(columns=["case_study", "sparsifier", "metric", "value", "ci_low", "ci_high"])

    rows: list[dict[str, Any]] = []
    for record in summary.itertuples(index=False):
        if record.case_study == "equities" and pd.notna(getattr(record, "naive_sharpe_mean", np.nan)):
            rows.append(
                {
                    "case_study": record.case_study,
                    "sparsifier": record.sparsifier,
                    "metric": "realized_sharpe",
                    "value": float(record.naive_sharpe_mean),
                    "ci_low": getattr(record, "naive_sharpe_ci_low"),
                    "ci_high": getattr(record, "naive_sharpe_ci_high"),
                }
            )
        if record.case_study == "betting" and pd.notna(getattr(record, "realized_roi_mean", np.nan)):
            rows.append(
                {
                    "case_study": record.case_study,
                    "sparsifier": record.sparsifier,
                    "metric": "realized_roi",
                    "value": float(record.realized_roi_mean),
                    "ci_low": getattr(record, "realized_roi_ci_low"),
                    "ci_high": getattr(record, "realized_roi_ci_high"),
                }
            )
    return pd.DataFrame(rows).sort_values(["case_study", "sparsifier", "metric"]).reset_index(drop=True) if rows else pd.DataFrame(columns=["case_study", "sparsifier", "metric", "value", "ci_low", "ci_high"])


def build_headline_figure_tables(tables: Mapping[str, pd.DataFrame]) -> dict[str, pd.DataFrame]:
    return {
        "figure1_dense_vs_sparse_graphs": figure1_dense_vs_sparse_graphs(tables),
        "figure2_embedding_topology_comparison": figure2_embedding_topology_comparison(tables),
        "figure3_embedding_frontier": figure3_embedding_frontier(tables),
        "figure4_regret_vs_qubit_overhead": figure4_regret_vs_qubit_overhead(tables),
        "figure5_chain_length_distribution": figure5_chain_length_distribution(tables),
        "figure6_support_overlap_heatmap": figure6_support_overlap_heatmap(tables),
        "figure7_validation_summary": figure7_validation_summary(tables),
    }


def write_headline_figure_tables(
    output_dir: str | Path,
    tables: Mapping[str, pd.DataFrame],
) -> list[Path]:
    destination = Path(output_dir)
    destination.mkdir(parents=True, exist_ok=True)
    paths: list[Path] = []
    for name, frame in build_headline_figure_tables(tables).items():
        path = destination / f"{name}.csv"
        frame.to_csv(path, index=False)
        paths.append(path)
    return paths
