#!/usr/bin/env python3
"""Generate manuscript figures from the saved figure-table CSVs."""

from __future__ import annotations

import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns

ROOT = Path(__file__).resolve().parents[1]
FIGURE_TABLES = ROOT / "results" / "real_data_full" / "figure_tables"
OUTPUT = ROOT / "manuscript" / "figures"
OUTPUT.mkdir(parents=True, exist_ok=True)

plt.rcParams.update(
    {
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
    }
)

sns.set_theme(style="whitegrid", font_scale=1.1)
PALETTE = sns.color_palette("Set2", 6)
SPARSIFIER_ORDER = ["dense", "threshold", "top_k", "domain_prior", "domain_prior_plus_residual"]
SPARSIFIER_LABELS = {
    "dense": "Dense",
    "threshold": "Threshold",
    "top_k": "Top-k",
    "domain_prior": "Domain Prior",
    "domain_prior_plus_residual": "Dom. Prior + Res.",
}
TOPO_LABELS = {"pegasus_m16": "Pegasus (m=16)", "zephyr_m12": "Zephyr (m=12)"}


def _label(s: str) -> str:
    return SPARSIFIER_LABELS.get(s, s)


def _save(fig, name):
    path = OUTPUT / name
    fig.savefig(path, dpi=300, bbox_inches="tight")
    plt.close(fig)
    print(f"  Saved {path.name}")


def _panel_label(ax, text: str) -> None:
    ax.text(0.02, 0.98, text, transform=ax.transAxes, va="top", ha="left", fontweight="bold")


# ---- Figure 1: Dense vs sparse logical graphs ----
def figure1():
    df = pd.read_csv(FIGURE_TABLES / "figure1_dense_vs_sparse_graphs.csv")
    df["sparsifier_label"] = df["sparsifier"].map(_label)

    fig, axes = plt.subplots(1, 2, figsize=(12, 5), sharey=True)
    for ax, cs in zip(axes, ["equities", "betting"]):
        sub = df[df["case_study"] == cs].drop_duplicates(subset=["sparsifier", "logical_nodes", "logical_edges"])
        sub = sub.sort_values("logical_edges")
        sns.barplot(data=sub, x="sparsifier_label", y="logical_edges", ax=ax, palette=PALETTE)
        ax.set_xlabel("Sparsifier")
        ax.set_ylabel("Logical Edges" if cs == "equities" else "")
        ax.tick_params(axis="x", rotation=30)
        _panel_label(ax, "(a) Equities" if cs == "equities" else "(b) Betting")

    fig.tight_layout()
    _save(fig, "figure1_dense_vs_sparse.pdf")


# ---- Figure 2: Embedding on Pegasus vs Zephyr ----
def figure2():
    df = pd.read_csv(FIGURE_TABLES / "figure2_embedding_topology_comparison.csv")
    df["topology_label"] = df["topology_target"].map(TOPO_LABELS).fillna(df["topology_target"])
    df["sparsifier_label"] = df["sparsifier"].map(_label)

    # Filter to equities for clearest comparison
    eq = df[df["case_study"] == "equities"].drop_duplicates(
        subset=["sparsifier", "topology_target", "logical_nodes"]
    )
    if eq.empty:
        eq = df.drop_duplicates(subset=["sparsifier", "topology_target", "logical_nodes"])

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 5))

    for topo, marker in [("pegasus_m16", "o"), ("zephyr_m12", "s")]:
        sub = eq[eq["topology_target"] == topo]
        if sub.empty:
            continue
        label = TOPO_LABELS.get(topo, topo)
        ax1.scatter(sub["logical_edges"], sub["physical_qubits"], label=label, marker=marker, s=60, alpha=0.7)
        ax2.scatter(sub["logical_edges"], sub["mean_chain_length"], label=label, marker=marker, s=60, alpha=0.7)

    ax1.set_xlabel("Logical Edges")
    ax1.set_ylabel("Physical Qubits")
    ax1.legend()

    ax2.set_xlabel("Logical Edges")
    ax2.set_ylabel("Mean Chain Length")
    ax2.legend()

    fig.tight_layout()
    _save(fig, "figure2_embedding_topology.pdf")


# ---- Figure 3: Embedding frontier (qubit overhead vs density) ----
def figure3():
    df = pd.read_csv(FIGURE_TABLES / "figure2_embedding_topology_comparison.csv")
    df["topology_label"] = df["topology_target"].map(TOPO_LABELS).fillna(df["topology_target"])
    df["logical_density"] = df["logical_edges"] / (df["logical_nodes"] * (df["logical_nodes"] - 1) / 2)

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 5))

    for i, topo in enumerate(["pegasus_m16", "zephyr_m12"]):
        sub = df[df["topology_target"] == topo]
        if sub.empty:
            continue
        label = TOPO_LABELS.get(topo, topo)
        ax1.scatter(sub["logical_density"], sub["qubit_overhead_ratio"],
                    label=label, marker=["o", "s"][i], s=40, alpha=0.5, color=PALETTE[i])
        ax2.scatter(sub["logical_density"], sub["mean_chain_length"],
                    label=label, marker=["o", "s"][i], s=40, alpha=0.5, color=PALETTE[i])

    ax1.set_xlabel("Logical Density")
    ax1.set_ylabel("Qubit Overhead Ratio")
    ax1.legend()

    ax2.set_xlabel("Logical Density")
    ax2.set_ylabel("Mean Chain Length")
    ax2.legend()

    fig.tight_layout()
    _save(fig, "figure3_embedding_frontier.pdf")


# ---- Figure 4: Regret vs qubit overhead ----
def figure4():
    df = pd.read_csv(FIGURE_TABLES / "figure4_regret_vs_qubit_overhead.csv")
    df["sparsifier_label"] = df["sparsifier"].map(_label)

    fig, ax = plt.subplots(figsize=(8, 6))
    for i, sp in enumerate(SPARSIFIER_ORDER):
        sub = df[df["sparsifier"] == sp]
        if sub.empty:
            continue
        ax.errorbar(
            sub["qubit_overhead_ratio_mean"], sub["regret_mean"],
            xerr=[sub["qubit_overhead_ratio_mean"] - sub["qubit_overhead_ratio_ci_low"],
                  sub["qubit_overhead_ratio_ci_high"] - sub["qubit_overhead_ratio_mean"]],
            yerr=[sub["regret_mean"] - sub["regret_ci_low"],
                  sub["regret_ci_high"] - sub["regret_mean"]],
            fmt="o", label=_label(sp), color=PALETTE[i], capsize=3, alpha=0.8,
        )

    ax.set_xlabel("Qubit Overhead Ratio")
    ax.set_ylabel("Objective Regret (%)")
    ax.legend()
    fig.tight_layout()
    _save(fig, "figure4_regret_vs_overhead.pdf")


# ---- Figure 5: Chain length distributions ----
def figure5():
    df = pd.read_csv(FIGURE_TABLES / "figure5_chain_length_distribution.csv")
    df["topology_label"] = df["topology_target"].map(TOPO_LABELS).fillna(df["topology_target"])
    df["sparsifier_label"] = df["sparsifier"].map(_label)

    fig, axes = plt.subplots(1, 2, figsize=(12, 5), sharey=True)
    for ax, topo in zip(axes, ["pegasus_m16", "zephyr_m12"]):
        sub = df[df["topology_target"] == topo]
        if sub.empty:
            continue
        sns.histplot(data=sub, x="chain_length", hue="sparsifier_label",
                     multiple="dodge", discrete=True, ax=ax, palette=PALETTE, shrink=0.8)
        ax.set_xlabel("Chain Length")
        ax.set_ylabel("Count" if topo == "pegasus_m16" else "")
        _panel_label(
            ax,
            "(a) Pegasus (m=16)" if topo == "pegasus_m16" else "(b) Zephyr (m=12)",
        )

    fig.tight_layout()
    _save(fig, "figure5_chain_lengths.pdf")


# ---- Figure 6: Support overlap heatmap ----
def figure6():
    df = pd.read_csv(FIGURE_TABLES / "figure6_support_overlap_heatmap.csv")

    # Use equities if available, else all
    eq = df[df["case_study"] == "equities"]
    if eq.empty:
        eq = df

    sparsifiers = sorted(set(eq["sparsifier_left"]) | set(eq["sparsifier_right"]))
    n = len(sparsifiers)
    matrix = np.ones((n, n))
    sp_idx = {s: i for i, s in enumerate(sparsifiers)}
    for _, row in eq.iterrows():
        i, j = sp_idx.get(row["sparsifier_left"]), sp_idx.get(row["sparsifier_right"])
        if i is not None and j is not None:
            matrix[i, j] = row["mean_support_jaccard"]
            matrix[j, i] = row["mean_support_jaccard"]

    labels = [_label(s) for s in sparsifiers]
    fig, ax = plt.subplots(figsize=(7, 6))
    sns.heatmap(matrix, xticklabels=labels, yticklabels=labels,
                annot=True, fmt=".2f", cmap="YlOrRd_r", vmin=0, vmax=1, ax=ax)
    fig.tight_layout()
    _save(fig, "figure6_support_overlap.pdf")


# ---- Figure 7: Validation summary ----
def figure7():
    df = pd.read_csv(FIGURE_TABLES / "figure7_validation_summary.csv")

    fig, axes = plt.subplots(1, 2, figsize=(13, 5))

    # Equities: realized Sharpe or return
    eq = df[(df["case_study"] == "equities") & (df["metric"].isin(["realized_return", "naive_sharpe", "realized_sharpe"]))]
    if not eq.empty:
        eq_metric = eq[eq["metric"] == eq["metric"].iloc[0]]
        ax = axes[0]
        ax.barh(eq_metric["sparsifier"], eq_metric["value"], color=PALETTE[:len(eq_metric)])
        ax.errorbar(eq_metric["value"], range(len(eq_metric)),
                    xerr=[eq_metric["value"] - eq_metric["ci_low"],
                          eq_metric["ci_high"] - eq_metric["value"]],
                    fmt="none", color="black", capsize=3)
        ax.set_xlabel(eq_metric["metric"].iloc[0].replace("_", " ").title())
        _panel_label(ax, "(a) Equities")
    else:
        _panel_label(axes[0], "(a) Equities")
        axes[0].text(0.5, 0.5, "No data", transform=axes[0].transAxes, ha="center", va="center")

    # Betting: realized ROI
    bt = df[(df["case_study"] == "betting") & (df["metric"] == "realized_roi")]
    if not bt.empty:
        ax = axes[1]
        ax.barh(bt["sparsifier"], bt["value"], color=PALETTE[:len(bt)])
        ax.errorbar(bt["value"], range(len(bt)),
                    xerr=[bt["value"] - bt["ci_low"], bt["ci_high"] - bt["value"]],
                    fmt="none", color="black", capsize=3)
        ax.set_xlabel("Realized ROI")
        _panel_label(ax, "(b) Betting")
    else:
        _panel_label(axes[1], "(b) Betting")
        axes[1].text(0.5, 0.5, "No data", transform=axes[1].transAxes, ha="center", va="center")

    fig.tight_layout()
    _save(fig, "figure7_validation_summary.pdf")


if __name__ == "__main__":
    print("Generating figures...")
    figure1()
    figure2()
    figure3()
    figure4()
    figure5()
    figure6()
    figure7()
    print(f"Done. {len(list(OUTPUT.glob('*.pdf')))} figures in {OUTPUT}")
