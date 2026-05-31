"""Graph-prior builders for equity and betting case studies."""

from __future__ import annotations

from typing import Iterable, Mapping, Sequence

import numpy as np
import pandas as pd


def empty_graph_mask(size: int) -> np.ndarray:
    if size < 0:
        raise ValueError("size must be non-negative.")
    return np.zeros((size, size), dtype=bool)


def complete_graph_mask(size: int) -> np.ndarray:
    mask = np.ones((size, size), dtype=bool)
    np.fill_diagonal(mask, False)
    return mask


def mask_from_edge_list(size: int, edges: Iterable[tuple[int, int]]) -> np.ndarray:
    mask = empty_graph_mask(size)
    for left, right in edges:
        if left == right:
            continue
        if not 0 <= left < size or not 0 <= right < size:
            raise ValueError("edge endpoints must lie inside the graph.")
        mask[left, right] = True
        mask[right, left] = True
    return mask


def clique_mask_from_groups(groups: Sequence[object]) -> np.ndarray:
    size = len(groups)
    mask = empty_graph_mask(size)
    for left in range(size):
        for right in range(left + 1, size):
            if groups[left] == groups[right]:
                mask[left, right] = True
                mask[right, left] = True
    return mask


def edge_count(mask: Sequence[Sequence[bool]] | np.ndarray) -> int:
    mask_array = np.asarray(mask, dtype=bool)
    if mask_array.ndim != 2 or mask_array.shape[0] != mask_array.shape[1]:
        raise ValueError("mask must be a square matrix.")
    return int(np.count_nonzero(np.triu(mask_array, k=1)))


def build_group_graph(
    labels: Sequence[str],
    groups: Sequence[object] | Mapping[str, object],
) -> np.ndarray:
    if isinstance(groups, Mapping):
        group_values = [groups.get(label, ("__missing__", label)) for label in labels]
    else:
        if len(groups) != len(labels):
            raise ValueError("groups must align with labels.")
        group_values = list(groups)
    return clique_mask_from_groups(group_values)


def build_knn_graph_from_similarity(
    similarity: Sequence[Sequence[float]] | np.ndarray,
    *,
    neighbor_count: int = 2,
    absolute: bool = True,
    min_similarity: float = 0.0,
) -> np.ndarray:
    """Build a symmetric kNN graph from a similarity matrix.

    Each node nominates up to ``neighbor_count`` nearest neighbors, then the
    result is symmetrized (if A nominates B, both A-B and B-A edges are set).
    This means the actual degree of a node can exceed ``neighbor_count`` when
    it is nominated by nodes outside its own top-k list.
    """
    if neighbor_count < 0:
        raise ValueError("neighbor_count must be non-negative.")

    matrix = np.asarray(similarity, dtype=float)
    if matrix.ndim != 2 or matrix.shape[0] != matrix.shape[1]:
        raise ValueError("similarity must be a square matrix.")

    size = matrix.shape[0]
    weights = np.abs(matrix) if absolute else matrix.copy()
    np.fill_diagonal(weights, -np.inf)
    mask = empty_graph_mask(size)

    for left in range(size):
        ranked = sorted(
            ((float(weights[left, right]), right) for right in range(size) if right != left),
            key=lambda item: (-item[0], item[1]),
        )
        kept = 0
        for score, right in ranked:
            if kept >= neighbor_count:
                break
            if not np.isfinite(score) or score <= 0.0 or score < float(min_similarity):
                continue
            mask[left, right] = True
            mask[right, left] = True
            kept += 1
    return mask


def build_equity_correlation_graph(
    returns: pd.DataFrame,
    *,
    neighbor_count: int = 2,
    absolute: bool = True,
    min_correlation: float = 0.0,
    group_mapping: Sequence[object] | Mapping[str, object] | None = None,
) -> np.ndarray:
    if returns.empty:
        raise ValueError("returns must be non-empty.")
    correlation = returns.corr().fillna(0.0)
    prior = build_knn_graph_from_similarity(
        correlation.to_numpy(dtype=float),
        neighbor_count=neighbor_count,
        absolute=absolute,
        min_similarity=min_correlation,
    )
    if group_mapping is None:
        return prior
    return prior | build_group_graph(list(correlation.columns), group_mapping)


def build_betting_settlement_graph(match_ids: Sequence[object]) -> np.ndarray:
    return clique_mask_from_groups(list(match_ids))


def build_betting_competition_date_graph(
    leagues: Sequence[object],
    dates: Sequence[pd.Timestamp | str],
    *,
    max_day_gap: int = 0,
) -> np.ndarray:
    if len(leagues) != len(dates):
        raise ValueError("leagues and dates must align.")
    if max_day_gap < 0:
        raise ValueError("max_day_gap must be non-negative.")

    normalized_dates = [pd.Timestamp(date).normalize() for date in dates]
    size = len(leagues)
    mask = empty_graph_mask(size)
    for left in range(size):
        for right in range(left + 1, size):
            if leagues[left] != leagues[right]:
                continue
            gap = abs((normalized_dates[left] - normalized_dates[right]).days)
            if gap <= max_day_gap:
                mask[left, right] = True
                mask[right, left] = True
    return mask


def build_betting_prior_graph(
    match_ids: Sequence[object],
    *,
    leagues: Sequence[object] | None = None,
    dates: Sequence[pd.Timestamp | str] | None = None,
    include_competition_edges: bool = False,
    max_day_gap: int = 0,
) -> np.ndarray:
    prior = build_betting_settlement_graph(match_ids)
    if include_competition_edges:
        if leagues is None or dates is None:
            raise ValueError("leagues and dates are required when include_competition_edges=True.")
        prior = prior | build_betting_competition_date_graph(leagues, dates, max_day_gap=max_day_gap)
    return prior


def build_residual_graph_from_similarity(
    similarity: Sequence[Sequence[float]] | np.ndarray,
    *,
    residual_edges: int,
    base_mask: Sequence[Sequence[bool]] | np.ndarray | None = None,
    absolute: bool = True,
) -> np.ndarray:
    if residual_edges < 0:
        raise ValueError("residual_edges must be non-negative.")

    matrix = np.asarray(similarity, dtype=float)
    if matrix.ndim != 2 or matrix.shape[0] != matrix.shape[1]:
        raise ValueError("similarity must be a square matrix.")
    size = matrix.shape[0]
    mask = empty_graph_mask(size) if base_mask is None else np.asarray(base_mask, dtype=bool).copy()
    if mask.shape != (size, size):
        raise ValueError("base_mask must match similarity shape.")
    np.fill_diagonal(mask, False)

    scores = np.abs(matrix) if absolute else matrix
    candidates: list[tuple[float, int, int]] = []
    for left in range(size):
        for right in range(left + 1, size):
            if mask[left, right]:
                continue
            score = float(scores[left, right])
            if not np.isfinite(score) or score <= 0.0:
                continue
            candidates.append((-score, left, right))

    for _, left, right in sorted(candidates)[:residual_edges]:
        mask[left, right] = True
        mask[right, left] = True
    return mask


def build_residual_graph_from_returns(
    returns: pd.DataFrame,
    *,
    residual_edges: int,
    base_mask: Sequence[Sequence[bool]] | np.ndarray | None = None,
    method: str = "correlation",
) -> np.ndarray:
    """Build residual edges from empirical return data.

    Supported methods:
      - "correlation": Pearson correlation (default).

    Planned but not yet implemented:
      - "shock_similarity": tail-dependence or Kendall-tau based measure.
    """
    if method != "correlation":
        raise ValueError(f"Unsupported residual graph method: {method}")
    similarity = returns.corr().fillna(0.0).to_numpy(dtype=float)
    return build_residual_graph_from_similarity(
        similarity,
        residual_edges=residual_edges,
        base_mask=base_mask,
        absolute=True,
    )
