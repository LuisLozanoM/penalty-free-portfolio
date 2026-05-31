"""Ideal-topology embedding utilities for Pegasus and Zephyr."""

from __future__ import annotations

from dataclasses import dataclass
from importlib.util import find_spec
from time import perf_counter
from typing import Any, Mapping, Sequence

from paper1.formulations import QuboProblem


EMBEDDING_DEPENDENCIES = ("networkx", "minorminer", "dwave_networkx")


def _module_available(name: str) -> bool:
    try:
        return find_spec(name) is not None
    except ModuleNotFoundError:
        return False


@dataclass(frozen=True)
class DependencyStatus:
    available: bool
    missing: tuple[str, ...]


@dataclass(frozen=True)
class EmbeddingStats:
    topology_family: str
    topology_size: int
    logical_nodes: int
    logical_edges: int
    target_nodes: int
    target_edges: int
    embeddable: bool
    embedding_time_seconds: float
    physical_qubits: int | None = None
    qubit_overhead_ratio: float | None = None
    mean_chain_length: float | None = None
    max_chain_length: int | None = None
    chain_length_distribution: tuple[int, ...] = ()
    seed: int | None = None


@dataclass(frozen=True)
class EmbeddingResult:
    stats: EmbeddingStats
    embedding: dict[Any, tuple[Any, ...]]


def embedding_dependency_status() -> DependencyStatus:
    missing = tuple(name for name in EMBEDDING_DEPENDENCIES if not _module_available(name))
    return DependencyStatus(available=(len(missing) == 0), missing=missing)


def require_embedding_dependencies() -> None:
    status = embedding_dependency_status()
    if status.available:
        return
    missing = ", ".join(status.missing)
    raise ImportError(
        "Embedding dependencies are not installed. "
        f"Install the optional 'qpu' extras before running embedding benchmarks: missing {missing}."
    )


def logical_graph_from_qubo(problem: QuboProblem):
    require_embedding_dependencies()
    import networkx as nx

    graph = nx.Graph()
    labels = problem.labels or tuple(range(problem.size))
    graph.add_nodes_from(labels)
    for left in range(problem.size):
        for right in range(left + 1, problem.size):
            weight = float(problem.matrix[left, right])
            if weight == 0.0:
                continue
            graph.add_edge(labels[left], labels[right], weight=weight)
    return graph


def build_ideal_topology_graph(
    topology_family: str,
    topology_size: int,
    *,
    zephyr_tile: int = 4,
    fabric_only: bool = True,
):
    require_embedding_dependencies()
    import dwave_networkx as dnx

    family = topology_family.lower()
    if family == "pegasus":
        return dnx.pegasus_graph(topology_size, fabric_only=fabric_only)
    if family == "zephyr":
        return dnx.zephyr_graph(topology_size, t=zephyr_tile)
    raise ValueError(f"Unsupported topology family: {topology_family}")


def _normalize_logical_graph(problem_or_graph):
    require_embedding_dependencies()
    import networkx as nx

    if isinstance(problem_or_graph, QuboProblem):
        return logical_graph_from_qubo(problem_or_graph)
    if isinstance(problem_or_graph, nx.Graph):
        return problem_or_graph.copy()
    raise TypeError("problem_or_graph must be a QuboProblem or a networkx.Graph.")


def _normalize_embedding(embedding: Mapping[Any, Sequence[Any]]) -> dict[Any, tuple[Any, ...]]:
    return {node: tuple(chain) for node, chain in embedding.items()}


def _assign_missing_isolated_nodes(logical_graph, target_graph, embedding: dict[Any, tuple[Any, ...]]) -> dict[Any, tuple[Any, ...]]:
    used_nodes = {target for chain in embedding.values() for target in chain}
    available_nodes = [node for node in target_graph.nodes if node not in used_nodes]

    completed = dict(embedding)
    for logical_node in logical_graph.nodes:
        if logical_node in completed:
            continue
        if not available_nodes:
            return {}
        completed[logical_node] = (available_nodes.pop(0),)
    return completed


def embedding_is_valid(logical_graph, target_graph, embedding: Mapping[Any, Sequence[Any]]) -> bool:
    require_embedding_dependencies()
    import networkx as nx

    if set(embedding) != set(logical_graph.nodes):
        return False

    used_target_nodes: set[Any] = set()
    normalized = _normalize_embedding(embedding)
    for logical_node in logical_graph.nodes:
        chain = normalized.get(logical_node, ())
        if not chain:
            return False
        if any(target_node not in target_graph for target_node in chain):
            return False
        if used_target_nodes.intersection(chain):
            return False
        used_target_nodes.update(chain)
        if len(chain) > 1 and not nx.is_connected(target_graph.subgraph(chain)):
            return False

    for left, right in logical_graph.edges:
        if not any(target_graph.has_edge(source, target) for source in normalized[left] for target in normalized[right]):
            return False
    return True


def _embedding_stats(
    logical_graph,
    target_graph,
    embedding: Mapping[Any, Sequence[Any]],
    *,
    topology_family: str,
    topology_size: int,
    embedding_time_seconds: float,
    seed: int | None = None,
) -> EmbeddingStats:
    embeddable = embedding_is_valid(logical_graph, target_graph, embedding)
    chain_lengths = tuple(sorted(len(tuple(chain)) for chain in embedding.values())) if embeddable else ()
    physical_qubits = sum(chain_lengths) if embeddable else None
    logical_nodes = logical_graph.number_of_nodes()
    return EmbeddingStats(
        topology_family=topology_family,
        topology_size=topology_size,
        logical_nodes=logical_nodes,
        logical_edges=logical_graph.number_of_edges(),
        target_nodes=target_graph.number_of_nodes(),
        target_edges=target_graph.number_of_edges(),
        embeddable=embeddable,
        embedding_time_seconds=float(embedding_time_seconds),
        physical_qubits=physical_qubits,
        qubit_overhead_ratio=(float(physical_qubits) / float(logical_nodes)) if embeddable and logical_nodes else None,
        mean_chain_length=(float(sum(chain_lengths)) / len(chain_lengths)) if chain_lengths else None,
        max_chain_length=max(chain_lengths) if chain_lengths else None,
        chain_length_distribution=chain_lengths,
        seed=seed,
    )


def find_embedding_for_graph(
    logical_graph,
    target_graph,
    *,
    random_seed: int | None = None,
    tries: int = 10,
    timeout: float | None = None,
) -> dict[Any, tuple[Any, ...]]:
    require_embedding_dependencies()
    import minorminer

    if logical_graph.number_of_nodes() == 0:
        return {}

    params: dict[str, Any] = {"tries": tries}
    if random_seed is not None:
        params["random_seed"] = random_seed
    if timeout is not None:
        params["timeout"] = timeout

    if logical_graph.number_of_edges() == 0:
        return _assign_missing_isolated_nodes(logical_graph, target_graph, {})

    raw_embedding = minorminer.find_embedding(list(logical_graph.edges()), list(target_graph.edges()), **params)
    normalized = _normalize_embedding(raw_embedding)
    return _assign_missing_isolated_nodes(logical_graph, target_graph, normalized)


def benchmark_embedding_on_target(
    problem_or_graph,
    target_graph,
    *,
    topology_family: str,
    topology_size: int,
    random_seed: int | None = None,
    tries: int = 10,
    timeout: float | None = None,
) -> EmbeddingResult:
    logical_graph = _normalize_logical_graph(problem_or_graph)
    started = perf_counter()
    embedding = find_embedding_for_graph(
        logical_graph,
        target_graph,
        random_seed=random_seed,
        tries=tries,
        timeout=timeout,
    )
    elapsed = perf_counter() - started
    stats = _embedding_stats(
        logical_graph,
        target_graph,
        embedding,
        topology_family=topology_family,
        topology_size=topology_size,
        embedding_time_seconds=elapsed,
        seed=random_seed,
    )
    return EmbeddingResult(stats=stats, embedding=embedding)


def benchmark_ideal_pegasus_embedding(
    problem_or_graph,
    *,
    topology_size: int = 16,
    fabric_only: bool = True,
    random_seed: int | None = None,
    tries: int = 10,
    timeout: float | None = None,
) -> EmbeddingResult:
    target_graph = build_ideal_topology_graph(
        "pegasus",
        topology_size,
        fabric_only=fabric_only,
    )
    return benchmark_embedding_on_target(
        problem_or_graph,
        target_graph,
        topology_family="pegasus",
        topology_size=topology_size,
        random_seed=random_seed,
        tries=tries,
        timeout=timeout,
    )


def benchmark_ideal_zephyr_embedding(
    problem_or_graph,
    *,
    topology_size: int = 16,
    zephyr_tile: int = 4,
    random_seed: int | None = None,
    tries: int = 10,
    timeout: float | None = None,
) -> EmbeddingResult:
    target_graph = build_ideal_topology_graph(
        "zephyr",
        topology_size,
        zephyr_tile=zephyr_tile,
    )
    return benchmark_embedding_on_target(
        problem_or_graph,
        target_graph,
        topology_family="zephyr",
        topology_size=topology_size,
        random_seed=random_seed,
        tries=tries,
        timeout=timeout,
    )


def embedding_reusable(problem_or_graph, target_graph, embedding: Mapping[Any, Sequence[Any]]) -> bool:
    logical_graph = _normalize_logical_graph(problem_or_graph)
    return embedding_is_valid(logical_graph, target_graph, embedding)
