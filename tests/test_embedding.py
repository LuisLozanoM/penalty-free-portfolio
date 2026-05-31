import numpy as np

from paper1.embedding import (
    benchmark_ideal_pegasus_embedding,
    benchmark_ideal_zephyr_embedding,
    build_ideal_topology_graph,
    embedding_reusable,
)
from paper1.formulations import QuboProblem


def _path_problem(size: int) -> QuboProblem:
    matrix = np.zeros((size, size), dtype=float)
    for left in range(size - 1):
        matrix[left, left + 1] = 1.0
        matrix[left + 1, left] = 1.0
    return QuboProblem(matrix=matrix)


def test_embedding_stats_return_expected_fields():
    result = benchmark_ideal_pegasus_embedding(_path_problem(4), topology_size=4, random_seed=7, tries=5)
    stats = result.stats

    assert stats.topology_family == "pegasus"
    assert stats.logical_nodes == 4
    assert stats.logical_edges == 3
    assert stats.target_nodes > 0
    assert stats.target_edges > 0
    assert isinstance(stats.chain_length_distribution, tuple)


def test_ideal_pegasus_embedding_runs_small_graph():
    result = benchmark_ideal_pegasus_embedding(_path_problem(5), topology_size=4, random_seed=7, tries=5)

    assert result.stats.embeddable
    assert result.stats.physical_qubits is not None
    assert result.stats.max_chain_length is not None


def test_ideal_zephyr_embedding_runs_small_graph():
    result = benchmark_ideal_zephyr_embedding(_path_problem(5), topology_size=3, random_seed=7, tries=5)

    assert result.stats.embeddable
    assert result.stats.physical_qubits is not None
    assert result.stats.max_chain_length is not None


def test_fixed_embedding_reuse_works_when_graph_unchanged():
    first = _path_problem(5)
    second_matrix = first.matrix.copy()
    second_matrix[0, 1] = 2.0
    second_matrix[1, 0] = 2.0
    second = QuboProblem(matrix=second_matrix)

    result = benchmark_ideal_pegasus_embedding(first, topology_size=4, random_seed=7, tries=5)
    target_graph = build_ideal_topology_graph("pegasus", 4)

    assert embedding_reusable(second, target_graph, result.embedding)
