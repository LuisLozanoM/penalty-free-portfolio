from types import SimpleNamespace

import dimod
import numpy as np
import pytest

from paper1.formulations import QuboProblem
from paper1.qpu import (
    _resolve_sampleset,
    capture_solver_metadata_from_sampler,
    qpu_status,
    sample_logical_qubo_on_qpu,
    sample_physical_qubo_on_qpu,
    sampler_working_graph,
)


class _MockSampler:
    def __init__(self):
        self.nodelist = [0, 1, 2]
        self.edgelist = [(0, 1), (1, 2)]
        self.properties = {
            "graph_id": "graph-123",
            "num_active_qubits": 3,
            "num_active_couplers": 2,
            "topology": {"type": "pegasus"},
        }
        self.solver = SimpleNamespace(id="Advantage_mock")


def test_solver_metadata_capture_smoke():
    sampler = _MockSampler()
    sampleset = SimpleNamespace(info={"timing": {"qpu_access_time": 12.0, "qpu_sampling_time": 5.0}})

    metadata = capture_solver_metadata_from_sampler(
        sampler,
        reads=100,
        chain_strength=1.5,
        anneal_time=20.0,
        sampleset=sampleset,
        total_service_time=0.12,
        timestamp="2026-03-29T12:00:00+00:00",
    )

    assert metadata.solver_name == "Advantage_mock"
    assert metadata.topology_family == "pegasus"
    assert metadata.graph_id == "graph-123"
    assert metadata.num_active_qubits == 3
    assert metadata.num_active_couplers == 2
    assert metadata.qpu_access_time == 12.0


def test_solver_metadata_parses_graph_id_from_solver_name():
    sampler = _MockSampler()
    sampler.properties = {"topology": {"type": "pegasus"}}
    sampler.solver = SimpleNamespace(id="Advantage_system4.1;graph_id=01d07086e1")

    metadata = capture_solver_metadata_from_sampler(sampler)

    assert metadata.graph_id == "01d07086e1"


def test_sampler_working_graph_smoke():
    graph = sampler_working_graph(_MockSampler())

    assert graph.number_of_nodes() == 3
    assert graph.number_of_edges() == 2


def test_resolve_sampleset_calls_resolve_when_available():
    resolved = {"called": False}

    class _DeferredSampleSet:
        def resolve(self):
            resolved["called"] = True

    sampleset = _DeferredSampleSet()

    assert _resolve_sampleset(sampleset) is sampleset
    assert resolved["called"] is True


def test_fixed_embedding_sampling_path_offline():
    sampler = dimod.StructureComposite(dimod.ExactSolver(), [0, 1, 2], [(0, 1), (1, 2)])
    problem = QuboProblem(matrix=np.array([[-1.0, 0.5], [0.5, -0.8]]))
    embedding = {0: [0], 1: [1, 2]}

    result = sample_logical_qubo_on_qpu(problem, embedding, sampler=sampler, reads=4, chain_strength=1.25)

    assert result.metadata.reads == 4
    assert result.metadata.chain_strength == 1.25
    assert len(result.sampleset) > 0


def test_physical_qubo_sampling_path_offline():
    sampler = dimod.StructureComposite(dimod.ExactSolver(), [0, 1], [(0, 1)])

    result = sample_physical_qubo_on_qpu({(0, 0): -1.0, (1, 1): -0.8, (0, 1): 0.5}, sampler=sampler, reads=3)

    assert result.metadata.reads == 3
    assert len(result.sampleset) > 0


@pytest.mark.live_qpu
def test_live_solver_property_capture_smoke():
    from paper1.qpu import get_live_sampler, require_live_qpu_ready

    require_live_qpu_ready()
    sampler = get_live_sampler()
    metadata = capture_solver_metadata_from_sampler(sampler)

    assert metadata.solver_name is not None
    assert metadata.topology_family is not None


@pytest.mark.live_qpu
def test_live_qpu_submission_smoke():
    from paper1.qpu import get_live_sampler, require_live_qpu_ready, sampler_working_graph

    require_live_qpu_ready()
    sampler = get_live_sampler()
    working_graph = sampler_working_graph(sampler)
    edge = next(iter(working_graph.edges), None)
    if edge is None:
        pytest.skip("Sampler working graph has no active couplers.")

    left, right = edge
    result = sample_physical_qubo_on_qpu({(left, left): -1.0, (right, right): -1.0, (left, right): 0.5}, sampler=sampler, reads=1)
    assert result.metadata.qpu_access_time is not None or result.metadata.total_service_time is not None
