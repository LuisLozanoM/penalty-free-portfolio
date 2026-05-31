"""Live-QPU interface helpers and solver metadata capture."""

from __future__ import annotations

import os
import re
from dataclasses import dataclass
from datetime import UTC, datetime
from importlib.util import find_spec
from time import perf_counter
from typing import Any, Mapping

from paper1.formulations import QuboProblem, to_qubo_dict
from paper1.results_io import SolverMetadata


QPU_DEPENDENCIES = ("dimod", "dwave.system", "networkx")
GRAPH_ID_PATTERN = re.compile(r"(?:^|[;,\s])graph_id=([^;,\s]+)")


def _module_available(name: str) -> bool:
    try:
        return find_spec(name) is not None
    except ModuleNotFoundError:
        return False


@dataclass(frozen=True)
class QpuStatus:
    dependencies_available: bool
    credentials_available: bool
    missing_dependencies: tuple[str, ...]


@dataclass(frozen=True)
class QpuSampleResult:
    sampleset: Any
    metadata: SolverMetadata


def _dwave_token_available() -> bool:
    """Check env var first, then fall back to dwave.conf in project root."""
    if os.getenv("DWAVE_API_TOKEN"):
        return True
    import configparser
    from pathlib import Path

    conf_path = Path(__file__).resolve().parents[2] / "dwave.conf"
    if conf_path.exists():
        cp = configparser.ConfigParser()
        cp.read(conf_path)
        if cp.get("defaults", "token", fallback=""):
            return True
    return False


def qpu_status() -> QpuStatus:
    missing = tuple(name for name in QPU_DEPENDENCIES if not _module_available(name))
    return QpuStatus(
        dependencies_available=(len(missing) == 0),
        credentials_available=_dwave_token_available(),
        missing_dependencies=missing,
    )


def require_live_qpu_ready() -> None:
    status = qpu_status()
    if not status.dependencies_available:
        missing = ", ".join(status.missing_dependencies)
        raise ImportError(
            "Live-QPU dependencies are not installed. "
            f"Install the optional 'qpu' extras before running live jobs: missing {missing}."
        )
    if not status.credentials_available:
        raise EnvironmentError(
            "No D-Wave credentials found. Set DWAVE_API_TOKEN env var or "
            "add a dwave.conf with [defaults] token = <your-token>."
        )


def get_live_sampler(**config):
    require_live_qpu_ready()
    from dwave.system import DWaveSampler

    return DWaveSampler(**config)


def _resolve_sampleset(sampleset):
    if hasattr(sampleset, "resolve"):
        sampleset.resolve()
        return sampleset
    try:
        len(sampleset)
    except TypeError:
        pass
    return sampleset


def sampler_working_graph(sampler):
    if not hasattr(sampler, "nodelist") or not hasattr(sampler, "edgelist"):
        raise ValueError("sampler must expose nodelist and edgelist.")

    import networkx as nx

    graph = nx.Graph()
    graph.add_nodes_from(list(sampler.nodelist))
    graph.add_edges_from(list(sampler.edgelist))
    return graph


def capture_solver_metadata_from_sampler(
    sampler,
    *,
    reads: int | None = None,
    chain_strength: float | None = None,
    anneal_time: float | None = None,
    sampleset: Any | None = None,
    total_service_time: float | None = None,
    timestamp: str | None = None,
) -> SolverMetadata:
    properties = dict(getattr(sampler, "properties", {}) or {})
    solver = getattr(sampler, "solver", None)
    topology = properties.get("topology", {}) if isinstance(properties.get("topology", {}), Mapping) else {}
    timing = dict(getattr(sampleset, "info", {}).get("timing", {}) or {}) if sampleset is not None else {}

    solver_name = None
    if solver is not None:
        solver_name = getattr(solver, "id", None)
        if solver_name is None and isinstance(solver, Mapping):
            solver_name = solver.get("id") or solver.get("name")
    if solver_name is None:
        solver_name = properties.get("chip_id") or getattr(sampler, "solver_id", None) or getattr(sampler, "name", None)

    graph_id = properties.get("graph_id")
    if graph_id is None and isinstance(solver_name, str):
        match = GRAPH_ID_PATTERN.search(solver_name)
        if match is not None:
            graph_id = match.group(1)

    num_active_qubits = properties.get("num_active_qubits")
    if num_active_qubits is None and hasattr(sampler, "nodelist"):
        num_active_qubits = len(list(sampler.nodelist))

    num_active_couplers = properties.get("num_active_couplers")
    if num_active_couplers is None and hasattr(sampler, "edgelist"):
        num_active_couplers = len(list(sampler.edgelist))

    timestamp_value = timestamp or datetime.now(UTC).replace(microsecond=0).isoformat()
    return SolverMetadata(
        solver_name=solver_name,
        topology_family=topology.get("type"),
        graph_id=graph_id,
        num_active_qubits=num_active_qubits,
        num_active_couplers=num_active_couplers,
        timestamp=timestamp_value,
        reads=reads,
        chain_strength=chain_strength,
        anneal_time=anneal_time,
        qpu_programming_time=timing.get("qpu_programming_time"),
        qpu_sampling_time=timing.get("qpu_sampling_time"),
        qpu_access_time=timing.get("qpu_access_time"),
        total_service_time=total_service_time,
    )


def sample_logical_qubo_on_qpu(
    problem: QuboProblem,
    embedding: Mapping[Any, Any],
    *,
    sampler=None,
    reads: int = 1000,
    chain_strength: float | None = None,
    anneal_time: float | None = None,
    **sampler_config,
) -> QpuSampleResult:
    if sampler is None:
        sampler = get_live_sampler(**sampler_config)

    from dwave.system import FixedEmbeddingComposite

    qubo, _ = to_qubo_dict(problem)
    composite = FixedEmbeddingComposite(sampler, embedding=embedding)
    supported = set(getattr(composite, "parameters", {}).keys())

    sample_kwargs: dict[str, Any] = {}
    if "num_reads" in supported:
        sample_kwargs["num_reads"] = reads
    if chain_strength is not None and "chain_strength" in supported:
        sample_kwargs["chain_strength"] = chain_strength
    if anneal_time is not None and "annealing_time" in supported:
        sample_kwargs["annealing_time"] = anneal_time

    started = perf_counter()
    sampleset = composite.sample_qubo(qubo, **sample_kwargs)
    sampleset = _resolve_sampleset(sampleset)
    elapsed = perf_counter() - started
    metadata = capture_solver_metadata_from_sampler(
        sampler,
        reads=reads,
        chain_strength=chain_strength,
        anneal_time=anneal_time,
        sampleset=sampleset,
        total_service_time=elapsed,
    )
    return QpuSampleResult(sampleset=sampleset, metadata=metadata)


def sample_physical_qubo_on_qpu(
    qubo: Mapping[tuple[Any, Any], float],
    *,
    sampler=None,
    reads: int = 1000,
    anneal_time: float | None = None,
    **sampler_config,
) -> QpuSampleResult:
    if sampler is None:
        sampler = get_live_sampler(**sampler_config)

    supported = set(getattr(sampler, "parameters", {}).keys())
    sample_kwargs: dict[str, Any] = {}
    if "num_reads" in supported:
        sample_kwargs["num_reads"] = reads
    if anneal_time is not None and "annealing_time" in supported:
        sample_kwargs["annealing_time"] = anneal_time

    started = perf_counter()
    sampleset = sampler.sample_qubo(dict(qubo), **sample_kwargs)
    sampleset = _resolve_sampleset(sampleset)
    elapsed = perf_counter() - started
    metadata = capture_solver_metadata_from_sampler(
        sampler,
        reads=reads,
        anneal_time=anneal_time,
        sampleset=sampleset,
        total_service_time=elapsed,
    )
    return QpuSampleResult(sampleset=sampleset, metadata=metadata)
