"""Result schemas and serialization helpers."""

from __future__ import annotations

import csv
import json
from dataclasses import asdict, dataclass, field, is_dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np
import pandas as pd


def _utc_timestamp() -> str:
    return datetime.now(UTC).replace(microsecond=0).isoformat()


def _to_plain_data(value: Any) -> Any:
    if is_dataclass(value):
        return {key: _to_plain_data(item) for key, item in asdict(value).items()}
    if isinstance(value, Mapping):
        return {str(key): _to_plain_data(item) for key, item in value.items()}
    if isinstance(value, tuple):
        return [_to_plain_data(item) for item in value]
    if isinstance(value, list):
        return [_to_plain_data(item) for item in value]
    return value


def _flatten_mapping(mapping: Mapping[str, Any], prefix: str = "") -> dict[str, Any]:
    flattened: dict[str, Any] = {}
    for key, value in mapping.items():
        flat_key = f"{prefix}{key}" if prefix else key
        if isinstance(value, Mapping):
            flattened.update(_flatten_mapping(value, prefix=f"{flat_key}_"))
        else:
            flattened[flat_key] = value
    return flattened


@dataclass(frozen=True)
class SolverMetadata:
    solver_name: str | None = None
    topology_family: str | None = None
    graph_id: str | None = None
    num_active_qubits: int | None = None
    num_active_couplers: int | None = None
    active_qubits: int | None = None
    active_couplers: int | None = None
    timestamp: str | None = None
    reads: int | None = None
    chain_strength: float | None = None
    anneal_time: float | None = None
    qpu_programming_time: float | None = None
    qpu_sampling_time: float | None = None
    qpu_access_time: float | None = None
    total_service_time: float | None = None

    def __post_init__(self) -> None:
        num_active_qubits = self.num_active_qubits if self.num_active_qubits is not None else self.active_qubits
        num_active_couplers = self.num_active_couplers if self.num_active_couplers is not None else self.active_couplers
        active_qubits = self.active_qubits if self.active_qubits is not None else self.num_active_qubits
        active_couplers = self.active_couplers if self.active_couplers is not None else self.num_active_couplers
        object.__setattr__(self, "num_active_qubits", num_active_qubits)
        object.__setattr__(self, "num_active_couplers", num_active_couplers)
        object.__setattr__(self, "active_qubits", active_qubits)
        object.__setattr__(self, "active_couplers", active_couplers)


@dataclass(frozen=True)
class ResultRow:
    run_id: str
    phase: str
    experiment: str
    case_study: str
    instance_id: str
    sparsifier: str
    logical_nodes: int
    logical_edges: int
    dense_energy: float | None = None
    sparse_energy: float | None = None
    regret: float | None = None
    support_jaccard: float | None = None
    feasible: bool | None = None
    seed: int | None = None
    timestamp: str = field(default_factory=_utc_timestamp)
    solver: SolverMetadata = field(default_factory=SolverMetadata)
    extras: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return _to_plain_data(self)

    @classmethod
    def from_dict(cls, payload: Mapping[str, Any]) -> "ResultRow":
        data = dict(payload)
        solver_payload = data.pop("solver", {}) or {}
        extras_payload = data.pop("extras", {}) or {}
        return cls(
            solver=SolverMetadata(**solver_payload),
            extras=dict(extras_payload),
            **data,
        )


def required_solver_metadata_fields() -> tuple[str, ...]:
    return tuple(field_name for field_name in SolverMetadata.__dataclass_fields__)


def solver_metadata_to_dict(metadata: SolverMetadata) -> dict[str, Any]:
    payload = metadata if isinstance(metadata, SolverMetadata) else SolverMetadata(**metadata)
    return _to_plain_data(payload)


def ensure_parent_directory(path: str | Path) -> Path:
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    return target


def write_json(path: str | Path, payload: Mapping[str, Any] | ResultRow | SolverMetadata) -> Path:
    target = ensure_parent_directory(path)
    plain_payload = _to_plain_data(payload)
    target.write_text(json.dumps(plain_payload, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    return target


def read_json(path: str | Path) -> Any:
    return json.loads(Path(path).read_text(encoding="utf-8"))


def write_result_rows_jsonl(path: str | Path, rows: Sequence[ResultRow]) -> Path:
    target = ensure_parent_directory(path)
    with target.open("w", encoding="utf-8") as handle:
        for row in rows:
            handle.write(json.dumps(row.to_dict(), sort_keys=True) + "\n")
    return target


def read_result_rows_jsonl(path: str | Path) -> list[ResultRow]:
    rows: list[ResultRow] = []
    with Path(path).open("r", encoding="utf-8") as handle:
        for line in handle:
            if not line.strip():
                continue
            rows.append(ResultRow.from_dict(json.loads(line)))
    return rows


def result_rows_to_frame(rows: Sequence[ResultRow]) -> pd.DataFrame:
    flattened = [_flatten_mapping(row.to_dict()) for row in rows]
    return pd.DataFrame(flattened)


def bootstrap_mean_interval(
    values: Sequence[float] | pd.Series | np.ndarray,
    *,
    confidence: float = 0.95,
    draws: int = 1000,
    random_seed: int = 0,
) -> tuple[float | None, float | None]:
    if not 0.0 < confidence < 1.0:
        raise ValueError("confidence must lie strictly between 0 and 1.")
    if draws <= 0:
        raise ValueError("draws must be positive.")

    sample = np.asarray(values, dtype=float)
    sample = sample[np.isfinite(sample)]
    if sample.size == 0:
        return None, None
    if sample.size == 1:
        value = float(sample[0])
        return value, value

    rng = np.random.default_rng(random_seed)
    indices = rng.integers(0, sample.size, size=(draws, sample.size))
    means = sample[indices].mean(axis=1)
    alpha = (1.0 - confidence) / 2.0
    return float(np.quantile(means, alpha)), float(np.quantile(means, 1.0 - alpha))


def _summarize_metrics(
    frame: pd.DataFrame,
    *,
    group_cols: Sequence[str],
    metric_map: Mapping[str, str],
    bootstrap_draws: int,
    random_seed: int,
) -> pd.DataFrame:
    if frame.empty:
        columns = [*group_cols, "n_rows"]
        for alias in metric_map.values():
            columns.extend([f"{alias}_mean", f"{alias}_ci_low", f"{alias}_ci_high"])
        return pd.DataFrame(columns=columns)

    summaries: list[dict[str, Any]] = []
    grouped = frame.groupby(list(group_cols), dropna=False, sort=True)
    for group_index, (group_key, group_frame) in enumerate(grouped):
        row: dict[str, Any] = {}
        key_values = group_key if isinstance(group_key, tuple) else (group_key,)
        for column, value in zip(group_cols, key_values, strict=False):
            row[column] = value
        row["n_rows"] = int(len(group_frame))

        for metric_offset, (source_column, alias) in enumerate(metric_map.items()):
            if source_column not in group_frame.columns:
                continue
            values = pd.to_numeric(group_frame[source_column], errors="coerce")
            values = values[np.isfinite(values.to_numpy(dtype=float))]
            if len(values) == 0:
                row[f"{alias}_mean"] = None
                row[f"{alias}_ci_low"] = None
                row[f"{alias}_ci_high"] = None
                continue
            row[f"{alias}_mean"] = float(values.mean())
            low, high = bootstrap_mean_interval(
                values.to_numpy(dtype=float),
                draws=bootstrap_draws,
                random_seed=random_seed + (1000 * group_index) + metric_offset,
            )
            row[f"{alias}_ci_low"] = low
            row[f"{alias}_ci_high"] = high
        summaries.append(row)

    return pd.DataFrame(summaries)


def preservation_plot_table(
    rows: Sequence[ResultRow],
    *,
    bootstrap_draws: int = 1000,
    random_seed: int = 0,
) -> pd.DataFrame:
    frame = result_rows_to_frame([row for row in rows if row.experiment in {"E1", "E4"}])
    if frame.empty:
        return _summarize_metrics(
            frame,
            group_cols=("experiment", "case_study", "sparsifier", "logical_nodes", "logical_edges"),
            metric_map={},
            bootstrap_draws=bootstrap_draws,
            random_seed=random_seed,
        )

    frame = frame.copy()
    frame["feasible_rate_input"] = pd.to_numeric(frame["feasible"], errors="coerce")
    if "extras_optimizer_preserved" in frame.columns:
        frame["optimizer_preserved_rate_input"] = pd.to_numeric(frame["extras_optimizer_preserved"], errors="coerce")

    metric_map = {
        "regret": "regret",
        "support_jaccard": "support_jaccard",
        "feasible_rate_input": "feasible_rate",
        "optimizer_preserved_rate_input": "optimizer_preserved_rate",
    }
    return _summarize_metrics(
        frame,
        group_cols=("experiment", "case_study", "sparsifier", "logical_nodes", "logical_edges"),
        metric_map=metric_map,
        bootstrap_draws=bootstrap_draws,
        random_seed=random_seed,
    )


def embedding_plot_table(
    rows: Sequence[ResultRow],
    *,
    bootstrap_draws: int = 1000,
    random_seed: int = 0,
) -> pd.DataFrame:
    frame = result_rows_to_frame([row for row in rows if row.experiment == "E2"])
    if frame.empty:
        return _summarize_metrics(
            frame,
            group_cols=("case_study", "sparsifier", "logical_nodes", "logical_edges", "extras_topology_target"),
            metric_map={},
            bootstrap_draws=bootstrap_draws,
            random_seed=random_seed,
        )

    frame = frame.copy()
    frame["embeddable_rate_input"] = pd.to_numeric(frame["extras_embeddable"], errors="coerce")
    metric_map = {
        "embeddable_rate_input": "embeddable_rate",
        "extras_qubit_overhead_ratio": "qubit_overhead_ratio",
        "extras_mean_chain_length": "mean_chain_length",
        "extras_embedding_time_seconds": "embedding_time_seconds",
    }
    return _summarize_metrics(
        frame,
        group_cols=("case_study", "sparsifier", "logical_nodes", "logical_edges", "extras_topology_target"),
        metric_map=metric_map,
        bootstrap_draws=bootstrap_draws,
        random_seed=random_seed,
    )


def validation_plot_table(
    rows: Sequence[ResultRow],
    *,
    bootstrap_draws: int = 1000,
    random_seed: int = 0,
) -> pd.DataFrame:
    frame = result_rows_to_frame([row for row in rows if row.experiment == "validation"])
    if frame.empty:
        return _summarize_metrics(
            frame,
            group_cols=("case_study", "sparsifier"),
            metric_map={},
            bootstrap_draws=bootstrap_draws,
            random_seed=random_seed,
        )

    metric_map = {
        "extras_realized_return": "realized_return",
        "extras_realized_roi": "realized_roi",
        "extras_naive_sharpe": "naive_sharpe",
        "extras_psr": "psr",
        "extras_hit_rate": "hit_rate",
        "extras_expected_value_mean": "expected_value_mean",
        "extras_brier_score": "brier_score",
        "extras_log_loss": "log_loss",
    }
    return _summarize_metrics(
        frame,
        group_cols=("case_study", "sparsifier"),
        metric_map=metric_map,
        bootstrap_draws=bootstrap_draws,
        random_seed=random_seed,
    )


def build_plot_input_tables(
    rows: Sequence[ResultRow],
    *,
    bootstrap_draws: int = 1000,
    random_seed: int = 0,
) -> dict[str, pd.DataFrame]:
    preservation_rows = [row for row in rows if row.experiment in {"E1", "E4"}]
    embedding_rows = [row for row in rows if row.experiment == "E2"]
    validation_rows = [row for row in rows if row.experiment == "validation"]
    return {
        "preservation_summary": preservation_plot_table(
            preservation_rows,
            bootstrap_draws=bootstrap_draws,
            random_seed=random_seed,
        ),
        "embedding_summary": embedding_plot_table(
            embedding_rows,
            bootstrap_draws=bootstrap_draws,
            random_seed=random_seed + 1,
        ),
        "validation_summary": validation_plot_table(
            validation_rows,
            bootstrap_draws=bootstrap_draws,
            random_seed=random_seed + 2,
        ),
        "preservation_detail": result_rows_to_frame(preservation_rows),
        "embedding_detail": result_rows_to_frame(embedding_rows),
        "validation_detail": result_rows_to_frame(validation_rows),
    }


def write_plot_input_tables(
    output_dir: str | Path,
    tables: Mapping[str, pd.DataFrame],
) -> list[Path]:
    destination = Path(output_dir)
    destination.mkdir(parents=True, exist_ok=True)
    paths: list[Path] = []
    for name, frame in tables.items():
        path = destination / f"{name}.csv"
        frame.to_csv(path, index=False)
        paths.append(path)
    return paths


def write_result_rows_csv(path: str | Path, rows: Sequence[ResultRow]) -> Path:
    target = ensure_parent_directory(path)
    flattened = [_flatten_mapping(row.to_dict()) for row in rows]
    fieldnames: list[str] = []
    for payload in flattened:
        for key in payload:
            if key not in fieldnames:
                fieldnames.append(key)

    with target.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        for payload in flattened:
            writer.writerow(payload)
    return target


def write_result_rows_parquet(path: str | Path, rows: Sequence[ResultRow]) -> Path:
    target = ensure_parent_directory(path)
    try:
        import pyarrow  # noqa: F401
    except ImportError as exc:
        raise ImportError("pyarrow is required to write Parquet result tables.") from exc
    frame = result_rows_to_frame(rows)
    frame.to_parquet(target, index=False)
    return target
