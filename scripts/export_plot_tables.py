#!/usr/bin/env python3
"""Export manuscript-facing plot tables from raw ResultRow JSONL files."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from paper1.results_io import build_plot_input_tables, read_result_rows_jsonl, write_plot_input_tables


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("input_dir", type=Path, help="Directory containing raw *.jsonl ResultRow files.")
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=None,
        help="Destination for plot-table CSVs. Defaults to <input_dir>/plot_tables.",
    )
    parser.add_argument("--bootstrap-draws", type=int, default=1000)
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()

    input_dir = args.input_dir
    jsonl_paths = sorted(path for path in input_dir.glob("*.jsonl") if path.is_file())
    if not jsonl_paths:
        raise ValueError(f"No JSONL files were found in {input_dir}.")

    rows = []
    for path in jsonl_paths:
        rows.extend(read_result_rows_jsonl(path))

    tables = build_plot_input_tables(
        rows,
        bootstrap_draws=args.bootstrap_draws,
        random_seed=args.seed,
    )
    destination = args.output_dir or (input_dir / "plot_tables")
    write_plot_input_tables(destination, tables)


if __name__ == "__main__":
    main()
