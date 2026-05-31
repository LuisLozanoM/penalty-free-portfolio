# Penalty-Free Pipeline for Direct Quantum-Annealer Portfolio Optimization

Reproducibility repository for the paper

> **A Penalty-Free Pipeline for Direct Quantum-Annealer Portfolio Optimization**
> Luis Lozano. Preprint: [arXiv:2605.17628](https://arxiv.org/abs/2605.17628). Submitted to *Quantum Machine Intelligence* (Springer Nature).

## What this repository contains

```
src/paper1/      Python package — QUBO construction, sparsification,
                 D-Wave QPU interfaces, post-processing, metrics
scripts/         Driver scripts for the offline grids and live-QPU
                 experiments (see "Reproducing results" below)
tests/           Pytest suite (offline + live-QPU markers); live-QPU
                 tests are gated by a marker and skipped without
                 credentials
data/raw/        Public datasets used in the paper
                   - equities/   Kenneth French 49 industry daily portfolios
                   - betting/    football-data.co.uk pre-match 1X2 odds
pyproject.toml   Package metadata and dependencies
LICENSE          MIT (covers the code in this repository only —
                 see "Licensing" below for the datasets)
```

The compiled manuscript, supplement, and working planning notes are
intentionally not tracked here; this repository is the code and data
needed to reproduce the experimental results.

## Datasets

Both datasets are publicly available; the copies included here are kept
in-repo for reproducibility convenience.

- **Kenneth French 49 industry daily portfolios.** Source:
  [Kenneth R. French Data Library](https://mba.tuck.dartmouth.edu/pages/faculty/ken.french/Data_Library/det_49_ind_port.html).
- **Football pre-match 1X2 odds (Premier League, La Liga, Serie A,
  Bundesliga, Ligue 1; seasons 2020/21–2024/25).** Source:
  [football-data.co.uk](https://www.football-data.co.uk/).

## Quick start

```bash
# Clone and install in editable mode (with dev dependencies for pytest)
git clone <repository URL>
cd <repo>
python -m venv .venv && source .venv/bin/activate
pip install -e ".[dev]"

# Run the offline unit and integration tests
pytest -m "not live_qpu"

# Run the offline sparsifier preservation sweep
python scripts/offline_sparsify_sweep.py

# Run the offline embedding benchmark on the ideal Pegasus and Zephyr graphs
python scripts/offline_embedding_benchmark.py
```

Live-QPU experiments require D-Wave Leap credentials in a `dwave.conf`
at the project root (this file is gitignored). To install the optional
D-Wave SDK extras:

```bash
pip install -e ".[qpu]"
```

## Reproducing specific results in the paper

| Paper result | Driver script(s) in `scripts/` |
|---|---|
| §3 Methods — offline sparsifier preservation | `offline_sparsify_sweep.py`, `offline_real_data_experiments.py` |
| §3 Methods — offline embedding benchmark | `offline_embedding_benchmark.py` |
| §4.1 chain-break scaling on live QPU (penalized) | `run_n_scaling_experiments.py` |
| §4.2 sparsify-and-project + projector ablation | `run_betting_qpu_and_equity_postprocessing.py`, `run_ablation.py` |
| §4.3 penalty-free pipeline (live equities + betting) | `run_penalty_free_investigation.py`, `run_penalty_free_scaling.py`, `run_betting_large_scaling.py` |
| §4.3 sanity-check OOS validation | `run_penalty_free_validation.py` |
| Result-table export for plots | `export_plot_tables.py` |
| Figure regeneration | `generate_figures.py` |
| Solver / live-QPU smoke check | `offline_phase6_smoke.py`, `live_phase6_qpu_smoke.py` |
| Bookkeeping (experiment log) | `generate_experiment_log.py` |

Each script accepts standard `argparse` options; pass `--help` for the
flag surface. The Methods section of the paper documents every solver
setting that is not a D-Wave Ocean default.

## Licensing

The **code** in this repository is released under the
[MIT License](LICENSE), Copyright © 2026 Luis Lozano.

The **datasets** under `data/raw/` are third-party data redistributed
in-repo for reproducibility convenience and remain subject to their
upstream terms:

- The Kenneth French 49-industry daily portfolios are provided by the
  [Kenneth R. French Data Library](https://mba.tuck.dartmouth.edu/pages/faculty/ken.french/Data_Library/);
  consult that page for current attribution and usage terms.
- The football pre-match 1X2 odds are aggregated by
  [football-data.co.uk](https://www.football-data.co.uk/); consult that
  site for current attribution and usage terms.

Re-users should cite the upstream data providers in addition to the
present repository when reusing the datasets.

## Citation

If you use this code, please cite the paper (preprint form, until the
peer-reviewed version is published):

```bibtex
@misc{lozano2026penalty,
  author       = {Lozano, Luis},
  title        = {A Penalty-Free Pipeline for Direct Quantum-Annealer Portfolio Optimization},
  year         = {2026},
  eprint       = {2605.17628},
  archivePrefix = {arXiv},
  primaryClass = {quant-ph},
  note         = {Submitted to Quantum Machine Intelligence (Springer Nature)}
}
```

## Contact

Luis Lozano — `lalozanom@tec.mx` — EGADE Business School, Tecnológico de
Monterrey. ORCID: [0000-0001-7202-3437](https://orcid.org/0000-0001-7202-3437).
