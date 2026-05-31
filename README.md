# Penalty-Free Pipeline for Direct Quantum-Annealer Portfolio Optimization

Reproducibility repository for the paper

> **A Penalty-Free Pipeline for Direct Quantum-Annealer Portfolio Optimization**
> Luis Lozano. Preprint: [arXiv:2605.17628](https://arxiv.org/abs/2605.17628). Submitted to *Quantum Machine Intelligence* (Springer Nature).

## What this repository contains

```
src/paper1/      Python package — QUBO construction, sparsification,
                 D-Wave QPU interfaces, post-processing, metrics
scripts/         Driver scripts for the experiments reported in the paper
tests/           Unit and integration tests (pytest); live-QPU tests
                 are gated by a marker and skipped without credentials
configs/         Solver / experiment configuration files
data/raw/        Public datasets used in the paper
                   - equities/   Kenneth French 49 industry daily portfolios
                   - betting/    football-data.co.uk pre-match 1X2 odds
pyproject.toml   Package metadata and dependencies
LICENSE          MIT
```

The compiled manuscript and supplement, and the working planning notes,
are intentionally not included; this repository is the code and data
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
# Clone and install in editable mode
git clone <repository URL>
cd <repo>
python -m venv .venv && source .venv/bin/activate
pip install -e .

# Run unit tests (offline, no QPU credentials needed)
pytest -m "not live_qpu"

# Reproduce the offline preservation grid
python scripts/run_e1_preservation.py

# Reproduce the offline embedding-frontier benchmark
python scripts/run_e2_embedding_frontier.py
```

Live-QPU experiments require D-Wave Leap credentials. Set them in a
`dwave.conf` at the project root (this file is gitignored). The scripts
expose a `--dry-run` flag for offline rehearsal:

```bash
python scripts/run_live_penalty_free.py --dry-run
```

See `scripts/README.md` (if present) for the full list of driver
scripts and their flags. The Methods section of the paper documents
every solver setting that is not the D-Wave Ocean default.

## Reproducing specific results in the paper

| Paper result | Driver script |
|---|---|
| §4.1 chain-break scaling (penalized) | `scripts/run_e3_qpu_sampling.py` |
| §4.2 sparsify-and-project ablation | `scripts/run_e3_postprocessing.py` |
| §4.3 penalty-free pipeline (live QPU) | `scripts/run_live_penalty_free.py` |
| §4.3 sanity-check OOS validation | `scripts/run_validation.py` |
| §4.2 betting projector ablation | `scripts/run_betting_allones_ablation.py` |

(Script names may differ slightly depending on local layout; consult
the `scripts/` directory directly.)

## Citation

If you use this code or data layout, please cite the paper:

```bibtex
@article{lozano2026penalty,
  author  = {Lozano, Luis},
  title   = {A Penalty-Free Pipeline for Direct Quantum-Annealer Portfolio Optimization},
  journal = {Quantum Machine Intelligence},
  year    = {2026},
  note    = {Submitted; preprint arXiv:2605.17628}
}
```

## License

[MIT](LICENSE). Code authored by Luis Lozano.

## Contact

Luis Lozano — `lalozanom@tec.mx` — EGADE Business School, Tecnológico de
Monterrey. ORCID: [0000-0001-7202-3437](https://orcid.org/0000-0001-7202-3437).
