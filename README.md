# Do-No-Harm Reliability Guarantees for Autonomous AI Remediation

Reference implementation and reproducible experiments for the manuscript
*"Do-No-Harm" Reliability Guarantees for Autonomous AI Remediation*
(IEEE Transactions on Reliability).

The **Error-Budget-Aware Do-No-Harm (DNH) controller** gates an LLM agent's
remediation actions so that the probability autonomous remediation *reduces*
availability is provably bounded, with the admissible risk coupled to the service
error budget and preserved under the context drift of cascading failures.

> **What this repo validates.** The *decision-layer* guarantees (Theorems 1–2,
> Corollary 1, Proposition 1) are validated here by executing real experiments on
> a synthetic, operationally grounded incident simulator with a leakage-safe
> protocol, 10 seeds, and significance testing. The *systems-level* validation on
> a live Kubernetes + Chaos Mesh cluster is provided as runnable code in
> [`chaos_harness/`](chaos_harness/) but was **not executed** in the build
> environment (no Docker/Kubernetes/GPU/LLM). Claims depending on a live cluster
> are flagged throughout and in the manuscript as `[TO FILL]`.

## Install
```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt        # or: pip install -e .
```

## Run everything (≈2–3 min, CPU-only)
```bash
python experiments/run_all.py
```
Outputs land in `results/` (`tables/`, `figures/`, `logs/`). Individual stages:
`run_main.py`, `run_ablation.py`, `run_sensitivity.py`.

## Tests
```bash
pytest -q        # 13 unit + integration tests
```

## Headline results (stationary regime, α = 0.10, 10 seeds)
| Method | Avail. (%) | MTTR (s) | Harm rate | Autonomy |
|---|---|---|---|---|
| B2 Unguarded agent | 98.02 | 71.4 | 0.337 | 1.00 |
| B4 Filter wrapper | 97.47 | 91.1 | 0.139 | 0.52 |
| B5 Human-in-loop | 91.44 | 308.3 | 0.000 | 0.64 |
| **DNH (ours)** | **97.20** | 100.9 | **0.063 ≤ α** | 0.31 |

DNH holds harm at/under the target in 10/10 seeds, beats human-in-the-loop on
availability at ~3× lower MTTR, and is the only *autonomous* method that controls
harm at the chosen level. Full evidence: [`reports/experimental_evidence_report.md`](reports/experimental_evidence_report.md).

## Repository layout
```
configs/        experiment configuration (default.yaml)
src/dnh/        library: simulator, estimator, rcps, controller, baselines, metrics, evaluation, viz
experiments/    run_main.py, run_ablation.py, run_sensitivity.py, run_all.py
chaos_harness/  runnable (not-run-here) Kubernetes + Chaos Mesh systems harness
tests/          pytest unit + integration tests
results/        tables/ (csv + tex), figures/ (png + pdf), logs/
docs/           methodology, experimental_design, dataset_licensing, reproducibility
reports/        experimental_evidence_report.md
data/           (no external data needed; optional SMD goes in data/raw/)
```

## Mapping to the manuscript
| Manuscript | Artifact |
|---|---|
| Table II (main) | `results/tables/main_table.tex`, `fig_harm_rate_vs_alpha`, `fig_availability_vs_harm` |
| Table III (ablation) | `results/tables/ablation_table.tex`, `fig_ablation` |
| Thm 1 calibration | `fig_calibration_curve` |
| Thm 2 progressive autonomy | `fig_budget_progressive_autonomy` |
| Prop 1 drift | `fig_drift_martingale`, ablation (drift column) |
| Sec. V-C sensitivity | `fig_sens_*`, `sensitivity.csv` |

## Data & ethics
No confidential, customer, production, or PII data is used. See
[`docs/dataset_licensing.md`](docs/dataset_licensing.md).

## License
MIT (see [`LICENSE`](LICENSE)). All dependencies are permissively licensed
(NumPy/SciPy/pandas/scikit-learn/Matplotlib/PyYAML); no third-party data is
bundled.
