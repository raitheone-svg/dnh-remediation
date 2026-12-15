# Reproducibility

## Environment
- Python >= 3.10. Install: `pip install -r requirements.txt` (or `pip install -e .`).
- Pinned-enough deps in `requirements.txt`; exact versions used to produce the
  committed `results/` are recorded in `results/logs/environment.txt`
  (regenerate with `python -m pip freeze`).
- No GPU, no network, and no cluster required for the simulation experiments.

## One command
```bash
python experiments/run_all.py           # uses configs/default.yaml
```
Runtime: ~2–3 minutes on 2 CPU cores. Outputs:
- `results/tables/*.csv` — raw + aggregated results, significance, traces.
- `results/tables/*.tex`  — manuscript-ready LaTeX tables.
- `results/figures/*.png|*.pdf` — all figures (300 dpi PNG + vector PDF).
- `results/logs/*.log` — execution logs.

## Determinism
All randomness flows through seeded `numpy.random.default_rng`. The seed list is
in `configs/default.yaml` (`seeds:`); stream seeds are offset per split
(`1000+`, `2000+`, `3000+`) so train/calibration/test never overlap. Re-running
with the same config reproduces every number bit-for-bit on the same NumPy build.

## Regenerate a single artifact
- Main table/figures: `python experiments/run_main.py`
- Ablation + traces:   `python experiments/run_ablation.py`
- Sensitivity sweeps:  `python experiments/run_sensitivity.py`

## Tests
```bash
pytest -q        # 13 unit/integration tests, ~5 s
```
`test_controller_metrics.py::test_dnh_controls_harm_stationary` is the integration
check that realised harm stays at/under the target `alpha`.

## Systems-level numbers
The live-cluster MTTR/availability figures are **not** produced here; run
`chaos_harness/` on your own Kubernetes cluster (see its README). Until then,
the corresponding manuscript cells remain `[TO FILL]`.
