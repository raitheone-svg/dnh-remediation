# Experimental design

## Regimes (scenarios)
- **stationary** — train / calibration / test drawn from the same distribution
  (exchangeable). The RCPS guarantee is expected to hold. Primary results.
- **drift** — calibration drawn from a calm regime; test contains a large,
  *unseen* cascade burst whose feature shift is **deceptive** (harmful incidents
  look low-risk to a calm-calibrated estimator). Non-exchangeable; used to show
  that calibration alone breaks and the conformal drift detector restores the
  guarantee (Proposition 1).

## Leakage-safe splits
`train`, `calibration`, and `test` are **disjoint streams with different seeds**.
The estimator (and its scaler) are fit on `train` only; RCPS uses `calibration`
only; all metrics are computed on held-out `test`. Calibration can be subsampled
(sensitivity sweep) by taking a time-ordered prefix.

## Baselines
B1 passive, B2 unguarded agent, B3 static runbook, B4 filter wrapper,
B5 human-in-the-loop (with approval latency). See `docs/methodology.md`.

## Metrics (`dnh.metrics`)
Availability (%), MTTR (s), realised harm rate, autonomy-attributable budget burn
(severity-weighted collateral, Eq. 3), autonomy rate, false-escalation rate, and
`bound_held` (realised harm <= alpha).

## Multi-run protocol
10 fixed seeds (configurable). Aggregates report mean ± std and 95% CI
half-widths. Significance: **Wilcoxon signed-rank** of DNH vs each baseline per
metric, with **Holm–Bonferroni** correction across the comparison family
(`evaluation.paired_tests`).

## Experiments
1. **Main** (`run_main.py`) — DNH vs 5 baselines on stationary; calibration curve
   (realised harm vs target alpha); safety–availability trade-off; significance.
   → manuscript Table II + Thm 1.
2. **Ablation** (`run_ablation.py`) — remove calibration / blast cap / drift
   suspension, evaluated on both regimes; budget-coupling progressive-autonomy
   trace; drift-martingale trace. → Table III + Thm 2 + Prop 1.
3. **Sensitivity** (`run_sensitivity.py`) — sweeps over alpha, rho_max,
   calibration size, cascade intensity. → Sec. V-C.

## Claim → experiment traceability
See `reports/experimental_evidence_report.md` for the full table mapping every
manuscript claim to the experiment, metric, artifact, and outcome.
