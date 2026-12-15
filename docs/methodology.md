# Methodology (implementation notes)

This document maps the manuscript's formal objects to code. Symbols follow the
paper (Table I).

## Objects
- **Context** `x_i` → `IncidentStream.X[i]` (observed features; a noisy, possibly
  drift-shifted view of a latent harm signal).
- **Blast radius** `rho(a)` → `IncidentStream.rho[i]` (`rho_max` cap in `DNHConfig`).
- **Counterfactual downtimes** `D0_i`, `D^a_i` → `simulator.realized_downtime`.
- **Harm** `Harm_i = 1{D^a_i > D0_i + m}` → `simulator.harm_indicator` (Eq. 2).
- **Harm-risk estimator** `rhat(x,a)` → `estimator.HarmEstimator` (scaler fit on
  train only; probabilities clipped to [0,1]).

## Admission gate (Eq. 4–7)
`controller.run_dnh` admits `a_i` iff `rhat(x_i) <= lambda_hat` **and**
`rho(a_i) <= rho_max`; otherwise applies the safe default. `lambda_hat` is chosen
by **RCPS** (`rcps.calibrate_threshold`, Eq. 7): the most permissive threshold
whose pointwise upper-confidence-bounded risk does not exceed `alpha`. The
admission loss is monotone in `lambda`, so a pointwise bound suffices for
`P(R(lambda_hat) <= alpha) >= 1 - delta`.

### Confidence bounds
- Hoeffding (`hoeffding_ucb`) — distribution-free, loose.
- Empirical-Bernstein (`empirical_bernstein_ucb`, Maurer & Pontil 2009) —
  variance-adaptive, tighter; selectable via `bound: bernstein`.

## Do-no-harm condition (Corollary 1)
`Delta_max = rho_max * (T_det + T_rb)`. With mean repair-time gain `g`, autonomy
is availability-non-decreasing in expectation when `alpha <= g / (g + Delta_max)`.
The code records `Delta_max` in `DNHResult.meta`; the worked example in the paper
(Example 1) is reproduced by plugging the config values into this formula.

## Error-budget coupling / progressive autonomy (Theorem 2, Eq. 12)
`run_dnh` tracks remaining budget `b_t` and, when `use_budget_coupling=True`, sets
a time-varying `alpha_t` from the empirical-Bernstein budget bound, then looks up
the matching `lambda_t` from a precomputed `alpha -> lambda` table. As `b_t`
depletes, `alpha_t` tightens (see `fig_budget_progressive_autonomy`).

## Validity under cascades (Proposition 1)
`rcps.ConformalDriftMartingale` is a power/betting conformal test martingale on
feature nonconformity scores. When `M_t >= 1/delta_drift` the controller latches
**autonomy suspension** (all incidents routed to the safe default). Under
exchangeability the false-alarm probability is `<= delta_drift` (Ville's
inequality); under the deceptive cascade drift in the `drift` scenario it fires
quickly and keeps realised harm within the ceiling (see the ablation).

## Baselines (Sec. IV-C)
`baselines.py`: passive, unguarded agent, static runbook, filter wrapper
(fixed-threshold safety filter — *no* calibration, hence no guarantee), and
human-in-the-loop (oracle approval with approval latency).
