# Experimental Evidence Report
### "Do-No-Harm" Reliability Guarantees for Autonomous AI Remediation

**Scope of this evidence.** These results validate the **decision-layer**
reliability guarantees of the manuscript (Theorems 1–2, Corollary 1,
Proposition 1) via a synthetic, operationally grounded incident-stream simulator
with a leakage-safe train/calibration/test protocol, 10 seeds, and
distribution-free significance testing. They do **not** include live-cluster
MTTR/availability numbers; those require the Kubernetes + Chaos Mesh harness in
`chaos_harness/`, which was not executed in the build environment (no
Docker/Kubernetes/GPU/LLM). This is stated wherever a claim depends on it. No
results were fabricated, and no datasets were manipulated.

---

## 1. Experiment objective
Quantify whether the DNH controller holds the probability that autonomous
remediation causes harm (increases unavailability vs a verified safe default) at
or below a user-set ceiling `alpha`, while retaining most of the availability
benefit of autonomy, and whether each mechanism behaves as its theorem predicts.

## 2. Dataset and licence
Synthetic incident stream (`src/dnh/simulator.py`); **no real/PII/production
data**. Systems harness and optional SMD are open (Apache-2.0 / open research).
Full provenance in `docs/dataset_licensing.md`.

## 3. Experimental setup
- 10 seeds; `n = 2000` incidents per stream; disjoint train/calib/test streams.
- Estimator: gradient-boosted trees; scaler fit on train only (no leakage).
- Target `alpha = 0.10`, `delta = 0.05`, blast cap `rho_max = 0.35`, Hoeffding UCB.
- Baselines: B1 passive, B2 unguarded agent, B3 static runbook, B4 filter
  wrapper, B5 human-in-the-loop (240 s approval latency).
- Significance: Wilcoxon signed-rank (DNH vs each baseline), Holm-corrected.

## 4. Configuration and parameters
See `configs/default.yaml` (committed). Reproduce with
`python experiments/run_all.py`. Environment captured in
`results/logs/environment.txt`.

## 5. Results

### 5.1 Main comparison — stationary regime (mean ± std, 10 seeds)

| Method | Availability (%) | MTTR (s) | Harm rate | Budget burn | Autonomy |
|---|---|---|---|---|---|
| B1 Passive | 83.33 ± 0.12 | 600.1 | 0.000 | 0.0 | 0.000 |
| B2 Unguarded | 98.02 ± 0.04 | 71.4 | **0.337** ± 0.007 | 103.6 | 1.000 |
| B3 Static | 97.20 ± 0.03 | 101.0 | **0.111** ± 0.008 | 16.0 | 0.378 |
| B4 Filter | 97.47 ± 0.04 | 91.1 | **0.139** ± 0.011 | 28.9 | 0.522 |
| B5 Human | 91.44 ± 0.04 | 308.3 | 0.000 | 0.0 | 0.635 |
| **DNH (ours)** | **97.20 ± 0.05** | 100.9 | **0.063 ± 0.005** | 13.0 | 0.310 |

*Reading:* DNH holds harm at 0.063 ≤ α = 0.10 (bound held in 10/10 seeds). The
two uncalibrated guardrails exceed α (static 0.111, filter 0.139); the unguarded
agent is at 0.337. DNH retains near-top availability (97.20%) — higher than
human-in-the-loop (91.44%) at ~3× lower MTTR — at the cost of lower autonomy
(0.310): the guarantee is bought with conservatism, exactly as the theory implies.

### 5.2 Significance (harm rate, DNH vs each baseline)
All comparisons: Wilcoxon raw p = 0.00195, **Holm-corrected p = 0.0098** (< 0.05),
i.e., DNH's harm rate differs significantly from every baseline. DNH is lower
than B2/B3/B4 (median diff −0.273 / −0.048 / −0.076) and higher than the
zero-harm B1/B5 (median diff +0.063), which trade harm for availability/speed.
Full matrix across all metrics: `results/tables/main_significance.csv`.

### 5.3 Calibration (Theorem 1)
Realised harm vs target α (`fig_calibration_curve`, `calibration_curve.csv`):
α = 0.02 → 0.000, 0.05 → 0.019, 0.10 → 0.063, 0.15 → 0.108, 0.20 → 0.154.
Realised harm stays below the y = x line at every level — the bound is satisfied
and reasonably tight (not vacuous).

### 5.4 Ablation (Theorems 1–2, Proposition 1)

| Variant | Harm (stationary) | Harm (drift) | Burn (stat.) | Bound held (drift) |
|---|---|---|---|---|
| Full DNH | 0.063 | 0.003 | 13.0 | 100% |
| − calibration | **0.139** | 0.005 | 28.9 | 100% |
| − blast cap | 0.063 | 0.004 | **19.3** | 100% |
| − drift suspension | 0.063 | **0.154** | 13.0 | **0%** |

*Reading:* removing **calibration** breaks the stationary ceiling (0.063 → 0.139);
removing the **blast cap** leaves the rate but inflates collateral burn
(13.0 → 19.3), matching its role of bounding Δ_max (Cor. 1 / Thm 2); removing
**drift suspension** breaks the bound under cascade drift (0.154 > α, held 0%),
while the full controller holds it (0.003, 100%) — the empirical counterpart of
Proposition 1.

### 5.5 Progressive autonomy (Theorem 2)
Under a scarce budget, the effective `alpha_t` spans [0.010, 0.250], tightening as
the error budget depletes (`fig_budget_progressive_autonomy`, `budget_trace.csv`).

### 5.6 Sensitivity / stress (Sec. V-C)
`sensitivity.csv` + figures. Harm stays ≤ α across α, blast cap, calibration
size, and in-distribution cascade intensity. Smaller calibration sets are more
conservative (n = 200 → harm 0.012, autonomy 0.08) and relax toward the target as
n grows (n = 2000 → 0.063, 0.31). Larger blast caps raise autonomy without raising
the harm rate.

## 6. Interpretation
Every theorem's qualitative prediction is borne out: calibration delivers the
probabilistic ceiling; the blast cap bounds collateral severity; budget coupling
yields progressive autonomy; and the conformal detector preserves validity under
non-exchangeable drift that otherwise breaks it. The controller is meaningfully
safer than uncalibrated guardrails at comparable availability, and faster than
human-in-the-loop at comparable (bounded) safety.

## 7. Limitations
- **Synthetic harm/counterfactual labels.** The simulator supplies the
  counterfactual the guarantee is defined on; real validation needs the
  twin-replica cluster protocol (`chaos_harness/`). Results transfer only insofar
  as the simulator's harm structure reflects reality.
- **Exchangeability.** The stationary guarantee assumes exchangeability; the drift
  variant handles shift by *suspending* autonomy (declining to act), not by acting
  safely under shift.
- **No live-cluster numbers.** MTTR/availability on real microservices are not yet
  measured; the corresponding manuscript cells remain `[TO FILL]`.
- Tail risk beyond Δ_max is bounded by the blast cap + watchdog assumptions
  (timely detection, reliable rollback), which are modelled, not independently
  verified here.

## 8. Corresponding manuscript sections
| Manuscript element | Experiment / artifact | Outcome |
|---|---|---|
| Thm 1 (harm ceiling) | main + calibration curve (`fig_harm_rate_vs_alpha`, `fig_calibration_curve`) | Supported (10/10 seeds; realised ≤ α) |
| Cor. 1 (availability non-decrease) | main table; `− blast cap` ablation | Supported (burn bounded by cap; Example 1 formula in `docs/methodology.md`) |
| Thm 2 (budget conservation / progressive autonomy) | budget trace (`fig_budget_progressive_autonomy`) | Supported (α_t tightens with budget) |
| Prop. 1 (validity under cascades) | drift ablation + martingale (`fig_drift_martingale`) | Supported (0.154 → 0.003 with detector) |
| Table II (main results) | `main_table.tex`, `main_aggregate.csv` | Generated from runs |
| Table III (ablation) | `ablation_table.tex`, `ablation_summary.csv` | Generated from runs |
| Sec. IV (systems validation) | `chaos_harness/` | **Not run here** — requires a cluster |

**Suggested figure/table placement** is listed in the handover (README →
"Mapping to the manuscript").
