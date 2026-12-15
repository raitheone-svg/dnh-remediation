"""
Error-Budget-Aware Do-No-Harm (DNH) controller (manuscript Algorithm 1).

Composes four mechanisms, each individually toggleable for ablation:
  (1) RCPS-calibrated admission gate   -> harm ceiling (Theorem 1)
  (2) blast-radius cap                 -> bounds Delta_max / tail (Cor. 1, Thm 2)
  (3) error-budget coupling            -> progressive autonomy (Theorem 2, Eq. 12)
  (4) conformal drift suspension       -> validity under cascades (Proposition 1)

The controller consumes a pre-fit harm-risk estimator and a held-out calibration
stream (disjoint from estimator training and from the test stream), then decides
per test incident whether to execute the agent action autonomously or fall back
to the verified safe default.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Optional
import numpy as np

from .estimator import HarmEstimator
from .rcps import calibrate_threshold, ConformalDriftMartingale
from .simulator import IncidentStream


@dataclass
class DNHConfig:
    alpha: float = 0.10              # target harm ceiling
    delta: float = 0.05             # calibration confidence
    rho_max: float = 0.35           # blast-radius cap
    bound: str = "hoeffding"        # UCB for RCPS: 'hoeffding' | 'bernstein'

    # budget coupling
    kappa: float = 0.5              # fraction of remaining budget reserved for autonomy
    alpha_min: float = 0.01
    alpha_max: float = 0.25
    beta_budget: float = 0.30       # error budget as a fraction of expected safe-default downtime

    # drift suspension
    delta_drift: float = 0.01

    # ablation flags
    use_calibration: bool = True    # if False, use a fixed naive threshold
    use_blast_cap: bool = True
    use_budget_coupling: bool = False  # off by default in the stationary main run
    use_drift_suspension: bool = True
    fixed_threshold: float = 0.5    # used when use_calibration is False


@dataclass
class DNHResult:
    execute: np.ndarray             # (n,) bool: autonomous action executed
    suspended: np.ndarray           # (n,) bool: autonomy suspended by drift detector
    lambda_trace: np.ndarray        # (n,) admission threshold used at each step
    alpha_trace: np.ndarray         # (n,) effective alpha at each step
    budget_trace: np.ndarray        # (n,) remaining error budget
    martingale: np.ndarray          # (n,) drift martingale value
    lambda_hat0: float              # initial calibrated threshold
    meta: dict = field(default_factory=dict)


def _precompute_lambda_of_alpha(rhat_c, harmful_c, rho_c, cfg: DNHConfig,
                                alpha_grid: np.ndarray) -> dict:
    rho_max = cfg.rho_max if cfg.use_blast_cap else 1.0
    table = {}
    for a in alpha_grid:
        res = calibrate_threshold(rhat_c, harmful_c, rho_c, alpha=float(a),
                                  delta=cfg.delta, rho_max=rho_max, bound=cfg.bound)
        table[float(a)] = res.lambda_hat
    return table


def run_dnh(test: IncidentStream,
            estimator: HarmEstimator,
            calib: IncidentStream,
            cfg: DNHConfig,
            seed: int = 0) -> DNHResult:
    rng = np.random.default_rng(seed)
    n = len(test)
    rho_max = cfg.rho_max if cfg.use_blast_cap else 1.0

    # ---- risk scores ----
    rhat_test = estimator.predict_risk(test.X)
    rhat_calib = estimator.predict_risk(calib.X)

    # ---- initial calibration (Eq. 7) ----
    if cfg.use_calibration:
        base = calibrate_threshold(rhat_calib, calib.harmful, calib.rho,
                                   alpha=cfg.alpha, delta=cfg.delta,
                                   rho_max=rho_max, bound=cfg.bound)
        lambda_hat0 = base.lambda_hat
    else:
        lambda_hat0 = cfg.fixed_threshold  # naive uncalibrated threshold

    # table alpha -> lambda for budget coupling
    alpha_grid = np.linspace(cfg.alpha_min, cfg.alpha_max, 25)
    lam_table = (_precompute_lambda_of_alpha(rhat_calib, calib.harmful, calib.rho,
                                             cfg, alpha_grid)
                 if (cfg.use_budget_coupling and cfg.use_calibration) else None)

    # ---- drift martingale on feature nonconformity ----
    # Nonconformity = L2 norm of standardised context (rises under cascade drift).
    mu = calib.X.mean(axis=0)
    sd = calib.X.std(axis=0) + 1e-8
    calib_nc = np.linalg.norm((calib.X - mu) / sd, axis=1)
    test_nc = np.linalg.norm((test.X - mu) / sd, axis=1)
    mart = ConformalDriftMartingale(calib_nc, delta_drift=cfg.delta_drift)

    # ---- error budget setup ----
    Delta_max = rho_max * (test.T_det + test.T_rb)
    B = cfg.beta_budget * float(np.sum(test.D0))      # total downtime budget (s)
    b_t = B

    execute = np.zeros(n, dtype=bool)
    suspended = np.zeros(n, dtype=bool)
    lambda_trace = np.zeros(n)
    alpha_trace = np.zeros(n)
    budget_trace = np.zeros(n)
    martingale = np.zeros(n)

    suspend_latch = False
    for i in range(n):
        # drift update
        M = mart.update(test_nc[i], rng)
        martingale[i] = M
        if cfg.use_drift_suspension and mart.is_flagged():
            suspend_latch = True

        # budget-coupled alpha
        if cfg.use_budget_coupling and cfg.use_calibration:
            remaining = max(n - i, 1)
            conc = 7.0 / 3.0 * Delta_max * np.log(2.0 / cfg.delta)
            a_t = (cfg.kappa * b_t - conc) / (remaining * Delta_max)
            a_t = float(np.clip(a_t, cfg.alpha_min, cfg.alpha_max))
            # nearest precomputed lambda
            keys = np.array(sorted(lam_table.keys()))
            lam = lam_table[float(keys[np.argmin(np.abs(keys - a_t))])]
        else:
            a_t = cfg.alpha
            lam = lambda_hat0
        alpha_trace[i] = a_t
        lambda_trace[i] = lam

        if suspend_latch:
            suspended[i] = True
            execute[i] = False
        else:
            admit = (rhat_test[i] <= lam) and (test.rho[i] <= rho_max)
            execute[i] = bool(admit)

        # consume budget: realised added downtime this incident
        if execute[i]:
            if test.harmful[i]:
                dt = test.D0[i] + test.excess[i]
            else:
                dt = max(test.D0[i] - test.gain[i], 1.0)
        else:
            dt = test.D0[i]
        b_t = b_t - dt
        budget_trace[i] = b_t

    return DNHResult(
        execute=execute, suspended=suspended, lambda_trace=lambda_trace,
        alpha_trace=alpha_trace, budget_trace=budget_trace, martingale=martingale,
        lambda_hat0=lambda_hat0,
        meta={"Delta_max": Delta_max, "B": B, "rho_max_eff": rho_max},
    )
