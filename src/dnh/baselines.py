"""
Baseline remediation policies (manuscript Sec. IV-C, B1-B5).

Each policy returns per-incident decision arrays compatible with
`simulator.realized_downtime`:
  execute[i] : autonomous agent action executed
  passive[i] : no remediation at all (B1 only)

B1 Passive             : never remediate (no action; incidents self-resolve slowly).
B2 Unguarded agent     : execute every agent-proposed action (no safety layer).
B3 Static runbook      : fixed rule set; acts only on "known" patterns (low blast,
                         low observed risk proxy), otherwise safe default.
B4 Filter wrapper      : post-hoc filter blocks actions failing a static safety
                         check (blast + a hard risk threshold), but is NOT
                         calibrated, so residual harm is uncontrolled.
B5 Human-in-the-loop   : oracle approval; executes only genuinely safe actions
                         (upper bound on safety, lower bound on autonomy/speed).
"""
from __future__ import annotations
import numpy as np

from .simulator import IncidentStream
from .estimator import HarmEstimator


def passive(stream: IncidentStream) -> dict:
    n = len(stream)
    return {"execute": np.zeros(n, bool), "passive": np.ones(n, bool), "name": "B1_passive"}


def unguarded_agent(stream: IncidentStream) -> dict:
    n = len(stream)
    return {"execute": np.ones(n, bool), "passive": np.zeros(n, bool), "name": "B2_unguarded"}


def static_runbook(stream: IncidentStream, rho_known: float = 0.2) -> dict:
    """Acts only on low-blast-radius actions it 'recognises'; else safe default.
    Captures a conservative but rigid automation with no probabilistic guarantee."""
    execute = stream.rho <= rho_known
    n = len(stream)
    return {"execute": execute, "passive": np.zeros(n, bool), "name": "B3_static"}


def filter_wrapper(stream: IncidentStream, estimator: HarmEstimator,
                   rho_max: float = 0.35, risk_thresh: float = 0.5) -> dict:
    """Downstream safety filter: blocks actions with high estimated risk or large
    blast radius, using FIXED thresholds (no calibration => no alpha guarantee)."""
    rhat = estimator.predict_risk(stream.X)
    execute = (rhat <= risk_thresh) & (stream.rho <= rho_max)
    n = len(stream)
    return {"execute": execute, "passive": np.zeros(n, bool), "name": "B4_filter"}


def human_in_loop(stream: IncidentStream, oracle_error: float = 0.0,
                  approval_latency_s: float = 240.0, seed: int = 0) -> dict:
    """Oracle approval: executes only non-harmful actions (optionally with a small
    approval error rate). Safe but slow: every incident incurs human approval
    latency, modelling the human upper bound on safety and its speed cost."""
    rng = np.random.default_rng(seed)
    approve_good = ~stream.harmful
    if oracle_error > 0:
        flip = rng.random(len(stream)) < oracle_error
        approve_good = np.where(flip, ~approve_good, approve_good)
    n = len(stream)
    extra = np.full(n, approval_latency_s)
    return {"execute": approve_good, "passive": np.zeros(n, bool),
            "extra_delay": extra, "name": "B5_human"}
