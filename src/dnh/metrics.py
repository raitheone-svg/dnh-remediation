"""
Evaluation metrics (manuscript Sec. IV-D).

All metrics are computed from realised per-incident downtime, so they are
directly comparable across the proposed controller and all baselines.
"""
from __future__ import annotations
import numpy as np

from .simulator import IncidentStream, realized_downtime, harm_indicator


def compute_metrics(stream: IncidentStream, execute: np.ndarray,
                    passive: np.ndarray | None = None,
                    extra_delay: np.ndarray | float | None = None,
                    mtbf_s: float = 3600.0,
                    severity_norm_c: float = 60.0,
                    alpha: float | None = None) -> dict:
    """
    Parameters
    ----------
    extra_delay   : optional per-incident latency (e.g., human approval) added to
                    realised downtime but excluded from the harm label.
    mtbf_s        : mean time between incidents (s); sets the availability window.
    severity_norm_c : normaliser c for severity-weighted budget burn (Eq. 3).
    alpha         : if given, report whether the realised harm rate <= alpha.
    """
    n = len(stream)
    if passive is None:
        passive = np.zeros(n, dtype=bool)

    dt = realized_downtime(stream, execute, passive, extra_delay=extra_delay)
    harm = harm_indicator(stream, execute)

    total_time = n * mtbf_s
    availability = 1.0 - float(np.sum(dt)) / total_time
    mttr = float(np.mean(dt))
    harm_rate = float(np.mean(harm))

    # autonomy-attributable budget burn (manuscript Eq. 3 / Thm 2): collateral
    # excess downtime from HARMFUL executed actions only. Benign latency (e.g.,
    # human approval) is an operational cost, not harm burn, and is excluded.
    collateral = np.where(execute & stream.harmful, stream.excess, 0.0)
    budget_burn_s = float(np.sum(collateral))
    # severity-weighted burn (Eq. 3): sum min(1, excess/c)
    burn_sev = float(np.sum(np.minimum(1.0, collateral / severity_norm_c)))

    autonomy_rate = float(np.mean(execute))
    # false escalation: a non-harmful action that was NOT executed (missed opportunity)
    nonharm = ~stream.harmful & ~passive
    false_escalation = float(np.mean((~execute) & nonharm)) if np.any(nonharm) else 0.0

    out = {
        "availability": availability,
        "availability_pct": availability * 100.0,
        "mttr_s": mttr,
        "harm_rate": harm_rate,
        "budget_burn_s": budget_burn_s,
        "budget_burn_sev": burn_sev,
        "autonomy_rate": autonomy_rate,
        "false_escalation_rate": false_escalation,
        "n_incidents": n,
        "n_harm_events": int(np.sum(harm)),
    }
    if alpha is not None:
        out["alpha"] = alpha
        out["bound_held"] = bool(harm_rate <= alpha)
        out["harm_minus_alpha"] = harm_rate - alpha
    return out
