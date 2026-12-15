"""
Risk-controlling calibration for the Do-No-Harm gate (manuscript Sec. III, Eq. 7).

Given a calibration set of incidents, we choose the most permissive admission
threshold lambda whose harm risk is certified at level (alpha, delta):

    lambda_hat = sup { lambda : Rplus(lambda') <= alpha  for all lambda' <= lambda }

where Rplus is a pointwise upper confidence bound (UCB) on the population risk
R(lambda) = E[ L(lambda) ], and the admission loss is

    L_i(lambda) = Harm_i * 1{ rhat(x_i, a_i) <= lambda  AND  rho(a_i) <= rho_max }.

Because L is monotone non-decreasing in lambda (a larger threshold only enlarges
the admission set), RCPS (Bates et al., J. ACM 2021) yields
P(R(lambda_hat) <= alpha) >= 1 - delta using a pointwise bound.

Two UCBs are provided:
  * Hoeffding (distribution-free, loose)
  * Empirical-Bernstein (Maurer & Pontil, 2009; variance-adaptive, tighter)
and an anytime-valid Hoeffding-style confidence sequence used by the
drift-robust variant (Proposition 1).
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Callable
import numpy as np


def hoeffding_ucb(losses: np.ndarray, delta: float) -> float:
    """Upper confidence bound on the mean of [0,1] losses via Hoeffding."""
    n = len(losses)
    if n == 0:
        return 1.0
    mean = float(np.mean(losses))
    return mean + np.sqrt(np.log(1.0 / delta) / (2.0 * n))


def empirical_bernstein_ucb(losses: np.ndarray, delta: float) -> float:
    """Empirical-Bernstein UCB (Maurer & Pontil 2009) on mean of [0,1] losses."""
    n = len(losses)
    if n == 0:
        return 1.0
    mean = float(np.mean(losses))
    var = float(np.var(losses, ddof=1)) if n > 1 else 0.0
    term = np.sqrt(2.0 * var * np.log(2.0 / delta) / n) + 7.0 * np.log(2.0 / delta) / (3.0 * (n - 1))
    return mean + term


UCB_FUNCS: dict[str, Callable[[np.ndarray, float], float]] = {
    "hoeffding": hoeffding_ucb,
    "bernstein": empirical_bernstein_ucb,
}


@dataclass
class CalibrationResult:
    lambda_hat: float
    alpha: float
    delta: float
    ucb_at_lambda: float
    n_calib: int
    bound: str
    admitted_fraction: float


def calibrate_threshold(
    rhat: np.ndarray,
    harmful: np.ndarray,
    rho: np.ndarray,
    alpha: float,
    delta: float,
    rho_max: float,
    bound: str = "hoeffding",
    grid: int = 200,
) -> CalibrationResult:
    """Select lambda_hat by RCPS (Eq. 7).

    Parameters
    ----------
    rhat     : (n,) calibrated harm-risk scores in [0,1].
    harmful  : (n,) bool/int, whether the proposed action is actually harmful.
    rho      : (n,) blast radius in [0,1].
    alpha    : target harm level (ceiling).
    delta    : calibration confidence (1 - delta coverage).
    rho_max  : blast-radius cap; actions with rho > rho_max are never admitted.
    bound    : 'hoeffding' or 'bernstein'.
    grid     : number of candidate thresholds scanned on [0,1].
    """
    ucb_fn = UCB_FUNCS[bound]
    harmful = np.asarray(harmful).astype(float)
    within_blast = rho <= rho_max

    lambdas = np.linspace(0.0, 1.0, grid + 1)
    lambda_hat = 0.0
    ucb_at = 0.0
    # Scan upward; keep the largest lambda for which no lower threshold violates alpha.
    for lam in lambdas:
        admit = (rhat <= lam) & within_blast
        # loss L_i(lambda) = harmful AND admitted
        losses = harmful * admit.astype(float)
        ucb = ucb_fn(losses, delta)
        if ucb <= alpha:
            lambda_hat = float(lam)
            ucb_at = float(ucb)
        else:
            break  # monotone risk: first violation caps the admissible region

    admit_final = (rhat <= lambda_hat) & within_blast
    return CalibrationResult(
        lambda_hat=lambda_hat,
        alpha=alpha,
        delta=delta,
        ucb_at_lambda=ucb_at,
        n_calib=len(rhat),
        bound=bound,
        admitted_fraction=float(np.mean(admit_final)),
    )


# ---------------------------------------------------------------------------
# Anytime-valid confidence sequence + conformal drift martingale (Proposition 1)
# ---------------------------------------------------------------------------
def hoeffding_confidence_sequence(losses: np.ndarray, delta: float) -> np.ndarray:
    """Time-uniform Hoeffding-style upper confidence sequence for a running mean.

    Returns U_t such that P( exists t: mean_t > U_t ) <= delta (bounded [0,1]).
    Uses a standard time-uniform bound ~ sqrt( (log log t + log(1/delta)) / t ).
    """
    n = len(losses)
    t = np.arange(1, n + 1)
    run_mean = np.cumsum(losses) / t
    # time-uniform width (stitched Hoeffding); +1 inside log for t=1 stability
    width = np.sqrt((np.log(np.log(np.e * t)) + np.log(1.0 / delta)) / (2.0 * t))
    return np.clip(run_mean + width, 0.0, 1.0)


class ConformalDriftMartingale:
    """Power/betting conformal test martingale on nonconformity scores.

    M_t is a nonnegative martingale with M_0 = 1 under exchangeability. We flag
    drift (and suspend autonomy) when M_t >= 1/delta_drift. By Ville's inequality
    the false-alarm probability under exchangeability is <= delta_drift.

    Nonconformity of a new score vs a calibration pool is its rank-based p-value;
    the simple-mixture power martingale integrates p^{eps-1}*eps over eps in [0,1].
    """

    def __init__(self, calib_scores: np.ndarray, delta_drift: float = 0.01):
        self.calib = np.sort(np.asarray(calib_scores, dtype=float))
        self.delta_drift = delta_drift
        self.logM = 0.0
        self.history: list[float] = []

    def _pvalue(self, score: float, rng: np.random.Generator) -> float:
        # smoothed conformal p-value (rank of new score among calibration pool)
        n = len(self.calib)
        greater = np.sum(self.calib > score)
        equal = np.sum(self.calib == score)
        theta = rng.random()
        return (greater + theta * (equal + 1)) / (n + 1)

    @staticmethod
    def _power_update(p: float) -> float:
        # integral_0^1 eps * p^(eps-1) d eps  (simple mixture power martingale)
        p = min(max(p, 1e-12), 1.0)
        lp = np.log(p)
        # closed form: (p*lp - p + 1) / (p * lp^2)
        denom = p * lp * lp
        if denom < 1e-18:
            return 1.0
        return (p * lp - p + 1.0) / denom

    def update(self, score: float, rng: np.random.Generator) -> float:
        p = self._pvalue(score, rng)
        factor = self._power_update(p)
        self.logM += np.log(max(factor, 1e-12))
        # report a finite, non-overflowing value; comparisons use log-space
        M = float(np.exp(min(self.logM, 700.0)))
        self.history.append(M)
        return M

    @property
    def log_threshold(self) -> float:
        return np.log(1.0 / self.delta_drift)

    def is_flagged(self) -> bool:
        return self.logM >= self.log_threshold

    @property
    def threshold(self) -> float:
        return 1.0 / self.delta_drift
