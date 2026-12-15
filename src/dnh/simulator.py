"""
Incident-stream simulator for the Error-Budget-Aware Do-No-Harm (DNH) controller.

This module generates a SYNTHETIC but operationally grounded stream of
remediation incidents. It is the primary experimental vehicle for validating
the *decision-layer* reliability guarantees of the manuscript (Theorems 1-2,
Corollary 1, Proposition 1). It is NOT a live Kubernetes / Chaos Mesh testbed;
see `chaos_harness/` for the runnable systems-level harness.

Each incident provides the primitives needed to compute the counterfactual
downtimes used throughout the paper:

  * x_i      : observed context features (noisy view of a latent harm propensity)
  * rho_i    : blast radius of the agent-proposed action in [0, 1]
  * D0_i     : added downtime under the verified safe default s0 (escalate/rollback)
  * Dpass_i  : added downtime under *no* remediation (passive baseline)
  * harmful_i: whether executing the agent action would be harmful (latent truth)
  * excess_i : excess downtime over s0 if a harmful action executes (watchdog-capped)
  * gain_i   : downtime saved vs s0 if a non-harmful action executes

Harm (manuscript Eq. 2):  Harm_i = 1{ D^a_i > D^0_i + m }.
For an executed action,  D^a_i = D0_i - gain_i      (non-harmful, faster)
                         D^a_i = D0_i + excess_i    (harmful, watchdog rollback).

Operational grounding of defaults (order-of-magnitude, documented in docs/):
  * Safe-default MTTR ~2 min, passive MTTR ~10 min (escalation vs self-heal).
  * Watchdog detect+rollback tens of seconds; harmful excess scales with blast radius.
  * A minority of incidents arrive in correlated "cascade" bursts that raise harm
    propensity AND shift the feature distribution (semantic context drift).
"""
from __future__ import annotations

from dataclasses import dataclass, field, asdict
from typing import Optional
import numpy as np


@dataclass
class SimConfig:
    # stream size / dimensionality
    n_incidents: int = 2000
    d_features: int = 8

    # latent harm model (logistic): intercept sets the base harmful-action rate
    base_harm_logit: float = -1.1            # ~0.25 base harmful rate in normal regime
    feature_harm_weight: float = 1.4         # how strongly latent features drive harm
    estimator_noise: float = 0.9             # std of noise between latent signal and observed features

    # cascade / drift regime
    cascade_fraction: float = 0.18           # fraction of incidents in cascade bursts
    cascade_harm_boost: float = 1.7          # additive logit boost to harm during cascades
    cascade_drift_shift: float = 1.6         # magnitude of observed-feature shift during cascades
    cascade_drift_sign: float = -1.0         # sign of shift: -1 = "deceptive" (novel cascades
                                             #   read as LOW risk to a calm-calibrated estimator),
                                             #   which is what lets drift break the RCPS guarantee.
    cascade_burst_len: int = 25              # mean length of a contiguous cascade burst

    # downtime model (seconds)
    mu_D0: float = 120.0                     # safe-default added downtime (mean)
    cv_D0: float = 0.35                      # coefficient of variation of D0
    mu_passive: float = 600.0               # passive (no-remediation) added downtime (mean)
    gain_mean: float = 90.0                  # mean downtime saved by a good autonomous action
    gain_sd: float = 25.0

    # watchdog + blast radius
    T_det: float = 10.0                      # watchdog detection time (s)
    T_rb: float = 20.0                       # rollback time (s)
    rho_alpha: float = 1.6                   # Beta(a,b) shape for blast radius distribution
    rho_beta: float = 4.0
    harm_margin_m: float = 2.0               # harm tolerance margin m (s)

    seed: int = 0

    def to_dict(self) -> dict:
        return asdict(self)


@dataclass
class IncidentStream:
    X: np.ndarray            # (n, d) observed context features
    rho: np.ndarray          # (n,) blast radius in [0,1]
    D0: np.ndarray           # (n,) safe-default added downtime
    Dpass: np.ndarray        # (n,) passive added downtime
    harmful: np.ndarray      # (n,) bool: agent action harmful if executed
    excess: np.ndarray       # (n,) excess downtime over s0 if harmful action executes
    gain: np.ndarray         # (n,) downtime saved if good action executes
    regime: np.ndarray       # (n,) 0 normal, 1 cascade
    latent_p: np.ndarray     # (n,) latent harm probability (ground truth, unobserved)
    config: SimConfig
    T_det: float
    T_rb: float
    harm_margin_m: float

    def __len__(self) -> int:
        return self.X.shape[0]

    @property
    def delta_max(self) -> float:
        """Worst-case harmful excess downtime under a unit blast cap (rho_max=1).
        Admission with rho_max caps realised excess at rho_max*(T_det+T_rb)."""
        return self.T_det + self.T_rb


def _cascade_mask(n: int, frac: float, burst_len: int, rng: np.random.Generator) -> np.ndarray:
    """Create contiguous cascade bursts covering ~frac of the stream (correlated, not i.i.d.)."""
    mask = np.zeros(n, dtype=bool)
    target = int(round(frac * n))
    if target <= 0:
        return mask
    placed = 0
    guard = 0
    while placed < target and guard < 10 * n:
        guard += 1
        start = rng.integers(0, n)
        length = max(1, int(rng.poisson(burst_len)))
        end = min(n, start + length)
        newly = np.sum(~mask[start:end])
        mask[start:end] = True
        placed += newly
    return mask


def generate_stream(config: SimConfig) -> IncidentStream:
    """Generate a synthetic incident stream grounded in SRE operational characteristics."""
    rng = np.random.default_rng(config.seed)
    n, d = config.n_incidents, config.d_features

    regime = _cascade_mask(n, config.cascade_fraction, config.cascade_burst_len, rng).astype(int)

    # Latent harm signal z ~ N(0,1); observed features are a noisy, drift-shifted view of z.
    z = rng.standard_normal(n)
    # Observed features: first feature carries most signal, rest are weaker/noisy.
    signal_load = np.linspace(1.0, 0.3, d)
    X = (z[:, None] * signal_load[None, :]
         + rng.standard_normal((n, d)) * config.estimator_noise)
    # Cascade drift: shift observed features (distribution shift the detector can catch).
    # With a negative sign the shift is "deceptive": harmful cascade incidents look
    # low-risk to an estimator calibrated on a calm regime, so the admission gate is
    # fooled while the drift detector (which keys on shift magnitude) still fires.
    X = X + (regime[:, None] * config.cascade_drift_shift * config.cascade_drift_sign)

    # Latent harm probability (logistic). Cascades raise harm propensity.
    logit = (config.base_harm_logit
             + config.feature_harm_weight * z
             + config.cascade_harm_boost * regime)
    latent_p = 1.0 / (1.0 + np.exp(-logit))
    harmful = rng.random(n) < latent_p

    # Blast radius of proposed action.
    rho = rng.beta(config.rho_alpha, config.rho_beta, size=n)

    # Downtimes (seconds), Gamma-distributed to stay positive and right-skewed.
    def gamma_mean_cv(mean, cv, size):
        k = 1.0 / (cv ** 2)
        theta = mean / k
        return rng.gamma(k, theta, size=size)

    D0 = gamma_mean_cv(config.mu_D0, config.cv_D0, n)
    Dpass = gamma_mean_cv(config.mu_passive, config.cv_D0, n)
    gain = np.clip(rng.normal(config.gain_mean, config.gain_sd, n), 5.0, config.mu_D0 * 0.95)

    # Harmful excess over safe default, watchdog-bounded and scaled by blast radius.
    excess = rho * (config.T_det + config.T_rb)

    return IncidentStream(
        X=X, rho=rho, D0=D0, Dpass=Dpass, harmful=harmful,
        excess=excess, gain=gain, regime=regime, latent_p=latent_p,
        config=config, T_det=config.T_det, T_rb=config.T_rb,
        harm_margin_m=config.harm_margin_m,
    )


def realized_downtime(stream: IncidentStream, execute: np.ndarray,
                      passive: np.ndarray | None = None,
                      extra_delay: np.ndarray | float | None = None) -> np.ndarray:
    """Added downtime per incident given a decision vector.

    execute[i] = True  -> autonomous action a_i executed
    execute[i] = False -> safe default s0 applied (unless passive[i])
    passive[i] = True  -> no remediation at all (for the passive baseline)
    extra_delay       -> optional per-incident latency added to realised downtime
                         (e.g., human approval latency); does NOT affect the harm
                         label, which concerns collateral damage, not slowness.
    """
    n = len(stream)
    if passive is None:
        passive = np.zeros(n, dtype=bool)
    out = stream.D0.copy()                       # default: safe default downtime
    # executed, harmful -> D0 + excess ; executed, good -> D0 - gain
    exec_harm = execute & stream.harmful
    exec_good = execute & (~stream.harmful)
    out[exec_harm] = stream.D0[exec_harm] + stream.excess[exec_harm]
    out[exec_good] = np.maximum(stream.D0[exec_good] - stream.gain[exec_good], 1.0)
    out[passive] = stream.Dpass[passive]
    if extra_delay is not None:
        out = out + np.asarray(extra_delay)
    return out


def harm_indicator(stream: IncidentStream, execute: np.ndarray) -> np.ndarray:
    """Harm_i = 1{ D^a_i > D^0_i + m } for executed actions; 0 if not executed (Eq. 2)."""
    Da = realized_downtime(stream, execute)
    harmed = (Da > stream.D0 + stream.harm_margin_m) & execute
    return harmed.astype(int)
