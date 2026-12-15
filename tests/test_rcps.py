import sys, pathlib
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1] / "src"))
import numpy as np
from dnh.rcps import (hoeffding_ucb, empirical_bernstein_ucb, calibrate_threshold,
                      ConformalDriftMartingale)


def test_ucb_bounds_mean():
    rng = np.random.default_rng(0)
    x = (rng.random(2000) < 0.1).astype(float)
    for fn in (hoeffding_ucb, empirical_bernstein_ucb):
        ucb = fn(x, 0.05)
        assert ucb >= x.mean()
        assert 0 <= ucb <= 1


def test_threshold_monotone_in_alpha():
    rng = np.random.default_rng(1)
    n = 3000
    rhat = rng.random(n)
    harmful = (rng.random(n) < rhat)       # higher score => more likely harmful
    rho = rng.beta(1.6, 4.0, n)
    lams = [calibrate_threshold(rhat, harmful, rho, a, 0.05, 0.5).lambda_hat
            for a in [0.02, 0.05, 0.1, 0.2]]
    # more permissive alpha => weakly larger threshold
    assert all(lams[i] <= lams[i + 1] + 1e-9 for i in range(len(lams) - 1))


def test_calibration_controls_risk_on_holdout():
    rng = np.random.default_rng(2)
    n = 4000
    rhat = rng.random(n)
    harmful = (rng.random(n) < rhat)
    rho = rng.beta(1.6, 4.0, n)
    res = calibrate_threshold(rhat[:2000], harmful[:2000], rho[:2000], 0.1, 0.05, 0.5)
    admit = (rhat[2000:] <= res.lambda_hat) & (rho[2000:] <= 0.5)
    realized = np.mean(harmful[2000:] & admit)
    assert realized <= 0.1 + 0.03  # holdout risk near/under target


def test_drift_martingale_fires_under_shift():
    rng = np.random.default_rng(3)
    calib = rng.standard_normal(1000)
    mart = ConformalDriftMartingale(calib, delta_drift=0.01)
    # feed shifted scores => martingale should grow and flag
    flagged = False
    for _ in range(300):
        mart.update(5.0 + rng.standard_normal(), rng)
        if mart.is_flagged():
            flagged = True
            break
    assert flagged


def test_drift_martingale_quiet_in_distribution():
    rng = np.random.default_rng(4)
    calib = rng.standard_normal(1000)
    mart = ConformalDriftMartingale(calib, delta_drift=0.01)
    for _ in range(500):
        mart.update(rng.standard_normal(), rng)
    # under exchangeability it should (almost surely) stay below 1/delta
    assert not mart.is_flagged()
