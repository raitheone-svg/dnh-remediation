import sys, pathlib
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1] / "src"))
import numpy as np
from dnh.simulator import SimConfig, generate_stream
from dnh.estimator import train_estimator
from dnh.controller import DNHConfig, run_dnh
from dnh.metrics import compute_metrics
from dnh import baselines as B


def _triple(seed=0, n=1500):
    base = SimConfig(n_incidents=n)
    from dataclasses import replace
    tr = generate_stream(replace(base, seed=1000 + seed))
    ca = generate_stream(replace(base, seed=2000 + seed))
    te = generate_stream(replace(base, seed=3000 + seed))
    return tr, ca, te


def test_metrics_ranges():
    tr, ca, te = _triple()
    m = compute_metrics(te, np.ones(len(te), bool), alpha=0.1)
    assert 0 <= m["availability"] <= 1
    assert 0 <= m["harm_rate"] <= 1
    assert m["mttr_s"] > 0


def test_human_baseline_no_collateral_burn():
    tr, ca, te = _triple()
    dec = B.human_in_loop(te)
    m = compute_metrics(te, dec["execute"], extra_delay=dec["extra_delay"], alpha=0.1)
    assert m["budget_burn_s"] == 0.0        # oracle executes no harmful action
    assert m["harm_rate"] == 0.0


def test_dnh_controls_harm_stationary():
    """Integration: realised harm <= alpha (with small finite-sample slack)."""
    alpha = 0.10
    harms = []
    for s in range(6):
        tr, ca, te = _triple(seed=s)
        est = train_estimator(tr.X, tr.harmful.astype(int), seed=s)
        res = run_dnh(te, est, ca, DNHConfig(alpha=alpha), seed=s)
        harms.append(compute_metrics(te, res.execute, alpha=alpha)["harm_rate"])
    assert np.mean(harms) <= alpha + 0.01    # controlled at target in expectation


def test_blastcap_bounds_collateral():
    tr, ca, te = _triple()
    est = train_estimator(tr.X, tr.harmful.astype(int), seed=0)
    tight = run_dnh(te, est, ca, DNHConfig(alpha=0.1, rho_max=0.2), seed=0)
    loose = run_dnh(te, est, ca, DNHConfig(alpha=0.1, use_blast_cap=False), seed=0)
    bt = compute_metrics(te, tight.execute, alpha=0.1)["budget_burn_s"]
    bl = compute_metrics(te, loose.execute, alpha=0.1)["budget_burn_s"]
    assert bt <= bl + 1e-6                    # tighter blast cap => no more burn
