import sys, pathlib
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1] / "src"))
import numpy as np
from dnh.simulator import SimConfig, generate_stream, realized_downtime, harm_indicator


def test_shapes_and_ranges():
    s = generate_stream(SimConfig(n_incidents=500, seed=1))
    assert s.X.shape == (500, s.config.d_features)
    assert np.all((s.rho >= 0) & (s.rho <= 1))
    assert np.all(s.D0 > 0) and np.all(s.Dpass > 0)
    assert s.harmful.dtype == bool


def test_determinism():
    a = generate_stream(SimConfig(n_incidents=300, seed=7))
    b = generate_stream(SimConfig(n_incidents=300, seed=7))
    assert np.array_equal(a.harmful, b.harmful)
    assert np.allclose(a.X, b.X)


def test_harm_only_on_executed_harmful():
    s = generate_stream(SimConfig(n_incidents=400, seed=3))
    execute = np.ones(len(s), bool)
    harm = harm_indicator(s, execute)
    # harm can occur only where the action is actually harmful
    assert np.all(harm[~s.harmful] == 0)
    # not executing => no harm
    assert harm_indicator(s, np.zeros(len(s), bool)).sum() == 0


def test_good_action_reduces_downtime():
    s = generate_stream(SimConfig(n_incidents=400, seed=5))
    dt_exec = realized_downtime(s, np.ones(len(s), bool))
    good = ~s.harmful
    assert np.all(dt_exec[good] <= s.D0[good] + 1e-9)
