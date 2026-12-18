#!/usr/bin/env python3
"""
Robustness to harm-model misspecification + gate overhead (reviewer-requested).

The central reviewer concern for a simulation study is that the guarantee might
be an artifact of one harm-generation configuration. This experiment sweeps the
simulator's harm model over a grid (base harm rate, estimator noise, repair
gain, safe-default MTTR) and checks that the DNH ceiling holds across ALL of
them. It also measures the controller's per-incident wall-clock overhead.
"""
from __future__ import annotations
import sys, time
from pathlib import Path
from dataclasses import replace
import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from dnh.common import load_config, get_logger, sim_config_from_dict, TABLES, FIGS
from dnh.evaluation import build_streams, run_all_methods
from dnh.controller import DNHConfig, run_dnh
from dnh.estimator import train_estimator
from dnh import viz

# Grid of harm-model perturbations (each a deviation from the base config).
PERTURBATIONS = {
    "base":              {},
    "low harm rate":     {"base_harm_logit": -1.8},
    "high harm rate":    {"base_harm_logit": -0.4},
    "noisier features":  {"estimator_noise": 1.4},
    "cleaner features":  {"estimator_noise": 0.5},
    "small repair gain": {"gain_mean": 45.0},
    "large repair gain": {"gain_mean": 140.0},
    "slow safe default": {"mu_D0": 240.0},
}


def main(config_path: str | None = None):
    cfg = load_config(config_path)
    log = get_logger("robustness", "robustness.log")
    seeds = cfg["seeds"]
    base = sim_config_from_dict(cfg)
    alpha = cfg["controller"]["alpha"]
    ek = cfg["estimator_kind"]
    TABLES.mkdir(parents=True, exist_ok=True)

    rows = []
    for name, pert in PERTURBATIONS.items():
        b = replace(base, **pert)
        hr, au, held = [], [], []
        for s in seeds:
            tr, ca, te = build_streams("stationary", s, b)
            r = run_all_methods(tr, ca, te, DNHConfig(**cfg["controller"]), seed=s,
                                estimator_kind=ek)["DNH"]
            hr.append(r["harm_rate"]); au.append(r["autonomy_rate"]); held.append(r["bound_held"])
        rows.append({"config": name, "harm_mean": np.mean(hr),
                     "harm_ci95": 1.96*np.std(hr, ddof=1)/np.sqrt(len(hr)),
                     "autonomy_mean": np.mean(au), "bound_held_frac": np.mean(held)})
    rob = pd.DataFrame(rows)
    rob.to_csv(TABLES / "robustness.csv", index=False)
    overall_held = float(np.mean([r["bound_held_frac"] for r in rows]))
    log.info("Robustness to harm-model misspecification:\n" + rob.round(3).to_string(index=False))
    log.info(f"Bound held across all configs x seeds: {overall_held:.1%}")

    # figure: harm per config with alpha line
    viz.fig_robustness(rob["config"].tolist(), rob["harm_mean"].to_numpy(),
                       rob["harm_ci95"].to_numpy(), alpha, FIGS)

    # ---- gate overhead (per-incident wall-clock) ----
    tr, ca, te = build_streams("stationary", 0, base)
    est = train_estimator(tr.X, tr.harmful.astype(int), kind=ek, seed=0)
    # warm up
    run_dnh(te, est, ca, DNHConfig(**cfg["controller"]), seed=0)
    reps, n = 5, len(te)
    t0 = time.perf_counter()
    for _ in range(reps):
        run_dnh(te, est, ca, DNHConfig(**cfg["controller"]), seed=0)
    dt = (time.perf_counter() - t0) / reps
    per_incident_us = dt / n * 1e6
    (TABLES / "overhead.txt").write_text(
        f"online decision loop over {n} incidents: {dt*1e3:.1f} ms/run\n"
        f"per-incident gate overhead: {per_incident_us:.1f} microseconds\n")
    log.info(f"Gate overhead: {per_incident_us:.1f} us/incident ({dt*1e3:.1f} ms for {n} incidents)")
    return rob, per_incident_us


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else None)
