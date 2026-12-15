#!/usr/bin/env python3
"""
Sensitivity / stress analysis (manuscript Sec. V-C).
Sweeps over target alpha, blast cap rho_max, calibration size n, and cascade
intensity; records realised harm rate (vs ceiling) and autonomy.
Outputs CSVs + figures for each sweep.
"""
from __future__ import annotations
import sys
from pathlib import Path
import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from dnh.common import load_config, get_logger, sim_config_from_dict, TABLES, FIGS
from dnh.evaluation import build_streams, run_all_methods
from dnh.controller import DNHConfig
from dnh import viz
from dnh.simulator import generate_stream
from dnh.estimator import train_estimator
from dnh.metrics import compute_metrics


def _run_point(scenario, seeds, base, controller_over, estimator_kind,
               calib_size=None):
    hr, au = [], []
    for s in seeds:
        tr, ca, te = build_streams(scenario, s, base)
        if calib_size is not None and calib_size < len(ca):
            # subsample calibration (first calib_size incidents, time-ordered)
            from dnh.simulator import IncidentStream
            ca = IncidentStream(ca.X[:calib_size], ca.rho[:calib_size], ca.D0[:calib_size],
                                ca.Dpass[:calib_size], ca.harmful[:calib_size],
                                ca.excess[:calib_size], ca.gain[:calib_size],
                                ca.regime[:calib_size], ca.latent_p[:calib_size],
                                ca.config, ca.T_det, ca.T_rb, ca.harm_margin_m)
        dnh_cfg = DNHConfig(**controller_over)
        r = run_all_methods(tr, ca, te, dnh_cfg, seed=s, estimator_kind=estimator_kind)
        hr.append(r["DNH"]["harm_rate"]); au.append(r["DNH"]["autonomy_rate"])
    return np.mean(hr), 1.96*np.std(hr, ddof=1)/np.sqrt(len(hr)), np.mean(au)


def main(config_path: str | None = None):
    cfg = load_config(config_path)
    log = get_logger("sensitivity", "sensitivity.log")
    seeds = cfg["seeds"]
    base = sim_config_from_dict(cfg)
    ek = cfg["estimator_kind"]
    sens = cfg["sensitivity"]
    base_ctrl = dict(cfg["controller"])
    TABLES.mkdir(parents=True, exist_ok=True)
    rows = []

    # (1) alpha sweep (stationary) -> realised harm should stay <= alpha
    xs = sens["alphas"]; hm, hc, am = [], [], []
    for a in xs:
        m, c, au = _run_point("stationary", seeds, base, {**base_ctrl, "alpha": a}, ek)
        hm.append(m); hc.append(c); am.append(au)
        rows.append({"sweep": "alpha", "x": a, "harm_mean": m, "harm_ci": c, "autonomy": au})
    viz.fig_calibration_curve(xs, hm, hc, FIGS, name="fig_sens_alpha")  # same y=x view

    # (2) rho_max sweep (stationary)
    xs = sens["rho_max"]; hm, hc = [], []
    for rm in xs:
        m, c, au = _run_point("stationary", seeds, base, {**base_ctrl, "rho_max": rm}, ek)
        hm.append(m); hc.append(c)
        rows.append({"sweep": "rho_max", "x": rm, "harm_mean": m, "harm_ci": c, "autonomy": au})
    viz.fig_sensitivity(xs, hm, hc, "Blast-radius cap $\\rho_{max}$",
                        "Sensitivity to blast cap", FIGS, "fig_sens_rhomax",
                        hline=base_ctrl["alpha"], hlabel=f"$\\alpha={base_ctrl['alpha']}$")

    # (3) calibration size sweep (stationary)
    xs = sens["calib_sizes"]; hm, hc = [], []
    for ncal in xs:
        m, c, au = _run_point("stationary", seeds, base, base_ctrl, ek, calib_size=ncal)
        hm.append(m); hc.append(c)
        rows.append({"sweep": "calib_size", "x": ncal, "harm_mean": m, "harm_ci": c, "autonomy": au})
    viz.fig_sensitivity(xs, hm, hc, "Calibration set size $n$",
                        "Sensitivity to calibration size", FIGS, "fig_sens_calibsize",
                        hline=base_ctrl["alpha"], hlabel=f"$\\alpha={base_ctrl['alpha']}$")

    # (4) cascade intensity sweep (stationary regime with varying cascade fraction)
    from dataclasses import replace
    xs = sens["cascade_intensity"]; hm, hc = [], []
    for ci in xs:
        b2 = replace(base, cascade_fraction=ci)
        m, c, au = _run_point("stationary", seeds, b2, base_ctrl, ek)
        hm.append(m); hc.append(c)
        rows.append({"sweep": "cascade_intensity", "x": ci, "harm_mean": m, "harm_ci": c, "autonomy": au})
    viz.fig_sensitivity(xs, hm, hc, "Cascade fraction",
                        "Sensitivity to cascade intensity (in-distribution)", FIGS,
                        "fig_sens_cascade", hline=base_ctrl["alpha"],
                        hlabel=f"$\\alpha={base_ctrl['alpha']}$")

    pd.DataFrame(rows).to_csv(TABLES / "sensitivity.csv", index=False)
    log.info("Sensitivity sweeps complete; wrote sensitivity.csv and 4 figures.")
    return pd.DataFrame(rows)


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else None)
