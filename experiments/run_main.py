#!/usr/bin/env python3
"""
Main experiment: DNH vs five baselines on the stationary regime.
Outputs: results/tables/main_*.csv, results/figures/fig_harm_rate_vs_alpha.*,
         fig_availability_vs_harm.*, fig_calibration_curve.*, LaTeX table.
Maps to manuscript Table II (main results) and the calibration claim (Thm 1).
"""
from __future__ import annotations
import sys
from pathlib import Path
import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from dnh.common import load_config, get_logger, sim_config_from_dict, dnh_config_from_dict, TABLES, FIGS, df_to_latex_table
from dnh.evaluation import run_multiseed, aggregate, paired_tests, build_streams, run_all_methods
from dnh.controller import DNHConfig
from dnh import viz

METRICS = ["availability_pct", "mttr_s", "harm_rate", "budget_burn_sev",
           "autonomy_rate", "false_escalation_rate"]


def main(config_path: str | None = None):
    cfg = load_config(config_path)
    log = get_logger("main", "main.log")
    seeds = cfg["seeds"]
    base = sim_config_from_dict(cfg)
    dnh_cfg = dnh_config_from_dict(cfg)
    alpha = dnh_cfg.alpha
    TABLES.mkdir(parents=True, exist_ok=True)

    log.info(f"Main experiment: {len(seeds)} seeds, n={base.n_incidents}, alpha={alpha}")
    df = run_multiseed("stationary", seeds, dnh_cfg, base, cfg["estimator_kind"])
    df.to_csv(TABLES / "main_raw.csv", index=False)

    agg = aggregate(df, METRICS)
    agg.to_csv(TABLES / "main_aggregate.csv", index=False)
    log.info("Aggregate (mean):\n" + agg[["method"] + [m + "_mean" for m in METRICS]].round(3).to_string(index=False))

    # significance tests vs DNH
    sig = pd.concat([paired_tests(df, m) for m in METRICS], ignore_index=True)
    sig.to_csv(TABLES / "main_significance.csv", index=False)

    # figures
    viz.fig_harm_bound(agg, alpha, FIGS)
    viz.fig_tradeoff(agg, FIGS)

    # calibration curve: realised harm vs target alpha
    alphas = cfg["sensitivity"]["alphas"]
    cal_mean, cal_ci = [], []
    for a in alphas:
        hr = []
        for s in seeds:
            tr, ca, te = build_streams("stationary", s, base)
            r = run_all_methods(tr, ca, te, DNHConfig(**{**cfg["controller"], "alpha": a}), seed=s,
                                estimator_kind=cfg["estimator_kind"])
            hr.append(r["DNH"]["harm_rate"])
        cal_mean.append(np.mean(hr))
        cal_ci.append(1.96 * np.std(hr, ddof=1) / np.sqrt(len(hr)))
    pd.DataFrame({"alpha": alphas, "realized_harm_mean": cal_mean,
                  "realized_harm_ci95": cal_ci}).to_csv(TABLES / "calibration_curve.csv", index=False)
    viz.fig_calibration_curve(alphas, cal_mean, cal_ci, FIGS)

    # LaTeX table for manuscript
    latex = df_to_latex_table(
        agg,
        cols={"availability_pct": "Avail.\\,(\\%)", "mttr_s": "MTTR\\,(s)",
              "harm_rate": "Harm rate", "budget_burn_sev": "Budget burn",
              "autonomy_rate": "Autonomy"},
        caption=f"Main results on the stationary regime (mean$\\pm$std over {len(seeds)} seeds). Target $\\alpha={alpha}$.",
        label="tab:main", alpha=alpha)
    (TABLES / "main_table.tex").write_text(latex)
    log.info("Wrote main_table.tex, figures, and CSVs.")
    return df, agg, sig


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else None)
