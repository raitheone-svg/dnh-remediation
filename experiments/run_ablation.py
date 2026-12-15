#!/usr/bin/env python3
"""
Ablation + mechanism experiments.
  (A) Component ablation under cascade drift: Full DNH vs removing calibration,
      blast cap, budget coupling, drift suspension. Maps to manuscript Table III.
  (B) Progressive-autonomy / budget-coupling trace (Thm 2, Eq. 12).
  (C) Drift-martingale trace (Proposition 1).
"""
from __future__ import annotations
import sys
from pathlib import Path
import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from dnh.common import load_config, get_logger, sim_config_from_dict, TABLES, FIGS, df_to_latex_table
from dnh.evaluation import build_streams, run_all_methods
from dnh.controller import DNHConfig, run_dnh
from dnh.estimator import train_estimator
from dnh import viz

ABLATIONS = {
    "Full DNH": {},
    "-- calibration": {"use_calibration": False},
    "-- blast cap": {"use_blast_cap": False},
    "-- drift suspension": {"use_drift_suspension": False},
}


def main(config_path: str | None = None):
    cfg = load_config(config_path)
    log = get_logger("ablation", "ablation.log")
    seeds = cfg["seeds"]
    base = sim_config_from_dict(cfg)
    alpha = cfg["controller"]["alpha"]
    TABLES.mkdir(parents=True, exist_ok=True)

    # ---------- (A) ablation on BOTH regimes (each component binds somewhere) ----------
    rows = []
    for name, override in ABLATIONS.items():
        ov = {k: v for k, v in override.items() if not k.startswith("_")}
        for scen in ("stationary", "drift"):
            for s in seeds:
                tr, ca, te = build_streams(scen, s, base)
                dnh_cfg = DNHConfig(**{**cfg["controller"], **ov})
                r = run_all_methods(tr, ca, te, dnh_cfg, seed=s, estimator_kind=cfg["estimator_kind"])
                m = r["DNH"]
                rows.append({"variant": name, "scenario": scen, "seed": s,
                             "harm_rate": m["harm_rate"], "budget_burn_sev": m["budget_burn_sev"],
                             "autonomy_rate": m["autonomy_rate"], "bound_held": m["bound_held"]})
    abl = pd.DataFrame(rows)
    abl.to_csv(TABLES / "ablation_raw.csv", index=False)

    def _agg(scen):
        g = abl[abl.scenario == scen]
        return g.groupby("variant", sort=False).agg(
            harm_mean=("harm_rate", "mean"), harm_std=("harm_rate", "std"),
            burn_mean=("budget_burn_sev", "mean"), autonomy_mean=("autonomy_rate", "mean"),
            bound_held_frac=("bound_held", "mean")).reset_index()

    stat, dft = _agg("stationary"), _agg("drift")
    summary = stat.merge(dft, on="variant", suffixes=("_stat", "_drift"))
    summary.to_csv(TABLES / "ablation_summary.csv", index=False)
    log.info("Ablation summary (stationary | drift harm):\n" +
             summary[["variant", "harm_mean_stat", "harm_mean_drift",
                      "burn_mean_stat", "bound_held_frac_drift"]].round(3).to_string(index=False))

    # figure: harm by variant in both regimes (grouped)
    viz.fig_ablation_grouped(summary["variant"].tolist(),
                             summary["harm_mean_stat"].to_numpy(),
                             summary["harm_mean_drift"].to_numpy(),
                             (summary["harm_std_stat"]/np.sqrt(len(seeds))*1.96).to_numpy(),
                             (summary["harm_std_drift"]/np.sqrt(len(seeds))*1.96).to_numpy(),
                             alpha, FIGS)

    # LaTeX ablation table (both regimes)
    header = "Variant & Harm (stat.) & Harm (drift) & Burn (stat.) & Held (drift) \\\\"
    lines = ["\\begin{table}[t]", "\\centering", "\\footnotesize", "\\setlength{\\tabcolsep}{4pt}",
             "\\renewcommand{\\arraystretch}{1.2}",
             "\\caption{Component ablation (mean over seeds). Harm rates in the stationary and drift regimes; target $\\alpha=%.2f$.}" % alpha,
             "\\label{tab:abl}", "\\begin{tabular}{@{}lcccc@{}}", "\\toprule", header, "\\midrule"]
    for _, r in summary.iterrows():
        held = f"{int(round(r['bound_held_frac_drift']*100))}\\%"
        lines.append(f"{r['variant']} & {r['harm_mean_stat']:.3f} & {r['harm_mean_drift']:.3f} & "
                     f"{r['burn_mean_stat']:.1f} & {held} \\\\")
    lines += ["\\bottomrule", "\\end{tabular}", "\\end{table}"]
    (TABLES / "ablation_table.tex").write_text("\n".join(lines))

    # ---------- (B) budget-coupling / progressive-autonomy trace ----------
    # Scarce budget so alpha_t visibly tightens as budget depletes.
    tr, ca, te = build_streams("stationary", 0, base)
    est = train_estimator(tr.X, tr.harmful.astype(int), kind=cfg["estimator_kind"], seed=0)
    scarce = DNHConfig(**{**cfg["controller"], "use_budget_coupling": True, "beta_budget": 0.08})
    res = run_dnh(te, est, ca, scarce, seed=0)
    idx = np.arange(len(te))
    pd.DataFrame({"incident": idx, "budget_s": res.budget_trace,
                  "alpha_t": res.alpha_trace}).to_csv(TABLES / "budget_trace.csv", index=False)
    viz.fig_budget_trace(idx, res.budget_trace, res.alpha_trace, FIGS)
    log.info(f"Budget coupling: alpha_t range [{res.alpha_trace.min():.3f}, {res.alpha_trace.max():.3f}]")

    # ---------- (C) drift martingale trace ----------
    tr, ca, te = build_streams("drift", 0, base)
    est = train_estimator(tr.X, tr.harmful.astype(int), kind=cfg["estimator_kind"], seed=0)
    res = run_dnh(te, est, ca, DNHConfig(**cfg["controller"]), seed=0)
    pd.DataFrame({"incident": np.arange(len(te)), "martingale": res.martingale,
                  "suspended": res.suspended.astype(int)}).to_csv(TABLES / "martingale_trace.csv", index=False)
    viz.fig_martingale(res.martingale, res.suspended, FIGS)
    log.info("Wrote ablation tables, budget trace, martingale trace, and figures.")
    return summary


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else None)
