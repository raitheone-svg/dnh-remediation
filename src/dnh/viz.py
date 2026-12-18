"""
Publication-quality figures (PNG + PDF) for the DNH experiments.

Every figure has a title, labelled axes with units, a legend where applicable,
and consistent styling. Figures are written to results/figures/ as both
high-resolution PNG (300 dpi) and vector PDF.
"""
from __future__ import annotations
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

# Colorblind-friendly palette (Okabe-Ito)
PALETTE = {
    "B1_passive": "#999999", "B2_unguarded": "#D55E00", "B3_static": "#0072B2",
    "B4_filter": "#56B4E9", "B5_human": "#009E73", "DNH": "#CC79A7",
}
LABELS = {
    "B1_passive": "B1 Passive", "B2_unguarded": "B2 Unguarded", "B3_static": "B3 Static",
    "B4_filter": "B4 Filter", "B5_human": "B5 Human", "DNH": "DNH (ours)",
}
plt.rcParams.update({
    "figure.dpi": 120, "font.size": 11, "axes.grid": True,
    "grid.alpha": 0.3, "axes.axisbelow": True, "savefig.bbox": "tight",
})


def _save(fig, outdir: Path, name: str):
    outdir = Path(outdir)
    outdir.mkdir(parents=True, exist_ok=True)
    fig.savefig(outdir / f"{name}.png", dpi=300)
    fig.savefig(outdir / f"{name}.pdf")
    plt.close(fig)


def fig_harm_bound(agg, alpha, outdir, name="fig_harm_rate_vs_alpha"):
    methods = agg["method"].tolist()
    means = agg["harm_rate_mean"].to_numpy()
    cis = agg["harm_rate_ci95"].to_numpy()
    colors = [PALETTE[m] for m in methods]
    fig, ax = plt.subplots(figsize=(6.4, 4.0))
    ax.bar([LABELS[m] for m in methods], means, yerr=cis, capsize=4,
           color=colors, edgecolor="black", linewidth=0.6)
    ax.axhline(alpha, color="red", ls="--", lw=1.5, label=f"target ceiling $\\alpha={alpha}$")
    ax.set_ylabel("Realised harm rate")
    ax.set_title("Harm rate by method (stationary regime)")
    ax.legend()
    plt.setp(ax.get_xticklabels(), rotation=20, ha="right")
    _save(fig, outdir, name)


def fig_tradeoff(agg, outdir, name="fig_availability_vs_harm"):
    fig, ax = plt.subplots(figsize=(6.0, 4.4))
    for _, r in agg.iterrows():
        m = r["method"]
        ax.errorbar(r["harm_rate_mean"], r["availability_pct_mean"],
                    xerr=r["harm_rate_ci95"], yerr=r["availability_pct_ci95"],
                    fmt="o", ms=9, color=PALETTE[m], label=LABELS[m],
                    capsize=3, ecolor="gray")
    ax.set_xlabel("Realised harm rate  (lower is safer)")
    ax.set_ylabel("Availability (%)")
    ax.set_title("Safety–availability trade-off")
    ax.legend(fontsize=9, loc="lower right")
    _save(fig, outdir, name)


def fig_calibration_curve(alphas, realized_mean, realized_ci, outdir,
                          name="fig_calibration_curve"):
    fig, ax = plt.subplots(figsize=(5.6, 4.6))
    a = np.asarray(alphas)
    ax.plot(a, a, "k--", lw=1.2, label="$y=x$ (bound is tight)")
    ax.fill_between(a, 0, a, color="green", alpha=0.06)
    ax.errorbar(a, realized_mean, yerr=realized_ci, fmt="o-", color=PALETTE["DNH"],
                capsize=3, label="DNH realised harm")
    ax.set_xlabel("Target harm ceiling $\\alpha$")
    ax.set_ylabel("Realised harm rate")
    ax.set_title("Calibration: realised harm vs target $\\alpha$")
    ax.text(0.97, 0.06, "shaded: guarantee satisfied",
            transform=ax.transAxes, ha="right", fontsize=9, color="darkgreen")
    ax.legend(loc="upper left")
    _save(fig, outdir, name)


def fig_ablation(labels, harm_means, harm_cis, alpha, outdir, name="fig_ablation_drift"):
    fig, ax = plt.subplots(figsize=(6.6, 4.0))
    x = np.arange(len(labels))
    colors = ["#CC79A7" if "Full" in l else "#D55E00" for l in labels]
    ax.bar(x, harm_means, yerr=harm_cis, capsize=4, color=colors,
           edgecolor="black", linewidth=0.6)
    ax.axhline(alpha, color="red", ls="--", lw=1.5, label=f"ceiling $\\alpha={alpha}$")
    ax.set_xticks(x)
    ax.set_xticklabels(labels, rotation=18, ha="right")
    ax.set_ylabel("Realised harm rate (drift regime)")
    ax.set_title("Ablation under cascade drift")
    ax.legend()
    _save(fig, outdir, name)


def fig_ablation_grouped(labels, harm_stat, harm_drift, ci_stat, ci_drift,
                         alpha, outdir, name="fig_ablation"):
    fig, ax = plt.subplots(figsize=(7.0, 4.2))
    x = np.arange(len(labels))
    w = 0.38
    ax.bar(x - w/2, harm_stat, w, yerr=ci_stat, capsize=3, label="stationary",
           color="#0072B2", edgecolor="black", linewidth=0.5)
    ax.bar(x + w/2, harm_drift, w, yerr=ci_drift, capsize=3, label="drift",
           color="#D55E00", edgecolor="black", linewidth=0.5)
    ax.axhline(alpha, color="red", ls="--", lw=1.5, label=f"ceiling $\\alpha={alpha}$")
    ax.set_xticks(x)
    ax.set_xticklabels(labels, rotation=18, ha="right")
    ax.set_ylabel("Realised harm rate")
    ax.set_title("Component ablation across regimes")
    ax.legend(fontsize=9)
    _save(fig, outdir, name)


def fig_robustness(configs, harm_mean, harm_ci, alpha, outdir, name="fig_robustness"):
    fig, ax = plt.subplots(figsize=(7.0, 4.0))
    x = np.arange(len(configs))
    ax.bar(x, harm_mean, yerr=harm_ci, capsize=3, color="#CC79A7",
           edgecolor="black", linewidth=0.5)
    ax.axhline(alpha, color="red", ls="--", lw=1.5, label=f"ceiling $\\alpha={alpha}$")
    ax.set_xticks(x)
    ax.set_xticklabels(configs, rotation=25, ha="right")
    ax.set_ylabel("Realised harm rate")
    ax.set_title("Robustness to harm-model misspecification")
    ax.legend()
    _save(fig, outdir, name)


def fig_sensitivity(x, y_mean, y_ci, xlabel, title, outdir, name,
                    hline=None, hlabel=None, logx=False):
    fig, ax = plt.subplots(figsize=(5.8, 4.2))
    ax.errorbar(x, y_mean, yerr=y_ci, fmt="o-", color=PALETTE["DNH"], capsize=3)
    if hline is not None:
        ax.axhline(hline, color="red", ls="--", lw=1.3, label=hlabel)
        ax.legend()
    if logx:
        ax.set_xscale("log")
    ax.set_xlabel(xlabel)
    ax.set_ylabel("Realised harm rate")
    ax.set_title(title)
    _save(fig, outdir, name)


def fig_budget_trace(incidents, budget, alpha_t, outdir, name="fig_budget_progressive_autonomy"):
    fig, ax1 = plt.subplots(figsize=(6.6, 4.0))
    ax1.plot(incidents, budget, color="#0072B2", label="remaining budget $b_t$ (s)")
    ax1.set_xlabel("Incident index")
    ax1.set_ylabel("Remaining error budget (s)", color="#0072B2")
    ax1.tick_params(axis="y", labelcolor="#0072B2")
    ax2 = ax1.twinx()
    ax2.plot(incidents, alpha_t, color="#CC79A7", label="effective $\\alpha_t$")
    ax2.set_ylabel("Effective harm level $\\alpha_t$", color="#CC79A7")
    ax2.tick_params(axis="y", labelcolor="#CC79A7")
    ax2.grid(False)
    ax1.set_title("Progressive autonomy: $\\alpha_t$ tightens as budget depletes")
    _save(fig, outdir, name)


def fig_martingale(mart, suspended, outdir, name="fig_drift_martingale"):
    fig, ax = plt.subplots(figsize=(6.6, 4.0))
    idx = np.arange(len(mart))
    ax.semilogy(idx, np.maximum(mart, 1e-3), color="#D55E00", label="drift martingale $M_t$")
    thr = None
    if np.any(suspended):
        thr = int(np.argmax(suspended))
        ax.axvline(thr, color="black", ls=":", lw=1.3, label=f"autonomy suspended @ {thr}")
    ax.set_xlabel("Incident index")
    ax.set_ylabel("$M_t$ (log scale)")
    ax.set_title("Conformal drift detector under cascade shift")
    ax.legend()
    _save(fig, outdir, name)
