"""
Experiment orchestration: scenarios, splits, multi-seed runs, and statistics.

Split protocol (leakage-safe, manuscript Sec. IV-B):
  * train / calibration / test are DISJOINT streams drawn with different seeds.
  * the estimator is fit on train only; the scaler is fit inside the estimator
    on train only; RCPS uses the calibration stream only; all metrics are on the
    held-out test stream.
"""
from __future__ import annotations

from dataclasses import dataclass, replace
from typing import Callable
import numpy as np
import pandas as pd
from scipy import stats

from .simulator import SimConfig, generate_stream, IncidentStream
from .estimator import train_estimator
from .controller import DNHConfig, run_dnh
from . import baselines as B
from .metrics import compute_metrics


# ---------------------------------------------------------------------------
# Scenario builders: produce (train, calib, test) stream triples.
# ---------------------------------------------------------------------------
def build_streams(scenario: str, seed: int, base: SimConfig) -> tuple[IncidentStream, IncidentStream, IncidentStream]:
    """Return disjoint (train, calib, test) streams for a scenario."""
    if scenario == "stationary":
        train = generate_stream(replace(base, seed=1000 + seed))
        calib = generate_stream(replace(base, seed=2000 + seed))
        test = generate_stream(replace(base, seed=3000 + seed))
        return train, calib, test

    if scenario == "drift":
        # Calibration drawn from a near-normal regime; test contains a large,
        # unseen cascade/drift burst (non-exchangeable shift) mid-stream.
        calm = replace(base, cascade_fraction=0.05, cascade_harm_boost=1.0)
        train = generate_stream(replace(calm, seed=1000 + seed))
        calib = generate_stream(replace(calm, seed=2000 + seed))
        drifted = replace(base, cascade_fraction=0.45, cascade_harm_boost=2.2,
                          cascade_drift_shift=2.2, seed=3000 + seed)
        test = generate_stream(drifted)
        return train, calib, test

    raise ValueError(f"unknown scenario: {scenario}")


# ---------------------------------------------------------------------------
# Single run: all methods on one (train, calib, test) triple.
# ---------------------------------------------------------------------------
def run_all_methods(train: IncidentStream, calib: IncidentStream, test: IncidentStream,
                    dnh_cfg: DNHConfig, seed: int,
                    estimator_kind: str = "gbdt") -> dict:
    est = train_estimator(train.X, train.harmful.astype(int), kind=estimator_kind, seed=seed)

    results = {}
    # Baselines
    for dec in (B.passive(test), B.unguarded_agent(test),
                B.static_runbook(test), B.filter_wrapper(test, est),
                B.human_in_loop(test, seed=seed)):
        m = compute_metrics(test, dec["execute"], dec.get("passive"),
                            extra_delay=dec.get("extra_delay"), alpha=dnh_cfg.alpha)
        results[dec["name"]] = m

    # Proposed DNH controller
    dnh = run_dnh(test, est, calib, dnh_cfg, seed=seed)
    m = compute_metrics(test, dnh.execute, alpha=dnh_cfg.alpha)
    m["suspended_frac"] = float(np.mean(dnh.suspended))
    m["lambda_hat"] = dnh.lambda_hat0
    results["DNH"] = m
    results["_dnh_obj"] = dnh  # keep traces for figures
    return results


# ---------------------------------------------------------------------------
# Multi-seed experiment.
# ---------------------------------------------------------------------------
METHOD_ORDER = ["B1_passive", "B2_unguarded", "B3_static", "B4_filter", "B5_human", "DNH"]


def run_multiseed(scenario: str, seeds: list[int], dnh_cfg: DNHConfig,
                  base: SimConfig, estimator_kind: str = "gbdt") -> pd.DataFrame:
    rows = []
    for s in seeds:
        train, calib, test = build_streams(scenario, s, base)
        res = run_all_methods(train, calib, test, dnh_cfg, seed=s,
                              estimator_kind=estimator_kind)
        for method in METHOD_ORDER:
            m = res[method]
            row = {"scenario": scenario, "seed": s, "method": method}
            row.update({k: v for k, v in m.items() if not k.startswith("_")})
            rows.append(row)
    return pd.DataFrame(rows)


def aggregate(df: pd.DataFrame, metrics: list[str]) -> pd.DataFrame:
    """Mean, std, and 95% CI half-width across seeds, per method."""
    recs = []
    for method, g in df.groupby("method", sort=False):
        rec = {"method": method, "n_seeds": len(g)}
        for mt in metrics:
            vals = g[mt].to_numpy(dtype=float)
            mean = float(np.mean(vals))
            sd = float(np.std(vals, ddof=1)) if len(vals) > 1 else 0.0
            ci = 1.96 * sd / np.sqrt(len(vals)) if len(vals) > 1 else 0.0
            rec[f"{mt}_mean"] = mean
            rec[f"{mt}_std"] = sd
            rec[f"{mt}_ci95"] = ci
        recs.append(rec)
    out = pd.DataFrame(recs).set_index("method").reindex(METHOD_ORDER).reset_index()
    return out


def paired_tests(df: pd.DataFrame, metric: str, reference: str = "DNH") -> pd.DataFrame:
    """Wilcoxon signed-rank of `reference` vs each other method on `metric`,
    with Holm-Bonferroni correction across the comparison family."""
    piv = df.pivot(index="seed", columns="method", values=metric)
    others = [m for m in METHOD_ORDER if m != reference and m in piv.columns]
    raw = []
    for m in others:
        a = piv[reference].to_numpy(float)
        b = piv[m].to_numpy(float)
        diff = a - b
        if np.allclose(diff, 0):
            pval, stat = 1.0, 0.0
        else:
            try:
                stat, pval = stats.wilcoxon(a, b)
            except ValueError:
                stat, pval = np.nan, 1.0
        raw.append({"metric": metric, "reference": reference, "vs": m,
                    "median_diff": float(np.median(diff)), "stat": float(stat),
                    "p_raw": float(pval)})
    # Holm correction
    raw.sort(key=lambda r: r["p_raw"])
    k = len(raw)
    prev = 0.0
    for i, r in enumerate(raw):
        adj = min(1.0, (k - i) * r["p_raw"])
        adj = max(adj, prev)  # enforce monotonicity
        r["p_holm"] = adj
        prev = adj
    return pd.DataFrame(raw)
