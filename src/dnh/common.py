"""Shared utilities: config loading, logging, paths, LaTeX table emission."""
from __future__ import annotations
from pathlib import Path
import logging
import yaml
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
RESULTS = ROOT / "results"
TABLES = RESULTS / "tables"
FIGS = RESULTS / "figures"
LOGS = RESULTS / "logs"


def load_config(path: str | Path | None = None) -> dict:
    path = Path(path) if path else ROOT / "configs" / "default.yaml"
    with open(path) as f:
        return yaml.safe_load(f)


def get_logger(name: str, logfile: str | None = None) -> logging.Logger:
    logger = logging.getLogger(name)
    if logger.handlers:
        return logger
    logger.setLevel(logging.INFO)
    fmt = logging.Formatter("%(asctime)s | %(levelname)s | %(message)s", "%H:%M:%S")
    sh = logging.StreamHandler()
    sh.setFormatter(fmt)
    logger.addHandler(sh)
    if logfile:
        LOGS.mkdir(parents=True, exist_ok=True)
        fh = logging.FileHandler(LOGS / logfile, mode="w")
        fh.setFormatter(fmt)
        logger.addHandler(fh)
    return logger


def sim_config_from_dict(d: dict, **overrides):
    from .simulator import SimConfig
    cfg = SimConfig(**d["simulator"])
    for k, v in overrides.items():
        setattr(cfg, k, v)
    return cfg


def dnh_config_from_dict(d: dict, **overrides):
    from .controller import DNHConfig
    cfg = DNHConfig(**d["controller"])
    for k, v in overrides.items():
        setattr(cfg, k, v)
    return cfg


def df_to_latex_table(agg: pd.DataFrame, cols: dict[str, str], caption: str,
                      label: str, alpha: float | None = None) -> str:
    """Render an aggregate table as a booktabs LaTeX table (mean +/- std)."""
    from .viz import LABELS
    header = " & ".join(["Method"] + list(cols.values())) + " \\\\"
    lines = ["\\begin{table}[t]", "\\centering", "\\footnotesize",
             "\\setlength{\\tabcolsep}{4pt}", "\\renewcommand{\\arraystretch}{1.2}",
             f"\\caption{{{caption}}}", f"\\label{{{label}}}",
             "\\begin{tabular}{@{}l" + "c" * len(cols) + "@{}}", "\\toprule", header,
             "\\midrule"]
    for _, r in agg.iterrows():
        cells = [LABELS.get(r["method"], r["method"])]
        for key in cols:
            mean = r[f"{key}_mean"]
            sd = r.get(f"{key}_std", 0.0)
            cells.append(f"{mean:.3f}$\\pm${sd:.3f}")
        lines.append(" & ".join(cells) + " \\\\")
    lines += ["\\bottomrule", "\\end{tabular}", "\\end{table}"]
    return "\n".join(lines)
