#!/usr/bin/env python3
"""Run every simulation experiment end-to-end and summarise outputs.

    python experiments/run_all.py [configs/default.yaml]

Produces all CSVs in results/tables/, all figures in results/figures/, and logs
in results/logs/. Reproducible from the config + fixed seeds.
"""
from __future__ import annotations
import sys, time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
import run_main, run_ablation, run_sensitivity, run_robustness  # noqa: E402  (same dir)
from dnh.common import get_logger


def main():
    cfg = sys.argv[1] if len(sys.argv) > 1 else None
    log = get_logger("run_all", "run_all.log")
    t0 = time.time()
    log.info("=== [1/3] main comparison ===")
    run_main.main(cfg)
    log.info("=== [2/3] ablation + mechanisms ===")
    run_ablation.main(cfg)
    log.info("=== [3/4] sensitivity / stress ===")
    run_sensitivity.main(cfg)
    log.info("=== [4/4] robustness + overhead ===")
    run_robustness.main(cfg)
    log.info(f"All experiments complete in {time.time()-t0:.0f}s. "
             f"See results/tables and results/figures.")


if __name__ == "__main__":
    main()
