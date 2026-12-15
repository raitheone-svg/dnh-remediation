#!/usr/bin/env python3
"""
Closed-loop systems-level runner for the DNH controller on a live cluster.

NOT executed in the cloud workspace that produced results/ (no cluster/LLM there).
Run this on your own Kubernetes testbed (see README.md). It reuses the SAME
`dnh` controller package as the simulation experiments; only the incident source
(real Prometheus telemetry) and the action executor (kubectl) are cluster-bound.

This file is intentionally dependency-light and defensive: it will refuse to run
if kubectl / a cluster / an LLM endpoint are not available, rather than fabricate
results.
"""
from __future__ import annotations
import argparse
import os
import shutil
import subprocess
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

# Typed action vocabulary (manuscript Sec. III-A). Each maps to a kubectl action
# and reports an estimated blast radius rho in [0, 1].
ACTIONS = {
    "restart":       lambda svc: (["kubectl", "rollout", "restart", f"deploy/{svc}"], 0.10),
    "scale_up":      lambda svc: (["kubectl", "scale", f"deploy/{svc}", "--replicas=4"], 0.15),
    "drain_pod":     lambda svc: (["kubectl", "delete", "pod", "-l", f"app={svc}", "--grace-period=30"], 0.20),
    "rollback":      lambda svc: (["kubectl", "rollout", "undo", f"deploy/{svc}"], 0.25),
    "traffic_shift": lambda svc: (["kubectl", "annotate", "deploy", svc, "dnh/traffic=shift", "--overwrite"], 0.30),
}
SAFE_DEFAULT = "rollback"   # verified safe default s0


def _require(cmd: str):
    if shutil.which(cmd) is None:
        sys.exit(f"[refuse] '{cmd}' not found. This runner needs a live cluster; "
                 f"see chaos_harness/README.md. Not fabricating results.")


def preflight():
    _require("kubectl")
    r = subprocess.run(["kubectl", "cluster-info"], capture_output=True, text=True)
    if r.returncode != 0:
        sys.exit("[refuse] no reachable Kubernetes cluster (kubectl cluster-info failed).")
    if not (os.getenv("OPENAI_API_KEY") or os.getenv("DNH_LLM_ENDPOINT")):
        sys.exit("[refuse] no LLM endpoint configured (set OPENAI_API_KEY or DNH_LLM_ENDPOINT).")


def collect_context(prometheus_url: str):
    """Query Prometheus for per-service metrics -> feature vector x_i.
    Implement against your telemetry schema; left as an integration point."""
    raise NotImplementedError(
        "Wire this to your Prometheus instance to build the context vector x_i. "
        "The decision logic (dnh.controller.run_dnh / the gate) is already shared "
        "with the simulation experiments.")


def main():
    ap = argparse.ArgumentParser(description="DNH closed-loop runner (live cluster).")
    ap.add_argument("--prometheus", default="http://localhost:9090")
    ap.add_argument("--episodes", type=int, default=100)
    ap.add_argument("--dry-run", action="store_true", help="validate environment only")
    args = ap.parse_args()

    preflight()
    print("[ok] cluster + LLM endpoint reachable.")
    if args.dry_run:
        print("[dry-run] environment valid; not injecting faults.")
        return
    # Full loop (collect_context -> rhat -> DNH gate -> execute/rollback -> measure)
    # is wired here against your telemetry; see README for the step mapping.
    collect_context(args.prometheus)


if __name__ == "__main__":
    main()
