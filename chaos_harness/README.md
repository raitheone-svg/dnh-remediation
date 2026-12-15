# Chaos fault-injection harness (systems-level validation)

This harness runs the **full systems-level validation** from Section IV of the
manuscript on a live Kubernetes cluster with Chaos Mesh fault injection. It is
provided as runnable code; it was **not executed in the cloud workspace** used
to produce `results/` (that environment has no Docker/Kubernetes/GPU and no live
LLM agent). The decision-layer reliability guarantees are validated in
simulation under `experiments/`; this harness is for reproducing the end-to-end
MTTR/availability-in-a-real-cluster numbers on your own infrastructure.

> Status of numbers produced here: **not yet run.** Cells in the manuscript that
> depend on a live cluster remain `[TO FILL]` until you execute this harness.

## Prerequisites
- Docker, `kind` (or a real cluster) + `kubectl`, `helm`, Python 3.10+
- An LLM endpoint for the agent (set `OPENAI_API_KEY` or point `agent_executor.py`
  at your own model/gateway). Do **not** commit keys.

## Steps
```bash
bash kind-cluster.sh            # 1. create local cluster
bash install_testbed.sh         # 2. deploy Online Boutique + Chaos Mesh + Prometheus
python agent_executor.py --help # 3. run the closed-loop controller against faults
kubectl apply -f faults/        # (used by the runner to inject faults)
```

The `agent_executor.py` reuses the *same* `dnh` controller package from `src/`,
so the admission gate, RCPS threshold, blast cap, budget coupling, and drift
detector are identical to the simulation experiments — only the incident source
(real cluster telemetry) and the action executor (`kubectl`) differ.

## Mapping to the paper
- Faults in `faults/` correspond to the fault families in Sec. IV-A
  (pod kill, CPU/memory stress, network latency/partition, dependency outage).
- Metrics (availability, MTTR, harm rate, budget burn) are computed by the same
  `dnh.metrics` module against measured downtimes.
