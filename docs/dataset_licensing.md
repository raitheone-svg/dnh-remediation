# Datasets, data provenance, and licensing

## Summary
The experiments in `results/` are driven by a **synthetic, operationally
grounded incident-stream simulator** (`src/dnh/simulator.py`). No real
operational, customer, banking, or personally identifiable data is used. This is
the honest and reproducible way to validate the *decision-layer* reliability
guarantees (Theorems 1–2, Corollary 1, Proposition 1), which concern the
controller's intervention decisions rather than the systems-level behaviour of a
specific cluster.

We deliberately **distinguish real open data from synthetic experimental data**
(as required by the research protocol):

| Component | Nature | Source / License |
|---|---|---|
| Incident contexts, harm labels, counterfactual downtimes | **Synthetic** (grounded in SRE characteristics) | generated locally; see `simulator.py` and `docs/experimental_design.md` |
| Microservice benchmark (systems harness) | Real, **open source** | Google Online Boutique / DeathStarBench — Apache-2.0 |
| Fault injection (systems harness) | Real, **open source** | Chaos Mesh (CNCF) — Apache-2.0 |
| Optional real metrics for the harm estimator | Real, **open** | Server Machine Dataset (SMD), from the OmniAnomaly release — open for research |

## Why synthetic is appropriate here
The manuscript's harm label requires a **counterfactual**: the downtime an action
*would* cause versus a safe default on the *same* incident. No public dataset
contains that counterfactual, because it requires executing two mutually
exclusive actions on the same failure. The simulator supplies the counterfactual
exactly and transparently; the systems harness (`chaos_harness/`) is the route to
measuring it empirically via twin-replica execution on a live cluster.

## Optional real data: SMD
The Server Machine Dataset (multivariate server telemetry with labeled anomalous
intervals) can be used to make the context-feature distributions realistic for a
"real-data-grounded" sensitivity variant. It is distributed with the OmniAnomaly
project for research use. If you use it:
- download it into `data/raw/` yourself (it is **not redistributed** in this repo),
- record the exact release/commit you used,
- note that even with SMD features, the **harm/counterfactual labels remain
  synthetic**, because SMD does not contain remediation-action outcomes.

## Attribution requirements
If you run the systems harness or use SMD, cite the respective projects (Online
Boutique, DeathStarBench, Chaos Mesh, OmniAnomaly/SMD) per their licenses. All
are permissive (Apache-2.0 / open research) and compatible with this repo's MIT
license. This repository bundles **no third-party data**, so there are no
redistribution obligations attached to the code release itself.
