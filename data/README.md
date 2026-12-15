# data/

This directory is intentionally almost empty. The simulation experiments require
**no external data** — the incident stream is generated in-process by
`src/dnh/simulator.py` (see `docs/dataset_licensing.md`).

- `raw/` — put optional real datasets here (e.g., SMD) if you run the
  real-data-grounded sensitivity variant. **Not committed** (see `.gitignore`).
  Record the exact release/commit you downloaded.
- `processed/` — any cached, preprocessed artifacts you choose to materialize.

No confidential, customer, production, or personally identifiable data is used or
should be placed here.
