"""Datasets: ONE module per dataset, each exporting `DATASET` (a `core.interfaces.Dataset`).

`multabench.py` is the shared MulTaBench loader (catalogue-level pins and the loading code);
`support/` holds descriptive audits and preparation tools; `upstream/` the frozen source
snapshot. Adding a dataset is adding a file; `core.registry.datasets()` discovers it.
"""
