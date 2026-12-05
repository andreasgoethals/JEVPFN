"""DecisionLift: an extensible evaluation framework for decision models as tabular text features.

A decision model reads a text field and answers a fixed, label-free question about the
prediction task; its answer probabilities become table columns. DecisionLift measures what
those numbers capture (evaluations A), when they improve held-out prediction (evaluations B)
and qualifies every component first (gates).

    core/         interfaces, registry/discovery, versions/provenance, shared utilities
    datasets/     one file per dataset (`DATASET`)
    models/       decision/, embedders/, encoders/, predictors/, native/ (one file per model)
    features/     questions, decision requests, per-dataset SQLite stores, extraction, PCA
    evaluations/  A/ (A1-A3), B/ (B1-B6), gates/ (0, A0, B0), common/ (shared protocol)
    results/      score-record schema
    reporting/    style, FigureSaver, generic figures, notebook runner
    platform/     executors: local and vsc/
    suites/       named, pinned suites (YAML)

`core` imports nothing else in the package; `tests/test_import_boundaries.py` enforces the
dependency rules. Nothing here imports `study` (the DecisionLift paper).
"""
