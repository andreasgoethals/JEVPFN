# Frozen MulTaBench sources

The directory named `3bb95079a6146ed35d45187e98bcad5b063273a1` holds the exact upstream files used to establish the first DecisionLift dataset catalogue. The Python files are reference material for inspecting metadata and are never imported. The CSV contains benchmark-level metadata. The per-dataset modules record the sources, hashes, task definitions and selected text columns. [Dataset registry](../)

Keep new dataset implementations in `decisionlift/datasets/` and raw data under `data/raw/`. The immutable reference files are excluded from package discovery, formatting and linting.
