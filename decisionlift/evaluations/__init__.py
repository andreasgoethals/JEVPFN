"""Evaluations: A (what decision probabilities capture), B (predictive utility), gates.

Each experiment module exports `EVALUATION` (a `core.interfaces.Evaluation`), discovered by
`core.registry.evaluations()`. `A` and `B` never import each other; both build on `common`.
"""
