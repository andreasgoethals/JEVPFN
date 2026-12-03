"""LightGBM gradient-boosted trees (CPU)."""

from __future__ import annotations

from src.models.predictors._spec import PredictorPlugin, common


def build(task, settings, encoder, n_train):
    classification, suffix, seed, device, params = common(task, settings)
    from src.benchmark.utility.predictors import LightGBMBackend
    return LightGBMBackend(task, settings, params)


PREDICTOR = PredictorPlugin(
    name="lightgbm",
    family="main",
    categories="dtype",
    cpu_only=True,
    order=7,
    builder=build,
)
