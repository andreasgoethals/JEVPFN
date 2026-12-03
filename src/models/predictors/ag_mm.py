"""AutoGluon multimodal: raw text and structured inputs."""

from __future__ import annotations

from src.models.predictors._spec import PredictorPlugin, common


def build(task, settings, encoder, n_train):
    classification, suffix, seed, device, params = common(task, settings)
    from src.benchmark.utility.predictors import _verify_assets
    _verify_assets(settings)
    from src.models.predictors.ag_mm_backend import AutoMMBackend

    return AutoMMBackend(task, settings, encoder)


PREDICTOR = PredictorPlugin(
    name="ag_mm",
    family="text",
    categories=None,
    cpu_only=False,
    order=10,
    builder=build,
)
