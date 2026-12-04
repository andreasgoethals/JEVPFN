"""AutoGluon multimodal: raw text and structured inputs."""

from __future__ import annotations

from decisionlift.models.predictors._spec import PredictorPlugin, common


def build(task, settings, encoder, n_train):
    classification, suffix, seed, device, params = common(task, settings)
    from decisionlift.evaluations.common.predictors import _verify_assets
    _verify_assets(settings)
    from decisionlift.models.native.ag_mm_backend import AutoMMBackend

    return AutoMMBackend(task, settings, encoder)


SYSTEM = PredictorPlugin(
    name="ag_mm",
    family="text",
    categories=None,
    cpu_only=False,
    order=10,
    builder=build,
)
