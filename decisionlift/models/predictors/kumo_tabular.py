"""Kumo tabular foundation model."""

from __future__ import annotations

from decisionlift.models.predictors._spec import PredictorPlugin, common


def build(task, settings, encoder, n_train):
    classification, suffix, seed, device, params = common(task, settings)
    from decisionlift.evaluations.common.predictors import KumoBackend
    return KumoBackend(task, settings, encoder.categorical_)


PREDICTOR = PredictorPlugin(
    name="kumo_tabular",
    family="main",
    categories=None,
    cpu_only=False,
    order=5,
    builder=build,
)
