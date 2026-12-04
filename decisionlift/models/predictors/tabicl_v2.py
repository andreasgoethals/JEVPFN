"""TabICL v2 in-context tabular foundation model."""

from __future__ import annotations

import importlib

from decisionlift.models.predictors._spec import PredictorPlugin, common


def build(task, settings, encoder, n_train):
    classification, suffix, seed, device, params = common(task, settings)
    from decisionlift.evaluations.common.predictors import _checkpoint
    cls = getattr(importlib.import_module("tabicl"), "TabICL" + suffix)
    if classification:
        params.setdefault("support_many_classes", True)
    return cls(
        model_path=_checkpoint(settings, task),
        allow_auto_download=False,
        device=device,
        random_state=seed,
        n_jobs=settings["threads"],
        **params,
    )


PREDICTOR = PredictorPlugin(
    name="tabicl_v2",
    family="main",
    categories="dtype",
    cpu_only=False,
    order=3,
    builder=build,
)
