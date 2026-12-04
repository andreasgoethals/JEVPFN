"""CatBoost gradient-boosted trees (CPU)."""

from __future__ import annotations

import importlib

from decisionlift.models.predictors._spec import PredictorPlugin, common


def build(task, settings, encoder, n_train):
    classification, suffix, seed, device, params = common(task, settings)
    cls = getattr(importlib.import_module("catboost"), "CatBoost" + suffix)
    return cls(
        random_seed=seed,
        task_type="CPU",
        thread_count=settings["threads"],
        cat_features=encoder.categorical_,
        verbose=False,
        allow_writing_files=False,
        **params,
    )


PREDICTOR = PredictorPlugin(
    name="catboost",
    family="main",
    categories="strings",
    cpu_only=True,
    order=1,
    builder=build,
)
