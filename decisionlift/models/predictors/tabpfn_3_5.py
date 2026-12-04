"""TabPFN v3.5 in-context tabular foundation model."""

from __future__ import annotations

import importlib

from decisionlift.models.predictors._spec import PredictorPlugin, common


def build(task, settings, encoder, n_train):
    classification, suffix, seed, device, params = common(task, settings)
    from decisionlift.evaluations.common.predictors import _checkpoint
    cls = getattr(importlib.import_module("tabpfn"), "TabPFN" + suffix)
    version = importlib.import_module("tabpfn.constants").ModelVersion.V3_5
    # Publisher docs: declare categorical positions; `category` dtype also counts as declared.
    params.setdefault(
        "categorical_features_indices",
        [encoder.columns_.index(c) for c in encoder.categorical_],
    )
    return cls.create_default_for_version(
        version,
        model_path=_checkpoint(settings, task),
        device=device,
        random_state=seed,
        n_preprocessing_jobs=settings["threads"],
        inference_config={"TRANSFORM_TEXT": False},
        **params,
    )


PREDICTOR = PredictorPlugin(
    name="tabpfn_3_5",
    family="main",
    categories="dtype",
    cpu_only=False,
    order=2,
    builder=build,
)
