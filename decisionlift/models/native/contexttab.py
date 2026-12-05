"""ConTextTab (SAP RPT OSS): raw text and structured inputs."""

from __future__ import annotations

import importlib
from pathlib import PurePosixPath

from decisionlift.models.predictors._spec import PredictorPlugin, common


def build(task, settings, encoder, n_train):
    classification, suffix, seed, device, params = common(task, settings)
    from decisionlift.evaluations.common.predictors import _verify_assets
    _verify_assets(settings)
    cls = getattr(importlib.import_module("sap_rpt_oss"), "SAP_RPT_OSS_" + suffix)
    if not settings.get("checkpoint_filename"):
        raise ValueError("ConTextTab needs its staged checkpoint filename")
    # The publisher passes this argument to hf_hub_download(filename=...). Its
    # offline cache, snapshot and main revision are all covered by the asset pins.
    checkpoint = PurePosixPath(settings["checkpoint_filename"].replace("\\", "/")).name
    # The default bagging=8/max_context_size=8192 silently samples. Override both.
    # Large full contexts are an unvalidated resource requirement, never a row cap.
    model = cls(
        checkpoint=checkpoint,
        bagging=1,
        max_context_size=n_train,
        **params,
    )
    model.seed = seed
    model.tokenizer.random_seed = seed
    return model


SYSTEM = PredictorPlugin(
    name="contexttab",
    family="text",
    categories=None,
    cpu_only=False,
    order=9,
    builder=build,
)
