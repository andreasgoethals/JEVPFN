"""TabSTAR v1.1: raw text and structured inputs, end-to-end."""

from __future__ import annotations

import importlib

from decisionlift.models.predictors._spec import PredictorPlugin, common


def build(task, settings, encoder, n_train):
    classification, suffix, seed, device, params = common(task, settings)
    from uuid import uuid4

    from decisionlift.core.utils import paths
    from decisionlift.evaluations.common.predictors import _verify_assets
    from decisionlift.models.predictors.checkpoint_paths import model_checkpoint_argument
    if settings.get("repositories"):
        from decisionlift.models.native.tabstar_assets import verified_settings

        repository, assets = verified_settings(settings, task)
        settings = {**settings, "pretrain_dataset_or_path": repository, "assets": assets}
    _verify_assets(settings)
    cls = getattr(importlib.import_module("tabstar.tabstarv1p1_model"), "TabSTARv1p1" + suffix)
    if not settings.get("pretrain_dataset_or_path"):
        raise ValueError("TabSTAR needs its reviewed staged checkpoint identity")
    return cls(
        device=device,
        random_state=seed,
        keep_model=False,  # Loaded adapters survive; transient epoch checkpoints are removed.
        pretrain_dataset_or_path=(settings["pretrain_dataset_or_path"]
            if settings.get("repositories") else
            model_checkpoint_argument(settings["pretrain_dataset_or_path"])),
        output_dir=str(
            paths.results_dir(
                "tabstar_training",
                uuid4().hex,
                phase=settings.get("output_phase", "B4"),
            )
        ),
        **params,
    )


SYSTEM = PredictorPlugin(
    name="tabstar",
    family="text",
    categories=None,
    cpu_only=False,
    order=8,
    builder=build,
)
