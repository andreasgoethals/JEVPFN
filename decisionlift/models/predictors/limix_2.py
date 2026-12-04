"""LiMiX 2 tabular foundation model (training-only preprocessing)."""

from __future__ import annotations

import importlib

from decisionlift.models.predictors._spec import PredictorPlugin, common


def build(task, settings, encoder, n_train):
    classification, suffix, seed, device, params = common(task, settings)
    from decisionlift.evaluations.common.predictors import _checkpoint, _limix_config
    from decisionlift.models.predictors.checkpoint_paths import checkpoint_path, verified_sha256
    from decisionlift.models.predictors.limix_preprocessing import TrainOnlyLimiX

    predictor = importlib.import_module("inference.predictor").LimiXPredictor
    pin = settings.get("inference_configs", {}).get(task)
    if not isinstance(pin, dict) or not pin.get("path") or not pin.get("sha256"):
        raise ValueError("Select and hash the publisher's V2 no-retrieval inference config")
    config_path = checkpoint_path(pin["path"])
    if not config_path.is_file() or verified_sha256(config_path) != pin["sha256"]:
        raise ValueError("LimiX inference config differs from its reviewed SHA256")
    params.setdefault("preprocess_num_jobs", settings["threads"])
    return TrainOnlyLimiX(
        predictor(
            device=importlib.import_module("torch").device(device),
            model_path=_checkpoint(settings, task),
            inference_config=_limix_config(config_path),
            seed=seed,
            categorical_features_indices=[
                encoder.columns_.index(c) for c in encoder.categorical_
            ],
            use_data_cache=False,
            **params,
        )
    )


PREDICTOR = PredictorPlugin(
    name="limix_2",
    family="main",
    categories=None,
    cpu_only=False,
    order=4,
    builder=build,
)
