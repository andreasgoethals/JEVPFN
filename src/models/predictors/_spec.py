"""The predictor plug-in record shared by every module in `src/models/predictors/`."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from typing import Any


@dataclass(frozen=True)
class PredictorPlugin:
    """One predictor: metadata plus its builder (`build(task, settings, encoder, n_train)`).

    `family`: main (structured inputs, the seven fixed predictors) or text (raw text,
    end-to-end). `categories`: how categorical columns reach it, `dtype` (pandas category,
    training-fold vocabulary) or `strings` (typed JSON); None for text systems.
    """

    name: str
    family: str
    categories: str | None
    cpu_only: bool
    order: int
    builder: Callable[..., Any]

    def build(self, task, settings, encoder, n_train):
        return self.builder(task, settings, encoder, n_train)


def common(task, settings):
    """`(classification, suffix, seed, device, params)` exactly as every builder reads them."""
    import copy

    classification = task != "regression"
    suffix = "Classifier" if classification else "Regressor"
    return classification, suffix, settings["seed"], settings["device"], copy.deepcopy(settings.get("parameters", {}))
