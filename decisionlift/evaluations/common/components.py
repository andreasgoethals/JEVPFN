"""The representation components an evaluation plans over, selected by capability.

Evaluations never name components. B2 plans every zero-shot embedder; B3 plans every
label-trained representation component (encoder, embedder or decision model declaring
`training: label_trained`), fitted inside each outer training partition through `fit`; B1
reads zero-shot decision models (`design.decision_providers`). A future hidden-state wrapper
registered as an embedder enters B2, and a LoRA/head-adapted decision model enters B3, without
editing evaluation code. With the release registries the plan equals the one the reviewed
configs list (`embedding_models.yaml`, `config/B/B3.yaml` `encoders`), so every recorded
identity is kept.
"""

from __future__ import annotations

from decisionlift.core import registry

#: The reference representation of the decision + embedding / decision + label-trained arms.
COMBINATION = {"pca_scope": "per_column", "pca_components": 32}
#: Kinds whose plug-ins can be label-trained text representations (B3), in planning order.
LABEL_TRAINED_KINDS = ("encoders", "embedders", "decision")


def embedders() -> list[str]:
    """Every zero-shot embedder, in declared order (B2, B3 probes, B0 contracts)."""
    return list(registry.select("embedders", training="zero_shot"))


def label_trained_encoders() -> list[str]:
    """Every label-trained representation component, in declared order (B3)."""
    return list(registry.select(*LABEL_TRAINED_KINDS, training="label_trained"))


def label_trained_encoder(name: str):
    """The plug-in that fits, reads and applies one label-trained component's fold bundles."""
    return registry.component(name, *LABEL_TRAINED_KINDS)
