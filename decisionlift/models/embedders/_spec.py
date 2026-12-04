"""The frozen-embedder plug-in record shared by the modules in `decisionlift/models/embedders/`."""

from __future__ import annotations

from dataclasses import dataclass
from typing import ClassVar


@dataclass(frozen=True)
class EmbedderPlugin:
    """A frozen text embedder; the embedding settings stay in `embedding_models.yaml`.

    The plug-in names the encoder and its pinned checkpoint; the conformance tests require
    these fields to equal the configuration the embedding stores were built from.
    """

    name: str
    model: str
    revision: str
    dimension: int
    pooling: str
    order: int
    #: Capability flags (`decisionlift.core.capabilities`): local weights, no label training.
    access: ClassVar[str] = "open_weight"
    training: ClassVar[str] = "zero_shot"


#: Name before 4 December 2026.
EncoderPlugin = EmbedderPlugin
