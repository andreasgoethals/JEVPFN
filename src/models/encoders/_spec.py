"""The frozen-encoder plug-in record shared by the modules in `src/models/encoders/`."""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class EncoderPlugin:
    """A frozen text encoder; the embedding settings stay in `embedding_models.yaml`.

    The plug-in names the encoder and its pinned checkpoint; the conformance tests require
    these fields to equal the configuration the embedding stores were built from.
    """

    name: str
    model: str
    revision: str
    dimension: int
    pooling: str
    order: int
