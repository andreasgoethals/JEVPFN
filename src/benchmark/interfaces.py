"""The three plug-in interfaces of the benchmark: decision models, encoders and predictors.

A plug-in is one module under `src/models/{decision,encoders,predictors}/` that exposes one
object (`MODEL`, `ENCODER` or `PREDICTOR`) satisfying the matching Protocol below;
`src.benchmark.registry` discovers them, so adding a model never edits dispatch code.
Metadata must equal what the stores already record (`extractors.yaml`, `embedding_models.yaml`,
predictor settings): the registry never renames a stored identity.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Protocol, runtime_checkable

KINDS = ("open_weight", "api")
PREDICTOR_FAMILIES = ("main", "text")
CATEGORY_INPUTS = ("dtype", "strings", None)


@dataclass(frozen=True)
class Resources:
    """What one decision model needs from the executor; never a scientific setting.

    `cpus`: CPU cores per GPU job (large checkpoints need 14). `torch`: the reviewed PyTorch
    release of its runtime. `max_batch`: largest verified multi-input batch (1 = no batch
    adapter). `gpu`: the accelerator class, None for API models.
    """

    gpu: str | None = "b200"
    cpus: int = 4
    torch: str | None = "2.12.1"
    max_batch: int = 1

    @property
    def large(self) -> bool:
        return self.cpus > 4


@dataclass
class Loaded:
    """A decision model loaded on the allocated device.

    `model` is the publisher runtime; `settings` are the extra `request_configuration` fields
    recorded with every response; `decode` and `request_class` serve runtimes that need them.
    """

    model: Any
    settings: dict = field(default_factory=dict)
    decode: Any = None
    request_class: Any = None


@runtime_checkable
class DecisionModel(Protocol):
    name: str  # Store key: provider ID in extractors.yaml, response stores and features.
    kind: str  # open_weight | api
    family: str  # Shared runtime family (`src/models/decision/_families.py`).
    provider: str  # Publisher organisation (display only).
    model: str  # Publisher model ID (extractors.yaml `model`).
    version: str  # Pinned revision (open weights) or release (API).
    resources: Resources

    def counter(self) -> Any:
        """The exact offline token counter whose identity the token audits recorded."""

    def asset_urls(self) -> dict[str, str]:
        """Pinned tokenizer/source assets (never weights)."""

    def stage_tokenizer(self) -> None:
        """Stage the pinned tokenizer/source assets; loads no weights."""

    def load(self, folder, counter, candidate: dict, torch) -> Loaded:
        """Load verified weights from `folder` on the allocated GPU."""

    def predict(self, client, payload: dict, question: dict) -> dict:
        """One label-free request -> the publisher response (`answers`, `usage`, ...).

        `client` holds what `load` returned (`client.model`, `client.decode`, ...).
        """

    def predict_many(self, client, payloads: list, questions: list, counts: list) -> list[dict]:
        """A verified batch; only called when `resources.max_batch > 1`."""


@runtime_checkable
class Encoder(Protocol):
    name: str  # Encoder ID of the embedding stores (embedding_models.yaml key).
    model: str
    revision: str
    dimension: int


@runtime_checkable
class Predictor(Protocol):
    name: str  # model_id of prediction stores.
    family: str  # main (structured inputs) | text (raw text end-to-end)
    categories: str | None  # dtype | strings | None: how categorical columns reach it.
    cpu_only: bool

    def build(self, task: str, settings: dict, encoder, n_train: int) -> Any:
        """The unfitted publisher estimator; imports optional packages only here."""
