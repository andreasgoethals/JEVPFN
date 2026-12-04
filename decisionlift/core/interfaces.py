"""The plug-in interfaces of DecisionLift.

A plug-in is ONE module that exposes one object satisfying the matching Protocol below:

    datasets/            DATASET     Dataset (with a DatasetMeta)
    models/decision/     MODEL       DecisionModel (optional capability: hidden_states)
    models/embedders/    EMBEDDER    Embedder (frozen)
    models/encoders/     ENCODER     LabelTrainedEncoder (fitted inside training partitions)
    models/predictors/   PREDICTOR   Predictor (structured inputs)
    models/native/       SYSTEM      NativeTextSystem (raw text end-to-end, B4)
    evaluations/{A,B,gates}/  EVALUATION  Evaluation

`decisionlift.core.registry` discovers them in these packages, in installed distributions'
`decisionlift.plugins` entry points and in include paths, so adding one never edits dispatch
code and never needs a fork. Every model component declares the uniform capability flags of
`decisionlift.core.capabilities` (`access`, `training`, optional `capabilities`), and
evaluations select components by those flags, never by name.
Metadata must equal what the stores already record (`extractors.yaml`, `embedding_models.yaml`,
predictor settings): the registry never renames a stored identity. `Executor` is the one
interface through which work reaches a hardware platform (`decisionlift.core.platform`).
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
    family: str  # Shared runtime family (`decisionlift/models/decision/_families.py`).
    provider: str  # Publisher organisation (display only).
    model: str  # Publisher model ID (extractors.yaml `model`).
    version: str  # Pinned revision (open weights) or release (API).
    resources: Resources
    access: str  # open_weight | api
    training: str  # zero_shot | label_trained
    # Optional: `capabilities` (e.g. {"hidden_states"}) with a `hidden_states` declaration;
    # a label-trained (adapted) decision model also defines `fit(dataset, fold)`.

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
class Embedder(Protocol):
    """A text embedder; zero-shot embedders' vectors are features or PCA inputs (B2).

    A label-trained embedder (`training: label_trained`) also defines `fit(dataset, fold)`
    and is planned in B3 instead.
    """

    name: str  # Encoder ID of the embedding stores (embedding_models.yaml key).
    model: str
    revision: str
    dimension: int
    access: str  # open_weight | api
    training: str  # zero_shot | label_trained


#: Before 4 December 2026 frozen embedders were called encoders (`registry.encoders()`).
Encoder = Embedder

#: Sources a label-trained encoder can adapt. An adapted decision model may instead live in
#: models/decision/ declaring `training: label_trained`; B3 selects both the same way.
ENCODER_SOURCES = ("embedder", "decision_model")


@runtime_checkable
class LabelTrainedEncoder(Protocol):
    """A text encoder fitted to dataset labels ONLY inside each outer training partition (B3).

    `source` names what is adapted: an `embedder` (TAR adapts E5-small-v2) or, once
    implemented, a `decision_model` (an adapted decision model; no implementation yet).
    `base` is the registered name of that embedder or decision model.
    """

    name: str  # Encoder ID of the representation stores.
    source: str  # embedder | decision_model
    base: str
    order: int
    access: str  # open_weight | api
    training: str  # zero_shot | label_trained

    def fit(self, dataset, fold, **options) -> Any:
        """Train on the outer TRAINING partition of `fold` only and save that fold's bundle."""

    def read_bundle(self, dataset, split, fold) -> Any:
        """Read a bundle bound to the exact training rows in this outer fold."""

    def control(self, estimator, dataset, split, bundles, arm) -> Any:
        """Provide the fold-specific features to the downstream predictor."""

    def representation(self, arm, cfg) -> dict:
        """Describe the scientific feature recipe saved with the predictions."""

    def validate_dataset(self, dataset) -> dict:
        """Verify every fold and its PCA evidence for B0, returning the dataset receipt."""


@runtime_checkable
class NativeTextSystem(Protocol):
    """A whole-system reference that reads raw text and structured inputs end to end (B4)."""

    name: str  # model_id of prediction stores.
    family: str  # always "text"
    categories: str | None
    cpu_only: bool
    access: str  # open_weight | api
    training: str  # zero_shot | label_trained

    def build(self, task: str, settings: dict, encoder, n_train: int) -> Any:
        """The unfitted publisher estimator; imports optional packages only here."""


@runtime_checkable
class Predictor(Protocol):
    name: str  # model_id of prediction stores.
    family: str  # main (structured inputs) | text (raw text end-to-end)
    categories: str | None  # dtype | strings | None: how categorical columns reach it.
    cpu_only: bool
    access: str  # open_weight | api
    training: str  # zero_shot | label_trained

    def build(self, task: str, settings: dict, encoder, n_train: int) -> Any:
        """The unfitted publisher estimator; imports optional packages only here."""


# -- datasets ------------------------------------------------------------------------------
TASK_TYPES = ("binary_classification", "multiclass_classification", "regression")


@dataclass(frozen=True)
class ClassMeaning:
    """One ORIGINAL class value (typed, never renamed) and its sourced meaning."""

    value: Any
    description: str


@dataclass(frozen=True)
class DatasetMeta:
    """Everything a framework user needs to know about a dataset before loading it.

    `classes` keep the original vocabulary in its stored order with sourced meanings (empty
    for regression, and for a catalogued dataset without reviewed semantics). `licence` is
    None until the licence has been verified at the pinned source. `selected` marks
    membership of the default suite; a catalogued but unselected dataset stays loadable for
    descriptive audits.
    """

    name: str  # Dataset ID used by every store (e.g. BIN_TEXT_FAKE_JOB_POSTING).
    display_name: str
    collection: str
    source: str  # Canonical source reference (repository or archive slug).
    revision: str  # Pinned source revision (archive version / commit).
    task_type: str  # binary_classification | multiclass_classification | regression
    target: str
    text_columns: tuple[str, ...]
    classes: tuple[ClassMeaning, ...] = ()
    licence: str | None = None
    split_protocol: str = "shared_outer_folds"
    selected: bool = True


@runtime_checkable
class Dataset(Protocol):
    meta: DatasetMeta
    order: int

    def load(self, *, allow_download: bool = False) -> Any:
        """The pinned, verified dataset (frame, task metadata, source identity)."""


# -- evaluations ---------------------------------------------------------------------------
@runtime_checkable
class Evaluation(Protocol):
    """One experiment or gate: a name used literally as phase ID, config, output and notebook.

    `requires` lists the registry kinds it consumes (`datasets`, `decision`, `embedders`,
    `encoders`, `predictors`, `native`), derived from capability selections; `components()`
    lists the matching registered components; `version()` is the declared config version that
    enters every run identity.
    """

    name: str
    group: str  # A | B | gates
    title: str
    requires: tuple[str, ...]

    def version(self) -> int: ...

    def components(self) -> dict[str, list[str]]: ...


# -- execution -----------------------------------------------------------------------------
@runtime_checkable
class Executor(Protocol):
    """Runs one command with declared resources; returns an identifier of the submitted work."""

    name: str

    def submit(self, command: list[str], *, resources: dict | None = None,
               dependencies: list[str] | None = None) -> str: ...
