"""Uniform capability flags: evaluations select components by capability, never by name.

Every model component (decision model, embedder, label-trained encoder, predictor, native
system) declares in its metadata:

    access     open_weight | api            where it runs (local weights or a hosted API)
    training   zero_shot | label_trained    whether it is fitted on dataset labels
    capabilities  optional extras, e.g. {"hidden_states"}

A `label_trained` representation component (decision model, embedder or encoder) exposes
`fit(dataset, fold)`: it is trained on the outer training partition of that fold only, and the
evaluations call it inside each outer training partition, exactly as TAR is fitted. Predictors
and native systems are always label-trained through `build(...)`.

Selection (`select`) is therefore data: B1 takes the zero-shot decision models, B2 every
zero-shot embedder (a future wrapper that turns a decision model declaring `hidden_states`
into an embedder appears there), B3 every label-trained representation component (TAR now; a
LoRA/head-adapted decision model declaring `training: label_trained` appears automatically).

`hidden_states` (decision models): the model can expose internal representations of a
decision request. No release decision model declares it and no extraction implements it; the
slot exists so hidden-state studies (now DecisionSubtext) can be added without code changes.
"""

from __future__ import annotations

from dataclasses import dataclass

ACCESS = ("open_weight", "api")
TRAINING = ("zero_shot", "label_trained")
#: Optional capability name -> plug-in kinds that may declare it.
CAPABILITIES = {"hidden_states": ("decision",)}
#: Kinds whose plug-ins must declare `access` and `training`.
FLAGGED_KINDS = ("decision", "embedder", "encoder", "predictor", "native")
#: Kinds whose label-trained plug-ins are representations fitted through `fit(dataset, fold)`.
REPRESENTATION_KINDS = ("decision", "embedder", "encoder")
LAYER_SELECTIONS = ("all", "last", "explicit")
TOKEN_SELECTIONS = ("last", "answer_slot", "all")
POOLINGS = ("none", "mean", "attention_mask_mean")


@dataclass(frozen=True)
class HiddenStates:
    """What a decision model would expose: which layers, which token positions, which pooling.

    `layers`: `all`, `last`, or `explicit` with `indices`. `token`: the request position read
    (`last` input token, the `answer_slot`, or `all`). `pooling` over the selected tokens.
    `dimension` is the hidden size of one layer.
    """

    layers: str
    token: str
    pooling: str
    dimension: int
    indices: tuple[int, ...] = ()

    def __post_init__(self):
        if self.layers not in LAYER_SELECTIONS or self.token not in TOKEN_SELECTIONS:
            raise ValueError("Unknown hidden-state layer or token selection")
        if self.pooling not in POOLINGS or self.dimension < 1:
            raise ValueError("Unknown hidden-state pooling or invalid dimension")
        if (self.layers == "explicit") != bool(self.indices):
            raise ValueError("Explicit layers need indices; other selections take none")


def declared(plugin) -> frozenset[str]:
    """The optional capabilities a plug-in declares (empty when it declares none)."""
    return frozenset(getattr(plugin, "capabilities", None) or ())


def flags(plugin) -> dict:
    """`{"access", "training", "hidden_states"}` of one plug-in (None when undeclared)."""
    return {"access": getattr(plugin, "access", None), "training": getattr(plugin, "training", None),
            "hidden_states": "hidden_states" in declared(plugin)}


def matches(plugin, **wanted) -> bool:
    """Whether a plug-in has every requested flag value (`training="zero_shot"`, ...)."""
    found = flags(plugin)
    return all(found.get(name) == value for name, value in wanted.items())


def validate(plugin, kind: str) -> list[str]:
    """Problems with a plug-in's capability declarations (empty when consistent)."""
    name = getattr(plugin, "name", repr(plugin))
    problems = []
    if kind in FLAGGED_KINDS:
        if getattr(plugin, "access", None) not in ACCESS:
            problems.append(f"{name}: access must be one of {ACCESS}")
        if getattr(plugin, "training", None) not in TRAINING:
            problems.append(f"{name}: training must be one of {TRAINING}")
        if kind in REPRESENTATION_KINDS and getattr(plugin, "training", None) == "label_trained":
            for method in ("fit", "read_bundle", "control", "representation", "validate_dataset"):
                if not callable(getattr(plugin, method, None)):
                    problems.append(f"{name}: a label-trained component needs {method}()")
        if kind == "encoder" and getattr(plugin, "training", None) != "label_trained":
            problems.append(f"{name}: encoders are label-trained (zero-shot ones are embedders)")
    for capability in sorted(declared(plugin)):
        if capability not in CAPABILITIES:
            problems.append(f"{name}: unknown capability {capability!r}")
        elif kind not in CAPABILITIES[capability]:
            problems.append(f"{name}: capability {capability!r} is not available to {kind}")
    if "hidden_states" in declared(plugin) and not isinstance(getattr(plugin, "hidden_states", None), HiddenStates):
        problems.append(f"{name}: declares hidden_states without a HiddenStates declaration")
    return problems
