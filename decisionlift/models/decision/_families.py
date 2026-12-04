"""Shared runtime families of the decision-model plug-ins (one module per model imports one).

Each family turns the identical publisher calls of the former `SelfHostedClient` branches
into the `decisionlift.core.interfaces.DecisionModel` methods. The runtimes themselves stay in
`decisionlift/models/decision/runtimes/` with their declared implementation identities, so recorded
counter IDs, settings and response identities are unchanged.
"""

from __future__ import annotations

import inspect
import sys
from dataclasses import dataclass, field
from pathlib import Path
from typing import ClassVar

from decisionlift.core.interfaces import Loaded, Resources
from decisionlift.core.utils import paths
from decisionlift.core.utils.serialization import canonical_json, file_sha256
from decisionlift.features.questions.provider import QUESTION_ID

#: Large checkpoints: 14 CPU cores per GPU job (formerly the `LARGE` provider sets).
LARGE = Resources(cpus=14)
#: The newer PyTorch release of the Blackwell-era runtimes (formerly in runtime_profiles).
NEW_TORCH = "2.14.0"


def _questions(payload, question):
    return {"state": payload["state"], "questions": {QUESTION_ID: question}}


@dataclass(frozen=True)
class DecisionPlugin:
    """Metadata shared by every decision model; families add the runtime calls."""

    name: str
    model: str
    version: str
    provider: str
    order: int
    resources: Resources = field(default_factory=Resources)
    kind: str = "open_weight"
    family: str = ""
    #: Capability flags (`decisionlift.core.capabilities`); class-level, so no recorded field
    #: of the plug-in changes. A label-trained (adapted) decision model overrides `training`.
    training: ClassVar[str] = "zero_shot"
    capabilities: ClassVar[frozenset] = frozenset()

    @property
    def access(self) -> str:
        """`open_weight` or `api` (the same value as `kind`)."""
        return self.kind

    def predict_many(self, client, payloads, questions, counts):
        raise ValueError(f"{self.name} has no verified multi-input batch adapter")


# ----------------------------------------------------------------- shared registry runtimes
@dataclass(frozen=True)
class _RegistryAssets(DecisionPlugin):
    """Counters and assets from the original registry (liquid, strands, perplexity, open, extended)."""

    def counter(self):
        from decisionlift.models.decision.runtimes import registry

        return registry.ExactCounter(self.name)

    def asset_urls(self):
        from decisionlift.models.decision.runtimes import registry

        return registry.asset_urls(self.name)

    def stage_tokenizer(self):
        from decisionlift.models.decision.runtimes import registry

        registry.stage_tokenizers([self.name])


@dataclass(frozen=True)
class Arena(DecisionPlugin):
    family: str = "arena"

    def counter(self):
        from decisionlift.models.decision.runtimes import arena

        return arena.Counter(self.name)

    def asset_urls(self):
        from decisionlift.models.decision.runtimes import arena

        return arena.asset_urls(self.name)

    def stage_tokenizer(self):
        from decisionlift.models.decision.runtimes import arena

        arena.stage_tokenizer(self.name)

    def load(self, folder, counter, candidate, torch):
        from decisionlift.models.decision.runtimes import arena

        return Loaded(arena.Runtime(self.name, folder, counter),
                      {"additional_runtime_sha256": arena.IMPLEMENTATION_SHA256})

    def predict(self, client, payload, question):
        return client.model.predict(_questions(payload, question))


@dataclass(frozen=True)
class Frontier(DecisionPlugin):
    family: str = "frontier"

    def counter(self):
        from decisionlift.models.decision.runtimes import frontier

        return frontier.Counter(self.name)

    def asset_urls(self):
        from decisionlift.models.decision.runtimes import frontier

        return frontier.asset_urls(self.name)

    def stage_tokenizer(self):
        from decisionlift.models.decision.runtimes import frontier

        frontier.stage_tokenizer(self.name)

    def load(self, folder, counter, candidate, torch):
        from decisionlift.models.decision.runtimes import frontier

        return Loaded(frontier.Runtime(self.name, folder, counter),
                      {"additional_runtime_sha256": frontier.IMPLEMENTATION_SHA256})

    def predict(self, client, payload, question):
        return client.model.predict(_questions(payload, question))


@dataclass(frozen=True)
class Glide(DecisionPlugin):
    family: str = "glide"

    def counter(self):
        from decisionlift.models.decision.runtimes import glide

        return glide.Counter()

    def asset_urls(self):
        from decisionlift.models.decision.runtimes import glide

        return glide.asset_urls()

    def stage_tokenizer(self):
        from decisionlift.models.decision.runtimes import glide

        glide.stage_tokenizer()

    def load(self, folder, counter, candidate, torch):
        from decisionlift.models.decision.runtimes import glide

        return Loaded(glide.Runtime(folder, counter), {
            "additional_runtime_sha256": glide.IMPLEMENTATION_SHA256,
            "native_midloop": glide.MIDLOOP,
            "score_readout": "mean_from_native_probabilities_preserving_modal_response",
        })

    def predict(self, client, payload, question):
        return client.model.predict(_questions(payload, question))

    def predict_many(self, client, payloads, questions, counts):
        return client.model.predict_many([_questions(p, q) for p, q in zip(payloads, questions)])


@dataclass(frozen=True)
class Extended(_RegistryAssets):
    """h2o, sii, kev, decision3, nimble: staged publisher code behind `ExtendedRuntime`."""

    family: str = "extended"

    def load(self, folder, counter, candidate, torch):
        from decisionlift.models.decision.runtimes import extended

        return Loaded(extended.ExtendedRuntime(self.name, folder, counter),
                      {"additional_runtime_sha256": extended.IMPLEMENTATION_SHA256})

    def predict(self, client, payload, question):
        return client.model.predict_payload(payload)


def _liquid_model(folder, torch):
    from transformers import AutoModel

    return (AutoModel.from_pretrained(str(folder), local_files_only=True, trust_remote_code=True,
                                      dtype=torch.bfloat16).to("cuda").eval())


@dataclass(frozen=True)
class Liquid(_RegistryAssets):
    """Liquid's native `system_one` runner with the publisher's default readout."""

    family: str = "liquid"

    def load(self, folder, counter, candidate, torch):
        return Loaded(_liquid_model(folder, torch))

    def predict(self, client, payload, question):
        return client.model.system_one(state=canonical_json(payload["state"]),
                                       questions={QUESTION_ID: question})


@dataclass(frozen=True)
class LiquidMean(Liquid):
    """Liquid's native runner with the expected-direction `mean` score readout."""

    def counter(self):
        from decisionlift.models.decision.runtimes import liquid_lfm3

        return liquid_lfm3.Counter()

    def asset_urls(self):
        from decisionlift.models.decision.runtimes import liquid_lfm3

        return liquid_lfm3.asset_urls()

    def stage_tokenizer(self):
        from decisionlift.models.decision.runtimes import liquid_lfm3

        liquid_lfm3.stage_tokenizer()

    def load(self, folder, counter, candidate, torch):
        return Loaded(_liquid_model(folder, torch), {"score_readout": "mean"})

    def predict(self, client, payload, question):
        return client.model.system_one(state=canonical_json(payload["state"]),
                                       questions={QUESTION_ID: question}, score_readout="mean")


@dataclass(frozen=True)
class Perplexity(_RegistryAssets):
    """The publisher's `autojev` scorer, checked against the audited renderer."""

    family: str = "perplexity"

    def load(self, folder, counter, candidate, torch):
        source = folder / "source" / "src"
        sys.path.insert(0, str(source))
        from autojev.model import DecisionModel, answer

        if Path(inspect.getfile(DecisionModel)).resolve() != (source / "autojev" / "model.py").resolve():
            raise ValueError("A different Perplexity runtime is already imported")
        if file_sha256(source / "autojev" / "model.py") != file_sha256(
            paths.tokenizer_dir(self.name) / "publisher_model.py"
        ):
            raise ValueError("Perplexity runtime differs from the audited renderer")
        return Loaded(DecisionModel(folder, device="cuda"), decode=answer)

    def predict(self, client, payload, question):
        row = {"state": canonical_json(payload["state"]), "question": question}
        runtime_count = client.model.prepare([row]).input_tokens
        probabilities = client.model.predict([row], batch_size=1)[0]
        return {
            "answers": {QUESTION_ID: client.decode(question, probabilities)},
            "usage": {"input_tokens": runtime_count, "output_tokens": 0},
            "raw_probabilities": probabilities,
        }

    def predict_many(self, client, payloads, questions, counts):
        rows = [{"state": canonical_json(p["state"]), "question": q} for p, q in zip(payloads, questions)]
        if client.model.prepare(rows).input_tokens != sum(counts):
            raise ValueError("Batch inference token count differs from audit")
        vectors = client.model.predict(rows, batch_size=len(rows))
        return [
            {
                "answers": {QUESTION_ID: client.decode(q, v)},
                "usage": {"input_tokens": n, "output_tokens": 0},
                "raw_probabilities": v,
            }
            for q, n, v in zip(questions, counts, vectors, strict=True)
        ]


@dataclass(frozen=True)
class Open(_RegistryAssets):
    """cloudflare and intern: pinned publisher modules behind `open.load_runtime`."""

    family: str = "open"

    def load(self, folder, counter, candidate, torch):
        from decisionlift.models.decision.runtimes import open as open_runtime

        return Loaded(open_runtime.load_runtime(self.name, folder, counter.limit),
                      {"additional_runtime_sha256": open_runtime.IMPLEMENTATION_SHA256})

    def predict(self, client, payload, question):
        return client.model.predict(_questions(payload, question))

    def predict_many(self, client, payloads, questions, counts):
        if self.resources.max_batch <= 1:
            return super().predict_many(client, payloads, questions, counts)
        return client.model.predict_many([_questions(p, q) for p, q in zip(payloads, questions)])


@dataclass(frozen=True)
class Strands(_RegistryAssets):
    """The installed, source-pinned Strands decider engine."""

    family: str = "strands"

    def load(self, folder, counter, candidate, torch):
        from strands_decider import infer, prompting
        from strands_decider.modeling import StrandsDeciderModel
        from strands_decider.schema import SystemOneRequest

        for module, name in ((infer, "infer.py"), (prompting, "prompting.py")):
            if file_sha256(Path(inspect.getfile(module))) != file_sha256(paths.tokenizer_dir(self.name) / name):
                raise ValueError("Installed Strands runtime differs from the pinned audited source")
        model = infer.SystemOneEngine(
            StrandsDeciderModel.load(str(folder)),
            infer.EngineConfig(device="cuda", strict_window=True, max_batch=1, model_name=candidate["model"]),
        )
        return Loaded(model, request_class=SystemOneRequest)

    def predict(self, client, payload, question):
        return client.model.evaluate(
            client.request_class(state=payload["state"], questions={QUESTION_ID: question})
        ).model_dump(mode="json")


# ------------------------------------------------------------------------------ API models
@dataclass(frozen=True)
class Hosted(DecisionPlugin):
    """An API decision model: requests go through `decisionlift.features.extraction.hosted`."""

    kind: str = "api"
    family: str = "hosted"
    resources: Resources = field(default_factory=lambda: Resources(gpu=None, cpus=1, torch=None))

    def counter(self):
        raise ValueError(f"{self.name}: the publisher tokenizer is not public; no exact counter")

    def asset_urls(self):
        return {}

    def stage_tokenizer(self):
        return None

    def load(self, folder, counter, candidate, torch):
        raise ValueError(f"{self.name} is an API model; use the hosted client")

    def predict(self, client, payload, question):
        raise ValueError(f"{self.name} is an API model; use the hosted client")
