"""Conformance of the plug-in models (`decisionlift.core.interfaces`) and their discovery.

Every discovered decision model, encoder and predictor implements its interface, names are
unique, and metadata equals the configuration the stores were built from. A toy model in a
new file is discovered and dispatched without editing any dispatch code.
"""

from __future__ import annotations

import textwrap
from contextlib import nullcontext
from types import SimpleNamespace

import pytest

from decisionlift.core import interfaces, registry
from decisionlift.core.utils.config import load_yaml
from decisionlift.core.utils.serialization import canonical_json
from decisionlift.features import catalog
from decisionlift.features.questions.provider import QUESTION_ID
from decisionlift.features.questions.requests import IntendedRequest


def test_every_decision_model_implements_the_interface_and_matches_its_candidate():
    models = registry.decision_models()
    candidates = load_yaml("extractors")["candidates"]
    assert set(models) == set(candidates)
    for name, model in models.items():
        assert isinstance(model, interfaces.DecisionModel), name
        assert model.name == name and model.kind in interfaces.KINDS
        assert model.model == candidates[name]["model"], name
        pinned = candidates[name].get("revision") or candidates[name].get("version")
        assert model.version == pinned, name
        assert isinstance(model.resources, interfaces.Resources)
        if model.kind == "api":
            assert model.resources.gpu is None
        else:
            assert candidates[name]["delivery"] == "self_hosted" and model.resources.gpu == "b200"
            assert 1 <= model.resources.max_batch <= 8


def test_the_catalogue_is_derived_from_the_open_weight_plug_ins():
    assert catalog.SELF_HOSTED == (
        "liquid", "strands", "perplexity", "cloudflare", "intern", "h2o", "sii", "kev",
        "decision3", "nimble", "liquid_lfm3", "glide", "mammoth", "drex_max", "knowline", "sieve")
    assert catalog.ADDED == ("h2o", "sii", "kev", "decision3", "nimble")
    assert {n: m.version for n, m in registry.decision_models("open_weight").items()} == catalog.PINS
    assert "jev" not in catalog.SELF_HOSTED and registry.decision_model("jev").kind == "api"


def test_declared_resources_reproduce_the_former_provider_sets():
    models = registry.decision_models("open_weight")
    assert {n for n, m in models.items() if m.resources.large} == {
        "perplexity", "sii", "kev", "decision3", "glide", "mammoth", "drex_max", "knowline", "sieve"}
    assert {n for n, m in models.items() if m.resources.torch == "2.14.0"} == {
        "perplexity", "glide", "mammoth", "drex_max", "knowline", "sieve"}
    assert {n for n, m in models.items() if m.resources.max_batch > 1} == {"cloudflare", "perplexity", "glide"}


def test_every_embedder_matches_the_embedding_configuration():
    configured = load_yaml("feature_creation/embedding_models")["models"]
    found = registry.embedders()
    assert list(found) == list(configured)
    for name, encoder in found.items():
        assert isinstance(encoder, interfaces.Embedder)
        cfg = configured[name]
        assert (encoder.model, encoder.revision, encoder.dimension, encoder.pooling) == (
            cfg["model"], cfg["revision"], cfg["dimensions"], cfg["pooling"])


def test_every_predictor_implements_the_interface_and_the_derived_groups():
    from decisionlift.evaluations.common import predictors

    found = registry.predictors()
    for name, predictor in found.items():
        assert isinstance(predictor, interfaces.Predictor), name
        assert predictor.family in interfaces.PREDICTOR_FAMILIES
        assert predictor.categories in interfaces.CATEGORY_INPUTS
    assert predictors.MAIN_MODELS == (
        "catboost", "tabpfn_3_5", "tabicl_v2", "limix_2", "kumo_tabular", "linear", "lightgbm")
    assert predictors.TEXT_MODELS == ("tabstar", "contexttab", "ag_mm")
    assert set(predictors.CPU_ONLY_MODELS) == {"catboost", "linear", "lightgbm"}
    assert set(predictors.CATEGORY_DTYPE_MODELS) == {"tabpfn_3_5", "tabicl_v2", "lightgbm"}
    assert set(predictors.STRING_CATEGORY_MODELS) == {"linear", "catboost"}
    # Exactly the predictors whose settings B1 declares (the prediction stores' model_id).
    assert set(load_yaml("B1/models")["models"]) == set(found)


def test_unknown_plug_ins_are_refused():
    with pytest.raises(ValueError, match="Unknown decision model"):
        registry.decision_model("absent")
    with pytest.raises(ValueError, match="Unknown predictor"):
        registry.predictor("absent")


TOY = '''
from decisionlift.core.interfaces import Loaded, Resources
from decisionlift.features.questions.provider import QUESTION_ID
from decisionlift.models.decision._families import DecisionPlugin


class Counter:
    limit = 100
    identity = {"counter_id": "toy"}

    def __call__(self, payload):
        return len(payload["state"]["text"]["t"])


class Toy(DecisionPlugin):
    def counter(self):
        return Counter()

    def asset_urls(self):
        return {}

    def stage_tokenizer(self):
        return None

    def load(self, folder, counter, candidate, torch):
        return Loaded(model=None, settings={"toy": True})

    def predict(self, client, payload, question):
        n = len(payload["state"]["text"]["t"])
        return {"answers": {QUESTION_ID: {"type": "noul", "noul": 0.25}},
                "usage": {"input_tokens": n, "output_tokens": 0}}


MODEL = Toy(name="toy", model="toy/model", version="0" * 40, provider="Fixture", order=99,
            resources=Resources(max_batch=2))
'''


@pytest.fixture
def toy_model(tmp_path, monkeypatch):
    import decisionlift.models.decision as package

    folder = tmp_path / "plugins"
    folder.mkdir()
    (folder / "toy.py").write_text(textwrap.dedent(TOY), encoding="utf-8")
    monkeypatch.setattr(package, "__path__", [*package.__path__, str(folder)])
    registry.refresh()
    yield registry.decision_model("toy")
    registry.refresh()


def test_a_toy_model_in_a_new_file_is_discovered_and_dispatched(toy_model):
    from decisionlift.features.extraction.self_hosted import SelfHostedClient, batch_size_for

    assert isinstance(toy_model, interfaces.DecisionModel)
    assert list(registry.decision_models())[-1] == "toy"
    counter = catalog.ExactCounter("toy")
    assert counter.identity == {"counter_id": "toy"} and catalog.asset_urls("toy") == {}
    settings = {"provider": "toy", "model": "toy/model", "version": "0" * 40,
                "api_mapping_version": "toy-self-hosted-v1",
                "request_configuration": {"batch_size": 1}}
    request = IntendedRequest(
        canonical_json({"state": {"text": {"t": "abc"}},
                        "question": {"kind": "binary_probability", "text": "Supported?"}}),
        canonical_json(settings), canonical_json({"dataset_id": "fixture"}))
    client = object.__new__(SelfHostedClient)
    client.provider, client.settings, client.counter = "toy", settings, counter
    client.torch = SimpleNamespace(inference_mode=nullcontext, cuda=SimpleNamespace(synchronize=lambda: None))
    response = client.evaluate(request)
    assert response["answers"][QUESTION_ID] == {"type": "noul", "noul": 0.25}
    assert response["usage"]["input_tokens"] == 3
    with pytest.raises(ValueError, match="batch"):
        toy_model.predict_many(client, [], [], [])
    assert callable(batch_size_for)


def test_feature_set_and_a2_study_registries_reproduce_the_recorded_names():
    from decisionlift.evaluations.A import robustness
    from decisionlift.evaluations.common import features as f

    # Names are store keys: the configured registry must reproduce the historical literals.
    assert f.MAIN_FEATURE_SETS == ("non_text", "non_text_plus_joint", "non_text_plus_per_column",
                                   "non_text_plus_both", "non_text_plus_frozen_e5")
    assert f.MAIN_FEATURE_SETS[:4] == f.DECISION_FEATURE_SETS
    assert f.EMBEDDING_FEATURE_SETS == f.MAIN_FEATURE_SETS[4:] == (f.EMBEDDING_BASELINE,)
    assert f.PROVIDER_INDEPENDENT_SETS == ("non_text", f.EMBEDDING_BASELINE, f.STRUCTURED_ONLY)
    assert f.TAR_FEATURE_SETS == (f.TAR, f.TAR_PLUS_DECISION) == ("non_text_plus_tar", "non_text_plus_tar_plus_both")
    assert f.GROUP_B_FEATURE_SETS == (f.DECISION_PLUS_EMBEDDING, f.SUPERVISED_PROBE,
                                      f.PER_COLUMN_WITHOUT_ONE, f.STRUCTURED_ONLY, f.TAR_PLUS_DECISION)
    assert f.NATIVE_FEATURE_SETS == ("original_features",)
    assert list(robustness.a2_studies()) == ["replay", "wording", "field_order", "option_order"]
    assert robustness.A2_FACTORS == {"wording": ("paraphrase_1", "paraphrase_2", "paraphrase_3"),
                                     "field_order": ("field_order",), "option_order": ("option_order",)}
