"""Current extractor catalogue, derived from the decision-model plug-ins (`decisionlift.core.registry`).

Separate from the fingerprinted historical counters: extending the catalogue must not
invalidate completed token audits for older models. The historical registry and tokenizer
implementations remain byte-for-byte frozen; each plug-in delegates to the runtime whose
counter identity the audits recorded.
"""

from decisionlift.core import registry
from decisionlift.models.decision.runtimes import registry as historical_registry

_OPEN = registry.decision_models("open_weight")
#: Every self-hosted (open-weight) decision model, in the declared catalogue order.
SELF_HOSTED = tuple(_OPEN)
#: Models served by `ExtendedRuntime`, not Liquid's native runner.
ADDED = tuple(name for name, model in _OPEN.items() if model.family == "extended")
HOSTED_UNAVAILABLE = historical_registry.HOSTED_UNAVAILABLE
PINS = {name: model.version for name, model in _OPEN.items()}


def asset_urls(provider):
    return registry.decision_model(provider).asset_urls()


def stage_tokenizers(providers=SELF_HOSTED):
    for provider in providers:
        registry.decision_model(provider).stage_tokenizer()


def ExactCounter(provider):
    return registry.decision_model(provider).counter()
