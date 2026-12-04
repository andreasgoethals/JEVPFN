"""perplexity-ai/pplx-decider-v1.1-27b (Perplexity): open-weight decision model `perplexity`."""

from decisionlift.core.interfaces import Resources
from decisionlift.models.decision._families import NEW_TORCH, Perplexity

MODEL = Perplexity(
    name="perplexity",
    model="perplexity-ai/pplx-decider-v1.1-27b",
    version="14c9d90137962d300f3de95633f7b6535e80c5ce",
    provider="Perplexity",
    order=3,
    resources=Resources(cpus=14, torch=NEW_TORCH, max_batch=8),
)
