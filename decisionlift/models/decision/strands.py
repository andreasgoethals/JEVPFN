"""StrandsAgents/strands-decider-2B-qwen3.5-v1-2610 (Strands Agents): open-weight decision model `strands`."""

from decisionlift.core.interfaces import Resources
from decisionlift.models.decision._families import Strands

MODEL = Strands(
    name="strands",
    model="StrandsAgents/strands-decider-2B-qwen3.5-v1-2610",
    version="216d1ccb46a9e9b036eb9187b248db98480f77d4",
    provider="Strands Agents",
    order=2,
    resources=Resources(),
)
