"""vllm-sr/d3-turbo (vLLM Semantic Router): open-weight decision model `decision3`."""

from decisionlift.core.interfaces import Resources
from decisionlift.models.decision._families import Extended

MODEL = Extended(
    name="decision3",
    model="vllm-sr/d3-turbo",
    version="a0f3e9e59ebd1202fe1d4de1c4c0f9a986758cbb",
    provider="vLLM Semantic Router",
    order=9,
    resources=Resources(cpus=14),
)
