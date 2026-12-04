"""nace-ai/drex-max-v1 (Nace AI): open-weight decision model `drex_max`."""

from decisionlift.core.interfaces import Resources
from decisionlift.models.decision._families import NEW_TORCH, Frontier

MODEL = Frontier(
    name="drex_max",
    model="nace-ai/drex-max-v1",
    version="005d4eb46cd2f2f56ae0e82c6444fba8363c9c17",
    provider="Nace AI",
    order=14,
    resources=Resources(cpus=14, torch=NEW_TORCH),
)
