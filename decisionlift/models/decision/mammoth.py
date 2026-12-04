"""baselabs/mammoth-1 (Base Labs): open-weight decision model `mammoth`."""

from decisionlift.core.interfaces import Resources
from decisionlift.models.decision._families import NEW_TORCH, Frontier

MODEL = Frontier(
    name="mammoth",
    model="baselabs/mammoth-1",
    version="61cec44c281c693992e3d6ebeb44dd3402dfa186",
    provider="Base Labs",
    order=13,
    resources=Resources(cpus=14, torch=NEW_TORCH),
)
