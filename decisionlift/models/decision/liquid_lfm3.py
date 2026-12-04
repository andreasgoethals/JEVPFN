"""LiquidAI/d1-2B (Liquid AI): open-weight decision model `liquid_lfm3`."""

from decisionlift.core.interfaces import Resources
from decisionlift.models.decision._families import LiquidMean

MODEL = LiquidMean(
    name="liquid_lfm3",
    model="LiquidAI/d1-2B",
    version="cfe5760ff5d5998f91d9ac56bd4b2dbd96996d41",
    provider="Liquid AI",
    order=11,
    resources=Resources(),
)
