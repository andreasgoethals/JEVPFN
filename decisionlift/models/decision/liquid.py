"""LiquidAI/d1-3B (Liquid AI): open-weight decision model `liquid`."""

from decisionlift.core.interfaces import Resources
from decisionlift.models.decision._families import Liquid

MODEL = Liquid(
    name="liquid",
    model="LiquidAI/d1-3B",
    version="051bcc464b01b9f92942b364d9586b0ef5912432",
    provider="Liquid AI",
    order=1,
    resources=Resources(),
)
