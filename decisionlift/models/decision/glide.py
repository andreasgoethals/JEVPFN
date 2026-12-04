"""fastino/GLiDE-27B (Fastino): open-weight decision model `glide`."""

from decisionlift.core.interfaces import Resources
from decisionlift.models.decision._families import NEW_TORCH, Glide

MODEL = Glide(
    name="glide",
    model="fastino/GLiDE-27B",
    version="4d32743ae96b74f0116f050d37742bbd43c04e7d",
    provider="Fastino",
    order=12,
    resources=Resources(cpus=14, torch=NEW_TORCH, max_batch=8),
)
