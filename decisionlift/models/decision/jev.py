"""Jev 1.14 (Typesafe): the hosted API decision model, called through the hosted client."""

from decisionlift.models.decision._families import Hosted

MODEL = Hosted(
    name="jev",
    model="jev-1.14.0",
    version="1.14.0",
    provider="Typesafe",
    order=0,
)
