"""Result records (schema only): `decisionlift.score/1` dataclasses, JSON Schema, validation."""

from decisionlift.results.schema import (  # noqa: F401
    SCHEMA,
    Component,
    Configuration,
    Cost,
    DatasetRef,
    MergeError,
    Provenance,
    SchemaError,
    ScoreRecord,
    validate,
)
