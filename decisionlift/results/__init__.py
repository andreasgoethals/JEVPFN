"""Results in three layers (imports only `decisionlift.core`).

    artifacts   layer 1: out-of-fold prediction Parquet files (no labels), response exports and
                the checksum manifest of every artifact folder
    schema      the `decisionlift.score/1` record (dataclasses, JSON Schema, validation, merge)
    store       layer 2: score records under `results/<suite>/<evaluation>/<component>/<dataset>.json`,
                merge refusal across versions, superseded records moved, never deleted
    scoring     scores from prediction artifacts, labels joined only here; recomputation
    headline    the configured headline utility, robustness and secondary views
    summaries   layer 3: Parquet and CSV summary tables rebuilt from the records
"""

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
