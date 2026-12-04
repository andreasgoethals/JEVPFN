"""TEMPORARY (DecisionLift R5): migrate existing results into the three-layer results format.

Delete after the VSC replay on the `data` and `project` tiers has run and been verified,
together with `scripts/migration/r4_*.py` and `study/legacy_identity.py`; receipts stay.

    python scripts/migration/r5_results.py --tier local                 # dry run (default)
    python scripts/migration/r5_results.py --tier local --apply
    python scripts/migration/r5_results.py --tier data --root "$VSC_DATA/JEVPFN" [--apply]
    python scripts/migration/r5_results.py --tier project --root "$JEVPFN_DURABLE_ROOT/JEVPFN" [--apply]

Steps (each idempotent; a repeated run reports `unchanged`/`already archived`):

* `records` (local, project): the verified A1, A2 and A3 exports become `decisionlift.score/1`
  records, one per decision model (or embedder) and dataset under
  `results/<suite>/<evaluation>/<component>/<dataset>.json`, plus a component-level `_all` A1
  record with the extraction compute. Each record holds per-dataset configurations (read by the
  summaries) and lossless copies of the export rows (`per_fold` names the source table and row),
  so every headline number the A1, A2 and A3 notebooks print is recomputed from the records with
  the notebooks' own functions and compared for EXACT equality; any difference stops the run.
  The exports stay where they are.
* `gate0` (local, data): every Experiment 0 acceptance under `output/general/0/manifests/
  before_extraction/` becomes a gate-0 record per model; the 24 November superseded acceptances
  are written under `results/<suite>/superseded/0/`.
* `artifacts` (local, project): ONE alias index, `results/<suite>/artifacts/index.json`, maps
  every content ID of the decision-feature and response views, embedding caches, PCA and
  TAR-PCA stores, TAR bundles and probe stores to (component, revision, dataset, kind, path,
  checksum). Stores are opened read-only; no byte changes.
* `archive_b0` (all tiers): `output/B/B0/` content MOVES to `archive/decisionlift_r5_b0/B/B0/`
  beside the output root, with before/after manifests (B0 is rerun later). Nothing is deleted.

Dry run by default: everything is computed and compared, nothing is written or moved.
`--apply` writes records, the index and receipts and performs the archive move. Receipts go to
`<root>/output/manifests/results_r5/<UTC>_<tier>.json`.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import sqlite3
import sys
from collections import defaultdict
from contextlib import closing
from datetime import UTC, datetime
from pathlib import Path

import numpy as np
import pandas as pd

REPO = Path(__file__).resolve().parents[2]
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))

from decisionlift import suites  # noqa: E402
from decisionlift.core import registry  # noqa: E402
from decisionlift.core.utils.serialization import digest  # noqa: E402
from decisionlift.results import store  # noqa: E402
from decisionlift.results.schema import (  # noqa: E402
    Component,
    Configuration,
    Cost,
    DatasetRef,
    Provenance,
    ScoreRecord,
)

SCHEMA = "decisionlift.r5-migration.v1"
INDEX_SCHEMA = "decisionlift.artifact-index/1"
TIERS = {"local": ("records", "gate0", "artifacts", "archive_b0"),
         "data": ("gate0", "archive_b0"),
         "project": ("records", "artifacts", "archive_b0")}
B0_ARCHIVE = "decisionlift_r5_b0"


# =============================================================================================
# helpers
# =============================================================================================
def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for block in iter(lambda: handle.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def readonly(path: Path):
    return closing(sqlite3.connect(Path(path).resolve().as_uri() + "?mode=ro", uri=True))


def _num(value):
    """A JSON number (None for missing); bools become 0/1."""
    if value is None:
        return None
    if isinstance(value, (bool, np.bool_)):
        return int(value)
    if isinstance(value, (int, np.integer)):
        return int(value)
    if isinstance(value, (float, np.floating)):
        return None if not np.isfinite(value) else float(value)
    return None


def _text(value):
    if isinstance(value, np.ndarray):  # array-valued cells (A2 effects): NaN-safe float lists
        return [None if not np.isfinite(v) else float(v) for v in value.astype(float)]
    if value is None or (isinstance(value, float) and np.isnan(value)):
        return None
    if isinstance(value, (np.integer, np.floating, np.bool_)):
        return value.item()
    return value if isinstance(value, (str, int, float, bool)) else str(value)


def _is_numeric(series: pd.Series) -> bool:
    return pd.api.types.is_numeric_dtype(series) and not pd.api.types.is_bool_dtype(series)


class Codec:
    """Lossless rows of one export table <-> configurations of per-component records.

    Numeric columns become metrics; boolean and text columns (including the key columns) go
    into the configuration's single `per_fold` entry with the source table and row position,
    so rows rebuild in their original order without parsing configuration names.
    """

    def __init__(self, table: str, component_column: str, dataset_column: str, arm, feature_set=None):
        self.table, self.component_column, self.dataset_column = table, component_column, dataset_column
        self.arm, self.feature_set = arm, feature_set

    def encode(self, frame: pd.DataFrame):
        frame = frame.reset_index(drop=True)
        numeric = [c for c in frame.columns if _is_numeric(frame[c])]
        booleans = [c for c in frame.columns if pd.api.types.is_bool_dtype(frame[c])]
        for i, row in enumerate(frame.to_dict("records")):
            entry = {"source": self.table, "row": i}
            entry.update({c: _text(row[c]) for c in frame.columns if c not in numeric})
            entry["_bool"] = booleans
            entry["_array"] = [c for c in frame.columns if isinstance(row[c], np.ndarray)]
            metrics = {c: _num(row[c]) for c in numeric}
            arm = self.arm(row)
            feature_set = self.feature_set(row) if self.feature_set else None
            yield (row[self.component_column], row[self.dataset_column]), Configuration(
                arm=arm, predictor=None, feature_set=feature_set, status="ok", metrics=metrics,
                per_fold=[entry], ci={})

    def decode(self, records, columns, dtypes) -> pd.DataFrame:
        rows = []
        for record in records:
            for c in record.configurations:
                if not c.per_fold or not isinstance(c.per_fold[0], dict) or c.per_fold[0].get("source") != self.table:
                    continue
                entry = dict(c.per_fold[0])
                position, booleans, arrays = entry.pop("row"), entry.pop("_bool"), entry.pop("_array")
                entry.pop("source")
                row = {**entry, **c.metrics}
                for name in booleans:
                    row[name] = bool(row[name]) if row[name] is not None else None
                for name in arrays:
                    row[name] = np.array([np.nan if v is None else v for v in row[name]], dtype=float)
                rows.append((position, row))
        rows.sort(key=lambda item: item[0])
        frame = pd.DataFrame([r for _, r in rows], columns=list(columns))
        for column in columns:
            if pd.api.types.is_bool_dtype(dtypes[column]):
                frame[column] = frame[column].astype(bool)
            elif _is_numeric(pd.Series(dtype=dtypes[column])):
                frame[column] = pd.to_numeric(frame[column]).astype(dtypes[column]) \
                    if pd.api.types.is_integer_dtype(dtypes[column]) and frame[column].notna().all() \
                    else pd.to_numeric(frame[column])
        return frame


def assert_equal(name: str, original, rebuilt, results: list) -> None:
    """Exact equality (values, NaN positions, index and columns); records the outcome."""
    try:
        if isinstance(original, pd.DataFrame):
            pd.testing.assert_frame_equal(original, rebuilt, check_exact=True, check_dtype=False)
        elif isinstance(original, pd.Series):
            pd.testing.assert_series_equal(original, rebuilt, check_exact=True, check_dtype=False)
        elif isinstance(original, float) and np.isnan(original):
            assert isinstance(rebuilt, float) and np.isnan(rebuilt)
        else:
            assert original == rebuilt, f"{original!r} != {rebuilt!r}"
    except AssertionError as exc:
        results.append({"check": name, "equal": False, "detail": str(exc)[:2000]})
        return
    shape = list(original.shape) if hasattr(original, "shape") else None
    results.append({"check": name, "equal": True, "shape": shape})


def _sort(frame: pd.DataFrame) -> pd.DataFrame:
    frame = frame.sort_index(axis=1)
    return frame.sort_index() if not isinstance(frame.index, pd.RangeIndex) else frame


# =============================================================================================
# step: records (A1, A2, A3)
# =============================================================================================
class Builder:
    """Collects configurations per (kind, component, dataset) and builds score records."""

    def __init__(self, suite: str, evaluation: str, receipt: dict, export_relative: str):
        self.suite, self.evaluation = suite, evaluation
        self.version = registry.evaluation(evaluation).version()
        run = receipt.get("run") or {}
        self.provenance = Provenance(
            commit=str(run.get("commit") or "unknown"),
            versions={evaluation: self.version, "export_schema": receipt["schema"],
                      **{f"run:{k}": v for k, v in (run.get("versions") or {}).items()}},
            created=receipt["created_utc"], job_ids=[str(receipt.get("origin", "")).rpartition(":")[2]],
            artifact_checksums={export_relative: receipt["sha256"]})
        self.items: dict = defaultdict(list)

    def add(self, kind: str, component: str, dataset: str, configuration: Configuration) -> None:
        self.items[(kind, component, dataset)].append(configuration)

    def add_codec(self, kind: str, codec: Codec, frame: pd.DataFrame) -> None:
        for (component, dataset), configuration in codec.encode(frame):
            self.add(kind, component, dataset, configuration)

    def records(self, cost: dict | None = None) -> list[ScoreRecord]:
        datasets = registry.datasets()
        out = []
        for (kind, component, dataset), configurations in sorted(self.items.items()):
            keys = [c.key for c in configurations]
            if len(set(keys)) != len(keys):
                duplicates = sorted({k for k in keys if keys.count(k) > 1}, key=str)[:5]
                raise ValueError(f"{self.evaluation}/{component}/{dataset}: duplicate configurations {duplicates}")
            plugin = registry.component(component)
            revision = getattr(plugin, "version", None) or getattr(plugin, "revision", None)
            revision_dataset = (datasets[dataset].meta.revision if dataset != store.ALL_DATASETS
                                else f"suite:{self.suite}")
            out.append(ScoreRecord(
                evaluation=self.evaluation, evaluation_version=self.version, suite=self.suite,
                component=Component(kind=kind, name=component, revision=str(revision)),
                dataset=DatasetRef(name=dataset, revision=revision_dataset),
                configurations=tuple(configurations),
                cost=Cost(**(cost or {}).get(component, {})) if dataset == store.ALL_DATASETS else Cost(),
                provenance=self.provenance))
        return out


def export_relative(path: str) -> str:
    from decisionlift.core.utils import paths

    absolute = Path(path).resolve()
    for base in (paths.outputs_dir().resolve().parent, paths.large_outputs_dir().resolve().parent, REPO):
        if absolute.is_relative_to(base):
            return absolute.relative_to(base).as_posix()
    return absolute.as_posix()


def _metric_configs(builder, frame, arm, feature_set, *, dataset_column="dataset_id", metric_column="metric",
                    value_column="value"):
    """Per-dataset summary configurations: one per (provider, dataset), metrics by name."""
    grouped = defaultdict(dict)
    for row in frame.to_dict("records"):
        grouped[(row["provider"], row[dataset_column])][row[metric_column]] = _num(row[value_column])
    for (provider, dataset), metrics in grouped.items():
        builder.add("decision", provider, dataset, Configuration(arm=arm, predictor=None, feature_set=feature_set,
                                                                 status="ok", metrics=metrics, per_fold=[], ci={}))


def _records_by_component(records) -> dict:
    return {(r.component.kind, r.component.name, r.dataset.name): r for r in records}


def convert_a1(suite: str, checks: list) -> list[ScoreRecord]:
    from decisionlift.evaluations.A import comparison_report as report
    from decisionlift.evaluations.A import group_a, zero_shot
    from study.group_b_export import cohort_record

    roster = cohort_record()["decision_roster"]
    result, receipt = report.read_report(report.report_config(), allow_previous_roster=True)
    if not receipt["status"].startswith("verified"):
        raise SystemExit(f"A1 export is not verified: {receipt['status']}")
    shape, loo = result.table("output_shape"), result.table("loo_consensus")
    quality, reliability = result.table("quality"), result.table("reliability")
    distributions, inventory, profile = result.table("distributions"), result.table("inventory"), result.table("model_profile")
    builder = Builder(suite, "A1", receipt, export_relative(receipt["path"]))

    values = group_a.a1_profile_values(shape, loo, quality, reliability)
    _metric_configs(builder, values, "profile", "joint")
    per_column = group_a.a1_dataset_values(shape, loo, pd.DataFrame(), mode="per_column")
    _metric_configs(builder, per_column, "profile", "per_column")
    shift = group_a.mode_shift_by_dataset(shape).assign(metric="normalized_entropy_joint_minus_per_column")
    _metric_configs(builder, shift, "mode_shift", None)
    preference = group_a.answer_preference(distributions, shape)
    _metric_configs(builder, preference, "answer_preference", "joint")
    descriptive = quality[quality.status.eq("descriptive") & quality.metric.eq("ece")]
    overconfidence = group_a.overconfidence_by_dataset(reliability)
    calibration = pd.concat([descriptive[["provider", "dataset_id", "metric", "value"]],
                             overconfidence[["provider", "dataset_id", "metric", "value"]]], ignore_index=True)
    _metric_configs(builder, calibration, "calibration", "joint")
    quality_codec = Codec("quality", "provider", "dataset_id", lambda r: f"quality/{r['metric']}")
    builder.add_codec("decision", quality_codec, quality)
    inventory_codec = Codec("inventory", "provider", "dataset_id", lambda r: "inventory", lambda r: r["representation"])
    builder.add_codec("decision", inventory_codec, inventory)
    profile_all = profile.assign(dataset_id=store.ALL_DATASETS)
    builder.add_codec("decision", Codec("model_profile", "provider", "dataset_id", lambda r: "model_profile"), profile_all)
    cost, models = {}, registry.decision_models()
    for row in profile.to_dict("records"):
        hours = _num(row.get("successful_gpu_hours"))
        per_1000 = _num(row.get("gpu_hours_per_1000_requests"))
        metrics = {k: _num(row.get(k)) for k in ("successful_gpu_hours", "distinct_requests", "gpu_hours_per_1000_requests",
                                                  "parameters_billion", "successful_datasets", "audited_datasets")}
        metrics["gpu_seconds_per_1000_requests"] = None if per_1000 is None else per_1000 * 3600.0
        builder.add("decision", row["provider"], store.ALL_DATASETS,
                    Configuration(arm="compute", predictor=None, feature_set=None, status="ok", metrics=metrics,
                                  per_fold=[], ci={}))
        cost[row["provider"]] = {"gpu_seconds": None if hours is None else hours * 3600.0,
                                 "requests": None if _num(row.get("distinct_requests")) is None
                                 else int(row["distinct_requests"]),
                                 "tokens": None, "hardware": models[row["provider"]].resources.gpu}
    records = builder.records(cost)

    # -- recompute every A1 headline number from the records -------------------------------
    def summary_long(arm, feature_set):
        rows = [{"provider": r.component.name, "dataset_id": r.dataset.name, "metric": m, "value": v}
                for r in records for c in r.configurations if c.arm == arm and c.feature_set == feature_set
                for m, v in c.metrics.items()]
        return pd.DataFrame(rows).assign(value=lambda t: pd.to_numeric(t.value))

    rebuilt_values = summary_long("profile", "joint")
    original = values.groupby(["provider", "metric"]).value.median().unstack("metric")
    rebuilt = rebuilt_values.groupby(["provider", "metric"]).value.median().unstack("metric")
    assert_equal("A1 profile medians per model (section 3)", _sort(original), _sort(rebuilt), checks)
    original = shift.groupby("provider").value.median()
    rebuilt = summary_long("mode_shift", None).groupby("provider").value.median()
    assert_equal("A1 median joint minus per-column entropy (section 4)", original.sort_index(), rebuilt.sort_index(), checks)
    original = preference.pivot_table(index=["metric", "dataset_id"], columns="provider", values="value").round(3)
    rebuilt = summary_long("answer_preference", "joint").pivot_table(index=["metric", "dataset_id"], columns="provider",
                                                                     values="value").round(3)
    assert_equal("A1 answer preference per dataset and model (section 4)", _sort(original), _sort(rebuilt), checks)
    rebuilt_quality = quality_codec.decode(records, quality.columns, quality.dtypes)
    assert_equal("A1 quality table rebuilt row for row", quality.reset_index(drop=True), rebuilt_quality, checks)
    assert_equal("A1 stand-alone score summary (section 5)", zero_shot.summary_table(quality),
                 zero_shot.summary_table(rebuilt_quality), checks)
    assert_equal("A1 every stand-alone score (section 5)",
                 quality.pivot_table(index=["dataset_id", "metric"], columns="provider", values="value").round(4),
                 rebuilt_quality.pivot_table(index=["dataset_id", "metric"], columns="provider", values="value").round(4),
                 checks)
    gap = overconfidence.pivot_table(index="dataset_id", columns="provider", values="value").round(4)
    calib = summary_long("calibration", "joint")
    rebuilt_gap = calib[calib.metric.eq("overconfidence")].pivot_table(index="dataset_id", columns="provider",
                                                                       values="value").round(4)
    assert_equal("A1 mean confidence minus accuracy (section 5)", _sort(gap), _sort(rebuilt_gap), checks)
    rebuilt_inventory = inventory_codec.decode(records, inventory.columns, inventory.dtypes)
    assert_equal("A1 feature inventory rebuilt row for row", inventory.reset_index(drop=True), rebuilt_inventory, checks)

    def blocks(table):
        return (table.assign(available=table.status.eq("available")).groupby("provider", sort=True)["available"]
                .agg(["sum", "size"]))
    assert_equal("A1 complete feature blocks per model (section 1)", blocks(inventory), blocks(rebuilt_inventory), checks)
    profile_codec = Codec("model_profile", "provider", "dataset_id", lambda r: "model_profile")
    rebuilt_profile = profile_codec.decode(records, profile_all.columns, profile_all.dtypes).drop(columns="dataset_id")
    assert_equal("A1 model profile incl. GPU-hours per 1,000 requests (section 2)", profile.reset_index(drop=True),
                 rebuilt_profile, checks)
    missing = sorted(set(roster) - {r.component.name for r in records})
    checks.append({"check": "A1 cohort members with records", "equal": not missing, "missing": missing})
    return records


def convert_a2(suite: str, checks: list) -> list[ScoreRecord]:
    from decisionlift.evaluations.A import group_a, study_reports
    from decisionlift.evaluations.A.robustness import A2_VARIANT_FACTOR
    from study.group_b_export import cohort_record

    roster = cohort_record()["decision_roster"]
    frames, receipt = study_reports.robustness_export_tables()
    if not str(receipt.get("status", "")).startswith("verified"):
        raise SystemExit(f"A2 export is not verified: {receipt.get('status')}")
    frames = group_a.cohort_frames(frames, roster)
    builder = Builder(suite, "A2", receipt, export_relative(receipt["path"]))

    def study(variant):
        return A2_VARIANT_FACTOR.get(variant, "replay" if str(variant).startswith("repeat") else "other")

    codecs = {
        "mode_effects": Codec("mode_effects", "provider", "dataset", lambda r: f"{study(r['variant'])}/{r['variant']}",
                              lambda r: r["mode"]),
        "effects": Codec("effects", "provider", "dataset", lambda r: f"{study(r['variant'])}/{r['variant']}",
                         lambda r: "all_modes"),
        "coverage": Codec("coverage", "provider", "dataset", lambda r: f"coverage/{r['variant']}", lambda r: r["status"]),
        "wording_averaging": Codec("wording_averaging", "provider", "dataset", lambda r: "wording_averaging",
                                   lambda r: r["mode"]),
        "averaging_quality": Codec("averaging_quality", "provider", "dataset",
                                   lambda r: f"averaging/{r['factor']}/{r['presentation']}", lambda r: r["metric"]),
        "sources": Codec("sources", "provider", "dataset", lambda r: "source"),
        "release_evidence": Codec("release_evidence", "provider", "dataset", lambda r: "release_evidence"),
    }
    for name, codec in codecs.items():
        builder.add_codec("decision", codec, frames[name])
    historical = frames["historical_0a"]
    in_suite = historical[historical.dataset_id.isin(suites.load(suite).datasets)]
    hist_codec = Codec("historical_0a", "provider", "dataset_id", lambda r: f"historical_0a/{r['variant']}",
                       lambda r: r["probe"])
    builder.add_codec("decision", hist_codec, in_suite)
    checks.append({"check": "A2 historical Experiment 0 probes stored (rows on suite datasets)", "equal": True,
                   "rows": int(len(in_suite)), "rows_elsewhere": int(len(historical) - len(in_suite))})
    excess = group_a.excess_by_dataset(frames["mode_effects"])
    for row in excess.to_dict("records"):
        builder.add("decision", row["provider"], row["dataset"], Configuration(
            arm=f"stability/{row['factor']}", predictor=None, feature_set=row["mode"], status="ok",
            metrics={k: _num(row[k]) for k in ("mean_tv", "excess_tv", "flip_rate", "min_matched_requests_per_variant",
                                               "max_matched_requests_per_variant", "matched_presentations")},
            per_fold=[], ci={}))
    skill = group_a.averaging_skill_by_dataset(frames["averaging_quality"])
    for row in skill.to_dict("records"):
        builder.add("decision", row["provider"], row["dataset"], Configuration(
            arm=f"averaging_skill/{row['factor']}", predictor=None, feature_set=row["contrast"], status="ok",
            metrics={"skill": _num(row["skill"])}, per_fold=[], ci={}))
    records = builder.records()

    rebuilt = {name: codec.decode(records, frames[name].columns, frames[name].dtypes) for name, codec in codecs.items()}
    for name in codecs:
        assert_equal(f"A2 {name} rebuilt row for row", frames[name].reset_index(drop=True), rebuilt[name], checks)
    assert_equal("A2 historical_0a rebuilt row for row", in_suite.reset_index(drop=True),
                 hist_codec.decode(records, in_suite.columns, in_suite.dtypes), checks)
    effects, rebuilt_effects = frames["mode_effects"], rebuilt["mode_effects"]
    assert_equal("A2 largest original-vs-replay distance (section 2)",
                 float(effects.loc[effects.variant.str.startswith("repeat"), "mean_tv"].max()),
                 float(rebuilt_effects.loc[rebuilt_effects.variant.str.startswith("repeat"), "mean_tv"].max()), checks)
    assert_equal("A2 excess change over replay with dataset-bootstrap CI (section 2)", group_a.excess_summary(effects),
                 group_a.excess_summary(rebuilt_effects), checks)
    assert_equal("A2 excess change and flip rate per dataset (section 2)", group_a.excess_by_dataset(effects),
                 group_a.excess_by_dataset(rebuilt_effects), checks)

    def flips(table):
        return group_a.flip_rate_by_dataset(table).groupby(["dataset", "factor"]).flip_rate.median().unstack("factor").round(4)
    assert_equal("A2 median flip rate per dataset and factor (section 2)", flips(effects), flips(rebuilt_effects), checks)

    def strands(table):
        part = table.query("provider == 'strands'")
        return part.groupby("variant", as_index=False).agg(
            datasets=("dataset", "nunique"), presentations=("measured", "sum"),
            mean_probability_distance=("mean_tv", "mean"), top_answer_change_rate=("flip_rate", "mean"))
    assert_equal("A2 Strands robustness summary (section 2)", strands(frames["effects"]), strands(rebuilt["effects"]), checks)
    quality, rebuilt_quality = frames["averaging_quality"], rebuilt["averaging_quality"]
    assert_equal("A2 averaging skill with dataset-bootstrap CI (section 3)", group_a.averaging_skill_summary(quality),
                 group_a.averaging_skill_summary(rebuilt_quality), checks)
    assert_equal("A2 every averaging contrast and metric (section 3)", study_reports.averaging_quality_summary(quality),
                 study_reports.averaging_quality_summary(rebuilt_quality), checks)
    assert_equal("A2 wording averaging (section 3)", study_reports.wording_averaging_summary(frames["wording_averaging"]),
                 study_reports.wording_averaging_summary(rebuilt["wording_averaging"]), checks)
    denominators = ["dataset", "provider", "factor", "requests", "rows"]
    assert_equal("A2 matched requests per factor (section 1)", quality[denominators].drop_duplicates(),
                 rebuilt_quality[denominators].drop_duplicates(), checks)
    # The per-dataset summary configurations equal the notebook's per-dataset functions.
    stored = pd.DataFrame([{"dataset": r.dataset.name, "provider": r.component.name, "mode": c.feature_set,
                            "factor": c.arm.split("/", 1)[1], **c.metrics}
                           for r in records for c in r.configurations if c.arm.startswith("stability/")])
    key = ["dataset", "provider", "mode", "factor"]
    assert_equal("A2 stored stability configurations = excess_by_dataset",
                 excess.sort_values(key).reset_index(drop=True)[stored.columns.tolist()],
                 stored.sort_values(key).reset_index(drop=True), checks)
    return records


def convert_a3(suite: str, checks: list) -> list[ScoreRecord]:
    from decisionlift.evaluations.A import group_a, study_reports
    from study.group_b_export import cohort_record

    roster = cohort_record()["decision_roster"]
    frames, receipt = study_reports.geometry_export_tables()
    if not str(receipt.get("status", "")).startswith("verified"):
        raise SystemExit(f"A3 export is not verified: {receipt.get('status')}")
    frames = group_a.cohort_frames(frames, roster)
    builder = Builder(suite, "A3", receipt, export_relative(receipt["path"]))
    comparisons, references = frames["comparisons"], frames["encoder_references"]
    comparison_codec = Codec("comparisons", "provider", "dataset", lambda r: r["encoder"], lambda r: r["field"])
    builder.add_codec("decision", comparison_codec, comparisons)
    reference_codec = Codec("encoder_references", "left_encoder", "dataset", lambda r: r["right_encoder"],
                            lambda r: r["field"])
    builder.add_codec("embedder", reference_codec, references)
    by_dataset = group_a.geometry_by_dataset(comparisons)
    for row in by_dataset.to_dict("records"):
        builder.add("decision", row["provider"], row["dataset"], Configuration(
            arm=f"geometry/{row['encoder']}", predictor=None, feature_set=None, status="ok",
            metrics={k: _num(row[k]) for k in ("spearman", "null_mean", "neighbour_overlap", "chance_overlap",
                                               "fields", "undefined_fields")}, per_fold=[], ci={}))
    records = builder.records()

    rebuilt = comparison_codec.decode(records, comparisons.columns, comparisons.dtypes)
    rebuilt_references = reference_codec.decode(records, references.columns, references.dtypes)
    assert_equal("A3 comparisons rebuilt row for row", comparisons.reset_index(drop=True), rebuilt, checks)
    assert_equal("A3 encoder references rebuilt row for row", references.reset_index(drop=True), rebuilt_references, checks)
    for metric, section in (("spearman", "2"), ("neighbour_overlap", "3")):
        assert_equal(f"A3 {metric} per model and encoder with dataset-bootstrap CI (section {section})",
                     group_a.geometry_summary(comparisons, metric), group_a.geometry_summary(rebuilt, metric), checks)
    assert_equal("A3 encoder-encoder reference (section 2)", group_a.encoder_reference_summary(references),
                 group_a.encoder_reference_summary(rebuilt_references), checks)

    def per_dataset(table):
        return group_a.geometry_by_dataset(table).pivot_table(index="dataset", columns="encoder", values="spearman",
                                                              aggfunc="median").round(3)
    assert_equal("A3 median distance correlation within each dataset (section 2)", per_dataset(comparisons),
                 per_dataset(rebuilt), checks)
    summary = group_a.geometry_summary(rebuilt, "spearman")
    assert_equal("A3 printed range of mean distance correlations (section 2)",
                 (round(group_a.geometry_summary(comparisons)["mean"].min(), 2),
                  round(group_a.geometry_summary(comparisons)["mean"].max(), 2)),
                 (round(summary["mean"].min(), 2), round(summary["mean"].max(), 2)), checks)
    return records


def step_records(args, receipt: dict) -> None:
    checks: list = []
    records = []
    for convert in (convert_a1, convert_a2, convert_a3):
        records += convert(args.suite, checks)
    failed = [c for c in checks if not c["equal"]]
    receipt["records"] = {"headline_checks": checks, "checks_passed": len(checks) - len(failed),
                          "checks_failed": len(failed)}
    if failed:
        receipt["records"]["status"] = "stopped_on_mismatch"
        raise SystemExit("Headline numbers differ between the exports and the converted records:\n"
                         + "\n".join(f"  {c['check']}: {c.get('detail', '')[:300]}" for c in failed))
    statuses = defaultdict(int)
    per_evaluation = defaultdict(int)
    for record in records:
        _, status = store.write_record(record, args.results, dry_run=not args.apply)
        statuses[status] += 1
        per_evaluation[f"{record.evaluation}/{record.component.kind}"] += 1
    receipt["records"].update({"status": "verified", "written": dict(statuses),
                               "records_by_evaluation_and_kind": dict(sorted(per_evaluation.items())),
                               "total": len(records)})


# =============================================================================================
# step: gate 0
# =============================================================================================
def _gate_record(suite: str, kind: str, component: str, body: dict, path: Path, root: Path, arm: str,
                 metrics: dict) -> ScoreRecord:
    plugin = registry.component(component)
    revision = getattr(plugin, "version", None) or getattr(plugin, "revision", None)
    inputs = body.get("input_sets")
    job = body.get("approval_job_id")
    return ScoreRecord(
        evaluation="0", evaluation_version=registry.evaluation("0").version(), suite=suite,
        component=Component(kind=kind, name=component, revision=str(revision)),
        dataset=DatasetRef(name=store.ALL_DATASETS, revision=f"input_sets:{digest(inputs)}" if inputs else f"suite:{suite}"),
        configurations=(Configuration(arm=arm, predictor=None, feature_set=None, status="ok", metrics=metrics,
                                      per_fold=[], ci={}),),
        cost=Cost(), provenance=Provenance(
            commit="unknown", versions={"0": registry.evaluation("0").version(), "stage": body.get("stage")},
            created=str(body.get("reviewed_utc") or ""), job_ids=[str(job)] if job else [],
            artifact_checksums={path.relative_to(root).as_posix(): sha256_file(path)}))


def step_gate0(args, receipt: dict) -> None:
    folder = args.root / "output" / "general" / "0" / "manifests" / "before_extraction"
    if not folder.is_dir():
        raise SystemExit(f"No Experiment 0 acceptances under {folder}")
    suite = args.suite
    current, superseded = [], []
    for path in sorted(folder.glob("accepted_*.json")):
        body = json.loads(path.read_text(encoding="utf-8"))
        name = path.stem.removeprefix("accepted_")
        notes = body.get("review_notes") or {}
        if name == "encoders":
            for embedder in registry.embedders():
                current.append(_gate_record(suite, "embedder", embedder, body, path, args.root, "before_extraction",
                                            {"accepted": int(bool(body.get("accepted")))}))
        elif name == "jev_pilot":
            current.append(_gate_record(suite, "decision", "jev", body, path, args.root, "jev_pilot",
                                        {"accepted": int(bool(body.get("full_feature_creation_authorized"))),
                                         "pilot_accepted": int(bool(body.get("accepted")))}))
        else:
            metrics = {"accepted": int(bool(body.get("accepted")))}
            for key in ("warm_median_request_seconds", "maximum_observed_aligned_TV"):
                if isinstance(notes.get(key), (int, float)):
                    metrics[key] = float(notes[key])
            current.append(_gate_record(suite, "decision", name, body, path, args.root, "before_extraction", metrics))
    for path in sorted(folder.glob("superseded_*/accepted_*.json")):
        body = json.loads(path.read_text(encoding="utf-8"))
        superseded.append(_gate_record(suite, "decision", path.stem.removeprefix("accepted_"), body, path, args.root,
                                       "before_extraction", {"accepted": int(bool(body.get("accepted")))}))
    statuses = defaultdict(int)
    for record in current:
        statuses[store.write_record(record, args.results, dry_run=not args.apply)[1]] += 1
    kept = []
    for record in superseded:
        target = store.superseded_path(record, args.results)
        kept.append(target.relative_to(args.results).as_posix())
        if target.exists():
            statuses["superseded_unchanged"] += 1
        elif args.apply:
            target.parent.mkdir(parents=True, exist_ok=True)
            target.write_text(json.dumps(record.to_dict(), indent=1) + "\n", encoding="utf-8")
            statuses["superseded_written"] += 1
        else:
            statuses["superseded_written"] += 1
    receipt["gate0"] = {"records": len(current), "superseded": kept, "written": dict(statuses),
                        "components": sorted(r.component.name for r in current)}


# =============================================================================================
# step: artifact alias index
# =============================================================================================
def _feature_entries(root: Path, revisions: dict) -> list[dict]:
    entries = []
    for folder in ("data/decision_features", "data/jev_cache"):
        for path in sorted((root / folder).glob("*.sqlite3")):
            with readonly(path) as db:
                tables = {r[0] for r in db.execute("SELECT name FROM sqlite_master WHERE type='table'")}
                if "feature_artifacts" not in tables:
                    continue
                cursor = db.execute("SELECT artifact_id, manifest_json, features_parquet, requests_parquet "
                                    "FROM feature_artifacts ORDER BY artifact_id")
                for artifact_id, manifest, features, requests in cursor:
                    body = json.loads(manifest)
                    identity = body.get("identity", {})
                    entries.append({
                        "content_id": artifact_id, "kind": "decision_features",
                        "view": identity.get("representation"), "component": identity.get("provider"),
                        "revision": identity.get("version"), "dataset": identity.get("dataset_id"),
                        "path": f"{path.relative_to(root).as_posix()}#feature_artifacts/{artifact_id}",
                        "checksum": "sha256:" + hashlib.sha256(features).hexdigest(),
                        "responses_checksum": "sha256:" + hashlib.sha256(requests).hexdigest(),
                        "registered_revision": revisions.get(identity.get("provider"))})
    return entries


def _store_keys(path: Path, table: str) -> list[str]:
    with readonly(path) as db:
        return [r[0] for r in db.execute(f"SELECT key FROM {table} ORDER BY key")]  # noqa: S608 (fixed names)


def _embedding_entries(root: Path, revisions: dict) -> list[dict]:
    entries = []
    base = root / "data" / "text_embeddings"
    for path in sorted(base.rglob("*.sqlite3")):
        encoder = "e5_small_v2" if path.parent == base else path.parent.name
        with readonly(path) as db:
            metadata = dict(db.execute("SELECT key, value FROM metadata"))
        entries.append({"content_id": metadata.get("artifact_id"), "kind": "text_embeddings", "view": None,
                        "component": encoder, "revision": revisions.get(encoder), "dataset": path.stem,
                        "path": path.relative_to(root).as_posix(), "checksum": "sha256:" + sha256_file(path)})
    return entries


def _keyed_store_entries(root: Path, pattern: str, kind: str, table: str, component_of, revisions: dict,
                         note: str | None = None) -> list[dict]:
    entries = []
    for path in sorted(root.glob(pattern)):
        component = component_of(path)
        entries.append({"content_id": f"store:{path.relative_to(root).as_posix()}", "content_ids": _store_keys(path, table),
                        "kind": kind, "view": None, "component": component, "revision": revisions.get(component),
                        "dataset": path.stem, "path": path.relative_to(root).as_posix(),
                        "checksum": "sha256:" + sha256_file(path), **({"note": note} if note else {})})
    return entries


def _tar_entries(root: Path, revisions: dict) -> list[dict]:
    entries = []
    for manifest in sorted(root.glob("output/B/B3/results/tar/*/fold_*/manifest.json")):
        body = json.loads(manifest.read_text(encoding="utf-8"))
        files = sorted(p for p in manifest.parent.rglob("*") if p.is_file())
        listing = {p.relative_to(manifest.parent).as_posix(): sha256_file(p) for p in files}
        entries.append({"content_id": body.get("artifact_id"), "kind": "tar_bundle", "view": manifest.parent.name,
                        "component": "e5_small_v2_tar", "revision": revisions.get("e5_small_v2_tar"),
                        "dataset": manifest.parent.parent.name, "path": manifest.parent.relative_to(root).as_posix(),
                        "checksum": "sha256:" + digest(listing), "files": listing, "status": body.get("status"),
                        "job_id": body.get("job_id")})
    return entries


def step_artifacts(args, receipt: dict) -> None:
    revisions = {}
    for kind in registry.MODEL_KINDS:
        for name, plugin in registry.discover(kind).items():
            revisions[name] = getattr(plugin, "version", None) or getattr(plugin, "revision", None)
    root = args.root
    entries = [*_feature_entries(root, revisions), *_embedding_entries(root, revisions)]
    entries += _keyed_store_entries(root, "output/B/B2/results/pca/*/*.sqlite3", "pca", "parameters",
                                    lambda p: p.parent.name, revisions)
    entries += _keyed_store_entries(root, "output/B/B3/results/tar_pca/*.sqlite3", "tar_pca", "parameters",
                                    lambda p: "e5_small_v2_tar", revisions)
    entries += _keyed_store_entries(root, "output/B/B3/results/supervised_probe/*/*.sqlite3", "label_probe",
                                    "features", lambda p: p.parent.name, revisions,
                                    note="earlier probe version (R4: never read by current code)")
    entries += _tar_entries(root, revisions)
    entries.sort(key=lambda e: (e["kind"], str(e["component"]), str(e["dataset"]), str(e["view"]), str(e["content_id"])))
    aliases = {}
    for position, entry in enumerate(entries):
        for content_id in [entry["content_id"], *entry.get("content_ids", [])]:
            if content_id in aliases and entries[aliases[content_id]]["kind"] != entry["kind"]:
                raise SystemExit(f"Content ID {content_id} names two kinds of artifact")
            aliases.setdefault(content_id, position)
    counts = defaultdict(int)
    for entry in entries:
        counts[entry["kind"]] += 1
    index = {"schema": INDEX_SCHEMA, "suite": args.suite, "tier_root": "relative paths below the tier root",
             "description": "Old content IDs -> (component, revision, dataset, kind, path, checksum); bytes untouched.",
             "counts": dict(sorted(counts.items())), "entries": entries, "by_content_id": aliases}
    target = store.artifacts_index_path(args.suite, args.results)
    if target.is_file():
        previous = json.loads(target.read_text(encoding="utf-8"))
        status = "unchanged" if previous == index else "differs"
        if status == "differs" and args.apply:
            raise SystemExit(f"{target} exists with different content; inspect it before replacing (never deleted)")
    else:
        status = "written"
        if args.apply:
            target.parent.mkdir(parents=True, exist_ok=True)
            target.write_text(json.dumps(index, indent=1, sort_keys=True) + "\n", encoding="utf-8")
    receipt["artifacts"] = {"status": status, "counts": dict(sorted(counts.items())), "content_ids": len(aliases),
                            "index": target.relative_to(args.results).as_posix(),
                            "index_sha256": digest(index)}


# =============================================================================================
# step: archive B0
# =============================================================================================
def _manifest(folder: Path) -> dict:
    return {p.relative_to(folder).as_posix(): {"bytes": p.stat().st_size, "sha256": sha256_file(p)}
            for p in sorted(folder.rglob("*")) if p.is_file()} if folder.is_dir() else {}


def step_archive_b0(args, receipt: dict) -> None:
    source = args.root / "output" / "B" / "B0"
    destination = args.root / "archive" / B0_ARCHIVE / "B" / "B0"
    before = _manifest(source)
    archived = _manifest(destination)
    result = {"source": source.relative_to(args.root).as_posix(),
              "destination": destination.relative_to(args.root).as_posix(), "files": len(before),
              "bytes": sum(v["bytes"] for v in before.values()), "before": before}
    if not before:
        result["status"] = "already archived" if archived else "nothing to archive"
        result["archived"] = archived
        receipt["archive_b0"] = result
        return
    clash = sorted(set(before) & set(archived))
    if clash:
        same = all(before[k] == archived[k] for k in clash)
        if not same:
            raise SystemExit(f"Archive already holds different files: {clash[:5]}")
    if args.apply:
        if os.stat(source).st_dev != os.stat(args.root).st_dev:
            raise SystemExit("Source and archive are not on one filesystem; a rename is required")
        for relative in before:
            target = destination / relative
            target.parent.mkdir(parents=True, exist_ok=True)
            if target.exists():  # an identical copy from an interrupted earlier run
                raise SystemExit(f"Refusing to overwrite {target}; resolve the interrupted run by hand")
            (source / relative).replace(target)
        after = _manifest(destination)
        moved = {k: after.get(k) for k in before}
        if moved != before:
            raise SystemExit("Archived files differ from the manifest taken before the move")
        left = [p for p in source.rglob("*") if p.is_file()]
        result.update({"status": "archived", "after": moved, "left_in_source": [str(p) for p in left]})
    else:
        result["status"] = "would archive"
    receipt["archive_b0"] = result


# =============================================================================================
def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--tier", choices=sorted(TIERS), required=True)
    parser.add_argument("--root", type=Path, default=None, help="tier root holding output/ (and data/); local: the checkout")
    parser.add_argument("--results", type=Path, default=None, help="score-record root (default <checkout>/results)")
    parser.add_argument("--suite", default=suites.DEFAULT)
    parser.add_argument("--steps", nargs="+", default=None, help="subset of the tier's steps")
    parser.add_argument("--apply", action="store_true", help="write records, index, receipts and move B0")
    args = parser.parse_args(argv)
    if args.tier != "local" and args.root is None:
        parser.error("--root is required for the data and project tiers")
    args.root = (args.root or REPO).resolve()
    args.results = (args.results or store.default_root()).resolve()
    steps = args.steps or list(TIERS[args.tier])
    unknown = set(steps) - set(TIERS[args.tier])
    if unknown:
        parser.error(f"steps {sorted(unknown)} do not run on tier {args.tier}")
    started = datetime.now(UTC)
    receipt = {"schema": SCHEMA, "tier": args.tier, "root": str(args.root), "results": str(args.results),
               "suite": args.suite, "applied": args.apply, "steps": steps, "started_utc": started.isoformat()}
    from decisionlift.core.provenance import git_state

    receipt["commit"], receipt["dirty"] = git_state()
    handlers = {"records": step_records, "gate0": step_gate0, "artifacts": step_artifacts,
                "archive_b0": step_archive_b0}
    for step in steps:
        print(f"[{step}] ...", flush=True)
        handlers[step](args, receipt)
        summary = {k: v for k, v in receipt[step].items() if k not in ("before", "after", "headline_checks", "archived")}
        print(f"[{step}] {json.dumps(summary, default=str)[:1500]}", flush=True)
    receipt["finished_utc"] = datetime.now(UTC).isoformat()
    if args.apply:
        folder = args.root / "output" / "manifests" / "results_r5"
        folder.mkdir(parents=True, exist_ok=True)
        path = folder / f"{started.strftime('%Y%m%dT%H%M%SZ')}_{args.tier}.json"
        path.write_text(json.dumps(receipt, indent=1, default=str) + "\n", encoding="utf-8")
        print(f"receipt: {path}")
    else:
        print("dry run: nothing written or moved (pass --apply)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
