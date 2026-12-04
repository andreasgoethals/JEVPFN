"""Score verified Group A exports, preserving their source tables and checking the reported numbers."""
from __future__ import annotations

from collections import defaultdict
from dataclasses import replace
from pathlib import Path

import numpy as np
import pandas as pd

from decisionlift.core import registry
from decisionlift.results import store
from decisionlift.results.schema import (
    Component,
    Configuration,
    Cost,
    DatasetRef,
    Provenance,
    ScoreRecord,
)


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
    for base in (paths.outputs_dir().resolve().parent, paths.large_outputs_dir().resolve().parent, paths.REPO_ROOT):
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


def convert_a1(suite, checks: list) -> list[ScoreRecord]:
    from decisionlift.evaluations.A import comparison_report as report
    from decisionlift.evaluations.A import group_a, zero_shot
    from decisionlift.evaluations.common.cohorts import cohort_record

    roster = cohort_record()["decision_roster"]
    result, receipt = report.read_report(report.report_config(), allow_previous_roster=True)
    if not receipt["status"].startswith("verified"):
        raise SystemExit(f"A1 export is not verified: {receipt['status']}")
    shape, loo = result.table("output_shape"), result.table("loo_consensus")
    quality, reliability = result.table("quality"), result.table("reliability")
    distributions, inventory, profile = result.table("distributions"), result.table("inventory"), result.table("model_profile")
    builder = Builder(suite.name, "A1", receipt, export_relative(receipt["path"]))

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
    return _attach_a1_response_bias(records, receipt, checks)


def _attach_a1_response_bias(records, comparison, checks):
    """Append verified native measurements to their existing model/dataset A1 records."""
    from decisionlift.core.provenance import config_version
    from decisionlift.evaluations.A import response_bias
    from decisionlift.evaluations.common.study_export import AWAITING

    frames, receipt = response_bias.read_export(cohort=comparison["decision_cohort"])
    if receipt["status"] == AWAITING:
        return records
    section = response_bias.SECTION
    run_versions = (receipt.get("run") or {}).get("versions", {})
    site, _, job = str(receipt.get("origin", "")).partition(":")
    if (receipt["status"] != "verified_export" or receipt.get("comparison_sha256") != comparison["sha256"]
            or site != "mindwell" or not job.isdecimal()
            or run_versions.get(section) != config_version(section) or run_versions.get("A1") != config_version("A1")):
        raise ValueError("A1 response-bias measurements lack matching native, comparison and section provenance")

    additions, codecs = defaultdict(list), {}
    for table in response_bias.TABLES:
        frame = frames[table]
        name = f"response_bias/{table}"

        def arm(row, name=name):
            if row["representation"] == "per_column" and "group" in row:
                return f"{name}/{row['group']}"
            return name

        codec = Codec(name, "provider", "dataset_id", arm, lambda row: row["representation"])
        codecs[table] = codec
        for key, configuration in codec.encode(frame):
            additions[key].append(configuration)
        if table in ("calibration", "length_sensitivity") and not frame.empty:
            # Keep each field's raw rows and population counts above. Across fields the
            # study gives each available field equal weight within a dataset and model.
            measures = [c for c in frame if _is_numeric(frame[c]) and c not in {"rows", "unique_inputs"}]
            columns = frame[frame.representation.eq("per_column")]
            for key, fields in columns.groupby(["provider", "dataset_id"], sort=False):
                means = {metric: _num(value) for metric, value in fields[measures].mean().items()}
                additions[key].append(Configuration(arm=name, predictor=None, feature_set="per_column",
                                                     status="ok", metrics={**means, "text_groups": len(fields)}))
    expected = {(r.component.name, r.dataset.name) for r in records if r.dataset.name != store.ALL_DATASETS}
    if set(additions) != expected:
        raise ValueError("A1 response-bias measurements do not cover the original model and dataset panel")

    result = []
    artifact = export_relative(receipt["path"])
    for record in records:
        extra = additions.get((record.component.name, record.dataset.name))
        if extra:
            old = record.provenance
            provenance = replace(old, versions={**old.versions, f"run:{section}": run_versions[section],
                                                f"{section}:export_schema": receipt["schema"]},
                                 job_ids=list(dict.fromkeys([*old.job_ids, job])),
                                 artifact_checksums={**old.artifact_checksums, artifact: receipt["sha256"]})
            record = replace(record, configurations=(*record.configurations, *extra), provenance=provenance)
        result.append(record)
    for table, codec in codecs.items():
        original = frames[table]
        assert_equal(f"A1 response bias {table} rebuilt row for row", original.reset_index(drop=True),
                     codec.decode(result, original.columns, original.dtypes), checks)
    return result


def convert_a2(suite, checks: list) -> list[ScoreRecord]:
    from decisionlift.evaluations.A import group_a, study_reports
    from decisionlift.evaluations.A.robustness import A2_VARIANT_FACTOR
    from decisionlift.evaluations.common.cohorts import cohort_record

    roster = cohort_record()["decision_roster"]
    frames, receipt = study_reports.robustness_export_tables()
    if not str(receipt.get("status", "")).startswith("verified"):
        raise SystemExit(f"A2 export is not verified: {receipt.get('status')}")
    frames = group_a.cohort_frames(frames, roster)
    builder = Builder(suite.name, "A2", receipt, export_relative(receipt["path"]))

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
    in_suite = historical[historical.dataset_id.isin(suite.datasets)]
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
    return _attach_meaning_receipts(records, roster, suite.datasets)


def _attach_meaning_receipts(records, roster, datasets):
    import json

    from decisionlift.core.utils.serialization import digest
    from decisionlift.evaluations.A import meaning_swap

    tables, exported = meaning_swap.read_export()
    if exported["status"] == "awaiting_export":
        return records
    if exported["status"] != "verified_export":
        raise ValueError(f"Unverified scientific meaning-swap export: {exported['status']}")
    path = Path(export_relative(exported["path"]))
    paired = {(row.provider, row.dataset): row for row in tables["sources"].itertuples(index=False)
              if row.provider in roster and row.dataset in datasets}
    result = []
    for record in records:
        row = paired.pop((record.component.name, record.dataset.name), None)
        if row is not None:
            if (record.component.kind != "decision" or record.component.revision != row.model_revision
                    or record.dataset.revision != row.dataset_revision):
                raise ValueError("Meaning-swap source does not match the scored model and dataset revision")
            body = json.loads(row.receipt_json)
            source = path.parent / row.dataset / row.provider / digest(body["design"])
            configuration = Configuration(arm="meaning_swap", predictor=None, feature_set="all_requests",
                                          status="ok", metrics=body["summary"])
            versions = {**record.provenance.versions, **{f"run:{k}": v for k, v in body["run"]["versions"].items()},
                        "meaning_swap_export_schema": exported["schema"], "meaning_swap_commit": body["run"]["commit"]}
            jobs = dict.fromkeys([*record.provenance.job_ids, *body["native_jobs"], exported["origin"].split(":")[-1]])
            provenance = replace(record.provenance, versions=versions, created=exported["created_utc"], job_ids=list(jobs),
                                 artifact_checksums={**record.provenance.artifact_checksums,
                                                     path.as_posix(): exported["sha256"],
                                                     source.with_suffix(".json").as_posix(): row.receipt_sha256,
                                                     source.with_suffix(".sqlite3").as_posix(): row.store_sha256})
            record = replace(record, configurations=(*record.configurations, configuration), provenance=provenance)
        result.append(record)
    if paired:
        raise ValueError(f"Meaning-reversal receipts without the corresponding qualified A2 result: {sorted(paired)}")
    return result


def convert_a3(suite, checks: list) -> list[ScoreRecord]:
    from decisionlift.evaluations.A import group_a, study_reports
    from decisionlift.evaluations.common.cohorts import cohort_record

    roster = cohort_record()["decision_roster"]
    frames, receipt = study_reports.geometry_export_tables()
    if not str(receipt.get("status", "")).startswith("verified"):
        raise SystemExit(f"A3 export is not verified: {receipt.get('status')}")
    frames = group_a.cohort_frames(frames, roster)
    builder = Builder(suite.name, "A3", receipt, export_relative(receipt["path"]))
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


def checked_export(converter):
    """Adapt a Group A export reader to the standard evaluation scoring hook."""
    def score(suite):
        checks = []
        records = converter(suite, checks)
        failed = [check["check"] for check in checks if not check["equal"]]
        if not checks or failed:
            raise ValueError(f"Scientific export failed its score comparisons: {failed}")
        return records

    return score
