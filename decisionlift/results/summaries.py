"""Layer 3 of the results: summary tables rebuilt from score records only (never hand-edited).

`collect(suite)` reads every current record of a suite (a loaded `decisionlift.suites.Suite`) and writes, as Parquet and CSV, into
`results/<suite>/summaries/`:

    records          one row per score record (identity, versions, checksum)
    per_dataset      every per-dataset metric of every configuration (source-row copies excluded)
    leaderboard      primary utility with its interval, robustness and secondary views, the
                     behaviour profile and the cost axis, one row per decision model
    predictor_matrix mean gain of every decision model with every predictor (weak ones included)
    rank_agreement   Kendall tau-b of the model ranking between predictor pairs
    behaviour        meaning-following (validity), stability and calibration per decision model
    cost             measured GPU-seconds per 1,000 requests with the recorded hardware, tokens
    models           every component of the suite with its registry identity and gate status
    site_per_dataset the compact per-dataset view of the results page

`sources.json` lists the checksum of every record read and the headline context (status,
strong predictors and how they were chosen); `MANIFEST.json` checksums every table. There is no
composite score: utility, behaviour and cost stay separate axes.

Configurations whose `per_fold` entries carry a `source` key are lossless copies of the rows of
an export (kept so the exporting notebook's numbers can be recomputed exactly); summaries read
only the per-dataset configurations beside them.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

from decisionlift.results import artifacts, headline, store
from decisionlift.results.scoring import HEADLINE_METRICS

TABLES = ("records", "per_dataset", "leaderboard", "predictor_matrix", "rank_agreement", "behaviour",
          "cost", "models", "site_per_dataset", "paired_gains")
AXES = ("validity", "stability", "calibration")


def is_source_copy(configuration) -> bool:
    return any(isinstance(f, dict) and "source" in f for f in configuration.per_fold)


def _task_types() -> dict:
    from decisionlift.core import registry

    return {name: d.meta.task_type for name, d in registry.datasets().items()}


def record_table(items) -> pd.DataFrame:
    rows = []
    for path, record in items:
        rows.append({"evaluation": record.evaluation, "evaluation_version": record.evaluation_version,
                     "kind": record.component.kind, "component": record.component.name,
                     "revision": record.component.revision, "dataset": record.dataset.name,
                     "dataset_revision": record.dataset.revision, "configurations": len(record.configurations),
                     "created": record.provenance.created, "sha256": artifacts.sha256_file(path)})
    return pd.DataFrame(rows)


def per_dataset_table(records, task_types: dict) -> pd.DataFrame:
    rows = []
    for record in records:
        for c in record.configurations:
            if is_source_copy(c):
                continue
            for metric, value in c.metrics.items():
                rows.append({"evaluation": record.evaluation, "kind": record.component.kind,
                             "component": record.component.name, "dataset": record.dataset.name,
                             "task_type": task_types.get(record.dataset.name), "arm": c.arm,
                             "predictor": c.predictor, "variant": c.feature_set, "status": c.status,
                             "metric": metric, "value": np.nan if value is None else float(value)})
    columns = ["evaluation", "kind", "component", "dataset", "task_type", "arm", "predictor", "variant",
               "status", "metric", "value"]
    return pd.DataFrame(rows, columns=columns)


def _axis_values(per_dataset: pd.DataFrame, axis: dict) -> pd.DataFrame:
    part = per_dataset[(per_dataset.evaluation == axis["evaluation"]) & (per_dataset.arm == axis["arm"])
                       & (per_dataset.metric == axis["metric"]) & (per_dataset.kind == "decision")
                       & (per_dataset.dataset != store.ALL_DATASETS)]
    variant = axis.get("feature_set")
    part = part[part.variant.isna()] if variant is None else part[part.variant == variant]
    return part[["component", "dataset", "value"]]


def behaviour_table(per_dataset: pd.DataFrame, config: dict, components) -> pd.DataFrame:
    """Per decision model and axis: equal-dataset mean with a dataset-bootstrap interval."""
    interval = config.get("interval", {})
    rows = []
    for name, axis in (config.get("axes") or {}).items():
        values = _axis_values(per_dataset, axis)
        for component in components:
            v = values[values.component == component].value.to_numpy(float)
            v = v[np.isfinite(v)]
            low, high = headline.bootstrap_ci(v, resamples=int(interval.get("resamples", 2000)),
                                              seed=int(interval.get("seed", 0)))
            rows.append({"component": component, "axis": name, "label": axis.get("label", name),
                         "better": axis.get("better", "higher"), "value": float(v.mean()) if len(v) else np.nan,
                         "ci_low": low, "ci_high": high, "datasets": int(len(v)),
                         "status": "measured" if len(v) else "not_measured",
                         "source": f"{axis['evaluation']}/{axis['arm']}/{axis.get('feature_set') or '-'}/{axis['metric']}"})
    return pd.DataFrame(rows, columns=["component", "axis", "label", "better", "value", "ci_low", "ci_high",
                                       "datasets", "status", "source"])


def cost_table(records, config: dict) -> pd.DataFrame:
    rows = []
    for record in records:
        if record.evaluation != config.get("evaluation") or record.dataset.name != store.ALL_DATASETS:
            continue
        found = {c.arm: c for c in record.configurations}
        compute = found.get(config.get("arm"))
        metrics = compute.metrics if compute else {}
        rows.append({"component": record.component.name, "kind": record.component.kind,
                     "gpu_seconds": record.cost.gpu_seconds, "requests": record.cost.requests,
                     "tokens": record.cost.tokens, "hardware": record.cost.hardware,
                     **{m: metrics.get(m) for m in config.get("metrics", ())}})
    columns = ["component", "kind", "gpu_seconds", "requests", "tokens", "hardware", *config.get("metrics", ())]
    return pd.DataFrame(rows, columns=columns)


def models_table(records, gates) -> pd.DataFrame:
    from decisionlift.core import registry

    seen = {}
    for record in records:
        seen.setdefault((record.component.kind, record.component.name), record.component.revision)
    gate_status = {}
    for record in records:
        if record.evaluation in gates:
            accepted = (record.dataset.name == store.ALL_DATASETS and bool(record.configurations)
                        and all(c.status == "ok" and c.metrics.get("accepted") == 1 for c in record.configurations))
            key = record.component.name, record.evaluation
            gate_status[key] = gate_status.get(key, True) and accepted
    rows = []
    for (kind, name), revision in sorted(seen.items()):
        try:
            plugin = registry.component(name)
        except ValueError:
            plugin = None
        row = {"kind": kind, "component": name, "revision": revision,
               "model": getattr(plugin, "model", None), "provider": getattr(plugin, "provider", None),
               "family": getattr(plugin, "family", None), "access": getattr(plugin, "access", None),
               "training": getattr(plugin, "training", None)}
        for gate in gates:
            accepted = gate_status.get((name, gate))
            row[f"gate_{gate}"] = "no_record" if accepted is None else ("accepted" if accepted else "not_accepted")
        rows.append(row)
    columns = ["kind", "component", "revision", "model", "provider", "family", "access", "training",
               *(f"gate_{gate}" for gate in gates)]
    return pd.DataFrame(rows, columns=columns)


def site_per_dataset(per_dataset: pd.DataFrame, gains: pd.DataFrame, strong: list[str], behaviour_cfg: dict):
    """Compact per-dataset rows for the results page: the behaviour axes and the paired gain."""
    parts = []
    for name, axis in (behaviour_cfg.get("axes") or {}).items():
        parts.append(_axis_values(per_dataset, axis).assign(measure=name))
    if not gains.empty:
        matrix = gains.pivot(index=["component", "dataset"], columns="predictor", values="gain")
        strong_gains = matrix.reindex(columns=strong).dropna().mean(axis=1)
        parts.append(strong_gains.rename("value").reset_index().assign(measure="utility"))
    columns = ["component", "dataset", "measure", "value"]
    parts = [p[columns] for p in parts if not p.empty]
    return pd.concat(parts, ignore_index=True) if parts else pd.DataFrame(columns=columns)


def build(suite, root: Path | None = None) -> dict[str, pd.DataFrame | dict]:
    """Every summary table of one suite (a loaded `decisionlift.suites.Suite`), in memory."""
    suite_name = suite.name
    items = list(store.iter_records(suite_name, root))
    records = [r for _, r in items]
    for record in records:
        if record.suite != suite_name:
            raise ValueError(f"A {record.suite} record is stored under suite {suite_name}")
    task_types = _task_types()
    per_dataset = per_dataset_table(records, task_types)
    config = {**suite.headline, "expected_datasets": list(suite.datasets)}
    scores = headline.headline_scores(records, task_types)
    table, context = headline.leaderboard(scores, config)
    decision_components = sorted({r.component.name for r in records if r.component.kind == "decision"})
    behaviour = behaviour_table(per_dataset, suite.behaviour, decision_components)
    cost = cost_table(records, suite.cost)
    leaderboard = pd.DataFrame({"component": pd.Series(decision_components, dtype=object)}).merge(table, on="component", how="left")
    for axis in AXES:
        values = behaviour[behaviour.axis == axis].set_index("component").value
        leaderboard[axis] = leaderboard.component.map(values)
    per_1000 = (suite.cost.get("metrics") or [None])[0]
    if per_1000 and not cost.empty:
        leaderboard["gpu_seconds_per_1000_requests"] = leaderboard.component.map(cost.set_index("component")[per_1000])
        leaderboard["hardware"] = leaderboard.component.map(cost.set_index("component").hardware)
    leaderboard["status"] = config.get("status", headline.PROPOSED)
    leaderboard = leaderboard.sort_values(["utility", "component"], ascending=[False, True],
                                          na_position="last", kind="mergesort").reset_index(drop=True)
    sources = {"suite": suite_name, "suite_version": suite.version, "records": len(items),
               "record_sha256": {str(p.relative_to(store.suite_root(suite_name, root)).as_posix()):
                                 artifacts.sha256_file(p) for p, _ in items},
               "headline": {k: context[k] for k in ("status", "strong_predictors", "strong_predictor_rule",
                                                     "mean_kendall_tau")},
               "metrics": HEADLINE_METRICS}
    return {"records": record_table(items), "per_dataset": per_dataset, "leaderboard": leaderboard,
            "paired_gains": context["gains"],
            "predictor_matrix": context["matrix"], "rank_agreement": context["rank_agreement"],
            "behaviour": behaviour, "cost": cost, "models": models_table(records, suite.gates),
            "site_per_dataset": site_per_dataset(per_dataset, context["gains"], context["strong_predictors"],
                                                 suite.behaviour),
            "_sources": sources}


def collect(suite, root: Path | None = None) -> Path:
    """Rebuild `results/<suite>/summaries/` from the score records; returns the folder."""
    suite_name = suite.name
    built = build(suite, root)
    folder = store.summaries_dir(suite_name, root)
    folder.mkdir(parents=True, exist_ok=True)
    for name in TABLES:
        table = built[name]
        table.to_csv(folder / f"{name}.csv", index=False, lineterminator="\n")
        table.to_parquet(folder / f"{name}.parquet", index=False)
    (folder / "sources.json").write_text(json.dumps(built["_sources"], indent=1, sort_keys=True) + "\n",
                                         encoding="utf-8", newline="\n")
    artifacts.write_manifest(folder)
    return folder


def load(suite_name: str, root: Path | None = None) -> dict[str, pd.DataFrame]:
    """The written summary tables (Parquet), for reports that never read records or artifacts."""
    folder = store.summaries_dir(suite_name, root)
    missing = [n for n in TABLES if not (folder / f"{n}.parquet").is_file()]
    if missing:
        raise FileNotFoundError(f"Summaries missing in {folder}: {missing}; run `decisionlift collect`")
    problems = artifacts.verify_manifest(folder)
    if problems:
        raise ValueError(f"Summary files differ from their release manifest: {problems[:3]}")
    out = {name: pd.read_parquet(folder / f"{name}.parquet") for name in TABLES}
    out["_sources"] = json.loads((folder / "sources.json").read_text(encoding="utf-8"))
    return out
