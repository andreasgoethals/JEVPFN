"""A1: publish the CPU analysis as a ZIP keyed by the selected decision-model roster; render it locally.

The Mindwell CPU job (`scripts/slurm/A1_outputs.slurm`) reads every complete published
feature store on GPFS PROJECT and writes one compact ZIP with the label-free comparison
tables, the output-shape, pairwise and leave-one-out consensus tables, the joint-request
stand-alone quality/calibration tables (labels used for scoring only) and the model profile
(compute time from the Slurm ledger). Row-level data stay on PROJECT.
"""

import argparse
import json
import os
import tempfile
from pathlib import Path

import pandas as pd

from decisionlift.core.provenance import run_identity, versions
from decisionlift.core.utils import paths
from decisionlift.core.utils.config import load_config, load_yaml
from decisionlift.core.utils.files import atomic_replace
from decisionlift.core.utils.locking import file_lock
from decisionlift.core.utils.serialization import digest, file_sha256
from decisionlift.evaluations.A.zero_shot import direct_scores
from decisionlift.evaluations.common import study_export
from decisionlift.evaluations.common.decision_comparison import Comparison, compare_saved_features
from decisionlift.evaluations.common.decision_diagnostics import (
    inspect_cases,
    peer_majority_agreement,
)

TABLES = (
    "inventory",
    "coverage",
    "pairs",
    "consensus",
    "distributions",
    "row_summary",
    "vote_patterns",
    "cases",
    "peer_majority",
    "output_shape",
    "level_histogram",
    "loo_consensus",
    "quality",
    "reliability",
    "model_profile",
)
SCHEMA = "jevpfn.rq1a.report.v2"


def report_config(cohort=None):
    from decisionlift.evaluations.common.cohorts import cohort_record

    cfg = load_config("A1")
    selected = cohort_record(cohort)
    configured = cfg["comparison"]["providers"]
    if set(selected["decision_roster"]) - set(configured):
        raise ValueError("A1 and the selected decision-model roster disagree")
    cfg["comparison"]["providers"] = selected["decision_roster"]
    cfg["decision_cohort"] = selected["decision_cohort"]
    cfg["decision_model_versions"] = selected["decision_model_versions"]
    pins = load_yaml("B1")["dataset_feature_artifacts"]
    for dataset, providers in pins.items():
        for provider, modes in providers.items():
            if provider not in selected["decision_roster"]:
                continue
            specific = (
                cfg["comparison"]["artifacts"].setdefault(dataset, {}).setdefault(provider, {})
            )
            for mode, identity in modes.items():
                if specific.setdefault(mode, identity) != identity:
                    raise ValueError("A1 and RQ2 select different decision features")
    return cfg


def _cohort_metadata(cfg):
    """Recorded roster and producer versions for the scientific scope, including historical subsets."""
    providers = (cfg.get("comparison") or {}).get("providers", [])
    versions = cfg.get("decision_model_versions")
    if versions is None:
        from decisionlift.evaluations.common.design import decision_versions

        versions = decision_versions(providers)
    else:
        by_provider = {v["provider"]: v for v in versions}
        if len(by_provider) != len(versions) or set(providers) - by_provider.keys():
            raise ValueError("A1 configuration lacks an unambiguous recorded version for each selected provider")
        versions = [by_provider[p] for p in providers]
    if len(set(providers)) != len(providers):
        raise ValueError("A1 configuration repeats a decision model")
    return {"decision_cohort": cfg.get("decision_cohort"), "decision_roster": list(providers),
            "decision_models": len(versions), "decision_model_versions": versions, "roster_sha256": digest(versions)}


def analysis_identity(cfg):
    # API prices and notebook-only settings do not change label-free comparisons.

    comparison = dict(cfg.get("comparison") or {})
    if "artifacts" in comparison and "providers" in comparison:
        included = set(comparison["providers"])
        chosen = {d: {p: v for p, v in pins.items() if p in included} for d, pins in comparison["artifacts"].items()}
        comparison["artifacts"] = {d: v for d, v in chosen.items() if v}
    return digest({"catalog": cfg.get("catalog"), "dataset_selection": cfg.get("dataset_selection"),
                   "comparison": comparison, "cohort": _cohort_metadata(cfg), "analysis": versions("A1")})


def report_path(cohort=None):
    from decisionlift.evaluations.common.cohorts import cohort_key

    return paths.results_dir("outputs", f"comparison.{cohort_key(cohort)}.zip", phase="A1")


def write_report(result, cfg, target, *, origin, joint_rows):
    """Atomically publish a complete report. Member hashes also bind scientific scope."""
    return study_export.write_export(
        target, {name: result.table(name) for name in TABLES}, schema=SCHEMA,
        identity=analysis_identity(cfg), origin=origin, extra={"joint_rows": joint_rows, **_cohort_metadata(cfg)},
        run=run_identity("A1"))


def read_tables(cfg, target=None, *, allow_previous_roster=False, cohort=None):
    """Read the current or legacy filename. A valid but stale archive supplies no measurements."""
    if target is None:
        from decisionlift.evaluations.common.cohorts import cohort_name

        selected = cfg.get("decision_cohort")
        if cohort is not None:
            target = report_path(cohort)
        else:
            target = report_path() if not selected or selected == cohort_name() else report_path(selected)
        legacy = target.with_name("comparison.zip")
        if not target.exists() and legacy.is_file():
            target = legacy
    frames, meta = study_export.read_export(target, schema=SCHEMA, tables=TABLES)
    if meta["status"] != "verified_export":
        return {}, {**meta, "status": "awaiting_cpu_report" if meta["status"] == study_export.AWAITING else meta["status"]}
    status = "verified_snapshot"
    pending = []
    selected_cfg = cfg
    if meta.get("config_sha256") != analysis_identity(cfg):
        from copy import deepcopy

        if not allow_previous_roster:
            return {}, {**meta, "status": "superseded_configuration"}
        previous = set(frames["inventory"].get("provider", []))
        configured = cfg["comparison"]["providers"]
        historical = deepcopy(cfg)
        historical["comparison"]["providers"] = [p for p in configured if p in previous]
        historical["decision_cohort"] = meta.get("decision_cohort")
        if (not previous < set(configured)
                or analysis_identity(historical) != meta.get("config_sha256")):
            return {}, {**meta, "status": "superseded_configuration"}
        pending = [p for p in configured if p not in previous]
        selected_cfg = historical
        status = "verified_previous_roster"
    if any(meta.get(k) != v for k, v in _cohort_metadata(selected_cfg).items()):
        raise ValueError("A1 archive cohort metadata differs from its scientific configuration")
    return frames, {**meta, "status": status, "unassessed_additions": pending}


def read_report(cfg, target=None, *, allow_previous_roster=False, cohort=None):
    """Show discovery status to notebooks and require an explicitly selected file to match."""
    frames, meta = read_tables(cfg, target, cohort=cohort, allow_previous_roster=allow_previous_roster)
    if target is not None and meta["status"] == "superseded_configuration":
        raise ValueError("Comparison report configuration differs")
    result = Comparison()
    result.frames["inventory"] = [pd.DataFrame(columns=["provider", "status"])]
    result.frames.update({name: [frame] for name, frame in frames.items()})
    return result, meta


def model_profile(cfg):
    """Model properties plus successful GPU-hours per 1,000 distinct requests (compute only)."""
    from decisionlift.evaluations.A import model_properties
    from decisionlift.features.extraction.token_audit import saved_request_audit

    ledger = read_compute_ledger(paths.outputs_dir() / cfg["comparison"]["compute_ledger"])
    audit = saved_request_audit()
    compute = model_properties.compute_per_thousand(ledger, audit, cfg["comparison"]["providers"])
    profile = model_properties.profile_table(compute)
    return profile[profile.provider.isin(cfg["comparison"]["providers"])].reset_index(drop=True)


def build(*, cohort=None):
    study_export.require_mindwell_cpu("A1 outputs")
    cfg = report_config(cohort)
    target = report_path() if cohort is None else report_path(cohort)
    target.parent.mkdir(parents=True, exist_ok=True)
    with file_lock(target.with_suffix(".lock")):
        result = compare_saved_features(cfg, workers=int(os.environ.get("SLURM_CPUS_PER_TASK", 1)))
        if result.table("pairs").empty:
            raise ValueError("At least two complete published providers are required for A1")
        inspect_cases(result)
        result.frames["peer_majority"] = [peer_majority_agreement(result)]
        quality, reliability = direct_scores(cfg=cfg)
        result.frames["quality"] = [quality]
        result.frames["reliability"] = [reliability]
        result.frames["model_profile"] = [model_profile(cfg)]
        rows = result.table("row_diagnostics")
        with tempfile.TemporaryDirectory(dir=target.parent) as work:
            candidate = Path(work) / "joint_rows.parquet"
            rows.to_parquet(candidate, index=False)
            checksum = file_sha256(candidate)
            name = f"joint_rows_{checksum}.parquet"
            atomic_replace(candidate, target.parent / name)
        write_report(
            result,
            cfg,
            target,
            origin=study_export.job_origin(),
            joint_rows={"name": name, "rows": len(rows), "sha256": checksum},
        )
        print(f"{target}  SHA256 {file_sha256(target)}", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cohort", metavar="COHORT")
    build(cohort=parser.parse_args().cohort)


# ---- Notebook views of the verified export (compact tables only; nothing is recomputed) ----

def dataset_mode_table(table, metrics):
    """Per model × dataset × request mode: distinct inputs, text fields with equal weight."""
    if table.empty:
        return pd.DataFrame(columns=["task", "dataset", "representation", "provider", *metrics])
    present = [m for m in metrics if m in table]
    frame = table[table.weighting.eq("unique_inputs")]
    return (frame.groupby(["task", "dataset", "representation", "provider"], sort=False)[present]
            .mean().reset_index())


def equal_dataset_table(table, metrics):
    """Per task, mode and model: equal dataset weight over `dataset_mode_table` rows."""
    frame = dataset_mode_table(table, metrics)
    if frame.empty:
        return frame
    present = [m for m in metrics if m in frame]
    out = frame.groupby(["task", "representation", "provider"], sort=False)[present].mean()
    out["datasets"] = frame.groupby(["task", "representation", "provider"], sort=False).size()
    return out.reset_index()


def pairwise_table(pairs):
    """Per task and mode, every model pair with equal dataset weight."""
    from decisionlift.evaluations.common.decision_comparison import dataset_balanced

    if pairs.empty or "top_agreement" not in pairs:
        return pd.DataFrame()
    frame = pairs[pairs.weighting.eq("unique_inputs")]
    tables = [dataset_balanced(rows, ["model_a", "model_b"], ["top_agreement", "total_variation", "earth_movers"])
              .assign(task=task, representation=mode)
              for (task, mode), rows in frame.groupby(["task", "representation"], sort=False)]
    return pd.concat(tables, ignore_index=True) if tables else pd.DataFrame()


OUTPUT_SHAPE_METRICS = ["mean_top_probability", "confident_share", "mean_normalized_entropy",
                        "mean_level_std", "expected_level_mean", "expected_level_median",
                        "expected_level_q1", "expected_level_q3"]
CONSENSUS_METRICS = ["top_agreement", "distance", "expected_level_difference", "coverage"]


def describe_receipt(receipt):
    """The notebook's one-line export identity, or its explicit waiting state."""
    if receipt["status"] == "awaiting_cpu_report":
        return study_export.describe({"status": study_export.AWAITING,
                                      "path": receipt.get("path", str(report_path()))})
    if receipt["status"] == "superseded_configuration":
        return f"Waiting for a matching A1 export. The archive at {receipt['path']} uses earlier settings."
    return study_export.describe(receipt)


def read_compute_ledger(path=None):
    """The Slurm compute ledger (written by the platform's compute ledger), or ``None`` when absent."""
    path = Path(path or paths.outputs_dir() / "compute_ledger.json")
    return json.loads(path.read_text(encoding="utf-8")) if path.is_file() else None
