"""Read-only analysis of explicit, bounded real-text Experiment 0 diagnostics.

Pass exact report files; never silently mix historical versions or dispatch new calls.
The inference entry points remain the bounded local Jev/GPU contracts in Experiment 0.
"""

import json
from pathlib import Path

import numpy as np
import pandas as pd

from decisionlift.core.utils import paths
from decisionlift.core.utils.serialization import file_sha256
from decisionlift.features.extraction.semantic_contracts import robustness_summary


def analyze(reports):
    rows, identities = [], set()
    for filename in reports:
        path = Path(filename)
        sha = file_sha256(path)
        if sha in identities:
            raise ValueError("The same diagnostic report was supplied twice")
        identities.add(sha)
        report = json.loads(path.read_text(encoding="utf-8"))
        if report.get("status") not in {
            "gpu_contracts_passed_requires_review",
            "jev_dataset_robustness_requires_review",
        }:
            raise ValueError("Cannot analyze a failed diagnostic as completed evidence")
        detail = report.get("real_prompt_robustness", report.get("prompt_robustness", {}))
        records = detail.get("probes", report.get("attempts", []))
        if not records or not all(r["probe"].startswith("real_") for r in records):
            raise ValueError(
                "Use completed real-text diagnostics, not synthetic known-answer tests"
            )
        comparison = robustness_summary(records)
        settings = report.get("settings") or {}
        provider = report.get("provider") or settings.get("provider", "jev")
        model = report.get("model") or settings.get("model")
        revision = settings.get("version") or settings.get("revision") or report.get("version")
        for item in comparison["comparisons"]:
            rows.append({"provider": provider, "recorded_model": model, "recorded_revision": revision,
                         "source_sha256": sha, "source": str(path), **item})
    return pd.DataFrame(rows)


def _read(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def _reports(folder):
    return [(p, _read(p)) for p in sorted(folder.glob("*.json"))]


def prompt_evidence(report_paths=None):
    """Analyze explicit local receipts, retaining their bank IDs, dates and hashes.

    Defaults to the real Jev receipt and latest real GPU contract for each provider.
    Different reports are plotted separately; they are never pooled into a rate.
    """
    folder = paths.manifests_dir("0") / "before_extraction"
    if report_paths is None:
        jev = folder / "jev_dataset_robustness.json"
        report_paths = [jev] if jev.is_file() else []
        grouped = {}
        for p, r in _reports(folder / "gpu_contracts"):
            if r.get("status") == "gpu_contracts_passed_requires_review" and r.get("real_prompt_robustness"):
                grouped.setdefault(r["provider"], []).append((r.get("created_utc", ""), p))
        report_paths += [max(items)[1] for items in grouped.values()]
    tables, probabilities, provenance = [], [], []
    for filename in report_paths:
        source = Path(filename)
        report = _read(source)
        table = analyze([source])
        table["created_utc"] = report.get("created_utc")
        table["variant"] = table.probe.str.split("__").str[-1]
        table["dataset_id"] = table.probe.str.removeprefix("real_").str.split("__").str[0]
        tables.append(table)
        detail = report.get("real_prompt_robustness", report.get("prompt_robustness", {}))
        records = detail.get("probes", report.get("attempts", []))
        for record in records:
            features = record["features"]
            if "expected_direction" in features:
                vector = np.array([features[f"p_{i}"] for i in range(9)], dtype=float)
                mean = float(vector @ np.arange(-4, 5))
                probabilities.append({"provider": table.provider.iloc[0], "probe": record["probe"],
                                      "mean": mean, "variance": float(vector @ (np.arange(-4, 5) - mean) ** 2),
                                      "probabilities": vector.tolist(), "source_sha256": file_sha256(source)})
        provenance.append({"path": str(source), "sha256": file_sha256(source),
                           "created_utc": report.get("created_utc"), "status": report["status"],
                           "scope": "selected diagnostic inputs; not a population estimate or current-code acceptance",
                           "input_sets": sorted({r.get("provenance", {}).get("input_set_id")
                                                 for r in records if r.get("provenance", {}).get("input_set_id")})})
    return (pd.concat(tables, ignore_index=True) if tables else pd.DataFrame(),
            pd.DataFrame(probabilities), provenance)
