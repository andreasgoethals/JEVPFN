"""TEMPORARY: the path-keyed code identities used before 3 December 2026.

Before run identities moved to declared config versions (src/utils/provenance.py), results
were keyed by `code_identity`, a digest of {repository-relative path: source checksum}. These
formulas are kept only so tests and the future re-keying migration can recompute the keys of
existing records, exports and PCA partitions. Pass `root` to evaluate an older checkout.

Import this module only from tests and that migration tool, never from production code.
Delete it once the migration has run and been verified.
"""

from __future__ import annotations

import hashlib
from pathlib import Path

from src.utils import paths
from src.utils.serialization import digest, file_sha256

#: The source lists the removed callers passed to `code_identity` (relative to the root).
OLD_SOURCES = {
    "A1_analysis": ["src/A/comparison_report.py", "src/benchmark/behaviour/decision_comparison.py",
                    "src/benchmark/behaviour/decision_diagnostics.py", "src/A/zero_shot.py",
                    "src/benchmark/behaviour/model_properties.py", "src/benchmark/utility/study_export.py"],
    "A2_analysis": ["src/A/robustness_export.py", "src/benchmark/behaviour/robustness.py",
                    "src/benchmark/behaviour/replay_batches.py", "src/benchmark/behaviour/field_presentation.py",
                    "src/benchmark/behaviour/replay_evidence.py", "src/benchmark/behaviour/decision_comparison.py",
                    "src/A/zero_shot.py", "src/stages/notebook_evidence.py",
                    "src/benchmark/utility/study_export.py"],
    "A3_analysis": ["src/benchmark/behaviour/geometry.py", "src/benchmark/behaviour/decision_comparison.py",
                    "src/benchmark/behaviour/geometry_study.py", "src/A/geometry_export.py"],
    "A3_protocol": ["src/benchmark/behaviour/geometry_study.py", "src/benchmark/behaviour/geometry.py",
                    "src/benchmark/behaviour/decision_comparison.py"],
    "pca_implementation": ["src/benchmark/utility/embedding_control.py", "src/benchmark/utility/pca_cache.py"],
    "fold_protocol": ["src/benchmark/utility/protocol.py", "src/benchmark/utility/metrics.py", "src/benchmark/utility/records.py",
                      "src/benchmark/utility/features.py", "src/benchmark/utility/text_overlap.py"],
    "campaign_settings": ["src/benchmark/utility/predictors.py", "src/models/predictors/limix_preprocessing.py",
                          "src/benchmark/utility/protocol.py", "src/benchmark/utility/features.py",
                          "src/benchmark/utility/metrics.py", "src/benchmark/utility/records.py",
                          "src/benchmark/utility/text_overlap.py", "src/benchmark/utility/campaign.py",
                          "src/benchmark/utility/embedding_control.py", "src/models/predictors/ag_mm_backend.py",
                          "src/benchmark/utility/widths.py", "src/benchmark/utility/design.py",
                          "src/benchmark/utility/pca_cache.py", "src/benchmark/utility/prepare_pca.py",
                          "src/models/encoders/tar.py", "src/benchmark/utility/label_probe.py",
                          "src/benchmark/utility/data_efficiency.py"],
    "text_embeddings": ["src/benchmark/extraction/text_embeddings.py"],
    "attribution": ["src/benchmark/utility/attribution.py"],
    "label_probe": ["src/benchmark/utility/label_probe.py"],
}


def _source_hash(path: Path) -> str:
    return hashlib.sha256(path.read_bytes().replace(b"\r\n", b"\n")).hexdigest()


def code_identity(relative_files=None, root=None) -> str:
    """The removed `provenance.code_identity`: {relative path: checksum}, so path-keyed."""
    root = Path(root or paths.REPO_ROOT)
    files = (sorted((root / "src").rglob("*.py")) if relative_files is None
             else sorted(root / name for name in relative_files))
    return digest({p.relative_to(root).as_posix(): (_source_hash(p) if p.suffix == ".py" else file_sha256(p))
                   for p in files})


def a1_analysis_identity(cfg, root=None) -> str:
    """The removed `comparison_report.analysis_identity` (A1 comparison export)."""
    from src.A.comparison_report import _cohort_metadata

    comparison = dict(cfg.get("comparison") or {})
    if "artifacts" in comparison and "providers" in comparison:
        included = set(comparison["providers"])
        chosen = {d: {p: v for p, v in pins.items() if p in included} for d, pins in comparison["artifacts"].items()}
        comparison["artifacts"] = {d: v for d, v in chosen.items() if v}
    return digest({"catalog": cfg.get("catalog"), "dataset_selection": cfg.get("dataset_selection"),
                   "comparison": comparison, "cohort": _cohort_metadata(cfg),
                   "analysis": code_identity(OLD_SOURCES["A1_analysis"], root)})


def a2_analysis_identity(cfg, cohort=None, root=None) -> str:
    """The removed `robustness_export.analysis_identity` (A2 stability export)."""
    from src.A.robustness_export import SCHEMA, _release_selectors
    from src.benchmark.utility.acceptance import EXECUTION_FIELDS
    from src.benchmark.utility.cohorts import cohort_record
    from src.utils.config import load_yaml

    settings = {k: v for k, v in cfg.items() if k not in EXECUTION_FIELDS and k != "scientific_dispatch"}
    record = cohort_record(cohort)
    return digest({"behavior": settings, "schema": SCHEMA, "cohort": record, "reporting": load_yaml("A2/reporting"),
                   "selectors": _release_selectors(record["decision_roster"]),
                   "analysis": code_identity(OLD_SOURCES["A2_analysis"], root)})


def a3_analysis_identity(cfg, cohort=None, root=None) -> str:
    """The removed `geometry_export.analysis_identity` (A3 geometry export)."""
    from src.A.geometry_export import SCHEMA
    from src.benchmark.utility.cohorts import cohort_record

    return digest({"geometry": cfg, "schema": SCHEMA, **cohort_record(cohort),
                   "code": code_identity(OLD_SOURCES["A3_analysis"], root)})


def pca_implementation_identity(root=None) -> str:
    """The removed `pca_cache.implementation_identity` (part of every PCA partition key)."""
    return code_identity(OLD_SOURCES["pca_implementation"], root)
