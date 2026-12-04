"""TEMPORARY: the path-keyed code identities used before 3 December 2026.

Before run identities moved to declared config versions (decisionlift/core/provenance.py), results
were keyed by `code_identity`, a digest of {repository-relative path: source checksum}. These
formulas are kept only so tests and the future re-keying migration can recompute the keys of
existing records, exports and PCA partitions. The source paths are historical: pass `root`
(a checkout of the `pre-decisionlift` tag) to reproduce a recorded identity.

Import this module only from tests and that migration tool, never from production code.
Delete it once the migration has run and been verified.
"""

from __future__ import annotations

import hashlib
from pathlib import Path

from decisionlift.core.utils import paths
from decisionlift.core.utils.serialization import digest, file_sha256

#: The source lists the removed callers passed to `code_identity`, at their historical paths
#: (the identity is path-keyed): evaluate them against a checkout of the `pre-decisionlift` tag.
OLD_SOURCES = {
    "A1_analysis": ["src/evaluation/comparison_report.py", "src/evaluation/decision_comparison.py",
                    "src/evaluation/decision_diagnostics.py", "src/evaluation/zero_shot.py",
                    "src/evaluation/model_properties.py", "src/evaluation/study_export.py"],
    "A2_analysis": ["src/evaluation/robustness_export.py", "src/evaluation/robustness.py",
                    "src/evaluation/replay_batches.py", "src/evaluation/field_presentation.py",
                    "src/evaluation/replay_evidence.py", "src/evaluation/decision_comparison.py",
                    "src/evaluation/zero_shot.py", "src/evaluation/notebook_evidence.py",
                    "src/evaluation/study_export.py"],
    "A3_analysis": ["src/evaluation/geometry.py", "src/evaluation/decision_comparison.py",
                    "src/evaluation/geometry_study.py", "src/evaluation/geometry_export.py"],
    "A3_protocol": ["src/evaluation/geometry_study.py", "src/evaluation/geometry.py",
                    "src/evaluation/decision_comparison.py"],
    "pca_implementation": ["src/evaluation/embedding_control.py", "src/evaluation/pca_cache.py"],
    "fold_protocol": ["src/evaluation/protocol.py", "src/evaluation/metrics.py", "src/evaluation/records.py",
                      "src/evaluation/features.py", "src/evaluation/text_overlap.py"],
    "campaign_settings": ["src/evaluation/models.py", "src/evaluation/limix_preprocessing.py",
                          "src/evaluation/protocol.py", "src/evaluation/features.py",
                          "src/evaluation/metrics.py", "src/evaluation/records.py",
                          "src/evaluation/text_overlap.py", "src/evaluation/campaign.py",
                          "src/evaluation/embedding_control.py", "src/evaluation/ag_mm.py",
                          "src/evaluation/widths.py", "src/evaluation/design.py",
                          "src/evaluation/pca_cache.py", "src/evaluation/prepare_pca.py",
                          "src/evaluation/tar.py", "src/evaluation/label_probe.py",
                          "src/evaluation/data_efficiency.py"],
    "text_embeddings": ["src/data/text_embeddings.py"],
    "attribution": ["src/evaluation/attribution.py"],
    "label_probe": ["src/evaluation/label_probe.py"],
    "features": ["src/jev/features.py", "src/jev/provider.py", "src/jev/requests.py", "src/jev/question_bank.py",
                 "src/jev/templates.py", "src/utils/serialization.py"],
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
    from decisionlift.evaluations.A.comparison_report import _cohort_metadata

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
    from decisionlift.core.utils.config import identity_view, load_yaml
    from decisionlift.evaluations.A.robustness_export import SCHEMA, _release_selectors
    from decisionlift.evaluations.common.acceptance import EXECUTION_FIELDS
    from decisionlift.evaluations.common.cohorts import cohort_record

    # Study keys renamed on 3 December 2026 keep their recorded names through identity_view.
    settings = {k: v for k, v in identity_view(cfg).items() if k not in EXECUTION_FIELDS and k != "scientific_dispatch"}
    record = cohort_record(cohort)
    return digest({"behavior": settings, "schema": SCHEMA, "cohort": record, "reporting": load_yaml("A2/reporting"),
                   "selectors": _release_selectors(record["decision_roster"]),
                   "analysis": code_identity(OLD_SOURCES["A2_analysis"], root)})


def a3_analysis_identity(cfg, cohort=None, root=None) -> str:
    """The removed `geometry_export.analysis_identity` (A3 geometry export)."""
    from decisionlift.evaluations.A.geometry_export import SCHEMA
    from decisionlift.evaluations.common.cohorts import cohort_record

    return digest({"geometry": cfg, "schema": SCHEMA, **cohort_record(cohort),
                   "code": code_identity(OLD_SOURCES["A3_analysis"], root)})


def pca_implementation_identity(root=None) -> str:
    """The removed `pca_cache.implementation_identity` (part of every PCA partition key)."""
    return code_identity(OLD_SOURCES["pca_implementation"], root)
