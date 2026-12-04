"""Identity of the tested evaluation pipeline, independent of execution switches.

B0 reports this identity. Its reviewed acceptance must carry the same
value when benchmarking starts. Printing it never grants approval or runs models.
"""

import json

from decisionlift.core.provenance import frozen_sources, source_hash, versions
from decisionlift.core.registry import load_catalog, semantics_catalog
from decisionlift.core.utils import paths
from decisionlift.core.utils.config import identity_view, load_yaml
from decisionlift.core.utils.serialization import digest

GROUP_B_CONFIGS = ("B6/text_column_refits", "B5")
PROVIDER_FIELDS = frozenset({"candidate_extractors", "initial_decision_providers", "decision_extensions",
                             "feature_selectors", "dataset_feature_artifacts"})
EXECUTION_FIELDS = frozenset({"enabled", "prepare_enabled", "training_enabled", "pilot_enabled",
                              "gate_acceptance", "pilot_acceptance", "status"})

#: Configs whose declared versions identify the code that constructs, fits, scores, stores or
#: verifies accepted benchmark folds (replacing the earlier per-module source checksums).
#: Frozen third-party code (vendored TAR, data-source snapshots) keeps content checksums.
PIPELINE_VERSIONS = ("feature_creation", "feature_creation/text_embeddings", "B0", "B1", "B1/models",
                     "B1/protocol", "B2", "B3", "B4", "B5", "B6")


def evaluation_identity():
    main = load_yaml("B1")
    catalog = load_yaml("B1/models")["models"]
    phases = {"B1": main}
    for phase in ("B2", "B3", "B4"):
        phases[phase] = load_yaml(phase)
    feature_fields = (
        "random_seed",
        "candidate_models",
        "candidate_combinations",
        "modes",
        "views",
        "dataset_selection",
    )
    body = {
        "schema": "jevpfn.evaluation_contract.v3",
        "dataset_catalog": load_catalog()["datasets"],
        "dataset_semantics": semantics_catalog()["datasets"],
        "environment": source_hash(paths.REPO_ROOT / "pyproject.toml"),
        "versions": versions(*PIPELINE_VERSIONS),
        "frozen_sources": frozen_sources(),
        "models": {
            name: {key: cfg.get(key) for key in ("runtime", "interface", "model_generation")}
            for name, cfg in catalog.items()
        },
        "evaluation": load_yaml("B1/protocol")["evaluation"],
        "features": {
            phase: {key: cfg.get(key) for key in feature_fields} for phase, cfg in phases.items()
        },
        "embeddings": {
            key: load_yaml("B2")[key] for key in ("encoders", "pca_grid")
        },

        "a2_questions": source_hash(paths.config_file("A2_question_versions.csv")),

        "downstream_contracts": {
            name: {k:v for k,v in identity_view(load_yaml(name)).items() if k not in EXECUTION_FIELDS | PROVIDER_FIELDS}
            for name in ("A0", "A2", "A3", "B0")
        },
        "tar": {k: v for k, v in load_yaml("B3").items()
                if k not in EXECUTION_FIELDS | PROVIDER_FIELDS},
        "native_models": load_yaml("B4")["candidate_models"],
        # B6/B5 scientific settings; execution switches and status labels stay outside,
        # as for the other phases.
        "group_b": {
            name: {k: v for k, v in load_yaml(name).items() if k not in EXECUTION_FIELDS | PROVIDER_FIELDS}
            for name in GROUP_B_CONFIGS
        },
        "encoder_definitions": {
            name: {key: value for key, value in cfg.items() if key != "enabled"}
            for name, cfg in load_yaml("feature_creation/embedding_models")["models"].items()
        },
    }
    return digest(body)


def decision_input_identity(providers):
    """Bind the scoped selectors and artifact pins, including inherited per-phase overrides."""
    from decisionlift.evaluations.common.design import decision_versions

    scoped = {}
    for phase in ("B1", "B2", "B3",
                  "B4", *GROUP_B_CONFIGS):
        config = load_yaml(phase)
        selectors = config.get("feature_selectors", {})
        pins = config.get("dataset_feature_artifacts", {})
        scoped[phase] = {
            "selectors": {p: selectors.get(p) for p in providers},
            "pins": {dataset: {p: items[p] for p in providers if p in items}
                     for dataset, items in pins.items() if any(p in items for p in providers)},
        }
    return digest({"decision_model_versions": decision_versions(providers), "phase_inputs": scoped})


if __name__ == "__main__":
    print(json.dumps({"evaluation_identity": evaluation_identity()}))
