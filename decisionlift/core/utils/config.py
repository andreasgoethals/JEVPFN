"""Read and validate inspection configuration using the repository's YAML convention.

Resolved notebook copies go beside their local figures. Live Jev and modelling switches remain disabled.
Phase configs may extend one other YAML file; package and credential loading stay separate.
"""

from __future__ import annotations

import copy
import math
import os

import yaml

from decisionlift.core.utils import paths
from decisionlift.core.utils.serialization import digest, write_json


def load_yaml(name: str, *, _seen: tuple[str, ...] = ()) -> dict:
    path = paths.config_path(name)
    # One file per experiment: `sections:` holds its further named configurations (B1/models).
    section = paths.config_section(name)
    key = f"{path}#{section}" if section is not None else str(path)
    if key in _seen:
        raise ValueError("Cyclic configuration inheritance.")
    with path.open(encoding="utf-8") as handle:
        child = yaml.safe_load(handle)
    if not isinstance(child, dict):
        raise ValueError("Configuration must be a mapping.")
    sections = child.pop("sections", None) or {}
    if section is not None:
        if section not in sections or not isinstance(sections[section], dict):
            raise ValueError(f"Unknown config section: {name}")
        child = copy.deepcopy(sections[section])
    # An integer `version:` is the run-identity version (provenance.config_version), not
    # configuration content: config digests stay unchanged when only the version is bumped.
    if isinstance(child.get("version"), int) and not isinstance(child["version"], bool):
        child.pop("version")
    parent = child.pop("extends", None)
    if parent is None:
        return child
    return _merge(load_yaml(parent, _seen=(*_seen, key)), child)


def identity_view(value):
    """The form of a configuration that enters stored identities.

    A mapping entry may declare `identity_key`: the name it had when its records were made.
    Identities digest the entry under that name, without the field, so renaming a readable
    key (A2 `replay` was `B1_replay`) leaves every recorded identity valid.
    """
    if isinstance(value, dict):
        out = {}
        for key, item in value.items():
            item = identity_view(item)
            if isinstance(item, dict) and "identity_key" in item:
                key = item.pop("identity_key")
            if key in out:
                raise ValueError(f"Two configuration entries share the identity key {key!r}")
            out[key] = item
        return out
    if isinstance(value, list):
        return [identity_view(item) for item in value]
    return value


def _merge(parent: dict, child: dict) -> dict:
    result = copy.deepcopy(parent)
    for key, value in child.items():
        result[key] = (
            _merge(result[key], value)
            if isinstance(value, dict) and isinstance(result.get(key), dict)
            else value
        )
    return result


def load_config(name: str = "audit") -> dict:
    """Load an exploration/feature config; never read credentials or load .env."""
    cfg = load_yaml(name)
    price = os.environ.get("JEV_INPUT_PRICE_PER_MILLION")
    if price is not None:
        cfg["cost"]["input_price_per_million"] = float(price)
        cfg["cost"]["price_source"] = "environment"
    else:
        cfg["cost"]["price_source"] = "config"
    validate_config(cfg)
    return cfg


def validate_config(cfg: dict) -> None:
    if cfg["dataset_collection"] != "multabench_core_text":
        raise ValueError("The dataset collection must remain the core MulTaBench text collection.")
    if cfg["jev"]["enabled"] is not False or cfg["downstream"]["enabled"] is not False:
        raise ValueError("Jev API calls and modelling are disabled in inspection configuration.")
    if cfg.get("feature_creation", {}).get("enabled", False) is not False:
        raise ValueError("Live feature creation is disabled in inspection configuration.")
    if "feature_creation" in cfg:
        feature = cfg["feature_creation"]
        modes = feature["modes"]
        if not modes or len(modes) != len(set(modes)) or not set(modes) <= {"per_column", "joint"}:
            raise ValueError("Feature modes must be distinct per_column/joint blocks.")
        if feature["missing_text_policy"] != "skip_empty_store_nan":
            raise ValueError("Empty inputs must be skipped and stored as missing features.")
        paths.jev_cache_path(feature["feature_directory"])
    if cfg["jev"]["representation"] not in {"per_column", "joint", "per_column_and_joint"}:
        raise ValueError("Unknown representation mode.")
    if cfg["jev"]["include_non_text_features"] is not False:
        raise ValueError("Non-text features are excluded from Jev requests.")
    if cfg["jev"]["missing_text_policy"] != "skip_empty_store_nan":
        raise ValueError("Empty inputs must be skipped and stored as missing features.")
    if cfg["jev"]["regression_scores"] != list(range(-4, 5)):
        raise ValueError("The agreed regression scale is exactly -4 through +4.")
    if cfg["jev"]["binary_positive_class"] != "canonical_last":
        raise ValueError("Only the documented mechanical binary orientation is implemented.")
    if cfg["token_estimation"]["method"] != "characters_divided_by_four":
        raise ValueError("Only the documented character-count approximation is implemented.")
    ratio = cfg["token_estimation"]["characters_per_token"]
    if not math.isfinite(ratio) or ratio <= 0:
        raise ValueError("characters_per_token must be finite and positive.")
    price = cfg["cost"]["input_price_per_million"]
    if price is not None and (not math.isfinite(price) or price < 0):
        raise ValueError("Input price must be null or a finite nonnegative number.")
    overhead = cfg["cost"]["provider_overhead_tokens_per_request"]
    if not math.isfinite(overhead) or overhead < 0:
        raise ValueError("Hypothetical provider overhead must be finite and nonnegative.")
    paths.jev_cache_path(cfg["jev"]["cache_location"])


def save_resolved_config(cfg: dict, notebook: str) -> str:
    resolved = copy.deepcopy(cfg)
    resolved["resolved_cache_path"] = str(paths.jev_cache_path(cfg["jev"]["cache_location"]))
    resolved["config_sha256"] = digest(cfg)
    write_json(paths.notebook_artifacts(notebook) / "_config.json", resolved)
    return resolved["config_sha256"]
