"""Offline local/compute checks: python -m decisionlift.platform.vsc.preflight --local --verify-data.

The network probe sends one credential-free HEAD request, never an inference POST.
Passing it establishes HTTPS reachability, not authentication or permission for a bulk job.
Omit --local inside a VSC compute allocation. --tests also runs deterministic contracts.
Neither a local check nor a compute preflight establishes full experiment-0 acceptance.
"""

from __future__ import annotations

import argparse
import importlib.metadata
import json
import os
import platform
import shutil
import socket
import subprocess
import sys
import urllib.error
import urllib.request
from datetime import UTC, datetime
from pathlib import Path
from uuid import uuid4

from decisionlift.core.registry import load_catalog, load_dataset, selected_entries
from decisionlift.core.utils import paths
from decisionlift.core.utils.config import load_yaml
from decisionlift.core.utils.serialization import digest, write_json
from decisionlift.features.stores.features import load_block


def network_probe(timeout: float = 15) -> dict:
    host = "api.typesafe.ai"
    result = {"host": host, "method": "HEAD", "credentials_sent": False, "inference_sent": False}
    try:
        socket.getaddrinfo(host, 443, type=socket.SOCK_STREAM)
        result["dns"] = "ok"
        request = urllib.request.Request(f"https://{host}/v1/systemone", method="HEAD")
        # Do not follow redirects: a response from another host cannot establish API reachability.
        opener = urllib.request.build_opener(_NoRedirect())
        try:
            with opener.open(request, timeout=timeout) as response:
                status = response.status
        except urllib.error.HTTPError as exc:
            status = exc.code
        result.update(
            https_status=status, reachable=status in {200, 204, 400, 401, 403, 404, 405, 422, 429}
        )
        result["interpretation"] = (
            "DNS/TLS/HTTP response only; verify account authentication and site policy separately."
        )
    except (OSError, urllib.error.URLError) as exc:
        result.update(reachable=False, error_type=type(exc).__name__)
    return result


class _NoRedirect(urllib.request.HTTPRedirectHandler):
    def redirect_request(self, req, fp, code, msg, headers, newurl):
        return None


def storage_policy_failures(cluster: str | None = None) -> list[str]:
    """Check tier separation/native storage without writing to protected inputs."""
    if not paths.on_vsc():
        return []
    failures = []
    project = paths.staging_root().resolve()
    personal = paths.data_root().resolve()
    if project == personal or project.is_relative_to(personal):
        failures.append("Large files must use PROJECT outside personal DATA.")
    if not project.is_dir():
        failures.append(
            "The project allocation parent must already exist; verify its mount/access."
        )
    # Site paths identify the native filesystem when available. Never infer that a
    # cross-mounted allocation is suitable merely because it is readable/writable.
    location = str(project).lower()
    if cluster == "mindwell" and "lustre" in location:
        failures.append("Mindwell requires native GPFS project storage, not cross-mounted Lustre.")
    if cluster == "wice" and "gpfs" in location:
        failures.append("wICE requires native Lustre project storage, not cross-mounted GPFS.")
    scratch_mode = (
        cluster == "mindwell" and os.environ.get("DECISIONLIFT_STORAGE_MODE") == "scratch_mirror"
    )
    native_variable = (
        "VSC_SCRATCH_GPFS1"
        if scratch_mode
        else {"wice": "VSC_PROJECT_LUSTRE1", "mindwell": "VSC_PROJECT_GPFS1"}.get(cluster)
    )
    if native_variable and os.environ.get(native_variable):
        native = Path(os.environ[native_variable]).resolve()
        if not project.is_relative_to(native):
            failures.append(f"Project storage is outside the site's {native_variable} root.")
    if scratch_mode:
        from decisionlift.platform.vsc.scratch_stage import MARKER

        durable = os.environ.get("DECISIONLIFT_DURABLE_ROOT", "")
        if (
            not durable
            or not Path(durable).is_dir()
            or not any(
                durable.startswith(prefix) and "/project/" in durable
                for prefix in ("/gpfs", "/lustre")
            )
        ):
            failures.append(
                "B200 scratch needs an explicitly selected existing durable PROJECT allocation."
            )
        if not (project / "DecisionLift" / MARKER).is_file():
            failures.append("B200 working set has not been CPU-staged and fingerprinted.")
    return failures


def dataset_checks(cfg: dict, *, review_overlap=False) -> list[dict]:
    """Load selected cached data, verify hashes and construct CV partitions without fitting."""
    from decisionlift.evaluations.common.protocol import shared_splits, validate_splits

    results = []
    for entry in selected_entries(load_catalog(), cfg):
        item = {"dataset_id": entry["id"], "status": "failed"}
        try:
            dataset = load_dataset(entry, allow_download=False)
            splits = shared_splits(dataset, seed=cfg.get("random_seed", 20260929))
            validate_splits(dataset, splits)
            if dataset.metadata.task_type == "binary_classification":
                target = dataset.frame[dataset.metadata.target]
                for fold in splits["folds"]:
                    if target.iloc[fold["train"]].value_counts().min() < 3:
                        raise ValueError("Insufficient binary inner-fold class coverage")
            item.update(
                status="passed",
                rows=len(dataset.frame),
                text_columns=len(dataset.metadata.text_columns),
                task_type=dataset.metadata.task_type,
                data_identity=dataset.source["data_identity"],
                task_schema_sha256=dataset.metadata.fingerprint,
                split_id=splits["split_id"],
                outer_folds=len(splits["folds"]),
                issues=dataset.issues,
            )
            if review_overlap:
                from decisionlift.evaluations.common.qualification import source_leakage_diagnostics

                diagnostics = source_leakage_diagnostics(dataset, splits)
                item["leakage_diagnostics"] = diagnostics
                if diagnostics["exact_target_copies"] or diagnostics["exact_class_target_recodings"]:
                    raise ValueError("A raw predictor column copies or exactly recodes the target")
        except Exception as exc:
            item["status"] = "failed"
            # Report the dataset failure and continue, without dumping raw records.
            item["error_type"] = type(exc).__name__
            item["error"] = str(exc)
        results.append(item)
    return results


def _validate_artifacts(cfg: dict, report: dict) -> None:
    catalog = {entry["id"]: entry for entry in selected_entries(load_catalog(), cfg)}
    for reference in cfg.get("feature_artifacts", []):
        item = {"reference": reference, "status": "failed"}
        try:
            if not isinstance(reference, dict) or set(reference) != {"dataset_id", "artifact_id"}:
                raise ValueError("Feature references require dataset_id and explicit artifact_id")
            dataset_id = reference["dataset_id"]
            if dataset_id not in catalog:
                raise ValueError("Feature artifact dataset is excluded or unknown")
            block = load_block(paths.dataset_cache_path(dataset_id), reference["artifact_id"])
            dataset = load_dataset(catalog[dataset_id], allow_download=False)
            identity = block.manifest["identity"]
            if (
                identity["dataset_id"] != dataset_id
                or identity["data_identity"] != dataset.source["data_identity"]
                or identity["task_schema_sha256"] != dataset.metadata.fingerprint
                or set(block.values.row_id) != {f"csv:{i}" for i in range(len(dataset.frame))}
            ):
                raise ValueError("Feature rows/source identity differ from the current raw dataset")
            item.update(
                status="passed", artifact_id=block.manifest["artifact_id"], rows=len(block.values)
            )
        except Exception as exc:
            item.update(error_type=type(exc).__name__, error=str(exc))
            report["failures"].append(f"Feature artifact validation failed: {type(exc).__name__}")
        report["feature_artifacts"].append(item)


def contract_tests(run_id: str, *, phase: str = "0") -> dict:
    """Exercise synthetic tests only, preserving the exact test process outcome in DATA logs."""
    command = [sys.executable, "-m", "pytest", "-q"]
    if paths.on_vsc():
        command += ["-m", "not notebook"]
    result = subprocess.run(
        command,
        cwd=paths.REPO_ROOT,
        capture_output=True,
        text=True,
        check=False,
    )
    log = paths.logs_dir(phase) / f"contracts_{run_id}.log"
    log.parent.mkdir(parents=True, exist_ok=True)
    with log.open("x", encoding="utf-8") as handle:
        handle.write(result.stdout + result.stderr)
    return {
        "status": "passed" if result.returncode == 0 else "failed",
        "exit_code": result.returncode,
        "log": str(log),
        "excluded_markers": ["notebook"] if paths.on_vsc() else [],
        "scope": "Synthetic contracts; no evidence of real provider/model/cluster compatibility.",
    }


def runtime_parity():
    """Compare the shared scientific stack against the installed-control lock."""
    lock = load_yaml("0/control_runtime")
    expected = lock["packages"]
    actual = {}
    for name in expected:
        try:
            actual[name] = importlib.metadata.version(name)
        except importlib.metadata.PackageNotFoundError:
            actual[name] = None
    python = platform.python_version()
    return {
        "platform": platform.system(),
        "python": python,
        "control_python": lock["python"],
        "expected": expected,
        "installed": actual,
        "packages_match": actual == expected,
        "matches_control": actual == expected and python == lock["python"],
    }


def decision_probability_labels(task_type, classes):
    """Ordered probability columns of one text group: the class vocabulary order, or the
    nine signed evidence levels lowest first. Ordinal scores (RPS) rely on this order."""
    if task_type == "binary_classification":
        return ["p_positive"]
    if task_type == "multiclass_classification":
        return [f"p_c{i:03d}" for i in range(len(classes))]
    if task_type == "regression":
        return [f"p_{i}" for i in range(9)]
    raise ValueError("Unknown task")


def validate_decision_group(values, missing, width, labels=None):
    """Observed text has a valid probability block; absent text has only missing values.

    With `labels`, the group's probability columns must also be exactly these, in order.
    """
    import numpy as np

    if labels is not None and (
        len(labels) != width
        or [str(c).rsplit("__", 1)[-1] for c in values.columns] != list(labels)
    ):
        raise ValueError("Decision probability columns differ from the ordered class/level schema")
    if values.loc[missing].notna().any().any():
        raise ValueError("Missing text has nonmissing decision features")
    array = values.loc[~missing].to_numpy(dtype=float)
    if (array.shape[1] != width or not np.isfinite(array).all()
            or ((array < 0) | (array > 1)).any()
            or (width > 1 and not np.allclose(array.sum(axis=1), 1, atol=1e-5, rtol=0))):
        raise ValueError("Decision feature values violate the benchmark input contract")


def decision_feature_checks(cfg):
    """Exercise the production selectors and feature modes for each dataset and provider."""

    from decisionlift.evaluations.common.design import decision_versions
    from decisionlift.evaluations.common.features import (
        assemble_feature_set,
        load_feature_selection,
        missing_column,
    )
    from decisionlift.evaluations.common.qualification import (
        decision_artifact_pins,
        decision_selector,
    )
    from decisionlift.features.stores.features import feature_view

    results = []
    for entry in selected_entries(load_catalog(), cfg):
        dataset = load_dataset(entry, allow_download=False)
        meta = dataset.metadata
        base = assemble_feature_set(dataset, [], "non_text")
        missing = base[[missing_column(i) for i in range(len(meta.text_columns))]].astype(bool)
        for provider in cfg["candidate_extractors"]:
            item = {"dataset_id": entry["id"], "provider": provider, "status": "failed"}
            try:
                selector = decision_selector(cfg, provider, entry["id"])
                pins = decision_artifact_pins(cfg, entry["id"], provider)
                blocks = load_feature_selection(paths.dataset_cache_path(entry["id"]), selector, artifact_pins=pins)
                for feature_set in ("non_text_plus_per_column", "non_text_plus_joint", "non_text_plus_both"):
                    assemble_feature_set(dataset, blocks, feature_set, selector=selector)
                ids, checksums = {}, {}
                registered, = decision_versions([provider])
                for block in blocks:
                    manifest = block.manifest
                    identity = manifest["identity"]
                    if any(identity.get(key) != registered[key] for key in ("provider", "model", "version")):
                        raise ValueError("Decision artifact differs from its registered provider, model or version")
                    settings = identity.get("request_configuration", {})
                    runtime = settings.get("runtime_revision")
                    if runtime is not None and registered.get("runtime_revision") not in (None, runtime):
                        raise ValueError("Decision artifact differs from its registered runtime revision")
                    if "runtime_revision" in settings or "runtime_revision" in registered:
                        item["runtime_revision"] = runtime
                    if settings.get("checkpoint_sha256"):
                        item["checkpoint_sha256"] = settings["checkpoint_sha256"]
                    mode = identity["representation"]
                    if manifest["text_columns"] != list(meta.text_columns) or manifest[
                        "class_labels"
                    ] != list(meta.classes):
                        raise ValueError(
                            "Decision artifact text/class schema differs from raw data"
                        )
                    groups = (
                        {"all_text": missing.all(axis=1)}
                        if mode == "joint"
                        else {
                            f"text_{i:03d}": missing[missing_column(i)]
                            for i in range(len(meta.text_columns))
                        }
                    )
                    values = (
                        feature_view(block, meta.task_type).set_index("row_id").reindex(base.index)
                    )
                    for group, expected_missing in groups.items():
                        refs = block.requests.loc[block.requests.group.eq(group)].set_index(
                            "row_id"
                        )
                        seen = refs.status.reindex(base.index).eq("missing_text")
                        if not seen.equals(expected_missing):
                            raise ValueError("Decision request availability differs from raw text")
                        labels = decision_probability_labels(meta.task_type, meta.classes)
                        group_values = values.loc[:, [f"__{group}__" in column for column in values]]
                        validate_decision_group(group_values, expected_missing, len(labels), labels)
                    ids[mode] = manifest["artifact_id"]
                    checksums[ids[mode]] = digest(manifest["sha256"])
                    item.update(model=identity["model"], version=identity["version"])
                item.update(
                    status="passed",
                    artifact_ids=ids,
                    artifact_checksums=checksums,
                    rows=len(dataset.frame),
                )
            except Exception as exc:
                item.update(error_type=type(exc).__name__, error=str(exc))
            results.append(item)
    return results


def embedding_checks(cfg: dict, *, bind_artifact_ids=False) -> list[dict]:
    """B0 must validate all saved encoder/dataset stores, not just an encoder smoke test."""
    from decisionlift.features.extraction.text_embeddings import (
        cache_path,
        encoder_config,
        validate_dataset,
    )

    results = []
    for entry in selected_entries(load_catalog(), cfg):
        try:
            dataset = load_dataset(entry, allow_download=False)
            load_error = None
        except Exception as exc:
            dataset, load_error = None, type(exc).__name__
        for encoder_id in load_yaml("feature_creation/embedding_models")["models"]:
            encoder = encoder_config(encoder_id)
            item = {
                "dataset_id": entry["id"],
                "encoder_id": encoder_id,
                "status": "failed",
                "path": str(cache_path(entry["id"], encoder)),
            }
            try:
                if load_error:
                    item["error_type"] = load_error
                    results.append(item)
                    continue
                recipe = validate_dataset(dataset, encoder)
                if bind_artifact_ids:
                    import sqlite3
                    from contextlib import closing

                    with closing(
                        sqlite3.connect(
                            Path(item["path"]).resolve().as_uri() + "?mode=ro", uri=True
                        )
                    ) as db:
                        (item["artifact_id"],) = db.execute(
                            "SELECT value FROM metadata WHERE key='artifact_id'"
                        ).fetchone()
                    from decisionlift.features.pca.prepare_pca import verify_prepared

                    item["prepared_pca_keys"] = verify_prepared(
                        dataset, encoder, item["artifact_id"]
                    )
                    from decisionlift.evaluations.common.label_probe import (
                        verify_prepared as verify_probes,
                    )
                    item["prepared_probe_keys"] = verify_probes(dataset, encoder, item["artifact_id"])
                item.update(
                    status="passed", rows=recipe["rows"], text_columns=recipe["text_columns"]
                )
            except Exception as exc:
                item["error_type"] = type(exc).__name__
            results.append(item)
    return results


def _feature_inputs(cfg):
    """Check all representations on the same selected source rows."""
    from decisionlift.evaluations.common import components

    result = {"decision_artifacts": decision_feature_checks(cfg),
              "embedding_artifacts": embedding_checks(cfg, bind_artifact_ids=True),
              "tar_artifacts": [], "failures": []}
    encoders = [components.label_trained_encoder(n) for n in components.label_trained_encoders()]
    for entry in selected_entries(load_catalog(), cfg):
        try:
            dataset = load_dataset(entry, allow_download=False)
        except Exception as exc:
            result["failures"].append(f"Label-trained inputs {entry['id']}: {type(exc).__name__}")
            continue
        for encoder in encoders:
            try:
                result["tar_artifacts"].append(encoder.validate_dataset(dataset))
            except Exception as exc:
                result["failures"].append(f"{encoder.name} {entry['id']}: {type(exc).__name__}: {exc}")
    return result


def _check_feature_inputs(cfg):
    """Partition only by dataset. The parent applies the same full-cohort acceptance check."""
    workers = int(os.environ.get("DECISIONLIFT_B0_WORKERS", "1"))
    if workers < 1:
        raise ValueError("B0 requires at least one feature-validation worker")
    if workers == 1:
        yield _feature_inputs(cfg)
        return
    from concurrent.futures import ProcessPoolExecutor
    from multiprocessing import get_context

    if workers > int(os.environ.get("SLURM_CPUS_PER_TASK", "1")):
        raise ValueError("B0 workers exceed the allocated CPU count")
    catalog = load_catalog()
    known = {entry["id"] for entry in catalog["datasets"]}
    selected = selected_entries(catalog, cfg)
    if not selected:
        raise ValueError("No B0 datasets selected")
    shards = [{**cfg, "dataset_selection": {**cfg.get("dataset_selection", {}),
                                           "exclude": sorted(known - {entry["id"]})}}
              for entry in selected]
    with ProcessPoolExecutor(max_workers=min(workers, len(shards)), mp_context=get_context("spawn")) as pool:
        yield from pool.map(_feature_inputs, shards)


def run_preflight(
    *,
    network: bool = False,
    gpu: bool = False,
    local: bool = False,
    verify_data: bool = False,
    tests: bool = False,
    stage: str = "before_extraction",
    cohort: str = "all",
    predictor_imports: bool = False,
    config: str = "0/debug",
) -> dict:
    if local and (paths.on_vsc() or os.environ.get("SLURM_JOB_ID")):
        raise RuntimeError("--local must run off VSC; use a VSC compute allocation there.")
    if not local and (not paths.on_vsc() or not os.environ.get("SLURM_JOB_ID")):
        raise RuntimeError("Experiment 0 must run inside a VSC compute allocation.")
    cfg = load_yaml(config)
    if stage not in cfg["stages"]:
        raise ValueError("Unknown Experiment 0 stage")
    os.environ["DECISIONLIFT_PHASE"] = "B0" if stage == "B0" else "0"
    report = {
        "phase": "preflight",
        "stage": stage,
        "run_id": uuid4().hex,
        "execution_site": "local" if local else "vsc_compute_node",
        "created_at": datetime.now(UTC).isoformat(),
        "job_id": os.environ.get("SLURM_JOB_ID"),
        "cluster": os.environ.get("SLURM_CLUSTER_NAME"),
        "node": platform.node(),
        "python": platform.python_version(),
        "executable": sys.executable,
        "paths": paths.describe(),
        "packages": {},
        "failures": [],
        "full_qualification_passed": False,
        "pending_acceptance": cfg["acceptance_checks"],
        "feature_artifacts": [],
        "datasets": [],
    }
    from decisionlift.platform.vsc.evidence import current_identity

    report["validation_identity"] = current_identity()
    if sys.version_info[:2] != (3, 12):
        report["failures"].append("Use Python 3.12 on both local and VSC environments.")
    required_packages = ("numpy", "pandas", "pyarrow", "pytest", "PyYAML", "scikit-learn")
    for name in (*required_packages, "tabpfn", "torch", "typesafe-sdk"):
        try:
            report["packages"][name] = importlib.metadata.version(name)
        except importlib.metadata.PackageNotFoundError:
            report["packages"][name] = None
            if name in required_packages:
                report["failures"].append(f"Missing offline preflight dependency: {name}")
    report["failures"].extend(storage_policy_failures(report["cluster"]))
    report["stage_pending_acceptance"] = [
        c for c in cfg["acceptance_checks"] if c["id"] in cfg["stages"][stage]["acceptance_ids"]
    ]
    for label, directory in {
        "small_outputs": paths.outputs_dir(),
        "large_outputs": paths.large_outputs_dir(),
    }.items():
        try:
            if label == "large_outputs" and not local and report["failures"]:
                # Do not create a directory under a missing/misconfigured project mount.
                continue
            paths.resolve_writable(directory)
        except OSError as exc:
            report["failures"].append(f"{label}: storage unavailable ({type(exc).__name__})")
    report["raw_directory_exists"] = paths.raw_dir().is_dir()
    report["feature_cache_exists"] = paths.jev_cache_path().is_dir()
    report["storage_capacity"] = {}
    for label, root in {"DATA": paths.data_root(), "PROJECT": paths.staging_root()}.items():
        if root.is_dir():
            try:
                report["storage_capacity"][label] = {
                    "filesystem_free_bytes": shutil.disk_usage(root).free,
                    "quota_verified": False,
                    "backup_verified": False,
                }
            except OSError as exc:
                report["failures"].append(f"{label}: capacity unavailable ({type(exc).__name__})")
    if not local and paths.outputs_dir().resolve() == paths.large_outputs_dir().resolve():
        report["failures"].append("Personal DATA and project output storage must differ on VSC.")
    if network:
        report["network"] = network_probe()
        if not report["network"]["reachable"]:
            report["failures"].append("API HTTPS reachability was not established from this node.")
    if gpu:
        try:
            from decisionlift.platform.vsc.scheduling import reject_a100_allocation

            reject_a100_allocation()
            import torch

            if not torch.cuda.is_available():
                raise RuntimeError("CUDA is unavailable")
            if predictor_imports:
                from tabpfn.constants import ModelVersion

                if ModelVersion.V3_5.value != "v3.5" or ModelVersion.V3.value != "v3":
                    raise RuntimeError("TabPFN-3/3.5 is unavailable")
            result = torch.ones((2, 2), device="cuda") @ torch.ones((2, 2), device="cuda")
            torch.cuda.synchronize()
            if result.sum().item() != 8:
                raise RuntimeError("CUDA arithmetic check failed")
            report["gpu"] = {
                "name": torch.cuda.get_device_name(),
                "torch_cuda": torch.version.cuda,
                "capability": list(torch.cuda.get_device_capability()),
                "device_memory_bytes": torch.cuda.get_device_properties(0).total_memory,
                "status": "tensor_smoke_passed",
                "model_weights_loaded": False,
            }
        except (ImportError, RuntimeError, AttributeError, OSError) as exc:
            report["failures"].append(f"GPU/package preflight: {type(exc).__name__}")
    benchmark_cfg = load_yaml("B1") if stage == "B0" else cfg
    if stage == "B0":
        from decisionlift.evaluations.common.acceptance import decision_input_identity
        from decisionlift.evaluations.common.design import decision_providers, decision_versions

        providers = list(decision_providers(cohort, main=benchmark_cfg))
        report["decision_cohort"] = cohort
        report["qualified_decision_providers"] = providers
        report["decision_model_versions"] = decision_versions(providers) if providers else []
        report["decision_input_identity"] = decision_input_identity(providers)
        benchmark_cfg = {**benchmark_cfg, "candidate_extractors": providers}
    if verify_data or stage == "B0":
        report["datasets"] = dataset_checks(
            benchmark_cfg, review_overlap=stage == "B0"
        )
        failed = sum(item["status"] != "passed" for item in report["datasets"])
        if failed:
            report["failures"].append(
                f"{failed} selected dataset(s) failed offline data/CV checks."
            )
    _validate_artifacts(cfg, report)
    if stage == "B0":
        from decisionlift.evaluations.common.acceptance import evaluation_identity
        from decisionlift.evaluations.common.qualification import feature_evidence

        report["evaluation_identity"] = evaluation_identity()
        report["runtime_parity"] = runtime_parity()
        if not report["runtime_parity"]["packages_match"] or (
            not local and not report["runtime_parity"]["matches_control"]
        ):
            report["failures"].append(
                "The shared scientific environment differs from the control lock."
            )
        report["decision_artifacts"] = []
        report["embedding_artifacts"] = []
        report["tar_artifacts"] = []
        if report["datasets"] and all(item["status"] == "passed" for item in report["datasets"]):
            for checked in _check_feature_inputs(benchmark_cfg):
                for key in ("decision_artifacts", "embedding_artifacts", "tar_artifacts", "failures"):
                    report[key].extend(checked[key])
        report["feature_validation"] = "incomplete"
        try:
            _, decisions, _ = feature_evidence(report)
            if cfg["feature_artifacts"]:
                selected = {
                    (item["dataset_id"], artifact)
                    for item in decisions.values()
                    for artifact in item["artifact_ids"].values()
                }
                requested = {
                    (ref["dataset_id"], ref["artifact_id"]) for ref in cfg["feature_artifacts"]
                }
                if selected != requested or len(requested) != len(cfg["feature_artifacts"]):
                    raise ValueError("Explicit feature list differs from benchmark selectors")
            report["feature_validation"] = "complete_benchmark_inputs"
        except ValueError as exc:
            report["failures"].append(f"B0 requires complete benchmark inputs. {exc}")
    else:
        report["feature_validation"] = (
            "see_per_artifact_results_not_full_campaign_acceptance"
            if cfg["feature_artifacts"]
            else "not_required_before_extraction"
        )
    if tests:
        report["contract_tests"] = contract_tests(report["run_id"], phase="B0" if stage == "B0" else "0")
        if report["contract_tests"]["status"] != "passed":
            report["failures"].append("Offline contract tests failed; inspect the saved log.")
    report["performed_checks"] = {
        "package_metadata_and_output_writes": True,
        "selected_dataset_hashes_schema_and_cv_feasibility": verify_data
        or stage == "B0",
        "synthetic_contract_suite": tests,
        "unauthenticated_https_head": network,
        "cuda_tensor_and_tabpfn_import": gpu and predictor_imports,
        "cuda_tensor": gpu,
        "model_weights_loaded": False,
        "live_decision_inference": False,
        "predictive_models_fitted": False,
        "complete_benchmark_artifacts_against_raw_rows": report["feature_validation"]
        == "complete_benchmark_inputs",
    }
    report["status"] = "failed" if report["failures"] else "preflight_passed"
    return report


def main() -> int:
    from decisionlift.evaluations.common.design import decision_scopes

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--runtime-parity",
        action="store_true",
        help="Report shared package and Python versions without running preflight",
    )
    parser.add_argument("--network", action="store_true")
    parser.add_argument("--gpu", action="store_true")
    parser.add_argument("--local", action="store_true", help="Offline preparation on a local host")
    parser.add_argument(
        "--verify-data", action="store_true", help="Read cached data; never download"
    )
    parser.add_argument("--tests", action="store_true", help="Run the deterministic pytest suite")
    parser.add_argument("--cohort", choices=decision_scopes(), default="open_weight")
    parser.add_argument(
        "--stage", choices=["before_extraction", "B0"], default="before_extraction"
    )
    parser.add_argument(
        "--predictor-imports",
        action="store_true",
        help="Also import TabPFN in its own model environment",
    )
    args = parser.parse_args()
    from decisionlift.platform.vsc import require_import_origin

    require_import_origin()
    if args.runtime_parity:
        parity = runtime_parity()
        print(json.dumps(parity, indent=2))
        return int(
            not parity["packages_match"] or (paths.on_vsc() and not parity["matches_control"])
        )
    report = run_preflight(
        network=args.network,
        gpu=args.gpu,
        local=args.local,
        verify_data=args.verify_data,
        tests=args.tests,
        stage=args.stage,
        cohort=args.cohort,
        predictor_imports=args.predictor_imports,
    )
    write_json(paths.manifests_dir("B0" if args.stage == "B0" else "0") / f"preflight_{report['run_id']}.json", report)
    print(json.dumps(report, indent=2))
    tests = report.get("contract_tests", {})
    if tests.get("status") == "failed":
        print(f"\nContract tests failed. Full log: {tests['log']}", flush=True)
        print(
            "\n".join(Path(tests["log"]).read_text(encoding="utf-8").splitlines()[-80:]), flush=True
        )
    return int(bool(report["failures"]))


if __name__ == "__main__":
    raise SystemExit(main())
