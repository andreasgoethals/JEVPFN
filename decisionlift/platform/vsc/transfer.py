"""Export PROJECT/DATA results together, then import locally without overwriting caches.

No SSH, deletion, credentials, weights, environments or raw datasets are involved.
Use scp to download the resulting ZIP. An interrupted import can be repeated safely.
"""

from __future__ import annotations

import argparse
import json
import shutil
import tempfile
import zipfile
from datetime import UTC, datetime
from pathlib import Path, PurePosixPath
from uuid import uuid4

from decisionlift.core.utils import paths, structure
from decisionlift.core.utils.config import load_yaml
from decisionlift.core.utils.locking import file_lock
from decisionlift.core.utils.serialization import file_sha256, write_json
from decisionlift.features.stores.merge import merge_cache, snapshot, validate_cache


def transfer_dir():
    return paths.require_project_output(paths.large_outputs_dir() / "transfers")


def _safe_relative(value):
    path = PurePosixPath(value)
    if (
        not value
        or path.is_absolute()
        or any(p in {".", ".."} or ":" in p or "\\" in p for p in path.parts)
    ):
        raise ValueError("Unsafe transfer path")
    if path.as_posix() != value:
        raise ValueError("Noncanonical transfer path")
    return path


def export_bundle(*, include_token_counts=True) -> Path:
    """Run after writers finish. Bundle is large, so it always lives on PROJECT on VSC."""
    if paths.on_vsc():
        from decisionlift.platform.vsc.preflight import storage_policy_failures

        failures = storage_policy_failures()
        if failures:
            raise ValueError("; ".join(failures))
    root = transfer_dir()
    root.mkdir(parents=True, exist_ok=True)
    bundle_id = datetime.now(UTC).strftime("%Y%m%dT%H%M%SZ") + "_" + uuid4().hex[:8]
    destination = root / f"JEVPFN_{bundle_id}.zip"
    partial = destination.with_suffix(".partial")
    records, seen = [], {}
    with tempfile.TemporaryDirectory(dir=root, prefix="snapshot_") as scratch:
        with zipfile.ZipFile(
            partial, "w", compression=zipfile.ZIP_STORED, allowZip64=True
        ) as archive:

            def add(source, logical_path, kind):
                _safe_relative(logical_path)
                name = f"files/{len(records):06d}/{source.name}"
                sha = file_sha256(source)
                if logical_path in seen:
                    if seen[logical_path] == sha:
                        return
                    # Same relative path on the two tiers must not erase either copy.
                    p = PurePosixPath(logical_path)
                    logical_path = str(p.with_name(f"{p.stem}__{sha[:12]}{p.suffix}"))
                seen[logical_path] = sha
                archive.write(source, name)
                records.append(
                    {
                        "member": name,
                        "path": logical_path,
                        "kind": kind,
                        "sha256": sha,
                        "bytes": source.stat().st_size,
                    }
                )

            for source in sorted(paths.jev_cache_path().glob("*.sqlite3")):
                with file_lock(source.with_suffix(".extraction.lock"), timeout=1):
                    copied = snapshot(source, Path(scratch) / source.name)
                dataset_id = validate_cache(copied)
                if source.stem != dataset_id:
                    raise ValueError("Dataset cache filename and identity differ")
                add(copied, f"data/jev_cache/{source.name}", "cache")
            from decisionlift.features.extraction.text_embeddings import (
                validate as validate_embeddings,
            )

            for source in sorted(paths.jev_cache_path("text_embeddings").rglob("*.sqlite3")):
                with file_lock(source.with_suffix(".lock"), timeout=1):
                    relative = source.relative_to(paths.jev_cache_path("text_embeddings"))
                    copied = snapshot(source, Path(scratch) / "embeddings" / relative)
                if validate_embeddings(copied)["dataset_id"] != source.stem:
                    raise ValueError("Embedding cache filename and identity differ")
                add(copied, f"data/text_embeddings/{relative.as_posix()}", "embedding_cache")
            for tier, output_root in enumerate(
                dict.fromkeys([paths.large_outputs_dir(), paths.outputs_dir()])
            ):
                for source in sorted(output_root.rglob("*")):
                    relative = source.relative_to(output_root)
                    if not source.is_file() or source.is_symlink():
                        continue
                    if any(".incomplete_" in part for part in relative.parts):
                        continue  # Unpublished TAR work is retained remotely for diagnosis.
                    if "token_audit" in relative.parts and "shards" in relative.parts:
                        continue  # Rebuildable CPU restart files; merged counts are exported.
                    if not include_token_counts and "token_audit" in relative.parts:
                        continue  # Keep compact token receipts, omit reproducible count databases.
                    # Operational phases and RQ scientific results; notebook intermediates stay local.
                    # Every registry folder (config/structure.yaml) is a phase tree inside one
                    # of the top-level groups (`general/0`, `B/B1`, ...).
                    if not relative.parts or relative.parts[0] not in paths.layout().top_level:
                        continue
                    if (
                        source.name.startswith(".")
                        or source.suffix in {".lock", ".partial"}
                        or source.name.endswith(("-wal", "-shm", "-journal"))
                    ):
                        continue
                    copied = Path(scratch) / str(tier) / relative
                    copied.parent.mkdir(parents=True, exist_ok=True)
                    if source.suffix == ".sqlite3":
                        snapshot(source, copied)
                    else:
                        shutil.copyfile(source, copied)
                    add(copied, f"{paths.OUTPUT_DIR_NAME}/{relative.as_posix()}", "output")
            manifest = {
                "schema": "jevpfn.transfer.v1",
                "bundle_id": bundle_id,
                "created_utc": datetime.now(UTC).isoformat(),
                "files": records,
                "omitted": [
                    "weights",
                    "environments",
                    "raw datasets",
                    "prepared inputs",
                    "token audit restart partitions",
                    "incomplete TAR bundles",
                    *([] if include_token_counts else ["rebuildable merged token counts"]),
                    "credentials",
                ],
            }
            archive.writestr("manifest.json", json.dumps(manifest, indent=2))
        partial.rename(destination)
    write_json(
        paths.manifests_dir("0") / "transfers" / f"export_{bundle_id}.json",
        {
            "bundle_id": bundle_id,
            "bundle": str(destination),
            "sha256": file_sha256(destination),
            "files": len(records),
            "bytes": destination.stat().st_size,
        },
    )
    return destination


def _publish_file(source, destination):
    """Atomic copy; preserve a local collision as a separate content-addressed version."""
    sha = file_sha256(source)
    if destination.exists():
        if file_sha256(destination) == sha:
            return "reused", destination
        destination = destination.with_name(
            f"{destination.stem}__vsc_{sha[:12]}{destination.suffix}"
        )
        if destination.exists():
            if file_sha256(destination) != sha:
                raise ValueError("Conflicting versioned output file")
            return "reused", destination
    destination.parent.mkdir(parents=True, exist_ok=True)
    temporary = destination.with_name(destination.name + ".partial")
    shutil.copyfile(source, temporary)
    temporary.replace(destination)
    return "added", destination


def _combine_token_reports(source, destination):
    """Extend the notebook's summary without losing provider audits already held locally."""
    incoming = json.loads(source.read_text(encoding="utf-8"))
    existing = (
        json.loads(destination.read_text(encoding="utf-8")) if destination.exists() else incoming
    )
    records = {r["provider"]: r for r in existing["self_hosted"]}
    for report in incoming["self_hosted"]:
        prior = records.get(report["provider"])
        if prior is None or prior["audit_id"] == report["audit_id"]:
            records[report["provider"]] = report
        # Different audit identities are retained in the versioned incoming report;
        # they need review/recount, never automatic replacement of a local audit.
    for report in records.values():
        report["counts_database"] = str(
            paths.token_audit_dir() / f"{report['provider']}_{report['audit_id']}.sqlite3"
        )
    from decisionlift.features.catalog import HOSTED_UNAVAILABLE

    combined = {
        **existing,
        "self_hosted": list(records.values()),
        "hosted_unverified": {
            k: v
            for k, v in HOSTED_UNAVAILABLE.items()
            if k in load_yaml("extractors")["candidates"]
        },
        "imported_utc": datetime.now(UTC).isoformat(),
    }
    temporary = destination.with_name(destination.name + ".partial")
    write_json(temporary, combined)
    temporary.replace(destination)


def import_bundle(bundle: Path) -> dict:
    """Validate every archived byte/path first. Each cache merge is one atomic transaction.

    A failure after earlier datasets committed is safe to resume: repeat this command.
    The original bundle and per-dataset pre-merge backups remain available.
    """
    if paths.on_vsc():
        raise RuntimeError("Bundle import is for the local repository, not VSC")
    root = transfer_dir()
    root.mkdir(parents=True, exist_ok=True)
    bundle = Path(bundle).resolve()
    with (
        file_lock(root / ".import.lock", timeout=1),
        tempfile.TemporaryDirectory(dir=root, prefix="import_") as scratch,
    ):
        with zipfile.ZipFile(bundle) as archive:
            names = archive.namelist()
            if len(names) != len(set(names)):
                raise ValueError("Duplicate ZIP members")
            manifest = json.loads(archive.read("manifest.json"))
            if manifest.get("schema") != "jevpfn.transfer.v1":
                raise ValueError("Unknown transfer schema")
            bundle_id = paths.output_component(manifest["bundle_id"])
            expected = {"manifest.json"}
            logical_paths = set()
            prepared = []
            for record in manifest["files"]:
                member, relative = _safe_relative(record["member"]), _safe_relative(record["path"])
                if str(member) in expected or str(relative) in logical_paths:
                    raise ValueError("Duplicate manifest entry")
                expected.add(str(member))
                logical_paths.add(str(relative))
                if record["kind"] in {"cache", "embedding_cache"}:
                    folder = "jev_cache" if record["kind"] == "cache" else "text_embeddings"
                    if (
                        relative.parts[:2] != ("data", folder)
                        or len(relative.parts)
                        not in ((3, 4) if record["kind"] == "embedding_cache" else (3,))
                        or relative.suffix != ".sqlite3"
                    ):
                        raise ValueError("Invalid cache destination")
                elif record["kind"] == "output":
                    if (
                        # Bundles exported before layout v5 carry the legacy root name.
                        relative.parts[0] not in {paths.OUTPUT_DIR_NAME, structure.LEGACY_OUTPUT_ROOT}
                        or len(relative.parts) < 3
                        or relative.parts[1] in {"transfers", "figures"}
                        # Notebook figures are local only (also the briefly used `<folder>/figures/`).
                        or relative.parts[2:3] == ("figures",)
                        or (relative.parts[1] in structure.GROUPS and relative.parts[3:4] == ("figures",))
                    ):
                        raise ValueError("Invalid output destination")
                else:
                    raise ValueError("Unknown transfer file kind")
                info = archive.getinfo(str(member))
                if (
                    info.file_size != record["bytes"]
                    or (info.external_attr >> 16) & 0o170000 == 0o120000
                ):
                    raise ValueError("Invalid archive size or symlink")
                target = Path(scratch) / str(len(prepared))
                with archive.open(info) as src, target.open("wb") as dst:
                    shutil.copyfileobj(src, dst)
                if file_sha256(target) != record["sha256"]:
                    raise ValueError("Transfer checksum mismatch")
                if record["kind"] == "cache" and validate_cache(target) != relative.stem:
                    raise ValueError("Cache dataset and filename differ")
                if record["kind"] == "embedding_cache":
                    from decisionlift.features.extraction.text_embeddings import (
                        encoder_id_for_model,
                    )
                    from decisionlift.features.extraction.text_embeddings import (
                        validate as validate_embeddings,
                    )

                    recipe = validate_embeddings(target)
                    encoder_id = encoder_id_for_model(recipe["encoder"]["model"])
                    expected_parts = (
                        ("data", "text_embeddings")
                        + (() if encoder_id == "e5_small_v2" else (encoder_id,))
                        + (relative.name,)
                    )
                    if relative.parts != expected_parts:
                        raise ValueError("Embedding namespace differs from its model")
                    if recipe["dataset_id"] != relative.stem:
                        raise ValueError("Embedding dataset and filename differ")
                prepared.append((record, target, relative))
            if set(names) != expected:
                raise ValueError("Unexpected archive members")
        report = {
            "bundle_id": bundle_id,
            "bundle_sha256": file_sha256(bundle),
            "caches": [],
            "embedding_caches": [],
            "outputs": [],
        }
        token_report = None
        for record, source, relative in prepared:
            if record["kind"] == "cache":
                report["caches"].append(
                    merge_cache(
                        source,
                        paths.dataset_cache_path(relative.stem),
                        backup_dir=root / "cache_backups",
                    )
                )
            elif record["kind"] == "embedding_cache":
                from decisionlift.features.extraction.text_embeddings import (
                    cache_path,
                    encoder_id_for_model,
                    merge,
                    validate,
                )

                encoder_id = encoder_id_for_model(validate(source)["encoder"]["model"])
                report["embedding_caches"].append(
                    merge(source, cache_path(relative.stem, {"encoder_id": encoder_id}))
                )
            else:
                # A bundle exported in an earlier layout (config/layout_aliases.yaml, e.g.
                # `B/exp09_data_efficiency/...`) lands in the current folders.
                moved = structure.translate_output(
                    PurePosixPath(*relative.parts[1:]),
                    legacy=relative.parts[0] == structure.LEGACY_OUTPUT_ROOT,
                )
                destination = paths.outputs_dir().joinpath(*(moved.parts if moved else relative.parts[1:]))
                if relative.name == "frozen_revision.json" and relative.parts[-2] == "manifests":
                    # A remote freeze is evidence, never authority to freeze this host.
                    destination = (
                        destination.parent / "imported_revisions"
                        / f"frozen_revision__vsc_{record['sha256'][:12]}.json"
                    )
                # Refuse pre-existing symlink parents pointing outside the local output root.
                if not destination.resolve().is_relative_to(paths.outputs_dir().resolve()):
                    raise ValueError("Output destination escapes the local output folder")
                if relative.suffix == ".sqlite3" and relative.parts[-3:-1] == (
                    "results",
                    "evaluation",
                ):
                    from decisionlift.evaluations.common.predictions import (
                        merge as merge_evaluations,
                    )

                    status = merge_evaluations(source, destination)
                    published = destination
                else:
                    status, published = _publish_file(source, destination)
                report["outputs"].append({"status": status, "path": str(published)})
                if (
                    relative.name == "token_audit.json"
                    and relative.parts[-2] == "before_extraction"
                ):
                    token_report = source, destination
        if token_report:
            _combine_token_reports(*token_report)
        write_json(
            paths.manifests_dir("0") / "transfers" / f"import_{bundle_id}.json", report
        )
        return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    exporter = sub.add_parser("export")
    exporter.add_argument("--omit-token-counts", action="store_true",
                          help="Back up responses, features and reports without rebuildable token databases")
    importer = sub.add_parser("import")
    importer.add_argument("bundle", type=Path)
    args = parser.parse_args()
    if args.command == "export":
        print(export_bundle(include_token_counts=not args.omit_token_counts), flush=True)
    else:
        print(json.dumps(import_bundle(args.bundle), indent=2), flush=True)


if __name__ == "__main__":
    main()
