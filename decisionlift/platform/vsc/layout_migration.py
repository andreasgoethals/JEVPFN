"""Move an existing output tree into the current layout (config/structure.yaml, schema v5).

Layout v5 (03-12-2026) renames the output root `output_JEVPFN` to `output` and swaps the
Group B numbers 4 and 6 (B4 raw-text systems, B6 when and why decision features help);
`general/{0,1_data_and_questions,2_feature_creation,3_study_audit,4_synthesis}`,
`A/{A0..A3}` and `B/{B0..B6}` (plus `<group>_synthesis`) are otherwise as in v4. Every
earlier folder maps through the ONE checksummed alias table, `config/layout_aliases.yaml`:
v1-v3 to v4 (`01_exp0a/` -> `general/0/`, `B/exp06_tar/` -> `B/B3/`, ...), then v4 to v5
(`B/B4/` -> `B/B6/`, `B/B6/` -> `B/B4/`, the same for `figures/B/`, with `b4_`/`b6_` file
tokens swapped); records of the retired combined qualification notebook move to
`archive/` beside the output root.

A legacy root (`output_JEVPFN`, layouts v1-v4) migrates into its sibling `output/`: every
file moves, translated paths to their v5 location and everything else (root manifests,
transfers, workspaces) to the same relative path, so the B4/B6 swap never collides. A v5
root (`output`) only receives in-place moves of paths that are not current.

Preview by default; nothing changes without --apply --writers-stopped:

    python -m decisionlift.platform.vsc.layout_migration --tier local
    python -m decisionlift.platform.vsc.layout_migration --tier local --apply --writers-stopped
    python -m decisionlift.platform.vsc.layout_migration --tier data      # on VSC: $VSC_DATA/DecisionLift/output_JEVPFN
    python -m decisionlift.platform.vsc.layout_migration --tier project   # on VSC: <durable>/DecisionLift/output_JEVPFN
    python -m decisionlift.platform.vsc.layout_migration --root <.../output_JEVPFN>

Directories are renamed within the output root, into the sibling v5 root or into the sibling
`archive/` (never copied); nothing is deleted except source directories that the moves left
empty. Before
moving, every file is inventoried (count, size, SHA-256); after moving, the same files are
verified at their destinations. A destination that already exists, a link, a live SQLite
sidecar or a locked database refuses the whole plan. Paths outside the layout (transfers,
workspaces, root manifests) stay where they are. The receipt
`<root>/manifests/layout_migration_<UTC>.json` maps every moved file old -> new.

Two re-creatable stores keyed by source hashes changed with the rename. After moving,
`--rekey` rewrites their keys in place and records old and new values (preview without
--apply): the prepared PCA stores (`B/B2/results/pca/`, keys contain the source identity
of the PCA implementation) and TAR bundles (`B/B3/results/tar/`, recipes contain the
adapter source hash). Payloads, vectors and fold contents are unchanged.

    python -m decisionlift.platform.vsc.layout_migration --tier local --rekey [--apply --writers-stopped]
"""

from __future__ import annotations

import argparse
import json
import os
import sqlite3
import stat
import subprocess
from contextlib import closing
from datetime import UTC, datetime
from pathlib import Path, PurePosixPath

from decisionlift.core.utils import paths, structure
from decisionlift.core.utils.serialization import file_sha256, write_json

SCHEMA = "jevpfn.layout-migration.v2"
SIDECARS = ("-wal", "-shm", "-journal")


def _linked(path: Path) -> bool:
    return path.is_symlink() or bool(getattr(path, "is_junction", lambda: False)())


def _source_root(root: Path) -> Path:
    """The legacy root beside a v5 root while it still exists (not yet migrated)."""
    legacy = root.parent / structure.LEGACY_OUTPUT_ROOT
    return legacy if legacy.is_dir() and not _linked(legacy) else root


def tier_root(tier: str) -> Path:
    """The output root of one tier (its legacy root while that exists); VSC tiers need VSC."""
    if tier == "local":
        if paths.on_vsc():
            raise RuntimeError("--tier local is for the local computer")
        return _source_root(paths.notebook_outputs_dir())
    if not paths.on_vsc():
        raise RuntimeError("DATA/PROJECT tiers resolve only in a VSC login shell; use --root to preview a copy")
    if tier == "data":
        return _source_root(paths.outputs_dir())
    if tier == "project":
        durable = paths.durable_project_override()
        if durable is None:
            raise ValueError("Select the durable PROJECT root explicitly")
        return _source_root(paths._under(durable, paths.OUTPUT_DIR_NAME))
    raise ValueError("Tier must be local, data or project")


def is_legacy(root: Path) -> bool:
    return Path(root).name == structure.LEGACY_OUTPUT_ROOT


def target_root(root: Path) -> Path:
    """Where translated paths land: the sibling v5 root for a legacy root, else in place."""
    root = Path(root)
    return root.parent / structure.OUTPUT_ROOT if is_legacy(root) else root


def translate(root: Path, relative) -> PurePosixPath | None:
    """v5 location; under a legacy root, a path outside the layout keeps its relative path."""
    moved = structure.translate_output(relative, legacy=is_legacy(root))
    return PurePosixPath(relative) if moved is None and is_legacy(root) else moved


def _files_under(path: Path) -> list[Path]:
    if path.is_file():
        return [path]
    return sorted(p for p in path.rglob("*") if p.is_file() or _linked(p))


def _uniform(root: Path, relative: PurePosixPath, target: PurePosixPath) -> bool:
    """Whether every file below `relative` moves by the same prefix substitution."""
    for file in _files_under(root / relative):
        sub = PurePosixPath(file.relative_to(root / relative).as_posix())
        if translate(root, relative / sub) != target / sub:
            return False
    return True


def destination_path(root: Path, target: PurePosixPath) -> Path:
    """Physical destination: inside the (v5) output root, or inside `archive/` beside it."""
    root = target_root(root)
    destination = Path(os.path.normpath(root / target))
    archive = paths.archive_dir(root)
    ancestor = root if destination.is_relative_to(root) else archive
    if not destination.is_relative_to(ancestor):
        raise ValueError(f"Destination outside the output root and its archive: {target}")
    for parent in destination.parents:
        if not parent.is_relative_to(ancestor):
            break
        if _linked(parent):
            raise ValueError(f"Linked layout destination requires separate review: {parent}")
    return destination


def _occupied(root: Path, target: PurePosixPath, planned: list[PurePosixPath]) -> bool:
    destination = destination_path(root, target)
    if destination.exists() or _linked(destination):
        return True
    return any(target == p or target in p.parents or p in target.parents for p in planned)


def plan(root: Path) -> dict:
    """Disjoint renames (source dir/file -> destination) plus files left unmapped."""
    root = Path(root)
    if root.name not in {paths.OUTPUT_DIR_NAME, structure.LEGACY_OUTPUT_ROOT}:
        raise ValueError(f"Select an exact {paths.OUTPUT_DIR_NAME} or {structure.LEGACY_OUTPUT_ROOT} folder")
    target = target_root(root)
    if target != root and (_linked(target) or (target.exists() and not target.is_dir())):
        raise ValueError(f"The v5 output root must be a real directory: {target}")
    if _linked(root) or not root.is_dir():
        raise ValueError("Output root must be a real directory")
    archive = paths.archive_dir(root)
    if _linked(archive) or (archive.exists() and not archive.is_dir()):
        raise ValueError(f"Archive must be a real directory: {archive}")
    moves: list[tuple[PurePosixPath, PurePosixPath]] = []
    empty: list[PurePosixPath] = []
    unmapped: list[str] = []
    conflicts: list[str] = []

    def visit(relative: PurePosixPath) -> None:
        path = root / relative
        if _linked(path):
            conflicts.append(f"link: {relative}")
            return
        target = translate(root, relative)
        if path.is_file():
            if target is None:
                unmapped.append(relative.as_posix())
            elif target != relative or is_legacy(root):
                if _occupied(root, target, [m[1] for m in moves]):
                    conflicts.append(f"destination exists: {relative} -> {target}")
                else:
                    moves.append((relative, target))
            return
        if target is not None and (target != relative or is_legacy(root)) and _uniform(root, relative, target):
            if not any(path.iterdir()):
                empty.append(relative)
                return  # An empty earlier directory; removed after the moves.
            if not _occupied(root, target, [m[1] for m in moves]):
                moves.append((relative, target))
                return
            # A partly existing destination: move the children individually.
        for child in sorted(path.iterdir(), key=lambda p: p.name):
            visit(relative / child.name)

    for child in sorted(root.iterdir(), key=lambda p: p.name):
        visit(PurePosixPath(child.name))
    sources = {s for s, _ in moves}
    return {"root": str(root), "target_root": str(target_root(root)), "archive": str(archive),
            "moves": moves, "unmapped": unmapped,
            "conflicts": conflicts, "sources": sources, "empty": empty}


def _inventory(root: Path, moves) -> dict[str, dict]:
    inventory = {}
    for source, target in moves:
        for file in _files_under(root / source):
            if _linked(file):
                raise ValueError(f"Linked file requires separate review: {file}")
            if file.name.endswith(SIDECARS):
                raise ValueError(f"Database sidecar present; stop writers first: {file}")
            if file.suffix == ".sqlite3":
                with closing(sqlite3.connect(file.resolve().as_uri() + "?mode=rw", uri=True, timeout=1)) as db:
                    db.execute("BEGIN EXCLUSIVE")  # Refuse while any writer holds the database.
                    db.rollback()
            relative = PurePosixPath(file.relative_to(root).as_posix())
            sub = relative.relative_to(source) if relative != source else PurePosixPath()
            destination = target / sub if sub.parts else target
            inventory[relative.as_posix()] = {
                "destination": destination.as_posix(),
                "bytes": file.stat().st_size,
                "sha256": file_sha256(file),
            }
    return inventory


def _git_head() -> str | None:
    try:
        return subprocess.run(["git", "rev-parse", "HEAD"], cwd=paths.REPO_ROOT, capture_output=True,
                              text=True, timeout=30, check=False).stdout.strip() or None
    except (OSError, subprocess.SubprocessError):
        return None


def _summary(result: dict) -> dict:
    return {
        "root": result["root"],
        "target_root": result["target_root"],
        "archive": result["archive"],
        "moves": [{"source": s.as_posix(), "destination": d.as_posix()} for s, d in result["moves"]],
        "conflicts": result["conflicts"],
        "empty_earlier_directories": [e.as_posix() for e in result["empty"]],
        "unmapped_files": len(result["unmapped"]),
        "unmapped_top_level": sorted({PurePosixPath(u).parts[0] for u in result["unmapped"]}),
    }


def _require_stopped(writers_stopped: bool) -> None:
    if not writers_stopped:
        raise ValueError("Confirm every writer/consumer of this output tree has stopped")
    if paths.on_vsc():
        from decisionlift.platform.vsc.maintenance import require_idle_vsc

        require_idle_vsc(allow_current=True)


def migrate(root: Path, *, writers_stopped: bool = False) -> dict:
    """Apply the plan; verify count, sizes and SHA-256 at every destination; write a receipt."""
    _require_stopped(writers_stopped)
    root = Path(root)
    result = plan(root)
    if result["conflicts"]:
        raise ValueError("Layout migration refused: " + "; ".join(result["conflicts"]))
    moves = result["moves"]
    inventory = _inventory(root, moves)
    started = datetime.now(UTC)
    receipt_path = root / "manifests" / f"layout_migration_{started.strftime('%Y%m%dT%H%M%SZ')}.json"
    receipt = {
        "schema": SCHEMA,
        "status": "moving",
        "created_utc": started.isoformat(),
        "root": str(root),
        "target_root": result["target_root"],
        "archive": result["archive"],
        "registry": str(structure.REGISTRY),
        "registry_sha256": file_sha256(structure.REGISTRY),
        "aliases_sha256": structure.aliases_sha256(structure.aliases_path()),
        "git_head": _git_head(),
        "planned_moves": [{"source": s.as_posix(), "destination": d.as_posix()} for s, d in moves],
        "files": inventory,
        "file_count": len(inventory),
        "bytes": sum(item["bytes"] for item in inventory.values()),
        "unmapped_files_left_in_place": result["unmapped"],
        "deleted_files": 0,
        "scientific_identities_changed": False,
    }
    # Written before anything moves, so an interruption still leaves the old -> new map.
    write_json(receipt_path, receipt)
    moved = []
    for source, target in moves:
        destination = destination_path(root, target)
        if destination.exists() or _linked(destination):
            raise ValueError(f"Destination appeared during migration: {target}")
        destination.parent.mkdir(parents=True, exist_ok=True)
        os.rename(root / source, destination)  # Same filesystem (sibling roots): a rename, no copy.
        moved.append({"source": source.as_posix(), "destination": target.as_posix()})
    if is_legacy(root):  # The receipt moved with the legacy `manifests/`, or moves now.
        moved_receipt = target_root(root) / "manifests" / receipt_path.name
        if receipt_path.exists():
            moved_receipt.parent.mkdir(parents=True, exist_ok=True)
            os.replace(receipt_path, moved_receipt)
        receipt_path = moved_receipt
    receipt.update(moves=moved, status="moved_verifying")
    write_json(receipt_path, receipt)
    failures = []
    for old, item in inventory.items():
        file = destination_path(root, PurePosixPath(item["destination"]))
        if (not file.is_file() or file.stat().st_size != item["bytes"]
                or file_sha256(file) != item["sha256"]):
            failures.append(old)
    receipt.update(verified=not failures, verification_failures=failures,
                   status="verified" if not failures else "verification_failed")
    write_json(receipt_path, receipt)
    if failures:
        raise RuntimeError("Moved files failed verification; both layouts preserved for review: "
                           + ", ".join(failures[:10]))
    removed, kept = remove_empty_earlier_directories(root, [s for s, _ in moves], result["empty"])
    if is_legacy(root) and root.is_dir() and not any(root.iterdir()) and _remove_empty(root):
        removed.append(".")  # The emptied legacy root itself.
    receipt.update(removed_empty_directories=removed, empty_directories_left=kept,
                   completed_utc=datetime.now(UTC).isoformat(), status="complete")
    write_json(receipt_path, receipt)
    return receipt


def _remove_empty(directory: Path) -> bool:
    """rmdir only; a read-only attribute (Windows/Drive restore) is cleared on the EMPTY dir."""
    try:
        directory.rmdir()
        return True
    except PermissionError:
        if os.name != "nt" or any(directory.iterdir()):
            return False
        try:
            os.chmod(directory, stat.S_IWRITE | stat.S_IREAD | stat.S_IEXEC)
            directory.rmdir()
            return True
        except OSError:
            return False


def remove_empty_earlier_directories(root: Path, sources=(), empty=()) -> tuple[list[str], list[str]]:
    """Remove earlier-layout directories that the moves left empty. Never removes a file.

    A directory qualifies when its path translates elsewhere (an earlier folder such as
    `01_exp0a/` or `B/exp05_frozen_embeddings/`) or it is a parent of a moved source.
    """
    root = Path(root)
    candidates = {root / e for e in empty}
    for source in sources:
        for parent in (root / source).parents:
            if parent == root or not parent.is_relative_to(root):
                break
            candidates.add(parent)
    for directory in root.rglob("*"):
        if directory.is_dir() and not _linked(directory):
            relative = PurePosixPath(directory.relative_to(root).as_posix())
            if relative.parts[0] in structure.ROOT_ENTRIES:
                continue
            target = translate(root, relative)
            if target is not None and (target != relative or is_legacy(root)):
                candidates.add(directory)
    removed, kept = [], []
    for directory in sorted(candidates, key=lambda p: -len(p.parts)):
        if not directory.is_dir() or _linked(directory) or any(directory.iterdir()):
            continue
        relative = PurePosixPath(directory.relative_to(root).as_posix()).as_posix()
        (removed if _remove_empty(directory) else kept).append(relative)
    return sorted(removed), sorted(kept)


# ---------------------------------------------------------------------------
# Re-keying the two re-creatable stores whose keys contained changed source hashes.
# ---------------------------------------------------------------------------


def rekey(root: Path, *, apply: bool = False, writers_stopped: bool = False) -> dict:
    """Re-key prepared PCA stores and TAR bundles under one migrated output root.

    The old values come from the alias map (`rekey:`); the new ones are recomputed from the
    current sources. A store whose keys are already current is reported, not changed.
    """
    if apply:
        _require_stopped(writers_stopped)
    root = Path(root)
    spec = structure.aliases()["rekey"]
    report = {"schema": SCHEMA, "root": str(root), "applied": apply, "pca": [], "tar": [],
              "aliases_sha256": structure.aliases_sha256(structure.aliases_path()),
              "created_utc": datetime.now(UTC).isoformat(), "git_head": _git_head()}
    pca_root = root / "B" / "B2" / "results" / "pca"
    if pca_root.is_dir():
        from decisionlift.core.registry import load_catalog, load_dataset
        from decisionlift.features.extraction.text_embeddings import cache_path as embedding_path
        from decisionlift.features.extraction.text_embeddings import encoder_config
        from decisionlift.features.pca.pca_cache import implementation_identity
        from decisionlift.features.pca.prepare_pca import rekey_prepared

        report["pca_implementation"] = {"old": spec["pca_implementation"]["old_code_identity"],
                                        "new": implementation_identity()}
        entries = {e["id"]: e for e in load_catalog()["datasets"]}
        for store in sorted(pca_root.glob("*/*.sqlite3")):
            encoder, dataset_id = store.parent.name, store.stem
            item = {"store": store.relative_to(root).as_posix()}
            try:
                dataset = load_dataset(entries[dataset_id], allow_download=False)
                config = encoder_config(encoder)
                with closing(sqlite3.connect(embedding_path(dataset_id, config).resolve().as_uri() + "?mode=ro",
                                             uri=True)) as db:
                    (artifact_id,) = db.execute("SELECT value FROM metadata WHERE key='artifact_id'").fetchone()
                item.update(rekey_prepared(dataset, config, artifact_id,
                                           spec["pca_implementation"]["old_code_identity"], apply=apply))
            except Exception as exc:  # Reported per store; nothing is changed for it.
                item.update(error_type=type(exc).__name__, error=str(exc))
            report["pca"].append(item)
    tar_root = root / "B" / "B3" / "results" / "tar"
    if tar_root.is_dir():
        from decisionlift.models.encoders.tar import rekey_manifest

        for manifest in sorted(tar_root.glob("*/fold_*/manifest.json")):
            item = {"bundle": manifest.parent.relative_to(root).as_posix()}
            try:
                item.update(rekey_manifest(manifest.parent, spec["tar_adapter_source"]["old_sha256_lf"],
                                           apply=apply))
            except Exception as exc:
                item.update(error_type=type(exc).__name__, error=str(exc))
            report["tar"].append(item)
    if apply:
        write_json(root / "manifests" / f"layout_rekey_{datetime.now(UTC).strftime('%Y%m%dT%H%M%SZ')}.json",
                   report)
    return report


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    where = parser.add_mutually_exclusive_group(required=True)
    where.add_argument("--tier", choices=("local", "data", "project"))
    where.add_argument("--root", type=Path)
    parser.add_argument("--apply", action="store_true", help="move or re-key; default is a preview")
    parser.add_argument("--writers-stopped", action="store_true")
    parser.add_argument("--rekey", action="store_true", help="re-key PCA stores and TAR bundles after moving")
    args = parser.parse_args(argv)
    root = args.root or tier_root(args.tier)
    if args.rekey:
        report = rekey(root, apply=args.apply, writers_stopped=args.writers_stopped)
    elif args.apply:
        receipt = migrate(root, writers_stopped=args.writers_stopped)
        report = {k: receipt[k] for k in ("root", "archive", "file_count", "bytes", "verified",
                                           "moves", "removed_empty_directories")}
    else:
        report = _summary(plan(root))
    print(json.dumps(report, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
