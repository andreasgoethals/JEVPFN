"""One-time native layout replay. A prior full checksum inventory is mandatory.

Move registered execution worktrees using Git and transfer the former Group C to its
sibling project. The common layout migrator handles all ordinary files and SQLite locks.
Reconcile every original pathname against the independent preflight before accepting.
Run on a Mindwell CPU with exclusive project access, before re-keying derived stores.
"""
from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
from pathlib import Path, PurePosixPath

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO))
from decisionlift.core.utils import paths  # noqa: E402
from decisionlift.core.utils.files import atomic_text  # noqa: E402
from decisionlift.core.utils.serialization import file_sha256, write_json  # noqa: E402
from decisionlift.platform.vsc import layout_migration as layout  # noqa: E402
from decisionlift.platform.vsc.maintenance import require_idle_vsc  # noqa: E402


def git(*args):
    return subprocess.check_output(["git", "-C", str(REPO), *map(str, args)], text=True).strip()


def group_c(rel):
    return rel.parts[0] == "C" or rel.parts[:2] == ("figures", "C")


def destination(base, rel):
    if group_c(rel):
        return base.parent / "DecisionSubtext" / "output" / rel
    old = base / "output_JEVPFN"
    return layout.destination_path(old, layout.translate(old, rel))


def has(path):
    return path.exists() or path.is_symlink()


def check_file(path, expected):
    if "link" in expected:
        return path.is_symlink() and os.readlink(path) == expected["link"]
    return (path.is_file() and not path.is_symlink() and path.stat().st_size == expected["bytes"]
            and file_sha256(path) == expected["sha256"])


def update_backlink(record, key):
    if record["type"] == "gitdir":
        atomic_text(Path(record["config"]), record[key] + "\n")
    else:
        git("config", "--file", record["config"], "core.worktree", record[key])


def relocate_worktree(source, target):
    """Update only Git administrative backlinks; preserve every file inside the checkout."""
    admin = Path(git("-C", source, "rev-parse", "--absolute-git-dir")).resolve()
    if not admin.is_relative_to(REPO / ".git/worktrees"):
        raise ValueError(f"Unexpected worktree admin root: {admin}")
    submodules = git("-C", source, "submodule", "status", "--recursive")
    names = git("-C", source, "submodule", "foreach", "--quiet", "--recursive", 'echo "$displaypath"').splitlines()
    settings = []
    for name in names:
        local = source / name
        module = Path(git("-C", local, "rev-parse", "--absolute-git-dir")).resolve()
        if (not module.is_relative_to(REPO / ".git")
                or Path(git("-C", local, "rev-parse", "--show-toplevel")).resolve() != local.resolve()):
            raise RuntimeError(f"Unverified module location: {local}")
        # A linked library worktree has its OWN gitdir backlink; its shared config
        # belongs to another checkout and must never be edited for this move.
        if (module / "commondir").is_file() and (module / "gitdir").is_file():
            config = module / "gitdir"
            value = config.read_text().strip()
            if (module / value).resolve() != (local / ".git").resolve():
                raise RuntimeError(f"Unexpected linked library backlink: {config}")
            new = (target / name / ".git").as_posix() if Path(value).is_absolute() else os.path.relpath(
                target / name / ".git", module)
            kind = "gitdir"
        else:
            config = module / "config"
            value = git("config", "--file", config, "--get", "core.worktree")
            if not module.is_relative_to(admin / "modules") or (module / value).resolve() != local.resolve():
                raise RuntimeError(f"Non-private library worktree: {local}")
            new = os.path.relpath(target / name, module)
            kind = "config"
        settings.append({"config": str(config), "type": kind, "old": value, "new": new, "path": name,
                         "head": git("-C", local, "rev-parse", "HEAD")})
    journal = REPO / "archive/decisionlift_r7_receipts" / ("worktree_" + target.name + ".json")
    write_json(journal, {"source": str(source), "destination": str(target), "git_head": target.name,
                         "module_backlinks": settings, "status": "moving"})
    os.rename(source, target)
    try:
        for record in settings:
            update_backlink(record, "new")
        git("worktree", "repair", target)
        for record in settings:
            local = target / record["path"]
            if (Path(git("-C", local, "rev-parse", "--show-toplevel")).resolve() != local.resolve()
                    or git("-C", local, "rev-parse", "HEAD") != record["head"]):
                raise RuntimeError(f"Library relocation failed: {local}")
        if (git("-C", target, "rev-parse", "HEAD") != target.name
                or git("-C", target, "status", "--porcelain", "--untracked-files=no")
                or git("-C", target, "submodule", "status", "--recursive") != submodules):
            raise RuntimeError(f"Moved checkout changed: {target}")
    except BaseException:
        os.rename(target, source)
        for record in settings:
            update_backlink(record, "old")
        git("worktree", "repair", source)
        raise
    write_json(journal, {"source": str(source), "destination": str(target), "git_head": target.name,
                         "module_backlinks": settings, "status": "verified"})


def move_special(base, originals, *, data, apply):
    old = base / "output_JEVPFN"
    sources = []
    if data:
        registered = {Path(line[9:]).resolve() for line in git("worktree", "list", "--porcelain").splitlines()
                      if line.startswith("worktree ")}
        prefix = ("manifests", "execution_sources")
        roots = {PurePosixPath(*p.parts[:3]) for p in originals if p.parts[:2] == prefix and len(p.parts) >= 4}
        for rel in sorted(roots):
            source, target = old / rel, destination(base, rel)
            active = source if has(source) else target
            if (active.resolve() not in registered or git("-C", active, "rev-parse", "HEAD") != rel.name
                    or git("-C", active, "status", "--porcelain", "--untracked-files=no")):
                raise RuntimeError(f"Unregistered, changed or unexpected frozen checkout: {active}")
            sources.append((source, target, True))
    for rel in (PurePosixPath("C"), PurePosixPath("figures/C")):
        if any(p == rel or rel in p.parents for p in originals):
            sources.append((old / rel, destination(base, rel), False))
    for source, target, worktree in sources:
        if has(source) == has(target):
            raise RuntimeError(f"Expected exactly one of {source} and {target}")
        if has(source) and apply:
            target.parent.mkdir(parents=True, exist_ok=True)
            if source.stat().st_dev != target.parent.stat().st_dev or source.is_symlink() or target.parent.is_symlink():
                raise RuntimeError(f"Unsafe cross-filesystem or linked move: {source}")
            if worktree:
                relocate_worktree(source, target)
            else:
                os.rename(source, target)
    return len(sources)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--inventory", required=True, type=Path)
    parser.add_argument("--apply", action="store_true")
    args = parser.parse_args()
    require_idle_vsc(allow_current=True)
    durable = paths.durable_project_override()
    if not paths.on_vsc() or not durable:
        raise RuntimeError("Run in the configured native VSC environment")
    bases = {"data": REPO, "project": paths._under(durable).resolve()}
    inventory = json.loads(args.inventory.read_text())["tiers"]
    if set(bases) != set(inventory):
        raise ValueError("Both original inventories are required")
    report = {}
    for tier, base in bases.items():
        if base.name != "JEVPFN" or (tier == "project" and not str(base).startswith("/gpfs1/project/")):
            raise ValueError(f"Unexpected tier root: {base}")
        originals = {PurePosixPath(k): v for k, v in inventory[tier].items()}
        if not originals or any(p.is_absolute() or ".." in p.parts for p in originals):
            raise ValueError(f"Invalid source inventory for {tier}")
        old = base / "output_JEVPFN"
        found = {PurePosixPath(p.relative_to(old).as_posix()) for p in old.rglob("*") if p.is_file() or p.is_symlink()}
        extra = [str(p) for p in found - originals.keys() if not (p.parent == PurePosixPath("manifests")
                 and p.name.startswith("layout_migration_") and p.suffix == ".json")]
        if extra:
            raise RuntimeError(f"New inputs since preflight on {tier}: {extra[:10]}")
        for rel, expected in originals.items():
            src, dst = old / rel, destination(base, rel)
            if has(src) == has(dst):
                raise RuntimeError(f"Ambiguous source/destination: {rel}")
            if not check_file(src if has(src) else dst, expected):
                raise RuntimeError(f"Changed input: {tier}/{rel}")
        special = move_special(base, originals, data=tier == "data", apply=args.apply)
        if args.apply and old.is_dir():
            result = layout.migrate(old, writers_stopped=True)
            if not result.get("verified"):
                raise RuntimeError(f"Unverified layout: {tier}")
        if args.apply:
            for rel, expected in originals.items():
                if not check_file(destination(base, rel), expected):
                    raise RuntimeError(f"Post-move verification failed for {tier}/{rel}")
        report[tier] = {"files": len(originals), "bytes": sum(v["bytes"] for v in originals.values()),
                        "special_directories": special, "verified_destinations": args.apply}
        print(tier, report[tier], flush=True)
    if args.apply:
        write_json(args.inventory.with_name("after_location.json"), report)


if __name__ == "__main__":
    main()
