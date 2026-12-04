"""Run identities from declared config versions, plus the execution environment.

Each experiment or stage declares an integer ``version:`` in its config file (a section may
declare its own; otherwise it inherits the file's). Records, receipts and exports store
``run_identity(...)``: those versions plus the git commit and a dirty flag. Resume and
verification compare versions only, so moving or copying a module never changes an
identity; a scientific code change is recorded by bumping the version. The commit is
provenance, and ``changed_since`` reports (never blocks) source changes since the commits
that produced an export's inputs. Content checksums remain for data integrity and for
frozen third-party code (``frozen_sources``).
"""

from __future__ import annotations

import functools
import hashlib
import importlib.metadata
import platform
import subprocess

import yaml

from decisionlift.core.utils import paths

#: Default paths whose changes `changed_since` reports.
SOURCE_PATHS = ("decisionlift", "study", "src", "scripts", "config")


def source_hash(path):
    """Treat CRLF/LF as equal in text source; shell scripts must actually use LF."""
    content = path.read_bytes()
    if path.suffix in {".sh", ".slurm"} and b"\r" in content:
        raise ValueError(f"Shell source must use LF line endings: {path.name}")
    return hashlib.sha256(content.replace(b"\r\n", b"\n")).hexdigest()


def _declared(mapping):
    value = mapping.get("version") if isinstance(mapping, dict) else None
    return value if isinstance(value, int) and not isinstance(value, bool) and value >= 1 else None


def config_version(name: str) -> int:
    """The integer ``version:`` declared by a config file or section (`B1/protocol`).

    Read from the file itself, not through ``extends:``: a version belongs to the
    configuration that declares it. A section without its own version uses the file's.
    """
    path = paths.config_path(name)
    with path.open(encoding="utf-8") as handle:
        raw = yaml.safe_load(handle)
    section = paths.config_section(name)
    own = _declared(((raw or {}).get("sections") or {}).get(section)) if section else None
    version = own or _declared(raw)
    if version is None:
        raise ValueError(f"Config {name} declares no integer version")
    return version


def versions(*names: str) -> dict[str, int]:
    """``{config name: declared version}`` for the named experiments or stages."""
    return {name: config_version(name) for name in dict.fromkeys(names)}


def version_label(*names: str) -> str:
    """A compact hashable form of `versions` (``"A2=1"``) for design fields and columns."""
    return ",".join(f"{name}={version}" for name, version in versions(*names).items())


def _git(*args):
    try:
        result = subprocess.run(["git", *args], cwd=paths.REPO_ROOT, text=True,
                                capture_output=True, check=False, timeout=60)
    except (OSError, subprocess.SubprocessError):
        return None
    return result.stdout.strip() if result.returncode == 0 else None


@functools.lru_cache(maxsize=1)
def git_state() -> tuple[str | None, bool | None]:
    """``(commit, dirty)`` of this checkout, or ``(None, None)`` without git (containers)."""
    commit = _git("rev-parse", "HEAD")
    if not commit:
        return None, None
    status = _git("status", "--porcelain")
    return commit, None if status is None else bool(status)


def run_identity(*names: str) -> dict:
    """``{"versions": {...}, "commit": ..., "dirty": bool}`` stored with each result.

    Only ``versions`` take part in resume and verification; commit and dirty are provenance.
    """
    commit, dirty = git_state()
    return {"versions": versions(*names), "commit": commit, "dirty": dirty}


def changed_since(commits, paths_=SOURCE_PATHS):
    """Files under `paths_` changed since any of `commits` (``git diff --name-only``).

    A non-blocking warning field for export manifests: returns the sorted file list (empty
    when nothing changed), or ``"unavailable"`` when git or a recorded commit is missing.
    """
    commits = sorted({c for c in commits} if commits is not None else set(), key=str)
    if not commits or any(not isinstance(c, str) or not c for c in commits):
        return "unavailable"
    changed = set()
    for commit in commits:
        listed = _git("diff", "--name-only", commit, "--", *paths_)
        if listed is None:
            return "unavailable"
        changed.update(line for line in listed.splitlines() if line)
    return sorted(changed)


#: Frozen third-party trees: declared identity name -> current location. The names are the
#: trees' locations until 3 December 2026; keeping them as names makes the checksums (part of
#: the B0 evaluation identity) independent of where the trees live.
FROZEN_TREES = {
    "src/evaluation/vendor": "decisionlift/models/encoders/vendor",
    "src/data/upstream": "decisionlift/datasets/upstream",
}


def frozen_sources() -> dict[str, str]:
    """Content checksums of frozen third-party code (vendored TAR, data-source snapshots)."""
    root = paths.REPO_ROOT
    found = {}
    for name, location in FROZEN_TREES.items():
        tree = root / location
        files = [*tree.rglob("*.py"), *([tree / "SOURCE.json"] if name.endswith("vendor") else [])]
        for p in sorted(files):
            if p.is_file():
                found[f"{name}/{p.relative_to(tree).as_posix()}"] = source_hash(p)
    return dict(sorted(found.items()))


def environment() -> dict:
    versions_ = {"python": platform.python_version()}
    for package in ("numpy", "pandas", "PyYAML", "matplotlib", "pyarrow"):
        versions_[package] = importlib.metadata.version(package)
    return versions_


def declared_versions() -> dict[str, int]:
    """Every registered config file's declared version (notebook execution identity)."""
    from decisionlift.core.utils import structure

    found = {}
    for entry in structure.registry().entries:
        if getattr(entry, "config", False):
            try:
                found[entry.id] = config_version(entry.id)
            except (OSError, ValueError):
                continue
    return found


def provenance() -> dict:
    commit, dirty = git_state()
    return {
        "versions": declared_versions(),
        "git_head": commit,
        "git_dirty": dirty,
        "tfm_library_pin": _git("submodule", "status"),
        "environment": environment(),
    }
