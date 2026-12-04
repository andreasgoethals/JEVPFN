"""Layer 2 of the results: score records on disk, `results/<suite>/<evaluation>/<component>/<dataset>.json`.

The three result layers:

1. Artifacts (large): per-dataset SQLite response stores, their Parquet exports and the
   out-of-fold prediction Parquet files (`decisionlift.results.artifacts`), each folder with a
   checksum manifest. They live on the durable storage of the platform.
2. Score records (this module): small JSON files in the `decisionlift.score/1` schema, one per
   suite, evaluation, component and dataset, tracked in Git.
3. Summaries (`decisionlift.results.summaries`): Parquet and CSV tables rebuilt from layer 2,
   never edited by hand.

Writing a record never deletes one. An identical record is left alone; a compatible record
(same schema, evaluation and version, suite, component and dataset revision) is merged; a
record of another version is refused unless the caller asks to supersede it, in which case the
old file MOVES to `results/<suite>/superseded/...` with a timestamped name.

`_all` is the reserved dataset name of a component-level record whose values are not per
dataset (for example a gate acceptance or extraction compute over the whole suite).
"""

from __future__ import annotations

import hashlib
import json
from collections.abc import Iterator
from datetime import UTC, datetime
from pathlib import Path

from decisionlift.core.utils import paths
from decisionlift.core.utils.files import atomic_text
from decisionlift.core.utils.locking import file_lock
from decisionlift.results.schema import MergeError, ScoreRecord

#: Dataset name of a component-level record (values over the whole suite, not per dataset).
ALL_DATASETS = "_all"
#: Folders of `results/<suite>/` that never hold current score records.
RESERVED = ("superseded", "summaries", "artifacts", "site", "receipts")
WRITE_STATUSES = ("written", "unchanged", "merged", "superseded")


def default_root() -> Path:
    """The tracked score-record root of the checkout: `<repo>/results`."""
    return paths.REPO_ROOT / "results"


def suite_root(suite: str, root: Path | None = None) -> Path:
    return Path(root or default_root()) / suite


def summaries_dir(suite: str, root: Path | None = None) -> Path:
    return suite_root(suite, root) / "summaries"


def artifacts_index_path(suite: str, root: Path | None = None) -> Path:
    return suite_root(suite, root) / "artifacts" / "index.json"


def record_files(suite: str, root: Path | None = None, *, evaluation: str | None = None,
                 component: str | None = None) -> list[Path]:
    """Current record files of one suite (never superseded copies, summaries or artifacts)."""
    base = suite_root(suite, root)
    if not base.is_dir():
        return []
    found = []
    for evaluation_dir in (p for p in base.iterdir() if p.is_dir() and p.name not in RESERVED):
        if evaluation is not None and evaluation_dir.name != evaluation:
            continue
        for component_dir in (p for p in evaluation_dir.iterdir() if p.is_dir()):
            if component is not None and component_dir.name != component:
                continue
            found.extend(component_dir.glob("*.json"))
    # Path ordering differs between NTFS and POSIX, including the reserved _all row.
    return sorted(found, key=lambda path: (path.as_posix().casefold(), path.as_posix()))


def iter_records(suite: str, root: Path | None = None, **selection) -> Iterator[tuple[Path, ScoreRecord]]:
    for path in record_files(suite, root, **selection):
        yield path, ScoreRecord.read(path)


def _stamp(record: ScoreRecord) -> str:
    created = "".join(c for c in record.provenance.created if c.isalnum())[:16] or "undated"
    body = json.dumps(record.to_dict(), sort_keys=True).encode()
    return f"{created}_{hashlib.sha256(body).hexdigest()[:10]}"


def superseded_path(record: ScoreRecord, root: Path) -> Path:
    base = Path(root) / record.suite / "superseded" / record.evaluation / record.component.name
    return base / f"{record.dataset.name}.{_stamp(record)}.json"


def write_record(record: ScoreRecord, root: Path | None = None, *, supersede: bool = False,
                 dry_run: bool = False) -> tuple[Path, str]:
    """Write one record; returns `(path, status)` with status in `WRITE_STATUSES`.

    Refuses (MergeError) a record whose identity (schema, evaluation and version, suite,
    component, dataset revision) differs from the stored one unless `supersede` is set; the
    superseded file is then moved, never deleted.
    """
    root = Path(root or default_root())
    target = record.path(root)
    if dry_run:
        return _write_locked(record, root, target, supersede, dry_run=True)
    identity = hashlib.sha256(target.relative_to(root).as_posix().encode()).hexdigest()
    with file_lock(root / ".locks" / (identity + ".lock")):
        return _write_locked(record, root, target, supersede, dry_run=False)


def _write_locked(record, root, target, supersede, *, dry_run):
    if not target.exists():
        if not dry_run:
            record.write(root)
        return target, "written"
    stored = ScoreRecord.read(target)
    if stored.to_dict() == record.to_dict():
        return target, "unchanged"
    if stored.identity == record.identity:
        merged = stored.merge(record)
        if merged.to_dict() == stored.to_dict():
            return target, "unchanged"
        if not dry_run:
            merged.write(root)
        return target, "merged"
    if not supersede:
        raise MergeError(f"{target} holds a record of another schema, evaluation, component or "
                         f"dataset version; pass supersede=True to move it under superseded/")
    if not dry_run:
        destination = superseded_path(stored, root)
        destination.parent.mkdir(parents=True, exist_ok=True)
        previous = target.read_text(encoding="utf-8")
        if destination.exists() and destination.read_text(encoding="utf-8") != previous:
            raise FileExistsError(f"Superseded copy differs: {destination}")
        if not destination.exists():
            atomic_text(destination, previous)
        record.write(root)
    return target, "superseded"


def now_utc() -> str:
    return datetime.now(UTC).isoformat()
