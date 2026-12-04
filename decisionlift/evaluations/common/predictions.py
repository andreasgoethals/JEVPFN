"""Compact immutable prediction records and resumable folds, one SQLite file per dataset.

Parquet payloads stay on PROJECT. Transactions are short; fitting never holds a
database transaction. DELETE journalling is deliberate for shared filesystems.
"""

from __future__ import annotations

import hashlib
import io
import json
import sqlite3
from contextlib import closing, contextmanager
from dataclasses import dataclass
from pathlib import Path

import pandas as pd

from decisionlift.core.utils import paths
from decisionlift.core.utils.serialization import canonical_json, digest, write_json

SCHEMA = "jevpfn.evaluation.v1"


def database(dataset_id, phase):
    return paths.results_dir(
        "evaluation", paths.output_component(dataset_id) + ".sqlite3", phase=phase
    )


@contextmanager
def connect(path):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    db = sqlite3.connect(path, timeout=120)
    db.execute("PRAGMA journal_mode=DELETE")
    db.execute("PRAGMA synchronous=FULL")
    db.executescript("""
        CREATE TABLE IF NOT EXISTS metadata (key TEXT PRIMARY KEY, value TEXT NOT NULL);
        CREATE TABLE IF NOT EXISTS records (
            id TEXT PRIMARY KEY, body TEXT NOT NULL, predictions BLOB NOT NULL);
        CREATE TABLE IF NOT EXISTS folds (
            id TEXT PRIMARY KEY, recipe TEXT NOT NULL, records TEXT NOT NULL);
        CREATE TABLE IF NOT EXISTS field_attribution (
            id TEXT PRIMARY KEY, fold_recipe_id TEXT NOT NULL, body TEXT NOT NULL);
    """)
    db.execute("INSERT OR IGNORE INTO metadata VALUES ('schema', ?)", (SCHEMA,))
    db.commit()
    if db.execute("SELECT value FROM metadata WHERE key='schema'").fetchone() != (SCHEMA,):
        db.close()
        raise ValueError("Unknown evaluation database schema")
    try:
        with db:
            yield db
    finally:
        db.close()


@contextmanager
def readonly(path):
    with closing(sqlite3.connect(Path(path).resolve().as_uri() + "?mode=ro", uri=True, timeout=120)) as db:
        yield db


@dataclass(frozen=True)
class RecordRef:
    database: Path
    key: str

    def __str__(self):
        return f"{self.database}#{self.key}"

    @property
    def name(self):
        return self.key

    def is_relative_to(self, root):
        return self.database.is_relative_to(root)

    def read_text(self, encoding="utf-8"):
        with readonly(self.database) as db:
            row = db.execute("SELECT body FROM records WHERE id=?", (self.key,)).fetchone()
        if row is None:
            raise ValueError("Missing evaluation record")
        return row[0]


def read_predictions(record):
    if isinstance(record, RecordRef):
        with readonly(record.database) as db:
            row = db.execute("SELECT body, predictions FROM records WHERE id=?", (record.key,)).fetchone()
        if row is None:
            raise ValueError("Missing evaluation record")
        body, payload = json.loads(row[0]), row[1]
        if hashlib.sha256(payload).hexdigest() != body["predictions"]["sha256"]:
            raise ValueError("Corrupt prediction payload")
        return pd.read_parquet(io.BytesIO(payload))
    body = json.loads(record.read_text(encoding="utf-8"))
    from decisionlift.core.utils.serialization import file_sha256

    path = record.parent / body["predictions"]["file"]
    if (
        path.resolve().parent != record.parent.resolve()
        or file_sha256(path) != body["predictions"]["sha256"]
    ):
        raise ValueError("Corrupt prediction payload")
    return pd.read_parquet(path)


def save(record, payload, run_id, phase):
    path = paths.require_project_output(database(record["metadata"]["dataset_id"], phase))
    record = {**record, "schema_version": 2}
    with connect(path) as db:
        try:
            db.execute(
                "INSERT INTO records VALUES (?, ?, ?)", (run_id, canonical_json(record), payload)
            )
        except sqlite3.IntegrityError as exc:
            raise FileExistsError("Immutable evaluation record already exists") from exc
    # A stable small locator, not thousands of per-fold metadata files on DATA.
    locator = paths.manifests_dir(phase) / "evaluations" / f"{path.stem}.json"
    expected = {
        "schema": SCHEMA,
        "dataset_id": path.stem,
        "project_relative_path": f"results/evaluation/{path.name}",
        "description": "Predictions, metrics, timings and completion records are in SQLite.",
    }
    if not locator.is_file() or json.loads(locator.read_text(encoding="utf-8")) != expected:
        write_json(locator, expected)
    return RecordRef(path, run_id)


def complete(recipe, records, phase):
    path = database(recipe["dataset_id"], phase).resolve()
    if any(not isinstance(r, RecordRef) or r.database.resolve() != path for r in records):
        raise ValueError("A fold must use records in its own dataset store")
    refs = [{"id": r.key, "sha256": digest(json.loads(r.read_text()))} for r in records]
    with connect(path) as db:
        row = (digest(recipe), canonical_json(recipe), canonical_json(refs))
        old = db.execute("SELECT id, recipe, records FROM folds WHERE id=?", (row[0],)).fetchone()
        if old is not None and old != row:
            raise ValueError("Conflicting completed fold")
        db.execute("INSERT OR IGNORE INTO folds VALUES (?, ?, ?)", row)


def completed(recipe, phase):
    path = database(recipe["dataset_id"], phase)
    if not path.exists():
        return None
    with readonly(path) as db:
        db.execute("BEGIN")
        fold_id = digest(recipe)
        row = db.execute("SELECT recipe, records FROM folds WHERE id=?", (fold_id,)).fetchone()
        if row is None:
            return None
        if json.loads(row[0]) != recipe:
            raise ValueError("Fold recipe identity differs")
        result, roles = [], []
        for item in json.loads(row[1]):
            stored = db.execute("SELECT body, predictions FROM records WHERE id=?", (item["id"],)).fetchone()
            if stored is None:
                raise ValueError("Missing evaluation record")
            body = json.loads(stored[0])
            if digest(body) != item["sha256"] or body["metadata"]["fold_recipe_id"] != fold_id:
                raise ValueError("Corrupt fold record")
            if hashlib.sha256(stored[1]).hexdigest() != body["predictions"]["sha256"]:
                raise ValueError("Corrupt prediction payload")
            roles.append(body["metadata"]["prediction_role"])
            result.append(RecordRef(path, item["id"]))
    expected = {"outer_test"}
    if recipe["task_type"] == "binary_classification" and recipe.get("binary_threshold_policy", "inner_oof_f1") == "inner_oof_f1":
        expected.add("inner_oof_binary_threshold")
    if len(roles) != len(expected) or set(roles) != expected:
        raise ValueError("Fold prediction roles differ")
    return result


def all_recipes(phase, *, dataset_id=None):
    """Store recipes plus legacy per-fold JSON markers, deduplicated by identity."""
    legacy = [
        json.loads(p.read_text(encoding="utf-8"))["recipe"]
        for p in sorted(paths.results_dir("cv_folds", phase=phase).glob("*.json"))
    ]
    if dataset_id is not None:
        legacy = [r for r in legacy if r.get("dataset_id") == dataset_id]
    return list({digest(r): r for r in [*legacy, *recipes(phase, dataset_id=dataset_id)]}.values())


def recipes(phase, *, dataset_id=None):
    if dataset_id is None:
        files = sorted(paths.results_dir("evaluation", phase=phase).glob("*.sqlite3"))
    else:
        path = database(dataset_id, phase)
        files = [path] if path.is_file() else []
    for path in files:
        with readonly(path) as db:
            for (recipe,) in db.execute("SELECT recipe FROM folds ORDER BY id"):
                yield json.loads(recipe)


def _has_table(db, name):
    return db.execute(
        "SELECT 1 FROM sqlite_master WHERE type='table' AND name=?", (name,)
    ).fetchone() is not None


def save_attribution(body, phase):
    """Supplementary per-fold field attribution, outside record/fold resume identities."""
    path = paths.require_project_output(database(body["dataset_id"], phase))
    key = digest({k: body[k] for k in ("fold_recipe_id", "settings")})
    with connect(path) as db:
        try:
            db.execute(
                "INSERT INTO field_attribution VALUES (?, ?, ?)",
                (key, body["fold_recipe_id"], canonical_json(body)),
            )
        except sqlite3.IntegrityError as exc:
            raise FileExistsError("Immutable field attribution already exists") from exc
    return key


def attribution_bodies(phase, *, dataset_id=None):
    """Stored attribution bodies; stores written before the table existed yield nothing."""
    if dataset_id is None:
        files = sorted(paths.results_dir("evaluation", phase=phase).glob("*.sqlite3"))
    else:
        path = database(dataset_id, phase)
        files = [path] if path.is_file() else []
    for path in files:
        with readonly(path) as db:
            if not _has_table(db, "field_attribution"):
                continue
            for (body,) in db.execute("SELECT body FROM field_attribution ORDER BY id"):
                yield json.loads(body)


def merge(source, destination):
    """Atomically union immutable records; refuse conflicts without changing destination."""
    if Path(source).resolve() == Path(destination).resolve():
        raise ValueError("Evaluation publication needs distinct source and destination stores")
    with readonly(source) as incoming:
        incoming.execute("BEGIN")
        if incoming.execute("SELECT value FROM metadata WHERE key='schema'").fetchone() != (
            SCHEMA,
        ):
            raise ValueError("Unknown incoming evaluation store")
        with connect(destination) as local:
            # Source stays on one SQLite snapshot. Validate the expensive payloads
            # before taking the writer slot used by independent CPU fits.
            initial_version = local.execute("PRAGMA data_version").fetchone()
            missing = []
            for row in incoming.execute("SELECT id, body, predictions FROM records"):
                body = json.loads(row[1])
                if body["metadata"]["dataset_id"] != Path(destination).stem:
                    raise ValueError("Incoming evaluation dataset differs")
                if hashlib.sha256(row[2]).hexdigest() != body["predictions"]["sha256"]:
                    raise ValueError("Corrupt incoming predictions")
                prior = local.execute(
                    "SELECT id, body, predictions FROM records WHERE id=?", (row[0],)
                ).fetchone()
                if prior is not None and prior != row:
                    raise ValueError("Conflicting immutable evaluation record")
                if prior is None:
                    missing.append(row[0])
            local.execute("BEGIN IMMEDIATE")
            if local.execute("PRAGMA data_version").fetchone() == initial_version:
                for key in missing:
                    row = incoming.execute("SELECT id, body, predictions FROM records WHERE id=?", (key,)).fetchone()
                    local.execute("INSERT INTO records VALUES (?, ?, ?)", row)
            else:
                # A writer committed during validation. Compare again under lock
                # before accepting its rows, including same-key conflicts.
                for row in incoming.execute("SELECT id, body, predictions FROM records"):
                    prior = local.execute("SELECT id, body, predictions FROM records WHERE id=?", (row[0],)).fetchone()
                    if prior is None:
                        local.execute("INSERT INTO records VALUES (?, ?, ?)", row)
                    elif prior != row:
                        raise ValueError("Conflicting immutable evaluation record")
            for row in incoming.execute("SELECT id, recipe, records FROM folds"):
                recipe = json.loads(row[1])
                if digest(recipe) != row[0] or recipe["dataset_id"] != Path(destination).stem:
                    raise ValueError("Invalid incoming fold identity")
                for ref in json.loads(row[2]):
                    record = local.execute(
                        "SELECT body FROM records WHERE id=?", (ref["id"],)
                    ).fetchone()
                    if record is None or digest(json.loads(record[0])) != ref["sha256"]:
                        raise ValueError("Missing or corrupt incoming fold record")
                prior = local.execute(
                    "SELECT id, recipe, records FROM folds WHERE id=?", (row[0],)
                ).fetchone()
                if prior is not None and prior != row:
                    raise ValueError("Conflicting completed evaluation fold")
                local.execute("INSERT OR IGNORE INTO folds VALUES (?, ?, ?)", row)
            if _has_table(incoming, "field_attribution"):
                for row in incoming.execute("SELECT id, fold_recipe_id, body FROM field_attribution"):
                    body = json.loads(row[2])
                    if (
                        body.get("dataset_id") != Path(destination).stem
                        or body.get("fold_recipe_id") != row[1]
                        or digest({k: body.get(k) for k in ("fold_recipe_id", "settings")}) != row[0]
                    ):
                        raise ValueError("Invalid incoming field attribution identity")
                    prior = local.execute(
                        "SELECT id, fold_recipe_id, body FROM field_attribution WHERE id=?",
                        (row[0],),
                    ).fetchone()
                    if prior is not None and prior != row:
                        raise ValueError("Conflicting field attribution")
                    local.execute("INSERT OR IGNORE INTO field_attribution VALUES (?, ?, ?)", row)
    return "merged"
