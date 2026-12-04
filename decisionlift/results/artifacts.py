"""Layer 1 of the results: large artifacts and the checksum manifest of every artifact folder.

Out-of-fold predictions: one Parquet file per (evaluation, component, dataset, arm, predictor,
fold), keyed by the source row id, WITHOUT labels. Labels are joined only when a score is
computed (`decisionlift.results.scoring`), so a published prediction never carries a target:

    <root>/<evaluation>/<component>/<dataset>/<arm>[__<variant>]/<predictor>/fold_<k>.parquet
    <root>/<evaluation>/<component>/<dataset>/<arm>[__<variant>]/<predictor>/MANIFEST.json

Columns: `row_id`, then `prediction` (regression) or `p_c000`, `p_c001`, ... in the recorded
class order. The Parquet schema metadata (`decisionlift`) records the evaluation, component,
dataset, arm, variant, predictor, fold, task type, class order and positive class.

Responses: the per-dataset SQLite stores stay the internal, protected format. `export_responses`
writes their feature and request tables as Parquet for publication (additional derived files;
the store is opened read-only and never modified).
"""

from __future__ import annotations

import hashlib
import io
import json
import re
import sqlite3
import tempfile
from contextlib import closing
from pathlib import Path

import numpy as np
import pandas as pd

from decisionlift.core.utils.files import atomic_replace, atomic_text
from decisionlift.core.utils.locking import file_lock

MANIFEST = "MANIFEST.json"
MANIFEST_SCHEMA = "decisionlift.artifact-manifest/1"
PREDICTION_SCHEMA = "decisionlift.predictions/1"
METADATA_KEY = b"decisionlift"
#: Column names a prediction artifact may never contain (labels are joined at scoring only).
LABEL_COLUMNS = frozenset({"y_true", "target", "label", "labels", "y"})
_SAFE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9_.=+-]*$")


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for block in iter(lambda: handle.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


# -- checksum manifests ----------------------------------------------------------------------
def write_manifest(folder: Path) -> Path:
    """(Re)write `MANIFEST.json` listing every file of `folder` (not recursive) with SHA-256."""
    folder = Path(folder)
    files = {p.name: {"sha256": sha256_file(p), "bytes": p.stat().st_size}
             for p in sorted(folder.iterdir()) if p.is_file() and p.name != MANIFEST and not p.name.endswith(".pending")}
    target = folder / MANIFEST
    atomic_text(target, json.dumps({"schema": MANIFEST_SCHEMA, "files": files}, indent=1) + "\n")
    return target


def verify_manifest(folder: Path) -> list[str]:
    """Problems of one artifact folder against its manifest (empty when every file matches)."""
    folder = Path(folder)
    path = folder / MANIFEST
    if not path.is_file():
        return [f"{folder}: no {MANIFEST}"]
    listed = json.loads(path.read_text(encoding="utf-8"))
    if listed.get("schema") != MANIFEST_SCHEMA:
        return [f"{path}: unknown manifest schema"]
    problems = []
    present = {p.name for p in folder.iterdir() if p.is_file() and p.name != MANIFEST and not p.name.endswith(".pending")}
    for name in sorted(present - set(listed["files"])):
        problems.append(f"{folder / name}: not in the manifest")
    for name, entry in sorted(listed["files"].items()):
        file = relative_member(folder, name)
        if not file.is_file():
            problems.append(f"{file}: listed but missing")
        elif sha256_file(file) != entry["sha256"]:
            problems.append(f"{file}: checksum differs from the manifest")
    return problems


def manifest_folders(root: Path) -> list[Path]:
    return sorted(p.parent for p in Path(root).rglob(MANIFEST))


# -- out-of-fold predictions -----------------------------------------------------------------
def _part(value: str, label: str) -> str:
    value = str(value)
    if not _SAFE.match(value) or ".." in value:
        raise ValueError(f"Unsafe {label} for an artifact path: {value!r}")
    return value


def arm_folder(arm: str, variant: str | None = None) -> str:
    return _part(arm, "arm") + (f"__{_part(variant.replace('/', '-'), 'variant')}" if variant else "")


def prediction_folder(root: Path, *, evaluation: str, component: str, dataset: str, arm: str,
                      predictor: str, variant: str | None = None) -> Path:
    return (Path(root) / _part(evaluation, "evaluation") / _part(component, "component")
            / _part(dataset, "dataset") / arm_folder(arm, variant) / _part(predictor, "predictor"))


def prediction_path(root: Path, *, fold: int, **keys) -> Path:
    if type(fold) is not int or fold < 0:
        raise ValueError("A fold number is a non-negative integer")
    return prediction_folder(root, **keys) / f"fold_{fold}.parquet"


def prediction_frame(row_ids, predictions, *, task_type: str, n_classes: int | None = None) -> pd.DataFrame:
    """`row_id` plus `prediction` (regression) or one probability column per class."""
    values = np.asarray(predictions, dtype=float)
    frame = pd.DataFrame({"row_id": [str(r) for r in row_ids]})
    if task_type == "regression":
        if values.ndim != 1:
            raise ValueError("Regression predictions are one value per row")
        frame["prediction"] = values
    else:
        if values.ndim != 2 or (n_classes is not None and values.shape[1] != n_classes):
            raise ValueError("Classification predictions are one probability per class and row")
        for i in range(values.shape[1]):
            frame[f"p_c{i:03d}"] = values[:, i]
    if len(frame) != len(values) or frame.row_id.duplicated().any():
        raise ValueError("Prediction rows must align one-to-one with distinct row ids")
    return frame


def validate_frame(frame, task_type, class_order):
    if not len(frame) or frame.columns.duplicated().any() or "row_id" not in frame:
        raise ValueError("Prediction artifacts need distinct columns and at least one identified row")
    ids = frame["row_id"]
    if ids.isna().any() or ids.duplicated().any() or not ids.map(lambda v: isinstance(v, str) and bool(v)).all():
        raise ValueError("Each prediction requires a distinct nonempty source row id")
    if task_type == "regression":
        if class_order:
            raise ValueError("Regression has no class order")
        columns = ["prediction"]
    else:
        n = len(class_order)
        if (len(set(class_order)) != n or
                not ((task_type == "binary_classification" and n == 2) or
                     (task_type == "multiclass_classification" and n >= 3))):
            raise ValueError("Invalid task type or class vocabulary")
        columns = [f"p_c{i:03d}" for i in range(n)]
    if list(frame.columns) != ["row_id", *columns]:
        raise ValueError("Prediction artifact columns must be row_id and only the declared outputs")
    values = frame[columns].to_numpy(dtype=float)
    if not np.isfinite(values).all():
        raise ValueError("Predictions must be finite")
    if task_type != "regression" and ((values < 0).any() or (values > 1).any() or
                                      not np.allclose(values.sum(axis=1), 1.0, atol=1e-6, rtol=0)):
        raise ValueError("Probability rows must be nonnegative and sum to one")


def relative_member(root, name):
    """Resolve a portable, relative artifact reference within its declared root."""
    if not isinstance(name, str) or not name or "\\" in name or ":" in name or any(
        part in {"", ".", ".."} for part in name.split("/")
    ):
        raise ValueError(f"Invalid relative artifact reference: {name!r}")
    root = Path(root).resolve()
    member = (root / name).resolve()
    if not member.is_relative_to(root):
        raise ValueError(f"Artifact reference leaves its root: {name!r}")
    return member


def write_predictions(root: Path, frame: pd.DataFrame, *, evaluation: str, component: str,
                      component_kind: str, dataset: str, arm: str, predictor: str, fold: int,
                      task_type: str, class_order=(), positive_class=None, variant: str | None = None,
                      extra: dict | None = None, exist_ok: bool = False) -> Path:
    """Write one fold's out-of-fold predictions (no labels) and refresh the folder manifest.

    Artifacts are immutable: an existing file is accepted only with `exist_ok` and only when it
    holds exactly the same rows and predictions (a resumed fold); anything else is refused.
    """
    import pyarrow as pa
    import pyarrow.parquet as pq

    if {c.lower() for c in frame.columns} & LABEL_COLUMNS:
        raise ValueError("Prediction artifacts never contain labels; they are joined at scoring")
    if list(frame.columns[:1]) != ["row_id"]:
        raise ValueError("The first prediction column is row_id")
    validate_frame(frame, task_type, class_order)
    if task_type == "binary_classification" and positive_class not in class_order:
        raise ValueError("Declare the binary positive class from the class vocabulary")
    keys = dict(evaluation=evaluation, component=component, dataset=dataset, arm=arm,
                predictor=predictor, variant=variant)
    path = prediction_path(root, fold=fold, **keys)
    metadata = {"schema": PREDICTION_SCHEMA, **keys, "component_kind": component_kind, "fold": fold,
                "task_type": task_type, "class_order": [_jsonable(c) for c in class_order],
                "positive_class": _jsonable(positive_class), "rows": int(len(frame))}
    if set(extra or {}) & metadata.keys():
        raise ValueError("Extra metadata cannot replace the prediction contract")
    metadata.update(extra or {})
    table = pa.Table.from_pandas(frame, preserve_index=False)
    table = table.replace_schema_metadata({**(table.schema.metadata or {}),
                                           METADATA_KEY: json.dumps(metadata, sort_keys=True).encode()})
    path.parent.mkdir(parents=True, exist_ok=True)
    lock = path.parent.parent / ".locks" / (path.parent.name + ".lock")
    with file_lock(lock):
        if path.exists():
            stored, recorded = read_predictions(path)
            if not (exist_ok and recorded == metadata and stored.equals(frame.reset_index(drop=True))):
                raise FileExistsError(f"Immutable prediction artifact already exists: {path}")
        else:
            with tempfile.NamedTemporaryFile(dir=path.parent, suffix=".pending", delete=False) as handle:
                temporary = Path(handle.name)
            pq.write_table(table, temporary)
            atomic_replace(temporary, path)
        # Rebuild even on an identical retry after interruption between the two publications.
        write_manifest(path.parent)
    return path


def read_predictions(path: Path) -> tuple[pd.DataFrame, dict]:
    import pyarrow.parquet as pq

    table = pq.ParquetFile(path).read()
    raw = (table.schema.metadata or {}).get(METADATA_KEY)
    if raw is None:
        raise ValueError(f"{path} is not a DecisionLift prediction artifact")
    metadata = json.loads(raw)
    if metadata.get("schema") != PREDICTION_SCHEMA:
        raise ValueError(f"{path}: unknown prediction schema {metadata.get('schema')!r}")
    frame = table.to_pandas()
    validate_frame(frame, metadata["task_type"], metadata["class_order"])
    if metadata.get("rows") != len(frame):
        raise ValueError(f"{path}: recorded row count differs")
    return frame, metadata


def prediction_files(root: Path) -> list[Path]:
    return sorted(Path(root).rglob("fold_*.parquet")) if Path(root).is_dir() else []


def _jsonable(value):
    if isinstance(value, np.generic):
        return value.item()
    return value


# -- response export -------------------------------------------------------------------------
def _readonly(path: Path):
    return closing(sqlite3.connect(Path(path).resolve().as_uri() + "?mode=ro", uri=True))


def response_artifacts(store: Path) -> list[dict]:
    """`{artifact_id, provider, dataset, representation, version}` of one store (read-only)."""
    with _readonly(store) as db:
        tables = {r[0] for r in db.execute("SELECT name FROM sqlite_master WHERE type='table'")}
        if "feature_artifacts" not in tables:
            return []
        rows = db.execute("SELECT artifact_id, manifest_json FROM feature_artifacts ORDER BY artifact_id").fetchall()
    found = []
    for artifact_id, manifest in rows:
        identity = json.loads(manifest).get("identity", {})
        found.append({"artifact_id": artifact_id, "provider": identity.get("provider"),
                      "dataset": identity.get("dataset_id"), "representation": identity.get("representation"),
                      "version": identity.get("version")})
    return found


def _publish_response(folder: Path, manifest: dict, tables: dict[str, bytes]) -> None:
    """Expose the complete directory in one rename and check identical retries against their source."""
    folder.parent.mkdir(parents=True, exist_ok=True)
    with file_lock(folder.parent / ".locks" / (folder.name + ".lock")):
        if folder.exists():
            expected = {*tables, "identity.json", MANIFEST}
            if (set(p.name for p in folder.iterdir()) != expected or verify_manifest(folder)
                    or json.loads((folder / "identity.json").read_text(encoding="utf-8")) != manifest
                    or any(sha256_file(folder / name) != manifest["sha256"][name] for name in tables)):
                raise FileExistsError(f"Different or incomplete response export already exists: {folder}")
            return
        with tempfile.TemporaryDirectory(dir=folder.parent, prefix=".export-") as work:
            staged = Path(work) / "artifact"
            staged.mkdir()
            for name, payload in tables.items():
                (staged / name).write_bytes(payload)
            (staged / "identity.json").write_text(json.dumps(manifest, indent=1, sort_keys=True) + "\n",
                                                  encoding="utf-8", newline="\n")
            write_manifest(staged)
            staged.rename(folder)


def export_responses(store: Path, out_dir: Path, *, components=None, limit: int | None = None) -> list[dict]:
    """Export the feature and request tables of a response store as Parquet (read-only).

    Writes `<out>/<component>/<dataset>/<representation>__<artifact id prefix>/` with
    `features.parquet`, `requests.parquet` (the stored Parquet payloads, byte for byte),
    `identity.json` (the stored manifest) and `MANIFEST.json`. Returns one row per export.
    """
    wanted = set(components) if components else None
    exported = []
    if limit is not None and limit < 0:
        raise ValueError("The export limit must be nonnegative")
    with _readonly(store) as db:
        db.execute("BEGIN")
        if not db.execute("SELECT 1 FROM sqlite_master WHERE type='table' AND name='feature_artifacts'").fetchone():
            return []
        rows = db.execute("SELECT artifact_id, manifest_json FROM feature_artifacts ORDER BY artifact_id")
        for artifact_id, manifest in rows:
            identity = json.loads(manifest).get("identity", {})
            provider = identity.get("provider")
            if wanted is not None and provider not in wanted:
                continue
            if limit is not None and len(exported) >= limit:
                break
            features, requests = db.execute("SELECT features_parquet, requests_parquet FROM feature_artifacts "
                                            "WHERE artifact_id = ?", (artifact_id,)).fetchone()
            source = json.loads(manifest)
            if source.get("artifact_id") != artifact_id:
                raise ValueError(f"Stored response artifact has a different identity: {artifact_id}")
            tables = {"features.parquet": features, "requests.parquet": requests}
            for name, payload in tables.items():
                if sha256_bytes(payload) != source.get("sha256", {}).get(name):
                    raise ValueError(f"Source checksum mismatch for {artifact_id}/{name}")
                pd.read_parquet(io.BytesIO(payload))
            folder = (Path(out_dir) / _part(provider, "component") / _part(identity["dataset_id"], "dataset")
                      / f"{_part(identity.get('representation') or 'all', 'representation')}__{_part(artifact_id, 'artifact')[:16]}")
            _publish_response(folder, source, tables)
            exported.append({"artifact_id": artifact_id, "component": provider, "dataset": identity["dataset_id"],
                             "representation": identity.get("representation"), "folder": str(folder),
                             "features_sha256": source["sha256"]["features.parquet"],
                             "requests_sha256": source["sha256"]["requests.parquet"]})
    return exported
