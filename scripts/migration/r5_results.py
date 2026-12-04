"""TEMPORARY (DecisionLift R5): migrate existing results into the three-layer results format.

Delete after the VSC replay on the `data` and `project` tiers has run and been verified,
together with `scripts/migration/r4_*.py` and `study/legacy_identity.py`; receipts stay.

    python scripts/migration/r5_results.py --tier local                 # dry run (default)
    python scripts/migration/r5_results.py --tier local --apply
    python scripts/migration/r5_results.py --tier data --root "$VSC_DATA/JEVPFN" [--apply]
    python scripts/migration/r5_results.py --tier project --root "$JEVPFN_DURABLE_ROOT/JEVPFN" [--apply]

Steps (each idempotent; a repeated run reports `unchanged`/`already archived`):

* `records` (local, project): the verified A1, A2 and A3 exports become `decisionlift.score/1`
  records, one per decision model (or embedder) and dataset under
  `results/<suite>/<evaluation>/<component>/<dataset>.json`, plus a component-level `_all` A1
  record with the extraction compute. Each record holds per-dataset configurations (read by the
  summaries) and lossless copies of the export rows (`per_fold` names the source table and row),
  so every headline number the A1, A2 and A3 notebooks print is recomputed from the records with
  the notebooks' own functions and compared for EXACT equality; any difference stops the run.
  The exports stay where they are.
* `gate0` (local, data): every Experiment 0 acceptance under `output/general/0/manifests/
  before_extraction/` becomes a gate-0 record per model; the 24 November superseded acceptances
  are written under `results/<suite>/superseded/0/`.
* `artifacts` (local, project): ONE alias index, `results/<suite>/artifacts/index.json`, maps
  every content ID of the decision-feature and response views, embedding caches, PCA and
  TAR-PCA stores, TAR bundles and probe stores to (component, revision, dataset, kind, path,
  checksum). Stores are opened read-only; no byte changes.
* `archive_b0` (all tiers): `output/B/B0/` content MOVES to `archive/decisionlift_r5_b0/B/B0/`
  beside the output root, with before/after manifests (B0 is rerun later). Nothing is deleted.

Dry run by default: everything is computed and compared, nothing is written or moved.
`--apply` writes records, the index and receipts and performs the archive move. Receipts go to
`<root>/output/manifests/results_r5/<UTC>_<tier>.json`.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import sqlite3
import sys
from collections import defaultdict
from contextlib import closing
from datetime import UTC, datetime
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))

from decisionlift import suites  # noqa: E402
from decisionlift.core import registry  # noqa: E402
from decisionlift.core.utils.serialization import digest  # noqa: E402
from decisionlift.evaluations.A.score_exports import convert_a1, convert_a2, convert_a3  # noqa: E402
from decisionlift.results import store  # noqa: E402
from decisionlift.results.schema import (  # noqa: E402
    Component,
    Configuration,
    Cost,
    DatasetRef,
    Provenance,
    ScoreRecord,
)

SCHEMA = "decisionlift.r5-migration.v1"
INDEX_SCHEMA = "decisionlift.artifact-index/1"
TIERS = {"local": ("records", "gate0", "artifacts", "archive_b0"),
         "data": ("gate0", "archive_b0"),
         "project": ("records", "artifacts", "archive_b0")}
B0_ARCHIVE = "decisionlift_r5_b0"


# =============================================================================================
# helpers
# =============================================================================================
def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for block in iter(lambda: handle.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def readonly(path: Path):
    return closing(sqlite3.connect(Path(path).resolve().as_uri() + "?mode=ro", uri=True))


def step_records(args, receipt: dict) -> None:
    checks: list = []
    records = []
    for convert in (convert_a1, convert_a2, convert_a3):
        records += convert(suites.load(args.suite), checks)
    failed = [c for c in checks if not c["equal"]]
    receipt["records"] = {"headline_checks": checks, "checks_passed": len(checks) - len(failed),
                          "checks_failed": len(failed)}
    if failed:
        receipt["records"]["status"] = "stopped_on_mismatch"
        raise SystemExit("Headline numbers differ between the exports and the converted records:\n"
                         + "\n".join(f"  {c['check']}: {c.get('detail', '')[:300]}" for c in failed))
    statuses = defaultdict(int)
    per_evaluation = defaultdict(int)
    for record in records:
        _, status = store.write_record(record, args.results, dry_run=not args.apply)
        statuses[status] += 1
        per_evaluation[f"{record.evaluation}/{record.component.kind}"] += 1
    receipt["records"].update({"status": "verified", "written": dict(statuses),
                               "records_by_evaluation_and_kind": dict(sorted(per_evaluation.items())),
                               "total": len(records)})


# =============================================================================================
# step: gate 0
# =============================================================================================
def _gate_record(suite: str, kind: str, component: str, body: dict, path: Path, root: Path, arm: str,
                 metrics: dict) -> ScoreRecord:
    plugin = registry.component(component)
    revision = getattr(plugin, "version", None) or getattr(plugin, "revision", None)
    inputs = body.get("input_sets")
    job = body.get("approval_job_id")
    return ScoreRecord(
        evaluation="0", evaluation_version=registry.evaluation("0").version(), suite=suite,
        component=Component(kind=kind, name=component, revision=str(revision)),
        dataset=DatasetRef(name=store.ALL_DATASETS, revision=f"input_sets:{digest(inputs)}" if inputs else f"suite:{suite}"),
        configurations=(Configuration(arm=arm, predictor=None, feature_set=None, status="ok", metrics=metrics,
                                      per_fold=[], ci={}),),
        cost=Cost(), provenance=Provenance(
            commit="unknown", versions={"0": registry.evaluation("0").version(), "stage": body.get("stage")},
            created=str(body.get("reviewed_utc") or ""), job_ids=[str(job)] if job else [],
            artifact_checksums={path.relative_to(root).as_posix(): sha256_file(path)}))


def step_gate0(args, receipt: dict) -> None:
    folder = args.root / "output" / "general" / "0" / "manifests" / "before_extraction"
    if not folder.is_dir():
        raise SystemExit(f"No Experiment 0 acceptances under {folder}")
    suite = args.suite
    current, superseded = [], []
    for path in sorted(folder.glob("accepted_*.json")):
        body = json.loads(path.read_text(encoding="utf-8"))
        name = path.stem.removeprefix("accepted_")
        notes = body.get("review_notes") or {}
        if name == "encoders":
            for embedder in registry.embedders():
                current.append(_gate_record(suite, "embedder", embedder, body, path, args.root, "before_extraction",
                                            {"accepted": int(bool(body.get("accepted")))}))
        elif name == "jev_pilot":
            current.append(_gate_record(suite, "decision", "jev", body, path, args.root, "jev_pilot",
                                        {"accepted": int(bool(body.get("full_feature_creation_authorized"))),
                                         "pilot_accepted": int(bool(body.get("accepted")))}))
        else:
            metrics = {"accepted": int(bool(body.get("accepted")))}
            for key in ("warm_median_request_seconds", "maximum_observed_aligned_TV"):
                if isinstance(notes.get(key), (int, float)):
                    metrics[key] = float(notes[key])
            current.append(_gate_record(suite, "decision", name, body, path, args.root, "before_extraction", metrics))
    for path in sorted(folder.glob("superseded_*/accepted_*.json")):
        body = json.loads(path.read_text(encoding="utf-8"))
        superseded.append(_gate_record(suite, "decision", path.stem.removeprefix("accepted_"), body, path, args.root,
                                       "before_extraction", {"accepted": int(bool(body.get("accepted")))}))
    statuses = defaultdict(int)
    for record in current:
        statuses[store.write_record(record, args.results, dry_run=not args.apply)[1]] += 1
    kept = []
    for record in superseded:
        target = store.superseded_path(record, args.results)
        kept.append(target.relative_to(args.results).as_posix())
        if target.exists():
            statuses["superseded_unchanged"] += 1
        elif args.apply:
            target.parent.mkdir(parents=True, exist_ok=True)
            target.write_text(json.dumps(record.to_dict(), indent=1) + "\n", encoding="utf-8")
            statuses["superseded_written"] += 1
        else:
            statuses["superseded_written"] += 1
    receipt["gate0"] = {"records": len(current), "superseded": kept, "written": dict(statuses),
                        "components": sorted(r.component.name for r in current)}


# =============================================================================================
# step: artifact alias index
# =============================================================================================
def _feature_entries(root: Path, revisions: dict) -> list[dict]:
    entries = []
    for folder in ("data/decision_features", "data/jev_cache"):
        for path in sorted((root / folder).glob("*.sqlite3")):
            with readonly(path) as db:
                tables = {r[0] for r in db.execute("SELECT name FROM sqlite_master WHERE type='table'")}
                if "feature_artifacts" not in tables:
                    continue
                cursor = db.execute("SELECT artifact_id, manifest_json, features_parquet, requests_parquet "
                                    "FROM feature_artifacts ORDER BY artifact_id")
                for artifact_id, manifest, features, requests in cursor:
                    body = json.loads(manifest)
                    identity = body.get("identity", {})
                    entries.append({
                        "content_id": artifact_id, "kind": "decision_features",
                        "view": identity.get("representation"), "component": identity.get("provider"),
                        "revision": identity.get("version"), "dataset": identity.get("dataset_id"),
                        "path": f"{path.relative_to(root).as_posix()}#feature_artifacts/{artifact_id}",
                        "checksum": "sha256:" + hashlib.sha256(features).hexdigest(),
                        "responses_checksum": "sha256:" + hashlib.sha256(requests).hexdigest(),
                        "registered_revision": revisions.get(identity.get("provider"))})
    return entries


def _store_keys(path: Path, table: str) -> list[str]:
    with readonly(path) as db:
        return [r[0] for r in db.execute(f"SELECT key FROM {table} ORDER BY key")]  # noqa: S608 (fixed names)


def _embedding_entries(root: Path, revisions: dict) -> list[dict]:
    entries = []
    base = root / "data" / "text_embeddings"
    for path in sorted(base.rglob("*.sqlite3")):
        encoder = "e5_small_v2" if path.parent == base else path.parent.name
        with readonly(path) as db:
            metadata = dict(db.execute("SELECT key, value FROM metadata"))
        entries.append({"content_id": metadata.get("artifact_id"), "kind": "text_embeddings", "view": None,
                        "component": encoder, "revision": revisions.get(encoder), "dataset": path.stem,
                        "path": path.relative_to(root).as_posix(), "checksum": "sha256:" + sha256_file(path)})
    return entries


def _keyed_store_entries(root: Path, pattern: str, kind: str, table: str, component_of, revisions: dict,
                         note: str | None = None) -> list[dict]:
    entries = []
    for path in sorted(root.glob(pattern)):
        component = component_of(path)
        entries.append({"content_id": f"store:{path.relative_to(root).as_posix()}", "content_ids": _store_keys(path, table),
                        "kind": kind, "view": None, "component": component, "revision": revisions.get(component),
                        "dataset": path.stem, "path": path.relative_to(root).as_posix(),
                        "checksum": "sha256:" + sha256_file(path), **({"note": note} if note else {})})
    return entries


def _tar_entries(root: Path, revisions: dict) -> list[dict]:
    entries = []
    for manifest in sorted(root.glob("output/B/B3/results/tar/*/fold_*/manifest.json")):
        body = json.loads(manifest.read_text(encoding="utf-8"))
        files = sorted(p for p in manifest.parent.rglob("*") if p.is_file())
        listing = {p.relative_to(manifest.parent).as_posix(): sha256_file(p) for p in files}
        entries.append({"content_id": body.get("artifact_id"), "kind": "tar_bundle", "view": manifest.parent.name,
                        "component": "e5_small_v2_tar", "revision": revisions.get("e5_small_v2_tar"),
                        "dataset": manifest.parent.parent.name, "path": manifest.parent.relative_to(root).as_posix(),
                        "checksum": "sha256:" + digest(listing), "files": listing, "status": body.get("status"),
                        "job_id": body.get("job_id")})
    return entries


def step_artifacts(args, receipt: dict) -> None:
    revisions = {}
    for kind in registry.MODEL_KINDS:
        for name, plugin in registry.discover(kind).items():
            revisions[name] = getattr(plugin, "version", None) or getattr(plugin, "revision", None)
    root = args.root
    entries = [*_feature_entries(root, revisions), *_embedding_entries(root, revisions)]
    entries += _keyed_store_entries(root, "output/B/B2/results/pca/*/*.sqlite3", "pca", "parameters",
                                    lambda p: p.parent.name, revisions)
    entries += _keyed_store_entries(root, "output/B/B3/results/tar_pca/*.sqlite3", "tar_pca", "parameters",
                                    lambda p: "e5_small_v2_tar", revisions)
    entries += _keyed_store_entries(root, "output/B/B3/results/supervised_probe/*/*.sqlite3", "label_probe",
                                    "features", lambda p: p.parent.name, revisions,
                                    note="earlier probe version (R4: never read by current code)")
    entries += _tar_entries(root, revisions)
    entries.sort(key=lambda e: (e["kind"], str(e["component"]), str(e["dataset"]), str(e["view"]), str(e["content_id"])))
    aliases = {}
    for position, entry in enumerate(entries):
        for content_id in [entry["content_id"], *entry.get("content_ids", [])]:
            if content_id in aliases and entries[aliases[content_id]]["kind"] != entry["kind"]:
                raise SystemExit(f"Content ID {content_id} names two kinds of artifact")
            aliases.setdefault(content_id, position)
    counts = defaultdict(int)
    for entry in entries:
        counts[entry["kind"]] += 1
    index = {"schema": INDEX_SCHEMA, "suite": args.suite, "tier_root": "relative paths below the tier root",
             "description": "Old content IDs -> (component, revision, dataset, kind, path, checksum); bytes untouched.",
             "counts": dict(sorted(counts.items())), "entries": entries, "by_content_id": aliases}
    target = store.artifacts_index_path(args.suite, args.results)
    if target.is_file():
        previous = json.loads(target.read_text(encoding="utf-8"))
        status = "unchanged" if previous == index else "differs"
        if status == "differs" and args.apply:
            raise SystemExit(f"{target} exists with different content; inspect it before replacing (never deleted)")
    else:
        status = "written"
        if args.apply:
            target.parent.mkdir(parents=True, exist_ok=True)
            target.write_text(json.dumps(index, indent=1, sort_keys=True) + "\n", encoding="utf-8")
    receipt["artifacts"] = {"status": status, "counts": dict(sorted(counts.items())), "content_ids": len(aliases),
                            "index": target.relative_to(args.results).as_posix(),
                            "index_sha256": digest(index)}


# =============================================================================================
# step: archive B0
# =============================================================================================
def _manifest(folder: Path) -> dict:
    return {p.relative_to(folder).as_posix(): {"bytes": p.stat().st_size, "sha256": sha256_file(p)}
            for p in sorted(folder.rglob("*")) if p.is_file()} if folder.is_dir() else {}


def step_archive_b0(args, receipt: dict) -> None:
    source = args.root / "output" / "B" / "B0"
    destination = args.root / "archive" / B0_ARCHIVE / "B" / "B0"
    before = _manifest(source)
    archived = _manifest(destination)
    result = {"source": source.relative_to(args.root).as_posix(),
              "destination": destination.relative_to(args.root).as_posix(), "files": len(before),
              "bytes": sum(v["bytes"] for v in before.values()), "before": before}
    if not before:
        result["status"] = "already archived" if archived else "nothing to archive"
        result["archived"] = archived
        receipt["archive_b0"] = result
        return
    clash = sorted(set(before) & set(archived))
    if clash:
        same = all(before[k] == archived[k] for k in clash)
        if not same:
            raise SystemExit(f"Archive already holds different files: {clash[:5]}")
    if args.apply:
        if os.stat(source).st_dev != os.stat(args.root).st_dev:
            raise SystemExit("Source and archive are not on one filesystem; a rename is required")
        for relative in before:
            target = destination / relative
            target.parent.mkdir(parents=True, exist_ok=True)
            if target.exists():  # an identical copy from an interrupted earlier run
                raise SystemExit(f"Refusing to overwrite {target}; resolve the interrupted run by hand")
            (source / relative).replace(target)
        after = _manifest(destination)
        moved = {k: after.get(k) for k in before}
        if moved != before:
            raise SystemExit("Archived files differ from the manifest taken before the move")
        left = [p for p in source.rglob("*") if p.is_file()]
        result.update({"status": "archived", "after": moved, "left_in_source": [str(p) for p in left]})
    else:
        result["status"] = "would archive"
    receipt["archive_b0"] = result


# =============================================================================================
def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--tier", choices=sorted(TIERS), required=True)
    parser.add_argument("--root", type=Path, default=None, help="tier root holding output/ (and data/); local: the checkout")
    parser.add_argument("--results", type=Path, default=None, help="score-record root (default <checkout>/results)")
    parser.add_argument("--suite", default=suites.DEFAULT)
    parser.add_argument("--steps", nargs="+", default=None, help="subset of the tier's steps")
    parser.add_argument("--apply", action="store_true", help="write records, index, receipts and move B0")
    args = parser.parse_args(argv)
    if args.tier != "local" and args.root is None:
        parser.error("--root is required for the data and project tiers")
    args.root = (args.root or REPO).resolve()
    args.results = (args.results or store.default_root()).resolve()
    steps = args.steps or list(TIERS[args.tier])
    unknown = set(steps) - set(TIERS[args.tier])
    if unknown:
        parser.error(f"steps {sorted(unknown)} do not run on tier {args.tier}")
    started = datetime.now(UTC)
    receipt = {"schema": SCHEMA, "tier": args.tier, "root": str(args.root), "results": str(args.results),
               "suite": args.suite, "applied": args.apply, "steps": steps, "started_utc": started.isoformat()}
    from decisionlift.core.provenance import git_state

    receipt["commit"], receipt["dirty"] = git_state()
    handlers = {"records": step_records, "gate0": step_gate0, "artifacts": step_artifacts,
                "archive_b0": step_archive_b0}
    for step in steps:
        print(f"[{step}] ...", flush=True)
        handlers[step](args, receipt)
        summary = {k: v for k, v in receipt[step].items() if k not in ("before", "after", "headline_checks", "archived")}
        print(f"[{step}] {json.dumps(summary, default=str)[:1500]}", flush=True)
    receipt["finished_utc"] = datetime.now(UTC).isoformat()
    if args.apply:
        folder = args.root / "output" / "manifests" / "results_r5"
        folder.mkdir(parents=True, exist_ok=True)
        path = folder / f"{started.strftime('%Y%m%dT%H%M%SZ')}_{args.tier}.json"
        path.write_text(json.dumps(receipt, indent=1, default=str) + "\n", encoding="utf-8")
        print(f"receipt: {path}")
    else:
        print("dry run: nothing written or moved (pass --apply)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
