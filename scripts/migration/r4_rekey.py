"""TEMPORARY (DecisionLift R4/R7): re-key stored records from path-keyed code identities.

Delete together with study/legacy_identity.py after the VSC replay (R7) has run and been
verified; the receipts it writes stay. Preview by default:

    python scripts/migration/r4_rekey.py --old-worktree <checkout of pre-decisionlift> --root output
    python scripts/migration/r4_rekey.py ... --apply --writers-stopped

Every store is first VERIFIED: its recorded identity must equal the old formula computed from
the `pre-decisionlift` sources, twice -- by the tag's own code (run in the old worktree) and by
`study.legacy_identity` with `root=<old worktree>`. Only verified records are rewritten to
the declared-version scheme; records that fail are listed and left byte-identical. One receipt
per store kind goes to `<root>/manifests/rekey_r4/<kind>_<UTC>.json`.

Store kinds and actions:
  a_exports        A1 comparison, A2 paired export, A3 geometry export: manifest.json inside the
                   ZIP gets the new `config_sha256`, a `run` identity and a recomputed receipt;
                   member bytes are unchanged. The original ZIP moves to
                   `archive/decisionlift_r4_rekey_originals/` (never deleted).
  a1_shards        A1 per-dataset shards: identity without the worker-file hash; the ZIP is
                   republished under its new identity name (original archived as above).
  pca              B2 prepared PCA stores: keys recomputed with the declared B2 version.
  tar_pca          B3 TAR training-only PCA store: same, with the TAR bundle artifact IDs.
  tar              B3 TAR bundles: `adapter_source` is a declared constant equal to the tag's
                   LF content hash, so a verified bundle needs no rewrite.
  fold_records     Experiment 0 predictor-fixture fold stores (`protocol_sha256`).
  supervised_probe B3 probe stores (reported; only stores at the current versioned path count).
  features         Decision feature artifacts and frozen-embedding caches: VERIFY ONLY. Their
                   artifact IDs are content addresses pinned in configs, reviews and PCA keys,
                   and AGENTS.md protects permanent features, so they are never rewritten.
  b0               B0 evaluation identity: reports the old and new values and live acceptances.
"""

from __future__ import annotations

import argparse
import json
import os
import shutil
import sqlite3
import subprocess
import sys
import tempfile
from contextlib import closing
from datetime import UTC, datetime
from pathlib import Path
from zipfile import ZIP_DEFLATED, ZipFile

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO))

from decisionlift.core.utils import paths  # noqa: E402
from decisionlift.core.utils.serialization import digest, file_sha256  # noqa: E402
from study import legacy_identity as L  # noqa: E402

STAMP = datetime.now(UTC).strftime("%Y%m%dT%H%M%SZ")

OLD_CODE = r'''
import hashlib, json, subprocess
from src.utils.provenance import code_identity
from src.utils.config import load_yaml
lf = lambda p: hashlib.sha256(open(p, "rb").read().replace(b"\r\n", b"\n")).hexdigest()
out = {"commit": subprocess.run(["git", "rev-parse", "HEAD"], capture_output=True, text=True).stdout.strip()}
for name, files in json.loads(SOURCES).items():
    out[name] = code_identity(files)
from src.evaluation.pca_cache import implementation_identity
out["pca_code"] = implementation_identity()
out["tar_adapter_source_lf"] = lf("src/evaluation/tar.py")
out["a1_shard_worker_lf"] = lf("src/evaluation/comparison_shards.py")
from src.evaluation import comparison_report as cr, robustness_export as re_, geometry_export as ge
out["A1"] = cr.analysis_identity(cr.report_config())
out["A2"] = re_.analysis_identity(load_yaml("A2"))
out["A3"] = ge.analysis_identity(load_yaml("A3"))
from src.evaluation.acceptance import evaluation_identity
out["B0"] = evaluation_identity()
print(json.dumps(out))
'''


def old_identities(worktree: Path) -> dict:
    """Old identities twice: the tag's code in its worktree, and legacy_identity(root=worktree)."""
    code = OLD_CODE.replace("SOURCES", repr(json.dumps(L.OLD_SOURCES)))
    run = subprocess.run([sys.executable, "-I", "-c", f"import sys; sys.path.insert(0, '.'); {code}"],
                         cwd=worktree, capture_output=True, text=True, check=True)
    tag = json.loads(run.stdout.strip().splitlines()[-1])
    from decisionlift.core.utils.config import load_yaml
    from decisionlift.evaluations.A import comparison_report as cr

    legacy = {name: L.code_identity(files, root=worktree) for name, files in L.OLD_SOURCES.items()}
    legacy.update(pca_code=L.pca_implementation_identity(root=worktree),
                  A1=L.a1_analysis_identity(cr.report_config(), root=worktree),
                  A2=L.a2_analysis_identity(load_yaml("A2"), root=worktree),
                  A3=L.a3_analysis_identity(load_yaml("A3"), root=worktree))
    disagree = sorted(k for k in legacy if legacy[k] != tag.get(k))
    if disagree:
        raise SystemExit(f"legacy_identity disagrees with the tag code for {disagree}; stop")
    return tag


def _receipt(root: Path, kind: str, body: dict, apply: bool) -> Path | None:
    body = {"schema": "jevpfn.r4-rekey.v1", "store": kind, "applied": apply, "created_utc": STAMP, **body}
    target = root / "manifests" / "rekey_r4" / f"{kind}_{STAMP}{'' if apply else '_preview'}.json"
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(json.dumps(body, indent=1, default=str), encoding="utf-8")
    return target


def _archive_original(root: Path, file: Path) -> Path:
    destination = paths.archive_dir(root) / "decisionlift_r4_rekey_originals" / file.relative_to(root)
    if destination.exists():
        raise ValueError(f"Archived original already exists: {destination}")
    destination.parent.mkdir(parents=True, exist_ok=True)
    os.rename(file, destination)
    return destination


def _rewrite_zip_manifest(root: Path, source: Path, target: Path, update: dict, apply: bool, canonical: Path | None = None) -> dict:
    """Rewrite manifest.json only; members keep their bytes. Verified by read-back."""
    from decisionlift.evaluations.common import study_export

    with ZipFile(source) as archive:
        names = archive.namelist()
        meta = json.loads(archive.read("manifest.json"))
        members = {n: archive.read(n) for n in names if n != "manifest.json"}
    old_receipt = meta.pop("receipt_sha256")
    if digest(meta) != old_receipt:
        raise ValueError("manifest receipt differs before re-keying")
    meta.update(update)
    new = {**meta, "receipt_sha256": digest(meta)}
    if canonical is not None:
        with ZipFile(canonical) as archive:
            exact = json.loads(archive.read("manifest.json"))
            if sorted(archive.namelist()) != sorted(names) or any(
                archive.read(name) != payload for name, payload in members.items()
            ):
                raise ValueError(f"Scientific table bytes differ: {canonical}")
        exact_body = dict(exact)
        if exact_body.pop("receipt_sha256") != digest(exact_body):
            raise ValueError("Invalid canonical export receipt")
        if "rekeyed" not in exact_body or not exact_body["rekeyed"].get("utc"):
            raise ValueError("Canonical export lacks its re-key receipt")
        meta["rekeyed"]["utc"] = exact_body["rekeyed"]["utc"]
        if exact_body != meta:
            raise ValueError("Canonical export differs beyond its verified migration timestamp")
        new = exact
    result = {"old_sha256": file_sha256(source), "old_receipt_sha256": old_receipt,
              "new_receipt_sha256": new["receipt_sha256"], "target": target.relative_to(root).as_posix()}
    if not apply:
        return result
    with tempfile.TemporaryDirectory(dir=source.parent) as work:
        candidate = Path(work) / target.name
        if canonical is None:
            with ZipFile(candidate, "w", compression=ZIP_DEFLATED) as out:
                for name in names:
                    out.writestr(name, json.dumps(new) if name == "manifest.json" else members[name])
        else:
            shutil.copyfile(canonical, candidate)
        tables = tuple(n.removesuffix(".parquet") for n in names if n.endswith(".parquet"))
        study_export.read_export(candidate, schema=new["schema"], tables=tables, identity=new["config_sha256"])
        result["archived_original"] = _archive_original(root, source).as_posix()
        os.rename(candidate, target)
    result["new_sha256"] = file_sha256(target)
    return result


# ---------------------------------------------------------------- Group A exports and shards


def rekey_a_exports(root: Path, old: dict, apply: bool, canonical_dir: Path | None = None) -> dict:
    from decisionlift.core.provenance import versions
    from decisionlift.core.utils.config import load_yaml
    from decisionlift.evaluations.A import comparison_report as cr
    from decisionlift.evaluations.A import geometry_export as ge
    from decisionlift.evaluations.A import robustness_export as re_

    cfg = cr.report_config()
    specs = [("A1", cr.report_path(), cr.analysis_identity(cfg)),
             ("A2", re_.export_path(), re_.analysis_identity(load_yaml("A2"))),
             ("A3", ge.export_path(), ge.analysis_identity(load_yaml("A3")))]
    # Earlier exports beside the current one (other schema or cohort) are verified too.
    seen = {s[1] for s in specs}
    for study, folder in (("A1", cr.report_path().parent), ("A2", re_.export_path().parent),
                          ("A3", ge.export_path().parent.parent)):
        for extra in sorted(folder.rglob("*.zip")):
            if extra not in seen and "dataset_shards" not in extra.parts:
                specs.append((study, extra, None))
    items = []
    for study, path, new_identity in specs:
        item = {"study": study, "path": path.relative_to(root).as_posix() if path.is_file() else str(path)}
        if not path.is_file():
            items.append({**item, "result": "absent"})
            continue
        with ZipFile(path) as archive:
            meta = json.loads(archive.read("manifest.json"))
        canonical = canonical_dir / (study + ".zip") if canonical_dir and new_identity else None
        if canonical and meta.get("config_sha256") == new_identity and file_sha256(path) == file_sha256(canonical):
            items.append({**item, "result": "already_verified", "sha256": file_sha256(path)})
            continue
        item.update(old_identity=meta.get("config_sha256"), expected_old_identity=old[study],
                    schema=meta.get("schema"))
        if meta.get("config_sha256") != old[study] or new_identity is None:
            items.append({**item, "result": "failed_verification",
                          "reason": "recorded identity is not the pre-decisionlift formula for this export"})
            continue
        update = {"config_sha256": new_identity,
                  "run": {"versions": versions(study), "commit": None, "dirty": None},
                  "source_changes": "unavailable",
                  "rekeyed": {"from_config_sha256": old[study], "verified_against": f"pre-decisionlift {old['commit']}",
                              "by": "scripts/migration/r4_rekey.py", "utc": STAMP,
                              "original_commit": "not recorded by the original export"}}
        item.update(new_identity=new_identity, result="verified_rekeyed" if apply else "verified_preview",
                    **_rewrite_zip_manifest(root, path, path, update, apply, canonical))
        items.append(item)
    return {"items": items}


def rekey_a1_shards(root: Path, old: dict, apply: bool) -> dict:
    from decisionlift.evaluations.A import comparison_report as cr
    from decisionlift.evaluations.A import comparison_shards as cs

    cfg = cr.report_config()
    folder = cr.report_path().parent / "dataset_shards"
    items = []
    for zip_path in sorted(folder.glob("*/*.zip")):
        dataset = zip_path.parent.name
        item = {"path": zip_path.relative_to(root).as_posix(), "dataset": dataset}
        try:
            meta = json.loads(ZipFile(zip_path).read("manifest.json"))
            _, new_identity = cs.selection(cfg, dataset)
            chosen = _chosen_artifacts(cfg, dataset)
            old_identity = digest(dict(analysis=old["A1"], dataset=dataset, artifacts=chosen,
                                       worker=old["a1_shard_worker_lf"]))
            item.update(old_identity=meta["config_sha256"], expected_old_identity=old_identity,
                        new_identity=new_identity)
            if meta["config_sha256"] != old_identity or zip_path.stem != old_identity:
                items.append({**item, "result": "failed_verification"})
                continue
            target = zip_path.with_name(new_identity + ".zip")
            if target.exists():
                raise ValueError("a shard already exists under the new identity")
            update = {"config_sha256": new_identity,
                      "rekeyed": {"from_config_sha256": old_identity,
                                  "verified_against": f"pre-decisionlift {old['commit']}", "utc": STAMP}}
            item.update(result="verified_rekeyed" if apply else "verified_preview",
                        **_rewrite_zip_manifest(root, zip_path, target, update, apply))
        except Exception as exc:  # Reported per shard; nothing changes for it.
            item.update(result="error", error=f"{type(exc).__name__}: {exc}")
        items.append(item)
    return {"items": items}


def _chosen_artifacts(cfg, dataset):
    from decisionlift.features.stores.portable_features import notebook_inventory

    options, inv, chosen = cfg["comparison"], notebook_inventory(dataset), []
    for provider in options["providers"]:
        for mode in options["representations"]:
            matches = inv[inv.provider.eq(provider) & inv.representation.eq(mode)]
            pin = options["artifacts"].get(dataset, {}).get(provider, {}).get(mode)
            if pin:
                matches = matches[matches.artifact_id.eq(pin)]
            chosen.append((provider, mode, matches.artifact_id.iloc[0]))
    return chosen


# ---------------------------------------------------------------- PCA, TAR and probes


def _datasets():
    from decisionlift.core.registry import load_catalog, load_dataset

    entries = {e["id"]: e for e in load_catalog()["datasets"]}
    cache = {}

    def get(dataset_id):
        if dataset_id not in cache:
            cache[dataset_id] = load_dataset(entries[dataset_id], allow_download=False)
        return cache[dataset_id]
    return get


def _store_keys(path: Path, table: str) -> set:
    with closing(sqlite3.connect(path.resolve().as_uri() + "?mode=ro", uri=True)) as db:
        return {k for (k,) in db.execute(f"SELECT key FROM {table}")}


def _apply_mapping(path: Path, table: str, mapping: dict, apply: bool) -> dict:
    stored = _store_keys(path, table)
    found = sorted(k for k in mapping if k in stored)
    unknown = sorted(stored - set(mapping) - set(mapping.values()))
    before = file_sha256(path)
    verified = bool(found) and not unknown and not (set(mapping.values()) & stored)
    if apply and verified:
        with closing(sqlite3.connect(path.resolve().as_uri() + "?mode=rw", uri=True)) as db, db:
            db.executemany(f"UPDATE {table} SET key=? WHERE key=?", [(mapping[k], k) for k in found])
        after = _store_keys(path, table)
        if after != {mapping[k] for k in found} | (stored - set(found)):
            raise RuntimeError(f"re-keyed key set differs: {path}")
    return {"partitions": len(mapping), "stored_keys": len(stored), "old_keys_found": len(found),
            "current_keys_found": len(set(mapping.values()) & stored), "unknown_keys": len(unknown),
            "sha256_before": before, "sha256_after": file_sha256(path),
            "result": ("verified_rekeyed" if apply else "verified_preview") if verified else "failed_verification",
            "key_map": {k: mapping[k] for k in found}}


def rekey_pca(root: Path, old: dict, apply: bool) -> dict:
    from decisionlift.features.extraction.text_embeddings import cache_path as embedding_path
    from decisionlift.features.extraction.text_embeddings import encoder_config
    from decisionlift.features.pca.pca_cache import implementation_identity
    from decisionlift.features.pca.prepare_pca import _partition_keys

    get = _datasets()
    items = []
    for store in sorted((root / "B" / "B2" / "results" / "pca").glob("*/*.sqlite3")):
        encoder, dataset_id = store.parent.name, store.stem
        item = {"store": store.relative_to(root).as_posix()}
        try:
            dataset, config = get(dataset_id), encoder_config(encoder)
            with closing(sqlite3.connect(embedding_path(dataset_id, config).resolve().as_uri() + "?mode=ro",
                                         uri=True)) as db:
                (artifact_id,) = db.execute("SELECT value FROM metadata WHERE key='artifact_id'").fetchone()
            olds = _partition_keys(dataset, config, artifact_id, implementation=old["pca_code"])
            news = _partition_keys(dataset, config, artifact_id)
            item.update(embedding_artifact=artifact_id, old_implementation=old["pca_code"],
                        new_implementation=implementation_identity(),
                        **_apply_mapping(store, "parameters", dict(zip(olds, news, strict=True)), apply))
        except Exception as exc:
            item.update(result="error", error=f"{type(exc).__name__}: {exc}")
        items.append(item)
    return {"items": items}


def rekey_tar(root: Path, old: dict, apply: bool) -> tuple[dict, dict]:
    from decisionlift.core.utils.config import load_yaml
    from decisionlift.evaluations.common.design import pca_grid
    from decisionlift.evaluations.common.protocol import shared_splits
    from decisionlift.features.pca import pca_cache
    from decisionlift.models.encoders import tar

    bundles = []
    for manifest in sorted((root / "B" / "B3" / "results" / "tar").glob("*/fold_*/manifest.json")):
        body = json.loads(manifest.read_text(encoding="utf-8"))
        source = body.get("recipe", {}).get("adapter_source")
        ok = body["artifact_id"] == digest({k: v for k, v in body.items() if k != "artifact_id"})
        verified = ok and source == old["tar_adapter_source_lf"] == tar.ADAPTER_SOURCE
        bundles.append({"bundle": manifest.parent.relative_to(root).as_posix(), "adapter_source": source,
                        "expected": old["tar_adapter_source_lf"], "artifact_id": body["artifact_id"],
                        "result": "verified_unchanged" if verified else "failed_verification",
                        "note": "adapter_source is the declared constant tar.ADAPTER_SOURCE; no rewrite"})
    get = _datasets()
    stores = []
    for store in sorted((root / "B" / "B3" / "results" / "tar_pca").glob("*.sqlite3")):
        item = {"store": store.relative_to(root).as_posix()}
        try:
            dataset = get(store.stem)
            split = shared_splits(dataset, seed=load_yaml("B3")["random_seed"], folds=5)
            groups = [[f"tar__{i:03d}__{j:03d}" for j in range(384)]
                      for i in range(len(dataset.metadata.text_columns))]
            mapping = {}
            for fold in range(5):
                folder = tar.directory(dataset.metadata.dataset_id, fold)
                if not (folder / "manifest.json").is_file():
                    continue
                artifact = json.loads((folder / "manifest.json").read_text(encoding="utf-8"))["artifact_id"]
                rows = __import__("pandas").DataFrame(index=[f"csv:{i}" for i in split["folds"][fold]["train"]])
                for scope, components in pca_grid():
                    for group in groups if scope == "per_column" else [[c for g in groups for c in g]]:
                        args = (rows, group, components, scope, tar.PCA_SEED, [artifact])
                        mapping[pca_cache.identity(*args, standardize=True, implementation=old["pca_code"])] = \
                            pca_cache.identity(*args, standardize=True)
            item.update(**_apply_mapping(store, "parameters", mapping, apply))
        except Exception as exc:
            item.update(result="error", error=f"{type(exc).__name__}: {exc}")
        stores.append(item)
    return {"items": bundles}, {"items": stores}


def report_probes(root: Path, old: dict) -> dict:
    from decisionlift.evaluations.common import label_probe

    base = root / "B" / "B3" / "results" / "supervised_probe"
    items = []
    for store in sorted(base.rglob("*.sqlite3")):
        current = store.parent.parent.name == label_probe.VERSION
        items.append({"store": store.relative_to(root).as_posix(), "keys": len(_store_keys(store, "features")),
                      "result": "failed_verification" if not current else "not_attempted",
                      "reason": (f"not under the probe version folder {label_probe.VERSION} used by the "
                                 "pre-decisionlift and current code (an earlier probe version); never read")
                      if not current else "current-version probe stores need a dedicated re-key"})
    return {"items": items, "old_label_probe_identity": old["label_probe"]}


def rekey_fold_records(root: Path, old: dict, apply: bool) -> dict:
    items = []
    for store in sorted((root / "general" / "0" / "results" / "evaluation").glob("*.sqlite3")):
        with closing(sqlite3.connect(store.resolve().as_uri() + "?mode=ro", uri=True)) as db:
            recipes = [json.loads(r) for (r,) in db.execute("SELECT recipe FROM folds")]
        recorded = sorted({r.get("protocol_sha256") for r in recipes} - {None})
        settings = sorted({(r.get("estimator_settings") or {}).get("code_sha256") for r in recipes} - {None})
        verified = recorded == [old["fold_protocol"]] and settings in ([], [old["campaign_settings"]])
        items.append({"store": store.relative_to(root).as_posix(), "folds": len(recipes),
                      "recorded_protocol_sha256": recorded, "expected": old["fold_protocol"],
                      "recorded_settings_code_sha256": settings,
                      "result": "failed_verification" if not verified else "verified_not_rewritten",
                      "reason": "recorded protocol identity predates the pre-decisionlift sources"
                      if not verified else "fold-id cascade needs a dedicated re-key"})
    return {"items": items}


# ---------------------------------------------------------------- protected stores (verify only)


def verify_features(old: dict) -> dict:
    features, embeddings = [], []
    for store in sorted(paths.jev_cache_path("decision_features").glob("*.sqlite3")):
        with closing(sqlite3.connect(store.resolve().as_uri() + "?mode=ro", uri=True)) as db:
            for artifact_id, encoded in db.execute("SELECT artifact_id, manifest_json FROM feature_artifacts"):
                identity = json.loads(encoded).get("identity", {})
                code = identity.get("code_sha256")
                features.append({"store": store.name, "artifact_id": artifact_id, "provider": identity.get("provider"),
                                 "representation": identity.get("representation"), "code_sha256": code,
                                 "verified": code == old["features"]})
    for store in sorted(paths.jev_cache_path("text_embeddings").rglob("*.sqlite3")):
        with closing(sqlite3.connect(store.resolve().as_uri() + "?mode=ro", uri=True)) as db:
            meta = dict(db.execute("SELECT key, value FROM metadata"))
        recipe = json.loads(meta.get("recipe", "{}"))
        code = recipe.get("code_sha256")
        embeddings.append({"store": store.relative_to(paths.jev_cache_path("text_embeddings")).as_posix(),
                           "artifact_id": meta.get("artifact_id"), "code_sha256": code,
                           "verified": code == old["text_embeddings"]})
    summary = lambda rows: {"total": len(rows), "verified": sum(r["verified"] for r in rows),  # noqa: E731
                            "distinct_recorded": sorted({r["code_sha256"] for r in rows} - {None})}
    return {"action": "verify_only_never_rewritten",
            "reason": ("artifact IDs are content addresses (digest of identity or recipe) pinned in configs, "
                       "signed reviews, PCA keys and fold recipes; AGENTS.md protects permanent features. "
                       "Current code loads them unchanged; feature_retirement ignores producer identities."),
            "expected_features_code_sha256": old["features"],
            "expected_text_embeddings_code_sha256": old["text_embeddings"],
            "features": summary(features), "text_embeddings": summary(embeddings),
            "feature_items": features, "embedding_items": embeddings}


def report_b0(root: Path, old: dict) -> dict:
    from decisionlift.evaluations.common.acceptance import evaluation_identity

    hits = []
    for file in sorted(root.rglob("*.json")):
        if "manifests/layout_" in file.as_posix() or "rekey_r4" in file.parts:
            continue
        text = file.read_text(encoding="utf-8", errors="ignore")
        if old["B0"] in text:
            hits.append(file.relative_to(root).as_posix())
    return {"old_evaluation_identity": old["B0"], "new_evaluation_identity": evaluation_identity(),
            "records_with_old_identity": hits,
            "live_b0_acceptances": sorted(p.relative_to(root).as_posix() for p in (root / "B" / "B0").rglob("*.json"))
            if (root / "B" / "B0").is_dir() else [],
            "action": ("records listed above keep the identity they recorded (historical evidence); a live B0 "
                       "acceptance, if any, must be regenerated under the new identity before Group B fits "
                       "(locally the B0 outputs were reset on 03-12-2026)")}


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--old-worktree", type=Path, required=True)
    parser.add_argument("--root", type=Path, default=None, help="v5 output root (default: this tier's)")
    parser.add_argument("--apply", action="store_true")
    parser.add_argument("--writers-stopped", action="store_true")
    parser.add_argument("--canonical-exports", type=Path, help="Local verified A1/A2/A3.zip envelopes")
    parser.add_argument("--only", nargs="*", default=None)
    args = parser.parse_args(argv)
    if args.apply and not args.writers_stopped:
        raise SystemExit("Confirm every writer/consumer has stopped (--writers-stopped)")
    root = (args.root or paths.notebook_outputs_dir()).resolve()
    if root.name != paths.OUTPUT_DIR_NAME:
        raise SystemExit("Select the migrated v5 output root")
    old = old_identities(args.old_worktree)
    summary = {}

    def run(kind, func):
        if args.only and kind not in args.only:
            return
        body = func()
        receipt = _receipt(root, kind, {"old_identities": old, **body}, args.apply)
        counts = {}
        for item in body.get("items", []):
            counts[item.get("result")] = counts.get(item.get("result"), 0) + 1
        summary[kind] = {"receipt": receipt.relative_to(root).as_posix(), **(counts or {
            k: v for k, v in body.items() if k in ("features", "text_embeddings", "records_with_old_identity")})}

    run("a_exports", lambda: rekey_a_exports(root, old, args.apply, args.canonical_exports))
    run("a1_shards", lambda: rekey_a1_shards(root, old, args.apply))
    run("pca", lambda: rekey_pca(root, old, args.apply))
    if not args.only or {"tar", "tar_pca"} & set(args.only):
        bundles, stores = rekey_tar(root, old, args.apply)
        run("tar", lambda: bundles)
        run("tar_pca", lambda: stores)
    run("supervised_probe", lambda: report_probes(root, old))
    run("fold_records", lambda: rekey_fold_records(root, old, args.apply))
    run("features", lambda: verify_features(old))
    run("b0", lambda: report_b0(root, old))
    print(json.dumps(summary, indent=1))
    return 0


if __name__ == "__main__":
    sys.exit(main())
