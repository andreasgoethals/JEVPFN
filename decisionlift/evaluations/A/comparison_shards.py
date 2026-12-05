"""One independently resumable Mindwell CPU job per A1 dataset."""
import argparse
import os
import shutil
import sqlite3
import tempfile
from contextlib import closing, contextmanager
from pathlib import Path

from decisionlift.core.registry import load_catalog, selected_entries
from decisionlift.core.utils.files import atomic_replace
from decisionlift.core.utils.locking import file_lock
from decisionlift.core.utils.serialization import digest, file_sha256
from decisionlift.evaluations.A import comparison_report as report
from decisionlift.evaluations.A.zero_shot import direct_scores
from decisionlift.evaluations.common import study_export
from decisionlift.evaluations.common.decision_comparison import Comparison, _compare_dataset
from decisionlift.evaluations.common.decision_diagnostics import (
    inspect_cases,
    peer_majority_agreement,
)
from decisionlift.features.stores.portable_features import notebook_inventory

TABLES = tuple(t for t in report.TABLES if t != "model_profile") + ("row_diagnostics",)
SCHEMA = "jevpfn.a1.dataset.v1"


def selection(cfg, dataset):
    options = cfg["comparison"]
    inv = notebook_inventory(dataset)
    chosen = []
    for provider in options["providers"]:
        for mode in options["representations"]:
            matches = inv[inv.provider.eq(provider) & inv.representation.eq(mode)]
            pin = options["artifacts"].get(dataset, {}).get(provider, {}).get(mode)
            if pin:
                matches = matches[matches.artifact_id.eq(pin)]
            if len(matches) != 1:
                raise ValueError(f"A1 requires one qualified block for {dataset}/{provider}/{mode}")
            chosen.append((provider, mode, matches.artifact_id.iloc[0]))
    identity = digest(dict(analysis=report.analysis_identity(cfg), dataset=dataset, artifacts=chosen))
    return inv, identity


@contextmanager
def local_reads(inventory, directory):
    """Snapshot sealed inputs on node-local storage to avoid random shared-filesystem I/O."""
    local = inventory.copy()
    for i, original in enumerate(local.feature_store.unique()):
        source = Path(original).resolve(strict=True)
        dest = Path(directory) / f"source_{i}.sqlite3"
        # Concurrent jobs on the same node reserve disk space by serializing copies.
        with file_lock(Path(directory).parent / f".decisionlift-a1-copy-{os.getuid()}.lock", timeout=7200):
            if shutil.disk_usage(directory).free < source.stat().st_size + 20 * 1024**3:
                continue
            with closing(sqlite3.connect(source.as_uri() + "?mode=ro", uri=True)) as src, closing(sqlite3.connect(dest)) as dst:
                src.backup(dst, pages=8192)
            dest.chmod(0o400)
        local.loc[local.feature_store.eq(original), "feature_store"] = str(dest)
    yield local


def shard(cfg, entry, folder):
    name = entry["id"]
    inventory, identity = selection(cfg, name)
    target = folder / name / (identity + ".zip")
    with file_lock(target.with_suffix(".lock"), timeout=60):
        if target.is_file():
            read_part(target, identity)
            return
        with tempfile.TemporaryDirectory(prefix="decisionlift-A1-", dir="/tmp") as work, local_reads(inventory, work) as inv:
            options = cfg["comparison"]
            result = _compare_dataset(entry, inv, options=options, comparison_options=options)
            if result.table("pairs").empty:
                raise ValueError(f"{name} produced no A1 comparisons")
            inspect_cases(result)
            result.frames["peer_majority"] = [peer_majority_agreement(result)]
            quality, reliability = direct_scores(entries=[entry], cfg=cfg)
            result.frames.update(quality=[quality], reliability=[reliability])
            study_export.write_export(target, {t: result.table(t) for t in TABLES}, schema=SCHEMA,
                                      identity=identity, origin=study_export.job_origin(), max_bytes=2**31)
    print(f"Verified A1 dataset {name}: {target.name}", flush=True)


def read_part(target, identity):
    frames, meta = study_export.read_export(target, schema=SCHEMA, identity=identity, tables=TABLES)
    if meta["status"] != "verified_export":
        raise ValueError(f"Missing current A1 dataset result: {target}")
    return frames


def merge(cfg, entries, folder, target):
    result = Comparison()
    for entry in entries:
        name = entry["id"]
        _, identity = selection(cfg, name)
        tables = read_part(folder / name / (identity + ".zip"), identity)
        for key, frame in tables.items():
            result.frames.setdefault(key, []).append(frame)
    result.frames["model_profile"] = [report.model_profile(cfg)]
    with file_lock(target.with_suffix(".lock"), timeout=600):
        with tempfile.TemporaryDirectory(dir=target.parent) as work:
            rows = result.table("row_diagnostics")
            temp = Path(work) / "rows.parquet"
            rows.to_parquet(temp, index=False)
            sha = file_sha256(temp)
            name = f"joint_rows_{sha}.parquet"
            atomic_replace(temp, target.parent / name)
        report.write_report(result, cfg, target, origin=study_export.job_origin(),
                            joint_rows={"name": name, "rows": len(rows), "sha256": sha})


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--index", type=int)
    group.add_argument("--merge", action="store_true")
    parser.add_argument("--cohort", default="open_weight")
    args = parser.parse_args()
    study_export.require_mindwell_cpu("A1 dataset comparisons")
    cfg = report.report_config(args.cohort)
    entries = selected_entries(load_catalog(cfg["catalog"]), cfg)
    target = report.report_path(args.cohort)
    folder = target.parent / "dataset_shards"
    if args.merge:
        merge(cfg, entries, folder, target)
    elif 0 <= args.index < len(entries):
        shard(cfg, entries[args.index], folder)
    else:
        parser.error("Dataset index outside the selected cohort")


if __name__ == "__main__":
    main()
