"""`python -m decisionlift {list,run,cell,score,collect,verify,report,export}`.

    list [KIND] [--json]                registered datasets, models, evaluations and suites
    run EVALUATION [--plan] [-- ARGS]   print the registry plan, or run the evaluation's entry
                                        point (arguments after `--` pass to it unchanged)
    run --component X [--suite S] [--evaluation E] [--submit]
                                        plan the missing score records (cells) of one component
                                        and print them with the active platform's submission;
                                        `--submit` hands them to the platform executor
    cell --suite S --evaluation E --component X --dataset D
                                        compute one cell with the evaluation's local cell runner
    score --suite S --evaluation E [--artifacts DIR]
                                        score records from out-of-fold prediction artifacts
    collect [--suite S]                 rebuild the summary tables from the score records
    verify [ROOT] [--suite S] [--component X] [--artifacts DIR] [--reexecute]
                                        schema, version and checksum checks; recompute every
                                        score from its stored predictions; non-zero on mismatch
    report [--suite S] [--site DIR]     standard figures and tables from the summaries only;
                                        `--site` writes the static results page
    report --notebooks [-- ARGS]        execute the notebooks (`decisionlift.reporting.run_notebooks`)
    export responses --dataset D --out DIR [--component X] [--limit N] [--store PATH]
                                        Parquet export of a response store (read-only)

`--include DIR` (repeatable, before the subcommand) loads external plug-ins from a directory,
like `DECISIONLIFT_PLUGINS`; installed `decisionlift.plugins` entry points load automatically.
`--root DIR` selects the score-record root (default `results/` of the checkout).

`run EVALUATION` adds no behaviour of its own: each entry point keeps its preview defaults,
authorisation checks and receipts. `run --component` submits nothing without `--submit`.
"""

from __future__ import annotations

import argparse
import json
import math
import subprocess
import sys
from pathlib import Path

from decisionlift import suites
from decisionlift.core import registry

LIST_KINDS = ("datasets", *registry.MODEL_KINDS, "evaluations", "suites")
REEXECUTE_SEED = 20261204
REEXECUTE_SHARE = 0.01


def _origin(kind: str, name: str) -> dict:
    """`{"origin": ...}` for an external plug-in (entry point or include path), else empty."""
    where = registry.origin(kind, name)
    return {} if where.startswith("built in") else {"origin": where}


def listing(kind: str) -> list[dict]:
    """One row per registered plug-in of `kind` (the `list` subcommand)."""
    if kind == "suites":
        return [{"name": name} for name in suites.available()]
    if kind == "datasets":
        return [{"name": n, "task": d.meta.task_type, "selected": d.meta.selected,
                 "text_columns": len(d.meta.text_columns), "licence": d.meta.licence,
                 **_origin("datasets", n)} for n, d in registry.datasets().items()]
    if kind == "evaluations":
        return [{"name": n, "group": e.group, "version": e.version(), "title": e.title,
                 **_origin("evaluations", n)} for n, e in registry.evaluations().items()]
    rows = []
    for name, plugin in registry.discover(kind).items():
        row = {"name": name}
        for field in ("access", "training", "kind", "family", "model", "revision", "version", "source", "base"):
            value = getattr(plugin, field, None)
            if isinstance(value, (str, int)):
                row[field] = value
        rows.append({**row, **_origin(kind, name)})
    return rows


def _list(args) -> int:
    kinds = [args.kind] if args.kind else list(LIST_KINDS)
    found = {kind: listing(kind) for kind in kinds}
    if args.json:
        print(json.dumps(found, indent=1))
        return 0
    for kind, rows in found.items():
        print(f"{kind} ({len(rows)})")
        for row in rows:
            details = ", ".join(f"{k}={v}" for k, v in row.items() if k != "name" and v is not None)
            print(f"  {row['name']}" + (f"  [{details}]" if details else ""))
    return 0


# -- run: evaluation entry points and per-component cells ------------------------------------
def _component_kind(name: str) -> str:
    for kind, schema_kind in (("decision", "decision"), ("embedders", "embedder"), ("encoders", "encoder"),
                              ("native", "native"), ("predictors", "predictor")):
        if name in registry.discover(kind):
            return schema_kind
    raise ValueError(f"Unknown component: {name}")


def plan_cells(suite_name: str, component: str, root: Path, evaluation: str | None = None) -> list[dict]:
    """Every (evaluation, dataset) cell of one component in a suite, with its record status.

    Gates have one component-level cell (`_all`); experiments one per suite dataset. An
    evaluation can declare multiple record owners for jointly measured participants.
    """
    from decisionlift.results import ScoreRecord, store

    suite = suites.load(suite_name)
    _component_kind(component)
    revisions = _revisions()
    registered_data = registry.datasets()
    if evaluation is not None and evaluation not in (*suite.gates, *suite.evaluations):
        raise ValueError(f"{evaluation} is not a gate or experiment in {suite.name}")
    cells = []
    for name in (*suite.gates, *suite.evaluations):
        if evaluation is not None and name != evaluation:
            continue
        spec = registry.evaluation(name)
        selected = {n for role, names in spec.components().items() if role != "datasets" for n in names}
        if component not in selected:
            continue
        hook = getattr(spec, "record_owners", None)
        owners = hook(component) if hook else (component,)
        kinds = {owner: _component_kind(owner) for owner in owners}
        version = spec.version()
        datasets = (store.ALL_DATASETS,) if spec.group == "gates" else suite.datasets
        for dataset in datasets:
            paths = [Path(root) / suite_name / name / owner / f"{dataset}.json" for owner in owners]
            states = set()
            for owner, path in zip(owners, paths, strict=True):
                if not path.is_file():
                    states.add("missing")
                    continue
                record = ScoreRecord.read(path)
                if (record.suite, record.evaluation, record.component.name, record.dataset.name) != (
                    suite.name, name, owner, dataset
                ):
                    raise ValueError(f"Score record belongs to a different cell: {path}")
                if (record.evaluation_version != version or record.component.kind != kinds[owner]
                        or record.component.revision != revisions[owner] or
                        (dataset != store.ALL_DATASETS and record.dataset.revision != registered_data[dataset].meta.revision)):
                    states.add("stale")
                elif not record.configurations or any(c.status == "error" for c in record.configurations):
                    states.add("incomplete")
                else:
                    states.add("recorded")
            state = next(s for s in ("stale", "incomplete", "missing", "recorded") if s in states)
            cells.append({"evaluation": name, "component": component, "dataset": dataset,
                          "record": str(paths[0]), "records": [str(p) for p in paths],
                          "present": state == "recorded", "state": state,
                          "local_runner": getattr(spec, "cell", None) is not None})
    return cells


def cell_command(cell: dict, suite_name: str, root: Path, includes) -> list[str]:
    command = [sys.executable, "-m", "decisionlift"]
    for directory in includes:
        command += ["--include", str(Path(directory).resolve())]
    return [*command, "--root", str(root.resolve()), "cell", "--suite", suite_name, "--evaluation", cell["evaluation"],
            "--component", cell["component"], "--dataset", cell["dataset"]]


def submission(command: list[str], cell: dict, suite_name: str):
    """What the active platform would run: the command locally, an sbatch call on a cluster."""
    from decisionlift.core import platform

    executor = platform.executor("batch")
    if executor.name == "slurm":
        name = f"decisionlift-{cell['evaluation']}-{cell['component']}-{cell['dataset']}"[:64]
        argv, resources = executor.cell_job(command, name)
        return executor, argv, resources
    return executor, command, None


def _run_cells(args) -> int:
    root = Path(args.root)
    suite_name = args.suite or suites.DEFAULT
    cells = plan_cells(suite_name, args.component, root, args.evaluation)
    missing = [c for c in cells if not c["present"]]
    planned = []
    for cell in missing:
        command = cell_command(cell, suite_name, root, args.include)
        executor, argv, resources = submission(command, cell, suite_name)
        shown = executor.command(argv, resources=resources) if resources is not None else argv
        planned.append({**cell, "platform": executor.name, "submission": shown})
    print(json.dumps({"suite": suite_name, "component": args.component, "cells": len(cells),
                      "present": len(cells) - len(missing), "missing": planned}, indent=1))
    if not args.submit:
        return 0
    conflicting = [c["record"] for c in planned if c["state"] in {"stale", "incomplete"}]
    if conflicting:
        raise SystemExit("Existing cells need review before replacement: " + ", ".join(conflicting))
    blocked = [c for c in planned if not c["local_runner"]]
    if blocked:
        names = sorted({c["evaluation"] for c in blocked})
        raise SystemExit(f"No local cell runner for {names}: run those evaluations through their entry "
                         "points (`decisionlift run EVALUATION -- ...`) on the platform")
    for cell in planned:
        command = cell_command(cell, suite_name, root, args.include)
        executor, argv, resources = submission(command, cell, suite_name)
        receipt = executor.submit(argv, resources=resources)
        print(f"submitted {cell['evaluation']}/{cell['component']}/{cell['dataset']}: {receipt}")
    return 0


def _run(args) -> int:
    if args.component:
        return _run_cells(args)
    if not args.evaluation:
        raise SystemExit("run needs an EVALUATION, or --component to plan one component's cells")
    evaluation = registry.evaluation(args.evaluation)
    if args.plan or not evaluation.entry_points:
        print(json.dumps(evaluation.plan(), indent=1, default=str))
        return 0
    command = [sys.executable, "-m", evaluation.entry_points[0], *getattr(evaluation, "entry_args", ()), *args.rest]
    return subprocess.run(command, check=False).returncode


def _cell(args) -> int:
    from decisionlift.results import store

    evaluation = registry.evaluation(args.evaluation)
    if getattr(evaluation, "cell", None) is None:
        raise SystemExit(f"{args.evaluation} has no local cell runner; run its entry point on the platform")
    record = evaluation.cell(component=args.component, dataset=args.dataset, suite=args.suite)
    if (record.suite, record.evaluation, record.component.name, record.dataset.name) != (
        args.suite, args.evaluation, args.component, args.dataset
    ) or record.evaluation_version != evaluation.version():
        raise ValueError("The plug-in returned a result for a different planned cell or evaluation version")
    path, status = store.write_record(record, Path(args.root))
    print(f"{status} {path}")
    return 0


# -- score, collect, verify ------------------------------------------------------------------
def _revisions() -> dict:
    found = {}
    for kind in registry.MODEL_KINDS:
        for name, plugin in registry.discover(kind).items():
            found[name] = getattr(plugin, "version", None) or getattr(plugin, "revision", None) or ""
    return found


def _default_artifacts(evaluation: str) -> Path:
    from decisionlift.core.utils import paths

    return paths.fold_predictions_dir(evaluation)


def _score(args) -> int:
    from decisionlift.core.provenance import git_state
    from decisionlift.results import scoring, store

    suite = suites.load(args.suite)
    if args.evaluation not in suite.evaluations:
        raise SystemExit(f"{args.evaluation} is not an evaluation of {suite.name}")
    evaluation = registry.evaluation(args.evaluation)
    export = getattr(evaluation, "score_export", None)
    if export is not None:
        if args.artifacts:
            raise SystemExit("--artifacts selects prediction folds; this evaluation reads its qualified export")
        records = export(suite)
        source = "verified scientific export"
    else:
        root = Path(args.artifacts) if args.artifacts else _default_artifacts(args.evaluation)
        records = scoring.score_artifacts(
            root, suite=suite.name, evaluation=args.evaluation,
            evaluation_version=evaluation.version(), revisions=_revisions(),
            dataset_revisions={n: d.meta.revision for n, d in registry.datasets().items()},
            commit=git_state()[0] or "unknown", created=store.now_utc(),
            test_folds=getattr(evaluation, "test_folds", None))
        source = f"prediction artifacts under {root}"
    if not records:
        raise SystemExit(f"No complete records could be scored from {source}")
    for record in records:
        if ((record.suite, record.evaluation, record.evaluation_version) !=
                (suite.name, evaluation.name, evaluation.version())
                or record.dataset.name not in (*suite.datasets, store.ALL_DATASETS)):
            raise ValueError("The scorer returned a record outside the requested suite or evaluation")
    for record in records:
        path, status = store.write_record(record, Path(args.root), supersede=args.supersede)
        print(f"{status} {path}")
    print(f"{len(records)} score records from {source}")
    return 0


def _collect(args) -> int:
    from decisionlift.results import summaries

    suite = suites.load(args.suite)
    folder = summaries.collect(suite, Path(args.root))
    built = summaries.load(suite.name, Path(args.root))
    for name in summaries.TABLES:
        print(f"{name}: {len(built[name])} rows")
    print(f"summaries of {built['_sources']['records']} score records -> {folder}")
    return 0


def _checksum_problems(record, cache: dict, *, required=False, evidence=None) -> tuple[list[str], int]:
    """Verify installed evidence on DATA or PROJECT. Full suite verification requires it."""
    from decisionlift.core.utils import paths
    from decisionlift.results import artifacts

    problems, checked = [], 0
    for name, expected in record.provenance.artifact_checksums.items():
        try:
            root = paths.REPO_ROOT
            if paths.on_vsc() and isinstance(name, str) and name.startswith(paths.OUTPUT_DIR_NAME + "/"):
                # The signed records on DATA belong to the campaign, also when the job runs
                # from a separately frozen worktree. Bulk output may live on PROJECT.
                root = paths.outputs_dir().parent
            path = artifacts.relative_member(root, name)
            if not path.is_file() and paths.on_vsc() and (durable := paths.durable_project_override()):
                path = artifacts.relative_member(paths._under(durable), name)
            if (not path.is_file() and evidence is not None and isinstance(expected, str)
                    and len(expected) == 64 and all(c in "0123456789abcdef" for c in expected)):
                path = artifacts.relative_member(evidence, expected)
        except ValueError as exc:
            problems.append(str(exc))
            continue
        if not path.is_file():
            if required:
                problems.append(f"{name}: referenced evidence is unavailable")
            continue
        if path not in cache:
            cache[path] = artifacts.sha256_file(path)
        checked += 1
        if cache[path] != expected:
            problems.append(f"{name}: checksum differs from the record")
    return problems, checked


def verify_records(root: Path, suite_name: str | None, component: str | None, artifacts_root: Path | None,
                   labels=None) -> tuple[int, int, list[str]]:
    """`(records, failures, messages)` for every record under ROOT (or one suite)."""
    from decisionlift.results import SchemaError, ScoreRecord, artifacts, scoring, store

    labels = labels or scoring.dataset_labels
    suite = suites.load(suite_name) if suite_name else None
    owners = {}
    if suite is not None:
        if component:
            for name in (*suite.gates, *suite.evaluations):
                hook = getattr(registry.evaluation(name), "record_owners", None)
                owners[name] = hook(component) if hook else (component,)
        files = [p for p in store.record_files(suite.name, root) if not component or
                 p.parent.name in owners.get(p.parent.parent.name, (component,))]
    else:
        files = sorted(p for p in root.rglob("*.json")
                       if not set(p.relative_to(root).parts[1:2]) & set(store.RESERVED)) if root.is_dir() else []
        if component:
            files = [p for p in files if p.parent.name == component]
    versions = {n: e.version() for n, e in registry.evaluations().items()}
    revisions = _revisions()
    datasets = {n: d.meta.revision for n, d in registry.datasets().items()}
    references, export_count = {}, 0
    failures, messages, cache, checked, recomputed = 0, [], {}, 0, 0
    for path in files:
        problems = []
        try:
            record = ScoreRecord.read(path)
            if record.path(root).resolve() != path.resolve():
                raise SchemaError(f"stored at {path}, expected {record.path(root)}")
        except (OSError, SchemaError, ValueError, KeyError, TypeError) as exc:
            failures += 1
            messages.append(f"FAIL {path}: {exc}")
            continue
        if suite is not None:
            if record.evaluation not in (*suite.gates, *suite.evaluations):
                problems.append(f"evaluation {record.evaluation} is not part of {suite.name}")
            if record.dataset.name != store.ALL_DATASETS and record.dataset.name not in suite.datasets:
                problems.append(f"dataset {record.dataset.name} is not part of {suite.name}")
            if versions.get(record.evaluation) != record.evaluation_version:
                problems.append(f"evaluation version {record.evaluation_version} != registered "
                                f"{versions.get(record.evaluation)} (supersede the stale record)")
            if record.dataset.name in datasets and datasets[record.dataset.name] != record.dataset.revision:
                problems.append(f"dataset revision differs from the registered {datasets[record.dataset.name]!r}")
            if record.component.name not in revisions:
                problems.append(f"unregistered component {record.component.name!r}; install its plug-in to verify the suite")
            else:
                if _component_kind(record.component.name) != record.component.kind:
                    problems.append("component kind differs from its registered plug-in")
                if revisions[record.component.name] != record.component.revision:
                    problems.append(f"component revision differs from the registered {revisions[record.component.name]!r}")
            if any(c.status == "ok" for c in record.configurations) and not record.provenance.artifact_checksums:
                problems.append("a measured result requires checksummed evidence")
        found, count = _checksum_problems(
            record, cache, required=suite is not None and not scoring.has_predictions(record),
            evidence=root / record.suite / "artifacts" / "evidence" / "sha256")
        problems += found
        checked += count
        spec = registry.evaluation(record.evaluation) if suite and record.evaluation in versions else None
        export = getattr(spec, "score_export", None)
        if export is not None and not problems:
            if record.evaluation not in references:
                try:
                    generated = export(suite)
                    expected = {(r.component.name, r.dataset.name): r for r in generated}
                    if len(expected) != len(generated):
                        raise ValueError("the scorer returned a duplicate component and dataset")
                    references[record.evaluation] = expected
                except (OSError, ValueError, KeyError, RuntimeError, SystemExit) as exc:
                    references[record.evaluation] = f"cannot score the qualified export: {exc}"
            expected = references[record.evaluation]
            if isinstance(expected, str):
                problems.append(expected)
            elif expected.get((record.component.name, record.dataset.name)) != record:
                problems.append("record contents differ from the qualified scientific export")
            else:
                export_count += 1
        partition = getattr(spec, "test_folds", None)
        if scoring.has_predictions(record) or (partition and any(c.status == "ok" for c in record.configurations)):
            where = artifacts_root or _default_artifacts(record.evaluation)
            problems += scoring.recompute(record, where, labels=labels, test_folds=partition)
            recomputed += 1
        if problems:
            failures += 1
            messages += [f"FAIL {path}: {p}" for p in problems]
    valid = len(files) - failures
    if suite is not None:
        base = store.suite_root(suite.name, root)
        present = {p.relative_to(base).as_posix() for p in files}
        expected_paths = {r.path(root).relative_to(base).as_posix()
                          for records in references.values() if isinstance(records, dict) for r in records.values()
                          if not component or r.component.name in owners.get(r.evaluation, (component,))}
        # A collected release can also reveal loss of an entire evaluation or component: a
        # scorer cannot be discovered by iterating missing records.
        folder = store.summaries_dir(suite.name, root)
        if (folder / "sources.json").exists() or (folder / artifacts.MANIFEST).exists():
            try:
                manifest = json.loads((folder / artifacts.MANIFEST).read_text(encoding="utf-8"))
                source_bytes = (folder / "sources.json").read_bytes()
                if (manifest["schema"] != artifacts.MANIFEST_SCHEMA or
                        artifacts.sha256_bytes(source_bytes) != manifest["files"]["sources.json"]["sha256"]):
                    raise ValueError("the summary source inventory differs from its manifest")
                sources = json.loads(source_bytes)
                inventory = sources["record_sha256"]
                if sources["suite"] != suite.name or sources["records"] != len(inventory):
                    raise ValueError("the summary source inventory has an inconsistent suite or record count")
                for name in inventory:
                    path = Path(name)
                    if not component or path.parent.name in owners.get(path.parent.parent.name, (component,)):
                        expected_paths.add(name)
            except (OSError, ValueError, KeyError, TypeError) as exc:
                failures += 1
                messages.append(f"FAIL {folder}: cannot verify the released score inventory: {exc}")
        missing = sorted(expected_paths - present)
        failures += len(missing)
        messages.extend(f"FAIL {base / name}: missing published score record" for name in missing)
    messages.append(f"{valid} valid, {failures} verification failures under {root}"
                    + (f" (suite {suite.name})" if suite else "")
                    + f"; {checked} referenced artifact checksums checked; "
                      f"{export_count} records reproduced from scientific exports; "
                      f"{recomputed} records recomputed from prediction artifacts")
    return len(files), failures, messages


def reexecution_plan(root: Path, suite_name: str, component: str | None, artifacts_root: Path | None,
                     seed: int = REEXECUTE_SEED, share: float = REEXECUTE_SHARE) -> dict:
    """The deterministic spot re-execution sample: one dataset x fold x predictor, ~1% of rows."""
    import numpy as np

    from decisionlift.results import artifacts, store

    candidates = []
    for _, record in store.iter_records(suite_name, root, component=component):
        for c in record.configurations:
            for fold in c.per_fold:
                if isinstance(fold, dict) and "artifact" in fold:
                    candidates.append((record.evaluation, record.component.name, record.dataset.name, c.arm,
                                       c.feature_set, c.predictor, fold["fold"], fold["artifact"]))
    if not candidates:
        return {"seed": seed, "status": "no_prediction_artifacts", "sample": None}
    candidates.sort(key=lambda c: tuple(map(str, c)))
    rng = np.random.default_rng(seed)
    evaluation, component_name, dataset, arm, variant, predictor, fold, relative = \
        candidates[int(rng.integers(len(candidates)))]
    root_ = artifacts_root or _default_artifacts(evaluation)
    path = Path(root_) / relative
    row_ids = sorted(artifacts.read_predictions(path)[0].row_id) if path.is_file() else []
    size = max(1, math.ceil(share * len(row_ids))) if row_ids else 0
    picked = sorted(rng.choice(row_ids, size=size, replace=False).tolist()) if size else []
    return {"seed": seed, "share": share, "evaluation": evaluation, "component": component_name,
            "dataset": dataset, "arm": arm, "variant": variant, "predictor": predictor, "fold": fold,
            "artifact": str(path), "rows_in_fold": len(row_ids), "request_ids": picked}


def _verify(args) -> int:
    root = Path(args.path or args.root)
    if args.reexecute:
        if not args.suite:
            raise SystemExit("--reexecute needs --suite")
        plan = reexecution_plan(root, args.suite, args.component,
                                Path(args.artifacts) if args.artifacts else None, seed=args.seed)
        print(json.dumps({"planned_spot_reexecution": plan}, indent=1))
        raise NotImplementedError("verify --reexecute: spot re-execution of the planned sample is not "
                                  "implemented yet; the plan above is what it will re-run")
    count, failures, messages = verify_records(root, args.suite, args.component,
                                               Path(args.artifacts) if args.artifacts else None)
    print("\n".join(messages))
    if args.suite and not count:
        print("No matching records to verify.")
        return 1
    return int(bool(failures))


# -- report and export -----------------------------------------------------------------------
def _report(args) -> int:
    if args.notebooks:
        from decisionlift.reporting import run_notebooks

        return run_notebooks.main(args.rest)
    from decisionlift.reporting import benchmark

    suite = suites.load(args.suite)
    print(benchmark.report(suite, Path(args.root), site=Path(args.site) if args.site else None))
    return 0


def _export(args) -> int:
    from decisionlift.core.utils import paths
    from decisionlift.results import artifacts

    if args.what != "responses":
        raise SystemExit("Only `export responses` exists")
    out = Path(args.out).resolve()
    if out.is_relative_to((paths.REPO_ROOT / "data").resolve()):
        raise SystemExit("Exports are additional files; never write them into the protected data/ tree")
    stores = [Path(args.store)] if args.store else [
        p for p in (paths.jev_cache_path("decision_features") / f"{args.dataset}.sqlite3",
                    paths.dataset_cache_path(args.dataset)) if p.is_file()]
    if not stores:
        raise SystemExit(f"No response store found for {args.dataset}")
    total = []
    for path in stores:
        found = artifacts.export_responses(path, out, components=args.component or None,
                                           limit=None if args.limit is None else args.limit - len(total))
        total += found
        if args.limit is not None and len(total) >= args.limit:
            break
    for row in total:
        print(f"exported {row['component']}/{row['dataset']}/{row['representation']} -> {row['folder']}")
    print(f"{len(total)} response artifacts exported from {len(stores)} store(s) (read-only)")
    return 0


def parser() -> argparse.ArgumentParser:
    from decisionlift.results import store

    root = argparse.ArgumentParser(prog="decisionlift", description=__doc__,
                                   formatter_class=argparse.RawDescriptionHelpFormatter)
    root.add_argument("--include", action="append", default=[], metavar="DIR",
                      help="directory of external plug-in modules (repeatable)")
    root.add_argument("--root", default=str(store.default_root()), help="score-record root (default results/)")
    commands = root.add_subparsers(dest="command", required=True)
    p = commands.add_parser("list", help="registered components, evaluations and suites")
    p.add_argument("kind", nargs="?", choices=LIST_KINDS)
    p.add_argument("--json", action="store_true")
    p.set_defaults(handler=_list)
    p = commands.add_parser("run", help="plan or run one evaluation, or plan one component's cells")
    p.add_argument("evaluation", nargs="?")
    p.add_argument("--plan", action="store_true", help="print the registry plan; run nothing")
    p.add_argument("--suite", default=None)
    p.add_argument("--component", default=None, help="plan the missing cells of this component")
    p.add_argument("--evaluation", dest="evaluation_filter", default=None, help=argparse.SUPPRESS)
    p.add_argument("--submit", action="store_true", help="hand the planned cells to the platform executor")
    p.set_defaults(handler=_run)
    p = commands.add_parser("cell", help="compute one cell with the evaluation's local runner")
    for flag in ("--suite", "--evaluation", "--component", "--dataset"):
        p.add_argument(flag, required=True)
    p.set_defaults(handler=_cell)
    p = commands.add_parser("score", help="score records from out-of-fold prediction artifacts")
    p.add_argument("--suite", default=suites.DEFAULT)
    p.add_argument("--evaluation", required=True)
    p.add_argument("--artifacts", default=None)
    p.add_argument("--supersede", action="store_true", help="move records of an older version under superseded/")
    p.set_defaults(handler=_score)
    p = commands.add_parser("collect", help="rebuild summary tables from score records")
    p.add_argument("--suite", default=suites.DEFAULT)
    p.set_defaults(handler=_collect)
    p = commands.add_parser("verify", help="check score records and recompute them from predictions")
    p.add_argument("path", nargs="?", default=None, help="record root (default --root)")
    p.add_argument("--suite", default=None)
    p.add_argument("--component", default=None)
    p.add_argument("--artifacts", default=None, help="prediction artifact root (default per evaluation)")
    p.add_argument("--reexecute", action="store_true", help="print the planned spot re-execution sample")
    p.add_argument("--seed", type=int, default=REEXECUTE_SEED)
    p.set_defaults(handler=_verify)
    p = commands.add_parser("report", help="standard figures and tables, or the notebooks")
    p.add_argument("--suite", default=suites.DEFAULT)
    p.add_argument("--site", default=None, help="write the static results page into this folder")
    p.add_argument("--notebooks", action="store_true", help="execute the notebooks instead")
    p.set_defaults(handler=_report)
    p = commands.add_parser("export", help="Parquet exports of protected stores (read-only)")
    p.add_argument("what", choices=["responses"])
    p.add_argument("--dataset", required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--component", action="append", default=[])
    p.add_argument("--limit", type=int, default=None)
    p.add_argument("--store", default=None)
    p.set_defaults(handler=_export)
    return root


def main(argv: list[str] | None = None) -> int:
    """Arguments after the first `--` pass unchanged to the entry point (`run`, `report`)."""
    argv = list(sys.argv[1:] if argv is None else argv)
    rest = argv[argv.index("--") + 1:] if "--" in argv else []
    own = argv[:argv.index("--")] if "--" in argv else argv
    args = parser().parse_args(own)
    args.rest = rest
    if args.command == "run" and args.component:
        args.evaluation = args.evaluation_filter or args.evaluation
    if args.include:
        registry.include(*args.include)
    return args.handler(args)


if __name__ == "__main__":
    raise SystemExit(main())
