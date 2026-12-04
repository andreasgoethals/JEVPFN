"""`python -m decisionlift {list,run,collect,verify,report}`.

    list [KIND] [--json]        registered datasets, models, evaluations and suites
    run EVALUATION [--plan]     print the registry plan, or run the evaluation's entry point
        [-- ARGS ...]           (arguments after `--` go to that entry point unchanged)
    collect                     gather stores into score records (not implemented yet)
    verify [ROOT]               validate every score record under ROOT (default: results/)
    report [-- ARGS ...]        execute the notebooks (`decisionlift.reporting.run_notebooks`)

`--include DIR` (repeatable, before the subcommand) loads external plug-ins from a directory,
like `DECISIONLIFT_PLUGINS`; installed `decisionlift.plugins` entry points load automatically.

`run` never adds behaviour of its own: each entry point keeps its preview defaults,
authorisation checks and receipts. Nothing here submits work unless that entry point does.
"""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
from pathlib import Path

from decisionlift import suites
from decisionlift.core import registry

LIST_KINDS = ("datasets", *registry.MODEL_KINDS, "evaluations", "suites")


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
                 "text_columns": len(d.meta.text_columns), **_origin("datasets", n)}
                for n, d in registry.datasets().items()]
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
            details = ", ".join(f"{k}={v}" for k, v in row.items() if k != "name")
            print(f"  {row['name']}" + (f"  [{details}]" if details else ""))
    return 0


def _run(args) -> int:
    evaluation = registry.evaluation(args.evaluation)
    if args.plan or not evaluation.entry_points:
        print(json.dumps(evaluation.plan(), indent=1, default=str))
        return 0
    command = [sys.executable, "-m", evaluation.entry_points[0], *args.rest]
    return subprocess.run(command, check=False).returncode


def _collect(args) -> int:
    raise NotImplementedError(
        "collect: converting response, prediction and export stores into score records is not "
        "implemented yet; the existing exports remain the source of results"
    )


def _verify(args) -> int:
    from decisionlift.results import SchemaError, ScoreRecord

    root = Path(args.root)
    files = sorted(root.rglob("*.json")) if root.is_dir() else []
    failures = 0
    for path in files:
        try:
            record = ScoreRecord.read(path)
            expected = record.path(root)
            if expected.resolve() != path.resolve():
                raise SchemaError(f"stored at {path}, expected {expected}")
        except (SchemaError, ValueError, KeyError, TypeError) as exc:
            failures += 1
            print(f"FAIL {path}: {exc}")
    print(f"{len(files) - failures} valid, {failures} invalid score records under {root}")
    return int(bool(failures))


def _report(args) -> int:
    from decisionlift.reporting import run_notebooks

    return run_notebooks.main(args.rest)


def parser() -> argparse.ArgumentParser:
    root = argparse.ArgumentParser(prog="decisionlift", description=__doc__,
                                   formatter_class=argparse.RawDescriptionHelpFormatter)
    root.add_argument("--include", action="append", default=[], metavar="DIR",
                      help="directory of external plug-in modules (repeatable)")
    commands = root.add_subparsers(dest="command", required=True)
    p = commands.add_parser("list", help="registered components, evaluations and suites")
    p.add_argument("kind", nargs="?", choices=LIST_KINDS)
    p.add_argument("--json", action="store_true")
    p.set_defaults(handler=_list)
    p = commands.add_parser("run", help="plan or run one evaluation")
    p.add_argument("evaluation")
    p.add_argument("--plan", action="store_true", help="print the registry plan; run nothing")
    p.set_defaults(handler=_run)
    p = commands.add_parser("collect", help="gather stores into score records")
    p.set_defaults(handler=_collect)
    p = commands.add_parser("verify", help="validate score records")
    p.add_argument("root", nargs="?", default="results")
    p.set_defaults(handler=_verify)
    p = commands.add_parser("report", help="execute the notebooks")
    p.set_defaults(handler=_report)
    return root


def main(argv: list[str] | None = None) -> int:
    """Arguments after the first `--` pass unchanged to the entry point (`run`, `report`)."""
    argv = list(sys.argv[1:] if argv is None else argv)
    rest = argv[argv.index("--") + 1:] if "--" in argv else []
    own = argv[:argv.index("--")] if "--" in argv else argv
    args = parser().parse_args(own)
    args.rest = rest
    if args.include:
        registry.include(*args.include)
    return args.handler(args)


if __name__ == "__main__":
    raise SystemExit(main())
