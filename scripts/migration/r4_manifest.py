"""TEMPORARY (DecisionLift R4/R7): file manifests that prove a move lost nothing.

Delete after the VSC replay (R7) has run and been verified; the manifests it wrote stay.

    python scripts/migration/r4_manifest.py record <out.json> <root> [<root> ...]
    python scripts/migration/r4_manifest.py compare <before.json> <after.json> [--receipt <out.json>]

`record` lists every file below each root: relative path, size and mtime, plus SHA-256 for
files below 200 MB (larger files are identified by size + mtime, which a same-volume rename
preserves). Drive-generated `desktop.ini` files are recorded but excluded from comparison.
`compare` checks that the multiset of content keys (sha256+size, or size+mtime for large
files) is identical before and after, whatever the paths; it never changes a file.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
from collections import Counter
from datetime import UTC, datetime
from pathlib import Path

LARGE = 200 * 1024 * 1024
IGNORED = {"desktop.ini"}


def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def record(roots: list[Path]) -> dict:
    files = []
    for root in roots:
        root = root.resolve()
        if not root.is_dir():
            continue
        for dirpath, _dirs, names in os.walk(root):
            for name in names:
                path = Path(dirpath) / name
                if path.is_symlink():
                    raise SystemExit(f"link found, stop: {path}")
                st = path.stat()
                item = {"root": str(root), "path": path.relative_to(root).as_posix(),
                        "bytes": st.st_size, "mtime_ns": st.st_mtime_ns}
                if st.st_size < LARGE:
                    item["sha256"] = _sha256(path)
                files.append(item)
    counted = [f for f in files if Path(f["path"]).name.lower() not in IGNORED]
    return {"schema": "jevpfn.r4-manifest.v1", "created_utc": datetime.now(UTC).isoformat(),
            "roots": [str(r.resolve()) for r in roots], "file_count": len(counted),
            "bytes": sum(f["bytes"] for f in counted), "ignored_files": len(files) - len(counted),
            "files": files}


def _key(item: dict) -> tuple:
    return ("sha", item["sha256"], item["bytes"]) if "sha256" in item else ("big", item["bytes"], item["mtime_ns"])


def compare(before: dict, after: dict) -> dict:
    keep = lambda m: [f for f in m["files"] if Path(f["path"]).name.lower() not in IGNORED]  # noqa: E731
    b, a = Counter(map(_key, keep(before))), Counter(map(_key, keep(after)))
    missing, extra = b - a, a - b
    return {"schema": "jevpfn.r4-manifest-compare.v1", "created_utc": datetime.now(UTC).isoformat(),
            "before": {"roots": before["roots"], "files": before["file_count"], "bytes": before["bytes"]},
            "after": {"roots": after["roots"], "files": after["file_count"], "bytes": after["bytes"]},
            "missing_after": sum(missing.values()), "extra_after": sum(extra.values()),
            "missing_examples": [f for f in keep(before) if _key(f) in missing][:50],
            "extra_examples": [f for f in keep(after) if _key(f) in extra][:50],
            "matched": not missing and not extra}


def main(argv=None) -> int:
    parser = argparse.ArgumentParser()
    sub = parser.add_subparsers(dest="cmd", required=True)
    r = sub.add_parser("record")
    r.add_argument("out", type=Path)
    r.add_argument("roots", type=Path, nargs="+")
    c = sub.add_parser("compare")
    c.add_argument("before", type=Path)
    c.add_argument("after", type=Path)
    c.add_argument("--receipt", type=Path)
    args = parser.parse_args(argv)
    if args.cmd == "record":
        manifest = record(args.roots)
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(json.dumps(manifest, indent=1), encoding="utf-8")
        print(json.dumps({k: manifest[k] for k in ("roots", "file_count", "bytes", "ignored_files")}))
        return 0
    result = compare(*(json.loads(p.read_text(encoding="utf-8")) for p in (args.before, args.after)))
    if args.receipt:
        args.receipt.write_text(json.dumps(result, indent=1), encoding="utf-8")
    print(json.dumps({k: v for k, v in result.items() if not k.endswith("examples")}, indent=1))
    return 0 if result["matched"] else 1


if __name__ == "__main__":
    sys.exit(main())
