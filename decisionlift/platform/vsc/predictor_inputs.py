"""Materialize the pinned Group B predictor inputs on PROJECT before GPU jobs."""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import shutil
import tarfile
import tempfile
from pathlib import Path
from urllib.request import urlopen


def checksum(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def _pins(runtime):
    pins = list(runtime.get("assets", []))
    for section in ("checkpoints", "inference_configs"):
        pins.extend(runtime.get(section, {}).values())
    return {pin["path"]: pin["sha256"] for pin in pins}


def stage(root, model, config):
    """Reuse verified local files, publishing each complete input atomically."""
    root = Path(root).resolve()
    pins = _pins(config["runtime"])
    staged = set()
    for source in config["asset_sources"]:
        kind, repo, revision = (source[key] for key in ("kind", "repository", "revision"))
        if (kind not in {"hub", "hub_cache", "github"} or not re.fullmatch(r"[a-zA-Z0-9._-]+/[a-zA-Z0-9._-]+", repo)
                or ".." in repo.split("/") or not re.fullmatch(r"[a-f0-9]{40}", revision)):
            raise ValueError(f"Invalid pinned source for {model}")
        cached = kind == "hub_cache"
        folder = Path("predictors", model, revision)
        hub = Path("huggingface", "hub", "models--" + repo.replace("/", "--"))
        if cached:
            folder = hub / "snapshots" / revision
        builder = root / "predictor_setup_sources"
        for filename, expected in pins.items():
            relative = Path(filename)
            if relative.is_absolute() or ".." in relative.parts or not re.fullmatch(r"[0-9a-f]{64}", expected):
                raise ValueError(f"Invalid predictor pin: {relative}")
            ref = cached and relative == hub / "refs/main"
            if not ref and not relative.is_relative_to(folder):
                continue
            target = root / relative
            if not target.resolve().is_relative_to(root):
                raise ValueError(f"Predictor asset escapes the checkpoint directory: {relative}")
            staged.add(filename)
            if target.is_file():
                if checksum(target) != expected:
                    raise ValueError(f"Existing predictor asset differs: {relative}")
                continue
            target.parent.mkdir(parents=True, exist_ok=True)
            with tempfile.TemporaryDirectory(dir=target.parent, prefix=".stage-") as work:
                tmp = Path(work) / "asset"
                if ref:
                    tmp.write_bytes(revision.encode("ascii"))
                else:
                    leaf = relative.relative_to(folder).as_posix()
                    candidate = builder / "weights" / model / revision / leaf
                    if candidate.is_file():
                        os.link(candidate, tmp)
                    elif kind == "github" and (archive := builder / f"{model}-{revision}.tar.gz").is_file():
                        member = f"{repo.split('/')[-1]}-{revision}/{leaf}"
                        with tarfile.open(archive) as repository:
                            data = repository.extractfile(member)
                            if data is None:
                                raise ValueError(f"Missing predictor recipe {member}")
                            with data, tmp.open("xb") as out:
                                shutil.copyfileobj(data, out)
                    else:
                        url = (f"https://raw.githubusercontent.com/{repo}/{revision}/{leaf}" if kind == "github"
                               else f"https://huggingface.co/{repo}/resolve/{revision}/{leaf}")
                        with urlopen(url, timeout=120) as response, tmp.open("xb") as out:
                            shutil.copyfileobj(response, out, length=4 * 1024 * 1024)
                if checksum(tmp) != expected:
                    raise ValueError(f"Predictor source differs from its release pin: {relative}")
                try:
                    os.link(tmp, target)
                except FileExistsError:
                    if checksum(target) != expected:
                        raise ValueError(f"Concurrent publication differs: {relative}") from None
    if not pins or staged != set(pins):
        raise ValueError("Every predictor asset requires a registered source")
    return {"model": model, "verified_files": len(staged)}


def main():
    from decisionlift.core.utils import paths
    from decisionlift.core.utils.config import load_yaml

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", required=True)
    args = parser.parse_args()
    models = load_yaml("B1/models")["models"]
    print(json.dumps(stage(paths.checkpoints_dir(), args.model, models[args.model])))


if __name__ == "__main__":
    main()
