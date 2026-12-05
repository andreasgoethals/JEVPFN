"""Resolve reviewed predictor assets on the filesystem used by the current job.

Configurations may name durable PROJECT paths. Mindwell executes the CPU-staged
copy under native GPFS instead; a configuration path never authorizes bulk reads
from a different filesystem or an unreviewed external asset tree.
"""

import os
from pathlib import Path

from decisionlift.core.utils import paths
from decisionlift.core.utils.serialization import file_sha256

# Immutable reviewed assets are hashed once per process, not once per fit. Any change
# to the file's identity (path, size, mtime, inode) forces a fresh full hash.
_VERIFIED = {}


def verified_sha256(path):
    path = Path(path).resolve()
    info = path.stat()
    key = (str(path), info.st_size, info.st_mtime_ns, info.st_ino)
    if key not in _VERIFIED:
        _VERIFIED[key] = file_sha256(path)
    return _VERIFIED[key]


def checkpoint_path(value):
    """Resolve relative pins, rebasing only approved durable pins on Mindwell."""
    source = Path(value)
    active = paths.checkpoints_dir()
    if os.environ.get("SLURM_CLUSTER_NAME") != "mindwell":
        return source if source.is_absolute() else active / source

    active = active.resolve()
    authority = paths.durable_project_override() or paths.staging_root()
    native_durable = authority.as_posix().startswith("/gpfs") and "/project/" in authority.as_posix()
    durable = (
        authority
        / "DecisionLift"
        / "checkpoints"
    ).resolve()
    if active.is_relative_to(durable) and not native_durable:
        raise ValueError("Mindwell predictor assets need their native staged checkpoint tree")
    if source.is_absolute():
        source = source.resolve()
        if source.is_relative_to(active):
            result = source
        elif source.is_relative_to(durable):
            result = active / source.relative_to(durable)
        else:
            raise ValueError("Predictor asset is outside the approved native/durable checkpoints")
    else:
        result = active / source
    result = result.resolve()
    if not result.is_relative_to(active):
        raise ValueError("Predictor asset escapes the native staged checkpoint tree")
    return result


def model_checkpoint_argument(value):
    """Keep existing local publisher arguments, but require a local asset on Mindwell."""
    if os.environ.get("SLURM_CLUSTER_NAME") != "mindwell":
        return value
    result = checkpoint_path(value)
    if not result.exists():
        raise ValueError("Native predictor checkpoint is missing; stage it on CPU first")
    return str(result)
