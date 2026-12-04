"""Prepare the reviewed PCA grid on CPU before allocating GPUs to predictors."""

import argparse
import hashlib
import os
import sqlite3
from contextlib import closing

import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedKFold

from decisionlift.core.registry import load_catalog, load_dataset
from decisionlift.core.utils.config import load_yaml
from decisionlift.core.utils.serialization import canonical_json, scalar
from decisionlift.evaluations.common.design import pca_grid
from decisionlift.evaluations.common.protocol import shared_splits
from decisionlift.features.extraction.text_embeddings import encoder_config, load
from decisionlift.features.pca.embedding_control import EmbeddingControl
from decisionlift.features.pca.pca_cache import cache_path, identity


def training_partitions(dataset, splits):
    for number, fold in enumerate(splits["folds"]):
        train = np.array(fold["train"])
        yield train
        if dataset.metadata.task_type == "binary_classification":
            labels = np.array(
                [
                    canonical_json(scalar(v))
                    for v in dataset.frame[dataset.metadata.target].iloc[train]
                ]
            )
            splitter = StratifiedKFold(3, shuffle=True, random_state=splits["seed"] + number)
            for left, _ in splitter.split(train, labels):
                yield train[left]


def _partition_keys(dataset, encoder, artifact_id, *, implementation=None):
    """Every prepared-partition key of one dataset/encoder store, without dense features."""
    seed = load_yaml("B2")["random_seed"]
    split = shared_splits(dataset, seed=seed, folds=5)
    groups = [
        [f"frozen_e5__text_{i:03d}__{j:03d}" for j in range(encoder["dimensions"])]
        for i in range(len(dataset.metadata.text_columns))
    ]
    joint = [[column for group in groups for column in group]]
    keys = []
    for train in training_partitions(dataset, split):
        rows = pd.DataFrame(index=[f"csv:{i}" for i in train])
        for scope, components in pca_grid():
            for group in groups if scope == "per_column" else joint:
                keys.append(identity(rows, group, components, scope, seed, [artifact_id],
                                     implementation=implementation))
    return keys


def rekey_prepared(dataset, encoder, artifact_id, old_implementation, *, apply=False):
    """Re-key one store whose keys hold an earlier implementation identity (layout v4).

    The payloads are unchanged; each key is recomputed from the same training rows, PCA
    recipe and embedding artifact with the current source identity. Returns counts and
    the store's SHA-256 before and after. Nothing changes without `apply`.
    """
    from decisionlift.core.utils.serialization import file_sha256

    path = cache_path(dataset.metadata.dataset_id, encoder["encoder_id"])
    old = _partition_keys(dataset, encoder, artifact_id, implementation=old_implementation)
    new = _partition_keys(dataset, encoder, artifact_id)
    mapping = dict(zip(old, new, strict=True))
    before = file_sha256(path)
    with closing(sqlite3.connect(path.resolve().as_uri() + ("?mode=rw" if apply else "?mode=ro"), uri=True)) as db:
        stored = {k for (k,) in db.execute("SELECT key FROM parameters")}
        found = [k for k in mapping if k in stored]
        current = [k for k in mapping.values() if k in stored]
        if apply and found:
            with db:
                db.executemany("UPDATE parameters SET key=? WHERE key=?",
                               [(mapping[k], k) for k in found if mapping[k] not in stored])
    return {"path": str(path), "partitions": len(mapping), "old_keys_found": len(found),
            "current_keys_found": len(current), "sha256_before": before,
            "sha256_after": file_sha256(path), "applied": bool(apply and found)}


def verify_prepared(dataset, encoder, artifact_id):
    """Verify every requested training partition without allocating a dense feature matrix."""
    path = cache_path(dataset.metadata.dataset_id, encoder["encoder_id"])
    if not path.is_file():
        raise FileNotFoundError("Missing CPU-prepared PCA store")
    keys = set(_partition_keys(dataset, encoder, artifact_id))
    seen = set()
    with closing(sqlite3.connect(path.resolve().as_uri() + "?mode=ro", uri=True)) as db:
        for key, payload, checksum in db.execute("SELECT key, payload, sha256 FROM parameters"):
            if key in keys:
                if hashlib.sha256(payload).hexdigest() != checksum:
                    raise ValueError("Corrupt prepared PCA parameters")
                seen.add(key)
    if not keys or seen != keys:
        raise ValueError(f"Missing {len(keys - seen)} of {len(keys)} prepared PCA partitions")
    return len(keys)


def run(dataset_id, encoder):
    from decisionlift.core.platform import check_if_present
    from decisionlift.core.registry import selected_entries
    from decisionlift.core.utils import paths

    if paths.on_vsc() and not os.environ.get("SLURM_JOB_ID"):
        raise RuntimeError("PCA preparation needs a CPU allocation")
    check_if_present()
    cfg = load_yaml("B2")
    entry = next((e for e in selected_entries(load_catalog(), cfg) if e["id"] == dataset_id), None)
    if entry is None:
        raise ValueError("Unselected dataset")
    dataset = load_dataset(entry, allow_download=False)
    vectors = load(dataset, encoder_config(encoder))
    groups = vectors.attrs["embedding_groups"]
    splits = shared_splits(dataset, seed=cfg["random_seed"], folds=5)
    for number, train in enumerate(training_partitions(dataset, splits)):
        for scope, components in pca_grid():
            EmbeddingControl(
                None,
                groups,
                components=components,
                scope=scope,
                seed=cfg["random_seed"],
                prepare=True,
                embedding_artifacts=vectors.attrs["feature_artifact_ids"],
                prepared_cache=cache_path(dataset_id, encoder),
            ).fit(vectors.iloc[train], None)
        print(f"{dataset_id}/{encoder}: training partition {number + 1} prepared", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", required=True)
    parser.add_argument("--encoder", required=True)
    args = parser.parse_args()
    run(args.dataset, args.encoder)


if __name__ == "__main__":
    main()
