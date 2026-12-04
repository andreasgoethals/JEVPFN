"""The shared MulTaBench loader: catalogue-level pins, the dataset plug-in class and loading.

Each MulTaBench dataset is ONE module in `decisionlift/datasets/` holding its catalogue entry
and its source-backed semantics (both moved verbatim from `config/general/1_data_and_questions/
datasets.yaml` and `dataset_semantics.yaml` on 4 December 2026). `catalog()` and
`semantics_catalog()` reassemble exactly the documents those files held, so every digest of
them (question banks, the B0 evaluation identity) is unchanged.

The template's storage constraints are preserved:

1. **Never build a path.** Ask `decisionlift.core.utils.paths`, so one call works on a laptop
   and on both cluster tiers.
2. **`data/raw/` is read-only**, and a cache is valid only once its marker file exists — write
   that marker LAST, so a run killed halfway leaves a cache correctly treated as absent.
"""

from __future__ import annotations

import copy
import json
import os
import shutil
import tempfile
import urllib.request
import zipfile
from dataclasses import dataclass, field
from datetime import UTC, datetime

import pandas as pd

from decisionlift.core import registry
from decisionlift.core.interfaces import ClassMeaning, DatasetMeta
from decisionlift.core.metadata import LoadedDataset, extract_metadata
from decisionlift.core.utils import paths
from decisionlift.core.utils.serialization import digest, file_sha256, write_json
from decisionlift.datasets.support.official_types import official_text_columns

__all__ = ["LoadedDataset", "MULTABENCH", "MulTaBenchDataset", "catalog", "semantics_catalog",
           "load_catalog", "download_dataset", "load_dataset"]

#: Catalogue-level fields of the former datasets.yaml (pinned upstream source snapshots).
CATALOG_FIELDS = {'collection': 'multabench_core_text',
     'upstream_commit': '3bb95079a6146ed35d45187e98bcad5b063273a1',
     'upstream_tag': 'paper_version',
     'tabstar_numeric_rule_version': '1.1.15',
     'sources': {'core.py': {'url': 'https://raw.githubusercontent.com/alanarazi7/MulTaBench/3bb95079a6146ed35d45187e98bcad5b063273a1/multabench/datasets/all_multabench_datasets.py',
                             'sha256': '3c2dec2eb125453024c2964737333559ed5fc5315cc8c34602f8c27ad2dcb9cd'},
                 'ids.py': {'url': 'https://raw.githubusercontent.com/alanarazi7/MulTaBench/3bb95079a6146ed35d45187e98bcad5b063273a1/multabench/datasets/all_datasets.py',
                            'sha256': '53eb0532ded23ad9829bf904e6f47aeb7da5a28e3f5dbd751900f451060ecb8d'},
                 'summary.csv': {'url': 'https://raw.githubusercontent.com/alanarazi7/MulTaBench/3bb95079a6146ed35d45187e98bcad5b063273a1/multabench/leaderboard/results/datasets_summary.csv',
                                 'sha256': '928ab76f66d13878a4c96614a2acede82521c53b6a7bc0a399b5ef8c7f390031'},
                 'summary_script.py': {'url': 'https://raw.githubusercontent.com/alanarazi7/MulTaBench/3bb95079a6146ed35d45187e98bcad5b063273a1/multabench/scripts/do_dataset_summary.py',
                                       'sha256': 'ea4adaaa8370bd59280cba65596e46710a61701ebecdecb19aad64d3da4ad32c'},
                 'feat_types.py': {'url': 'https://raw.githubusercontent.com/alanarazi7/MulTaBench/3bb95079a6146ed35d45187e98bcad5b063273a1/multabench/preprocessing/feat_types.py',
                                   'sha256': 'ea926610bdb9e6673ae8e588e5c32b573957911c2ee07ee3780bac6eaf0f0c84'},
                 'nulls.py': {'url': 'https://raw.githubusercontent.com/alanarazi7/MulTaBench/3bb95079a6146ed35d45187e98bcad5b063273a1/multabench/utils/nulls.py',
                              'sha256': 'e781f1d7ce5984cb6a6e0dd7b4f80161d914e60c36ab514c705e81c92f72b6ce'},
                 'load.py': {'url': 'https://raw.githubusercontent.com/alanarazi7/MulTaBench/3bb95079a6146ed35d45187e98bcad5b063273a1/multabench/benchmark/load.py',
                             'sha256': 'aa5591e947406d05ddb03a738e4dce01f4505f1c039a9585665263c1e58b3ab5'},
                 'curation.py': {'url': 'https://raw.githubusercontent.com/alanarazi7/MulTaBench/3bb95079a6146ed35d45187e98bcad5b063273a1/multabench/benchmark/utils/curation.py',
                                 'sha256': '273d21e2af8cfb648c4009af6db6118eef4489e49ea6ef96407fb59905414d3b'}}}

#: Document-level fields of the former dataset_semantics.yaml.
SEMANTICS_FIELDS = {'version': 'dataset-semantics-v1',
     'verified_on': '2026-10-13',
     'policy': 'Documentary definitions only; no row targets, target statistics or prediction '
               'results. Raw labels and column names are preserved.'}
CATALOG_SIZE = 20


@dataclass(frozen=True)
class Collection:
    """A family of datasets sharing one source, loader and catalogue document."""

    name: str
    catalog_fields: dict
    semantics_fields: dict

    def members(self) -> list:
        return [d for d in registry.datasets().values() if d.collection is self]

    def catalog(self) -> dict:
        entries = [copy.deepcopy(d.catalog_entry) for d in self.members()]
        return {**copy.deepcopy(self.catalog_fields), "datasets": entries}

    def semantics(self) -> dict:
        found = {d.meta.name: copy.deepcopy(d.semantics) for d in self.members() if d.semantics is not None}
        return {**copy.deepcopy(self.semantics_fields), "datasets": found}

    def load(self, entry: dict, *, allow_download: bool = False) -> LoadedDataset:
        return load_dataset(entry, allow_download=allow_download)

    def load_catalog(self) -> dict:
        return load_catalog()


MULTABENCH = Collection(CATALOG_FIELDS["collection"], CATALOG_FIELDS, SEMANTICS_FIELDS)


@dataclass(frozen=True)
class MulTaBenchDataset:
    """One MulTaBench dataset plug-in: metadata, its verbatim catalogue entry and semantics."""

    meta: DatasetMeta
    order: int
    collection: Collection = field(repr=False)
    catalog_entry: dict = field(repr=False, hash=False, compare=False)
    semantics: dict | None = field(repr=False, hash=False, compare=False)

    @classmethod
    def create(cls, *, collection, order, catalog_entry, semantics, task_type, target):
        classes = tuple(ClassMeaning(c["value"], c["description"]) for c in (semantics or {}).get("classes", ()))
        meta = DatasetMeta(
            name=catalog_entry["id"],
            display_name=(semantics or {}).get("dataset_display_name", catalog_entry["name"]),
            collection=collection.name,
            source=f"https://www.kaggle.com/datasets/chico89/{catalog_entry['slug']}",
            revision=f"version {catalog_entry['version']}; upstream {collection.catalog_fields['upstream_commit']}",
            task_type=task_type,
            target=target,
            text_columns=tuple(catalog_entry["text_columns"]),
            classes=classes,
            licence=None,  # Not recorded at the pinned source; verify before redistribution.
            split_protocol="shared_outer_folds (config/B/B1.yaml protocol: 5 outer folds)",
            selected=semantics is not None,
        )
        return cls(meta, order, collection, catalog_entry, semantics)

    @property
    def name(self) -> str:
        return self.meta.name

    def load(self, *, allow_download: bool = False) -> LoadedDataset:
        return self.collection.load(self.catalog_entry, allow_download=allow_download)


def catalog() -> dict:
    """The former datasets.yaml document, reassembled from the dataset modules."""
    return MULTABENCH.catalog()


def semantics_catalog() -> dict:
    """The former dataset_semantics.yaml document, reassembled from the dataset modules."""
    return MULTABENCH.semantics()


def load_catalog(name: str = "datasets") -> dict:
    if name != "datasets":
        raise ValueError(f"Unknown dataset catalogue {name!r}; datasets are registered modules")
    found = catalog()
    if len(found["datasets"]) != CATALOG_SIZE or any("_TEXT_" not in d["id"] for d in found["datasets"]):
        raise ValueError("Expected exactly the 20 core TEXT datasets.")
    if len({d["directory"] for d in found["datasets"]}) != CATALOG_SIZE:
        raise ValueError("Each dataset needs a unique numbered local directory.")
    return found


def download_dataset(entry: dict, *, allow_download: bool) -> dict:
    """Retrieve the official public Kaggle archive at the catalog's explicit version.

    No authentication, upstream Python execution, model import or curation is involved.
    A marker is written last, after member hashes. Raw completed files are never rewritten.
    """
    slug, version = entry["slug"], entry["version"]
    directory = entry.get("directory", slug)
    marker = paths.dataset_file(directory, "download.json")
    if marker.is_file():
        info = json.loads(marker.read_text(encoding="utf-8"))
        if info.get("version") != version or info.get("kaggle_ref") != f"chico89/{slug}":
            raise ValueError(f"Cached source/version differs from the configured pin for {slug}.")
        for name, expected in info["sha256"].items():
            if file_sha256(paths.dataset_file(directory, name)) != expected:
                raise ValueError(f"Corrupt raw file for {slug}: {name}; restore it before reuse.")
        return info
    if not allow_download:
        raise FileNotFoundError(
            f"{slug} v{version} is not cached; enable allow_download or prepare it."
        )
    url = f"https://www.kaggle.com/api/v1/datasets/download/chico89/{slug}?datasetVersionNumber={version}"
    folder = marker.parent
    folder.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=folder, prefix="download_") as temporary:
        # This is an input download, not an inference endpoint.
        archive = paths.Path(temporary) / "archive.zip"
        with urllib.request.urlopen(url, timeout=60) as response, archive.open("wb") as out:
            shutil.copyfileobj(response, out)
        with zipfile.ZipFile(archive) as zf:
            wanted = ("data.csv", "metadata.json")
            if not set(wanted) <= set(zf.namelist()):
                raise ValueError(f"Unexpected archive layout for {slug}.")
            hashes = {}
            for name in wanted:
                extracted = paths.Path(temporary) / name
                with zf.open(name) as incoming, extracted.open("wb") as out:
                    shutil.copyfileobj(incoming, out)
                hashes[name] = file_sha256(extracted)
                target = paths.dataset_file(directory, name)
                if target.exists():
                    if file_sha256(target) != hashes[name]:
                        raise ValueError(f"Refusing to overwrite different raw content: {target}")
                else:
                    os.replace(extracted, target)
        info = {
            "url": url,
            "kaggle_ref": f"chico89/{slug}",
            "version": version,
            "retrieved_at": datetime.now(UTC).isoformat(),
            "sha256": hashes,
            "archive_sha256": file_sha256(archive),
        }
        write_json(marker, info)
    return info


def load_dataset(entry: dict, *, allow_download: bool = False) -> LoadedDataset:
    source = download_dataset(entry, allow_download=allow_download)
    if "sha256" in entry and source["sha256"] != entry["sha256"]:
        raise ValueError(f"Released files disagree with pinned hashes for {entry['id']}.")
    official = json.loads(
        paths.dataset_file(entry.get("directory", entry["slug"]), "metadata.json").read_text(
            encoding="utf-8"
        )
    )
    # Match the official loader's read_csv defaults; low_memory=False only stabilises inference.
    frame = pd.read_csv(
        paths.dataset_file(entry.get("directory", entry["slug"]), "data.csv"),
        low_memory=False,
    )
    if official.get("image_col") is not None:
        raise ValueError("An image dataset is outside the configured collection.")
    if len(frame) != official["num_rows"] or len(frame.columns) - 1 != official["num_features"]:
        raise ValueError(f"Shape disagrees with official metadata for {entry['id']}.")
    features = frame.drop(columns=[official["target"]])
    # The initial catalog freezes the upstream detector's output, including column order.
    # Subsequent runs use those reviewed names instead of rediscovering a split in each fold.
    text = entry.get("text_columns")
    if text is None:
        text = official_text_columns(features)
    metadata = extract_metadata(
        frame, official, dataset_id=entry["id"], dataset_name=entry["name"], text_columns=text
    )
    issues = []
    expected = entry["paper_summary"]
    for key, observed in {
        "rows": len(frame),
        "text_columns": len(text),
        "non_text_columns": len(metadata.non_text_columns),
    }.items():
        if expected[key] != observed:
            issues.append(f"Paper summary {key}={expected[key]}, observed {observed}.")
    if frame[metadata.target].isna().any():
        issues.append("Missing target values retained in audit; evaluation handling remains open.")
    source = {
        **source,
        "dataset_id": entry["id"],
        "schema_sha256": metadata.fingerprint,
        "data_identity": digest(source["sha256"]),
    }
    return LoadedDataset(frame, metadata, official, source, issues)
