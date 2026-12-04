"""Prepare public data only: python -m decisionlift.datasets.support.prepare [--offline].

Downloads (or, with --offline, verifies) the pinned archives of every registered dataset.
The catalogue itself is the dataset modules (`decisionlift/datasets/`); `--create-catalog`
was the one-time October 2026 bootstrap and is retired.
"""

from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor

from decisionlift.core.registry import load_catalog, load_dataset
from decisionlift.core.utils import paths
from decisionlift.core.utils.serialization import write_json

#: The pinned MulTaBench commit of the frozen source snapshot in `decisionlift/datasets/upstream/`.
COMMIT = "3bb95079a6146ed35d45187e98bcad5b063273a1"


def create_catalog() -> None:
    """Retired: the catalogue was pinned once (October 2026) and now lives in dataset modules.

    Since layout v6 (4 December 2026) each dataset is one module in `decisionlift/datasets/`
    holding its verbatim catalogue entry; add or review a dataset by adding that file.
    """
    raise RuntimeError("The dataset catalogue is the registered dataset modules; add a file in "
                       "decisionlift/datasets/ instead of regenerating a catalogue")


def prepare(entry: dict, *, allow_download: bool = True) -> dict:
    try:
        dataset = load_dataset(entry, allow_download=allow_download)
        result = {
            "dataset": entry["id"],
            "status": "ok",
            "rows": len(dataset.frame),
            "text_columns": list(dataset.metadata.text_columns),
            "issues": dataset.issues,
            "source": dataset.source,
        }
    except Exception as exc:
        result = {
            "dataset": entry["id"],
            "status": "failed",
            "error": f"{type(exc).__name__}: {exc}",
        }
    print(f"{result['status']}: {entry['id']}", flush=True)
    return result


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--create-catalog", action="store_true")
    parser.add_argument(
        "--offline", action="store_true", help="Verify cached data without downloads"
    )
    args = parser.parse_args()
    if args.create_catalog:
        if args.offline:
            parser.error("--create-catalog requires network access")
        create_catalog()
    catalog = load_catalog()
    with ThreadPoolExecutor(max_workers=3) as pool:
        status = list(
            pool.map(
                lambda entry: prepare(entry, allow_download=not args.offline), catalog["datasets"]
            )
        )
    write_json(paths.manifest_path("dataset_preparation", phase="question_preparation"), status)
    print(f"{sum(s['status'] == 'ok' for s in status)}/20 datasets loaded")
    return int(any(s["status"] != "ok" for s in status))


if __name__ == "__main__":
    raise SystemExit(main())
