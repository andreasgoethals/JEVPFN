"""Cross-experiment paired summary and confirmatory inference (`synthesis` phase).

`python -m study.paired_summary [--save] [--infer --cohort COHORT]`: aggregates the
complete, checksummed CV arms (`decisionlift.evaluations.common.results`) and, with `--infer`, runs the
pre-registered confirmatory family of `config/general/4_synthesis/analysis.yaml`.
"""

import argparse
import json

from decisionlift.core.utils import paths
from decisionlift.core.utils.serialization import write_json
from decisionlift.evaluations.common.results import collect


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--save", action="store_true")
    parser.add_argument("--cohort", metavar="COHORT")
    parser.add_argument(
        "--infer", action="store_true", help="Requires the approved pre-results analysis plan"
    )
    args = parser.parse_args()
    reports = None
    if args.infer:
        from decisionlift.core.utils.config import load_yaml
        from decisionlift.evaluations.common.inference import (
            POOLED_CONTRASTS,
            confirmatory_tests,
            dataset_differences,
        )
        from study.learner_scores import publish_confirmatory, run_confirmatory_family

        plan = load_yaml("synthesis/analysis")
        if any(c.get("type") in POOLED_CONTRASTS for c in plan.get("contrasts", [])):
            result = run_confirmatory_family(analysis=plan, cohort=args.cohort)
            if result["status"] != "compared":
                raise SystemExit(f"Confirmatory family {result['status']}: {result.get('reason') or result.get('missing') or ''}")
            inference = result["results"]
            if args.save:
                print(publish_confirmatory(result, analysis=plan))
        else:
            reports = collect()
            inference = confirmatory_tests(dataset_differences(reports[3]), plan)
        print(inference.to_string(index=False))
        if not args.save:
            return
    report, folds, summary, paired = reports if reports is not None else collect()
    if args.save and not folds.empty:
        destination = paths.results_dir("paired_summary", phase="synthesis")
        destination.mkdir(parents=True, exist_ok=True)
        for name, table in (("folds", folds), ("per_dataset", summary), ("paired", paired)):
            table.to_parquet(destination / f"{name}.parquet", index=False)
        from decisionlift.evaluations.common.inference import across_datasets, dataset_differences

        datasets = dataset_differences(paired)
        datasets.to_parquet(destination / "dataset_differences.parquet", index=False)
        across_datasets(datasets).to_parquet(destination / "across_datasets.parquet", index=False)
        if args.infer:
            from decisionlift.evaluations.common.cohorts import cohort_key

            inference.to_parquet(destination / f"confirmatory_tests.{cohort_key(args.cohort)}.parquet", index=False)
        summary.loc[summary.feature_set.eq("original_features")].to_parquet(
            destination / "native_text_references.parquet", index=False
        )
        write_json(paths.manifests_dir("synthesis") / "paired_summary.json", report)
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
