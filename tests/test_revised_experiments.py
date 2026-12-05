from collections import Counter
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest

from decisionlift.evaluations.common.campaign import benchmark_plan
from decisionlift.evaluations.common.widths import pca_width_table
from decisionlift.features.pca.embedding_control import EmbeddingControl


def test_primary_grid_and_widths():
    plan = benchmark_plan(cohort="with_jev")
    assert Counter(a["phase"] for a in plan) == {
        "B1": 6678,  # B1: (2 + 17 x 3) x 7 x 18, incl. structured_only
        "B2": 2898,
        "B3": 3150,  # B3: (2 TAR + 6 probes + 17 TAR + both) x 7 x 18
        "B4": 54,
        "B6": 9282,
        "B5": 61446,
    }
    assert all(a["provider"] is None for a in plan
               if (a["phase"] in ("B3", "B4") and a["feature_set"] != "non_text_plus_tar_plus_both")
               or a["feature_set"] in ("non_text_plus_frozen_e5", "structured_only"))
    assert all(a["width_status"] == "within_known_width_limit" for a in plan)
    widened = [a for a in plan if a.get("kumo_max_columns_override")]
    assert {(a["model"], a["dataset_id"]) for a in widened} == {
        ("kumo_tabular", "REG_TEXT_ROTTEN_TOMATOES")}
    assert len(widened) == 34  # 17 decision + frozen, 17 TAR + both
    table = pca_width_table()
    assert table.per_column_32.max() == 431
    assert table.joint_64.max() == 108
    assert table.max_embedding_columns.max() == 431
    assert table.conservative_kumo_upper_bound.max() == 433




@pytest.mark.parametrize("scope", ["joint", "per_column"])
def test_cpu_prepared_pca_is_identical_and_never_refits_on_gpu(tmp_path, monkeypatch, scope):
    from decisionlift.features.pca import embedding_control
    from decisionlift.features.pca.pca_cache import identity

    rng = np.random.default_rng(9)
    x = pd.DataFrame(
        rng.normal(size=(28, 8)), columns=list("abcdefgh"), index=[f"csv:{i}" for i in range(28)]
    )
    x.loc["csv:0", :] = np.nan
    x.loc["csv:1", list("abcd")] = np.nan
    train, test = x.iloc[:20], x.iloc[20:]
    groups = [list("abcd"), list("efgh")]
    path = tmp_path / "pca.sqlite3"
    args = dict(components=3, scope=scope)
    direct = EmbeddingControl(SimpleNamespace(fit=lambda x, y: None), groups, **args).fit(
        train, None
    )
    EmbeddingControl(
        None, groups, **args, prepared_cache=path, embedding_artifacts=["pinned"], prepare=True
    ).fit(train, None)
    monkeypatch.setattr(
        embedding_control.PCA, "fit", lambda *a, **k: pytest.fail("Must reuse CPU PCA")
    )
    cached = EmbeddingControl(
        SimpleNamespace(fit=lambda x, y: None),
        groups,
        **args,
        prepared_cache=path,
        embedding_artifacts=["pinned"],
    ).fit(train, None)
    np.testing.assert_allclose(cached.transform(test), direct.transform(test), equal_nan=True)
    assert list(cached.transform(train)) == list(cached.transform(test))
    with pytest.raises(ValueError, match="CPU-prepared"):
        EmbeddingControl(
            None, groups, **args, prepared_cache=path, embedding_artifacts=["pinned"]
        ).fit(x.iloc[1:21], None)
    assert identity(train, groups[0], 3, scope, 1, ["pinned"]) != identity(
        train, groups[0], 3, scope, 1, ["other"]
    )


def test_training_partitions_exclude_outer_test_rows():
    from decisionlift.evaluations.common.predictor_contracts import fixtures
    from decisionlift.evaluations.common.protocol import shared_splits
    from decisionlift.features.pca.prepare_pca import training_partitions

    for dataset in fixtures():
        splits = shared_splits(dataset)
        parts = list(training_partitions(dataset, splits))
        per_fold = 4 if dataset.metadata.task_type == "binary_classification" else 1
        assert len(parts) == 5 * per_fold
        for i, fold in enumerate(splits["folds"]):
            for train in parts[i * per_fold : (i + 1) * per_fold]:
                assert set(train) <= set(fold["train"])
                assert not set(train) & set(fold["test"])


def test_verify_prepared_pca_checks_all_inner_and_outer_keys(tmp_path, monkeypatch):
    import sqlite3
    from contextlib import closing

    from decisionlift.evaluations.common.predictor_contracts import fixtures
    from decisionlift.evaluations.common.protocol import shared_splits
    from decisionlift.features.pca import prepare_pca

    dataset = next(d for d in fixtures() if d.metadata.task_type == "binary_classification")
    path = tmp_path / "pca.sqlite3"
    seed = prepare_pca.load_yaml("B2")["random_seed"]
    monkeypatch.setattr(prepare_pca, "cache_path", lambda *_: path)
    encoder = {"encoder_id": "fixture", "dimensions": 2}
    columns = [[f"frozen_e5__text_{i:03d}__{j:03d}" for j in range(2)] for i in range(2)]
    frame = pd.DataFrame(
        np.random.default_rng(5).normal(size=(len(dataset.frame), 4)),
        columns=columns[0] + columns[1],
        index=[f"csv:{i}" for i in range(len(dataset.frame))],
    )
    partitions = list(prepare_pca.training_partitions(dataset, shared_splits(dataset, seed=seed)))

    def prepare(scope, count):
        control = EmbeddingControl(
            None, columns, components=count, scope=scope, seed=seed, prepare=True,
            embedding_artifacts=["artifact"], prepared_cache=path,
        )
        for rows in partitions:
            control.fit(frame.iloc[rows], None)

    prepare("joint", 64)
    with pytest.raises(ValueError, match="Missing 40 of 60"):
        prepare_pca.verify_prepared(dataset, encoder, "artifact")
    prepare("per_column", 32)
    assert prepare_pca.verify_prepared(dataset, encoder, "artifact") == 60
    with closing(sqlite3.connect(path)) as db, db:
        db.execute("UPDATE parameters SET sha256 = 'invalid'")
    with pytest.raises(ValueError, match="Corrupt prepared PCA"):
        prepare_pca.verify_prepared(dataset, encoder, "artifact")


def test_gpu_routes_use_native_scratch_and_cpu_plan_has_no_gpu():
    from decisionlift.platform.vsc.benchmark_jobs import plan
    from decisionlift.platform.vsc.scheduling import gpu_profile

    assert gpu_profile("mindwell_b200")["storage_mode"] == "scratch_mirror"
    assert gpu_profile("wice_h100")["partition"] == "gpu_h100"
    assert plan("B1", "catboost")["gpu"] is False
    assert plan("B1", "tabpfn_3_5")["gpu"] is True


def test_gpu_sampling_does_not_claim_unallocated_devices(monkeypatch):
    from decisionlift.platform.vsc import monitor

    monkeypatch.delenv("SLURM_JOB_GPUS", raising=False)
    monkeypatch.delenv("SLURM_STEP_GPUS", raising=False)
    monkeypatch.setattr(monitor.subprocess, "run", lambda *a, **k: pytest.fail("No GPU allocation"))
    assert monitor.gpu_sample() == []


def test_gpu_sampling_uses_slurm_device_zero(monkeypatch):
    from decisionlift.platform.vsc import monitor

    monkeypatch.delenv("SLURM_STEP_GPUS", raising=False)
    monkeypatch.setenv("SLURM_JOB_GPUS", "0")

    def query(command, **kwargs):
        assert command[:3] == ["nvidia-smi", "-i", "0"]
        return SimpleNamespace(stdout="uuid, H100, 80, 20, 500, 80000, 190\n")

    monkeypatch.setattr(monitor.subprocess, "run", query)
    assert monitor.gpu_sample()[0][2] == "80"


def test_gpu_sampling_uses_the_captured_host_binary_and_allocated_device(monkeypatch):
    from decisionlift.platform.vsc import monitor

    monkeypatch.delenv("SLURM_STEP_GPUS", raising=False)
    monkeypatch.setenv("SLURM_JOB_GPUS", "3")
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "0")
    monkeypatch.setenv("DECISIONLIFT_NVIDIA_SMI", "/host/bin/nvidia-smi")

    def query(command, **kwargs):
        assert command[:3] == ["/host/bin/nvidia-smi", "-i", "3"]
        return SimpleNamespace(stdout="allocated-uuid, H100, 80, 20, 500, 80000, 190\n")

    monkeypatch.setattr(monitor.subprocess, "run", query)
    assert monitor.gpu_sample()[0][0] == "allocated-uuid"


def test_telemetry_failure_preserves_diagnostics_without_changing_model_result(
    monkeypatch, tmp_path
):
    import json
    import subprocess
    import sys

    from decisionlift.platform.vsc import monitor

    monkeypatch.setenv("SLURM_JOB_ID", "1234")
    monkeypatch.setenv("SLURM_JOB_GPUS", "3")
    monkeypatch.setattr(monitor.paths, "on_vsc", lambda: True)
    monkeypatch.setattr(monitor.paths, "logs_dir", lambda phase: tmp_path / "logs")
    monkeypatch.setattr(monitor.paths, "manifests_dir", lambda phase: tmp_path / "manifests")

    def failed_query():
        raise subprocess.CalledProcessError(
            6, ["nvidia-smi", "-i", "3"], output="fixture stdout", stderr="fixture NVML error"
        )

    monkeypatch.setattr(monitor, "gpu_sample", failed_query)
    assert monitor.run([sys.executable, "-c", "pass"], interval=1) == 0
    report = json.loads(next((tmp_path / "manifests").rglob("*.json")).read_text())
    assert report["sampling_status"] == "failed"
    assert report["gpu_samples"] == 0 and report["mean_gpu_util_percent"] is None
    assert report["sampling_error_details"] == [
        {
            "type": "CalledProcessError",
            "returncode": 6,
            "command": ["nvidia-smi", "-i", "3"],
            "stdout": "fixture stdout",
            "stderr": "fixture NVML error",
        }
    ]
    assert report["gpu_allocation"]["SLURM_JOB_GPUS"] == "3"


def test_telemetry_preserves_child_failure_and_uses_separate_small_outputs(monkeypatch, tmp_path):
    import gzip
    import json
    import sys

    from decisionlift.platform.vsc import monitor

    monkeypatch.setenv("SLURM_JOB_ID", "1234")
    monkeypatch.setattr(monitor.paths, "on_vsc", lambda: True)
    monkeypatch.setattr(monitor.paths, "logs_dir", lambda phase: tmp_path / "logs")
    monkeypatch.setattr(monitor.paths, "manifests_dir", lambda phase: tmp_path / "manifests")
    monkeypatch.setattr(monitor, "gpu_sample", lambda: [])
    assert monitor.run([sys.executable, "-c", "raise SystemExit(7)"], interval=1) == 7
    receipt = json.loads(next((tmp_path / "manifests").rglob("*.json")).read_text())
    assert receipt["exit_code"] == 7
    assert receipt["gpu_samples"] == 0
    assert receipt["mean_gpu_util_percent"] is None
    with gzip.open(receipt["samples_file"], "rt") as stream:
        assert "gpu_uuid" in stream.read()


def test_telemetry_host_step_preserves_wrapper_and_child_failure(monkeypatch, tmp_path):
    import json
    import sys

    from decisionlift.platform.vsc import monitor

    monkeypatch.setenv("SLURM_JOB_ID", "1234")
    monkeypatch.setattr(monitor.paths, "on_vsc", lambda: True)
    monkeypatch.setattr(monitor.paths, "logs_dir", lambda phase: tmp_path / "logs")
    monkeypatch.setattr(monitor.paths, "manifests_dir", lambda phase: tmp_path / "manifests")
    monkeypatch.setattr(monitor, "gpu_sample", lambda: [])
    original = ["/project/model/bin/python", "-m", "target.module"]
    observed = []

    def host_step(command):
        observed.append(command)
        return [sys.executable, "-c", "raise SystemExit(7)"]

    monkeypatch.setattr(monitor, "host_step_command", host_step)
    assert monitor.run(original, interval=1, host_step=True) == 7
    assert observed == [original]
    receipt = json.loads(next((tmp_path / "manifests").rglob("*.json")).read_text())
    assert receipt["command"] == original and receipt["host_step"] is True
    assert receipt["exit_code"] == 7
    observed.clear()
    assert monitor.run([sys.executable, "-c", "pass"], interval=1) == 0
    assert not observed  # Existing extraction launch mode remains unchanged.


def test_array_plan_reports_width_exclusions(monkeypatch):
    from decisionlift.platform.vsc import benchmark_jobs

    valid = dict(phase="B1", model="catboost", width_status="within_known_width_limit")
    excluded = {**valid, "width_status": "unsupported_width", "predictor_columns": 501}
    monkeypatch.setattr(benchmark_jobs, "benchmark_plan", lambda **kw: [valid, excluded])
    result = benchmark_jobs.plan("B1", "catboost")
    assert result["arms"] == [valid]
    assert result["excluded_arms"] == [excluded]


def test_retired_experiments_have_no_grid_or_configuration():
    from decisionlift.core.utils.config import load_yaml
    from decisionlift.evaluations.common.features import EMBEDDING_FEATURE_SETS, NATIVE_FEATURE_SETS
    assert EMBEDDING_FEATURE_SETS == ("non_text_plus_frozen_e5",)
    assert NATIVE_FEATURE_SETS == ("original_features",)
    assert not any(a.get("control") or a.get("selection_id") for a in benchmark_plan())
    for phase in ("experiment_5", "experiment_6", "B7"):
        with pytest.raises((ValueError, FileNotFoundError)):
            load_yaml(phase + "/main")
    assert load_yaml("synthesis/analysis")["test"] == "two_sided_wilcoxon_signed_rank"
