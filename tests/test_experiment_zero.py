import json
from copy import deepcopy
from types import SimpleNamespace

import pytest

from decisionlift.core.utils import paths
from decisionlift.platform.vsc import experiment_zero as exp0


def test_preview_never_submits_or_calls_api(monkeypatch):
    monkeypatch.setattr(exp0.subprocess, "run", lambda *a, **k: pytest.fail("No execution"))
    for site in ("local", "vsc"):
        report = exp0.run(site)
        assert report["status"] == "preview" and not report["full_feature_creation_enabled"]
    assert "jev_dataset_pilot" not in [s["name"] for s in exp0.steps("local")]
    assert exp0.steps("local", dataset_pilot=True)[-1]["name"] == "jev_dataset_pilot"


def test_vsc_jobs_resume_after_disconnect_and_submit_independent_ready_jobs(
    isolated_output, monkeypatch
):
    from decisionlift.platform.vsc import freeze

    monkeypatch.setattr(freeze, "check_if_present", lambda: {"frozen": True})
    monkeypatch.setattr(exp0, "require_idle_vsc", lambda: None)
    commands = []
    states = {}

    def submit(command, **kwargs):
        if command[0] == "sacct":
            job = command[command.index("-j") + 1]
            return SimpleNamespace(stdout=f"{job}|{states.get(job, 'RUNNING')}|0:0\n")
        commands.append(command)
        cluster = next(
            (value.split("=", 1)[1] for value in command if value.startswith("--clusters=")), "wice"
        )
        return SimpleNamespace(stdout=f"{100 + len(commands)};{cluster}\n")

    monkeypatch.setattr(exp0.subprocess, "run", submit)
    report = exp0.run("vsc", execute=True)
    assert len(commands) == 6  # CPU/storage plus four short recovery jobs; partitions follow.
    while report["status"] == "waiting_for_job":
        previous = len(commands)
        exp0.run("vsc", execute=True)
        assert len(commands) == previous  # Resume does not duplicate submitted jobs.
        complete = {s["name"] for s in report["steps"] if s.get("status") == "completed"}
        for step in report["steps"]:
            if step.get("job_id"):
                assert set(step["depends_on"]) <= complete or step.get("status") == "completed"
                states[step["job_id"]] = "COMPLETED"
        report = exp0.run("vsc", execute=True)
    report = exp0.run("vsc", execute=True)
    assert report["status"] == "vsc_checks_completed_requires_review"
    assert all("--wait" not in c for c in commands)
    assert all(
        "--cpus-per-task=14" in c for c in commands if "perplexity" in c and "--partition=gpu_b200" in c
    )
    exp0.run("vsc", execute=True)
    assert len(commands) == len(exp0.steps("vsc"))


def test_submission_failure_is_recorded_and_stops_rest(isolated_output, monkeypatch):
    monkeypatch.setattr(exp0, "require_idle_vsc", lambda: None)
    from decisionlift.platform.vsc import freeze

    monkeypatch.setattr(freeze, "check_if_present", lambda: {"frozen": True})
    monkeypatch.setattr(exp0.subprocess, "run", lambda *a, **k: SimpleNamespace(stdout="uncertain"))
    with pytest.raises(ValueError, match="Unrecognized"):
        exp0.run("vsc", execute=True)
    receipt = next((paths.manifests_dir("0") / "0A_vsc").glob("*.json"))
    body = json.loads(receipt.read_text())
    assert body["status"] == "stopped_requires_review"
    assert body["steps"][0]["status"] == "starting"
    assert "status" not in body["steps"][1]


def test_failed_vsc_job_never_starts_the_next_test(isolated_output, monkeypatch):
    from decisionlift.platform.vsc import freeze

    monkeypatch.setattr(freeze, "check_if_present", lambda: {"frozen": True})
    monkeypatch.setattr(exp0, "require_idle_vsc", lambda: None)
    plan = [s for s in exp0.steps("vsc") if s["name"] in {"cpu", "storage"}
            or (s["name"].startswith("liquid_") and not s["name"].startswith("liquid_lfm3_"))]
    monkeypatch.setattr(exp0, "steps", lambda *a, **k: deepcopy(plan))
    monkeypatch.setattr(exp0.subprocess, "run", lambda *a, **k: SimpleNamespace(stdout="777;wice"))
    exp0.run("vsc", execute=True)
    monkeypatch.setattr(
        exp0.subprocess,
        "run",
        lambda c, **k: (
            SimpleNamespace(stdout="777|FAILED|1:0\n")
            if c[0] == "sacct"
            else pytest.fail("Must not submit")
        ),
    )
    report = exp0.run("vsc", execute=True)
    assert report["status"] == "vsc_checks_completed_with_failures"
    assert len(report["summary"]["failures"]) == 3  # CPU/storage/token preparation; descendants blocked.
    assert exp0.run("vsc", execute=True)["summary"] == report["summary"]


@pytest.mark.parametrize("timed_out", [False, True])
def test_frozen_submission_preserves_scheduler_error(isolated_output, monkeypatch, timed_out):
    import subprocess

    from decisionlift.platform.vsc import freeze

    monkeypatch.setattr(freeze, "check_if_present", lambda: {"frozen": True})
    monkeypatch.setattr(exp0, "require_idle_vsc", lambda: None)
    commands = []

    def fail(command, **kwargs):
        commands.append(command)
        if timed_out:
            raise subprocess.TimeoutExpired(command, 60, stderr="Slurm socket timed out")
        raise subprocess.CalledProcessError(1, command, stderr="Slurm socket timed out")

    monkeypatch.setattr(exp0.subprocess, "run", fail)
    with pytest.raises((subprocess.CalledProcessError, subprocess.TimeoutExpired)):
        exp0.run("vsc", execute=True)
    receipt = next((paths.manifests_dir("0") / "0A_vsc").glob("*.json"))
    body = json.loads(receipt.read_text())
    assert body["status"] == "stopped_requires_review"
    assert body["steps"][0]["status"] == "starting"
    assert body["steps"][0]["submission_diagnostics"]["stderr"] == "Slurm socket timed out"
    assert len(commands) == 1


def test_saved_sequence_cannot_be_reused_after_source_change(isolated_output, monkeypatch):
    from decisionlift.platform.vsc import freeze

    monkeypatch.setattr(
        freeze, "check_if_present", lambda: {"frozen": True, "source_sha256": "old"}
    )
    monkeypatch.setattr(exp0, "require_idle_vsc", lambda: None)
    monkeypatch.setattr(exp0.subprocess, "run", lambda *a, **k: SimpleNamespace(stdout="777;wice"))
    exp0.run("vsc", execute=True)
    monkeypatch.setattr(
        freeze, "check_if_present", lambda: {"frozen": True, "source_sha256": "new"}
    )
    monkeypatch.setattr(
        exp0.subprocess, "run", lambda *a, **k: pytest.fail("Must stop before querying/submitting")
    )
    with pytest.raises(ValueError, match="different source"):
        exp0.run("vsc", execute=True)
