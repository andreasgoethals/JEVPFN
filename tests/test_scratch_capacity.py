import json
import sqlite3
import subprocess
from contextlib import contextmanager
from pathlib import Path
from types import SimpleNamespace

import pytest
from test_cache_merge import cache, request, response
from test_scratch_stage import marker
from test_scratch_stage import roots as roots_fixture

from decisionlift.core.utils import paths
from decisionlift.core.utils.config import load_yaml
from decisionlift.platform.vsc import job_graph
from decisionlift.platform.vsc import scratch_capacity as cap
from decisionlift.platform.vsc import scratch_stage as stage
from decisionlift.platform.vsc.workspace_graph import add_releases

roots = roots_fixture

pytestmark = pytest.mark.usefixtures("historical_workspace_limits")


def copied_assets(durable, work):
    marker(durable, work)
    for relative in (
        "data/raw/x.csv",
        "data/decision_inputs/x.sqlite3",
        "checkpoints/model.bin",
        "containers/image.sif",
    ):
        for root in (durable, work):
            p = root / relative
            p.parent.mkdir(parents=True, exist_ok=True)
            p.write_bytes(b"copied inputs")


def test_release_preserves_mutable_queues_and_publishes_features(roots):
    durable, work = roots
    copied_assets(durable, work)
    remote = cache(work / "data/jev_cache/fixture.sqlite3", request("intern"))
    with remote._connect() as db:
        db.execute("CREATE TABLE extraction_jobs (request_key TEXT PRIMARY KEY,status TEXT)")
        db.execute("INSERT INTO extraction_jobs VALUES ('uncertain','attempting')")
    preview = cap.release("intern")
    assert preview["removable_bytes"] > 0 and (work / "checkpoints/model.bin").exists()
    result = cap.release("intern", apply=True)
    assert result["applied"] and not (work / "checkpoints").exists()
    assert (durable / "checkpoints/model.bin").exists()
    assert remote.get(request("intern"), kind="verified_response") == response()
    with remote._connect() as db:
        assert db.execute("SELECT status FROM extraction_jobs").fetchone() == ("attempting",)
    assert (
        cache(durable / "data/jev_cache/fixture.sqlite3").get(
            request("intern"), kind="verified_response"
        )
        == response()
    )
    assert json.loads((work / stage.MARKER).read_text())["status"] == "released_requires_restage"
    assert cap.release("intern", apply=True)["removable_bytes"] == 0


def test_failed_publication_never_removes_inputs(roots):
    durable, work = roots
    copied_assets(durable, work)
    cache(durable / "data/jev_cache/fixture.sqlite3", value=0.7)
    cache(work / "data/jev_cache/fixture.sqlite3", value=0.9)
    with pytest.raises(ValueError):
        cap.release("intern", apply=True)
    assert (work / "containers/image.sif").exists()


def test_release_can_resume_after_publication_lock_timeout(roots, monkeypatch):
    from decisionlift.platform.vsc import scheduling

    durable, work = roots
    copied_assets(durable, work)
    source = work / "data/jev_cache/fixture.sqlite3"
    cache(source, request("intern"))
    lock = stage.file_lock
    busy = True

    @contextmanager
    def publication_lock(path, **kwargs):
        if busy and path.parent.name == ".publication-locks":
            raise TimeoutError("Other publisher owns the lock")
        with lock(path, **kwargs):
            yield

    monkeypatch.setattr(stage, "file_lock", publication_lock)
    monkeypatch.setattr(scheduling, "require_cpu_staging", lambda: None)
    monkeypatch.setattr("sys.argv", ["scratch_capacity", "--runtime", "intern", "--apply"])
    assert cap.main() == cap.PUBLICATION_LOCK_UNAVAILABLE
    assert source.is_file() and (work / "checkpoints/model.bin").is_file()
    busy = False
    assert cap.main() is None  # The module entry point exits successfully for None.
    assert cache(durable / "data/jev_cache/fixture.sqlite3").get(
        request("intern"), kind="verified_response") == response()


@pytest.mark.parametrize("unknown", [False, True])
def test_shared_assets_release_retires_only_published_mutable_copies(roots, unknown):
    durable, work = roots
    marker(durable, work)
    p = work / stage.MARKER
    p.write_text(json.dumps({**json.loads(p.read_text()), "shared_immutable_root": str(durable)}))
    source = work / "data/jev_cache/fixture.sqlite3"
    cache(source, request("intern"))
    if unknown:
        (work / "unpublished.txt").write_text("preserve this")
        with pytest.raises(ValueError, match="Unpublished"):
            cap.release("intern", apply=True)
        assert source.is_file() and (work / "unpublished.txt").is_file()
    else:
        result = cap.release("intern", apply=True)
        assert result["published_mutable_retirement"]["bytes"] > 0
        assert not source.exists() and p.is_file()
    assert cache(durable / "data/jev_cache/fixture.sqlite3").get(
        request("intern"), kind="verified_response") == response()


@pytest.mark.parametrize("folder,registered", [("B/B1", True), ("B/misspelled", False)])
def test_shared_release_requires_a_registered_result_folder(roots, folder, registered):
    durable, work = roots
    marker(durable, work)
    p = work / stage.MARKER
    p.write_text(json.dumps({**json.loads(p.read_text()), "shared_immutable_root": str(durable)}))
    relative = Path("output") / folder / "results/example.json"
    source = work / relative
    source.parent.mkdir(parents=True)
    source.write_text('{"complete": true}')
    if registered:
        cap.release("intern", apply=True)
        assert not source.exists() and (durable / relative).read_text() == '{"complete": true}'
    else:
        with pytest.raises(ValueError, match="Unpublished"):
            cap.release("intern", apply=True)
        assert source.exists()


def test_partial_stage_can_release_copies_but_unknown_workspace_cannot(roots):
    durable, work = roots
    copied_assets(durable, work)
    p = work / stage.MARKER
    d = json.loads(p.read_text())
    d["status"] = "staging"
    p.write_text(json.dumps(d))
    assert cap.release("intern", apply=True)["applied"]
    p.unlink()
    with pytest.raises(ValueError, match="No workspace identity"):
        cap.release("intern", apply=True)


def test_missing_authoritative_inputs_prevent_release(roots):
    durable, work = roots
    marker(durable, work)
    (work / "checkpoints").mkdir()
    (work / "checkpoints/only-copy").write_text("keep")
    with pytest.raises(ValueError, match="Missing durable"):
        cap.release("intern", apply=True)
    assert (work / "checkpoints/only-copy").exists()


def test_release_uses_verified_unmasked_control_image_not_its_executing_bin(roots, monkeypatch):
    from decisionlift.core.utils.serialization import write_json
    from decisionlift.platform.vsc import control_runtime as control

    durable, work = roots
    copied_assets(durable, work)
    source = durable / "containers/control-v1"
    unmasked = durable / "host-view"
    source.mkdir()
    (unmasked / "bin").mkdir(parents=True)
    (unmasked / "deps.sqfs").write_bytes(b"dependencies")
    (unmasked / "bin/_debug_exec").write_bytes(b"host-only wrapper")
    body = dict(provider="control", runtime_profile="cpu-control-v1", files=control.image_files(unmasked))
    body["container_id"] = control.digest(body)
    write_json(source / control.MARKER, body)
    native = work / "containers/control-v1/bin/_debug_exec"
    native.parent.mkdir(parents=True)
    native.write_bytes(b"host-only wrapper")
    monkeypatch.setenv("DECISIONLIFT_CONTROL_IMAGE", str(source))
    monkeypatch.setattr(control, "HOST_VIEW", unmasked)
    assert cap.release("intern")["status"] == "preview"
    (unmasked / "deps.sqfs").write_bytes(b"corrupt authoritative image")
    with pytest.raises(ValueError, match="sealed identity"):
        cap.release("intern", apply=True)
    assert native.is_file()


def test_release_refuses_running_workspace_lease(roots):
    durable, work = roots
    copied_assets(durable, work)
    with stage.workspace_lease(work), pytest.raises(RuntimeError, match="in use"):
        cap.release("intern", apply=True)
    assert (work / "data/raw/x.csv").exists()


@pytest.mark.parametrize("owner,blocked", [("intern", True), ("liquid", False), (None, True)])
def test_queued_consumers_are_protected_and_other_runtime_does_not_block(
    monkeypatch, owner, blocked
):
    monkeypatch.setattr(paths, "on_vsc", lambda: True)

    def output(argv, **kwargs):
        if argv[0] == "squeue":
            return (
                "123|decisionlift-exp0-contracts|/data/DecisionLift\n" if "--clusters=mindwell" in argv else ""
            )
        return (
            "SubmitLine=sbatch scripts/slurm/test.slurm " + (owner or "") + " WorkDir=/data/DecisionLift"
        )

    monkeypatch.setattr(cap.subprocess, "check_output", output)
    if blocked:
        with pytest.raises(RuntimeError, match="123"):
            cap.require_runtime_idle("intern")
    else:
        cap.require_runtime_idle("intern")


@pytest.mark.parametrize("failing_command", ["squeue", "scontrol"])
def test_release_defers_when_slurm_cannot_verify_idle(roots, monkeypatch, failing_command):
    from decisionlift.platform.vsc import scheduling

    durable, work = roots
    copied_assets(durable, work)
    monkeypatch.setattr(stage, "roots", lambda runtime: (durable, work))
    monkeypatch.setattr(paths, "on_vsc", lambda: True)
    monkeypatch.setattr(scheduling, "require_cpu_staging", lambda: None)
    monkeypatch.setenv("SLURM_JOB_ID", "456")
    monkeypatch.setattr("sys.argv", ["scratch_capacity", "--runtime", "intern", "--apply"])

    def output(argv, **kwargs):
        if argv[0] == failing_command:
            raise subprocess.CalledProcessError(1, argv)
        return "123|decisionlift-exp0-contracts|/data/DecisionLift\n"

    monkeypatch.setattr(cap.subprocess, "check_output", output)
    assert cap.main() == cap.QUEUE_CHECK_UNAVAILABLE
    assert (work / "checkpoints/model.bin").is_file()


def test_capacity_limits_count_resident_sets_not_just_active_copies(roots, monkeypatch):
    durable, work = roots
    marker(durable, work)
    for runtime in ("liquid", "strands"):
        (work.parent.parent / runtime / "DecisionLift/checkpoints").mkdir(parents=True)
    with pytest.raises(OSError, match="slots"):
        cap.check_capacity(work, {}, durable / "containers/blackwell-cu130/intern")


def test_shared_asset_workspaces_still_consume_resident_slots(roots):
    durable, work = roots
    for runtime in ("liquid", "strands"):
        other = work.parent.parent / runtime / "DecisionLift"
        marker(durable, other)
    with pytest.raises(OSError, match="slots"):
        cap.check_capacity(work, {}, durable / "containers/blackwell-cu130/intern", shared_assets=True)


@pytest.mark.parametrize("budget", ["scratch_working_set_gib", "scratch_allocation_gib"])
def test_byte_budget_is_not_confused_with_filesystem_free_space(roots, monkeypatch, budget):
    durable, work = roots
    marker(durable, work)
    settings = load_yaml("0/scheduling")
    settings[budget] = 1
    monkeypatch.setattr(cap, "load_yaml", lambda name: settings)
    monkeypatch.setattr(cap.shutil, "disk_usage", lambda p: SimpleNamespace(free=10**15))
    with pytest.raises(OSError, match="budget"):
        cap.check_capacity(work, {}, durable / "containers/blackwell-cu130/intern")


def test_predictors_do_not_copy_any_decision_token_database(roots, monkeypatch):
    from decisionlift.platform.vsc import containers

    durable, _ = roots
    monkeypatch.setattr(paths, "REPO_ROOT", Path(stage.__file__).resolve().parents[3])
    p = durable / "data/decision_inputs/fixture.sqlite3"
    p.parent.mkdir(parents=True)
    with sqlite3.connect(p) as db:
        db.execute("CREATE TABLE x (id)")
    tokens = durable / "output" / paths.phase_folder("0") / "results/token_audit"
    tokens.mkdir(parents=True)
    (tokens / "decision3_large.sqlite3").write_bytes(b"must never be copied")
    image = durable / "containers/blackwell-cu130/linear"
    image.mkdir(parents=True)
    (image / containers.MARKER).write_text("{}")
    monkeypatch.setattr(containers, "relocate", lambda *a: None)
    result = stage.stage("linear")
    assert not (Path(result["working_root"]) / tokens.relative_to(durable)).exists()


def test_graph_bounds_residency_through_queue_wait_and_releases_after_failure():
    steps = []
    for runtime in ("a", "b", "c"):
        steps += [
            dict(name=runtime + "_scratch", dependencies=[], cluster="wice"),
            dict(
                name=runtime + "_contracts", dependencies=[runtime + "_scratch"], cluster="mindwell"
            ),
            dict(
                name=runtime + "_pilot", dependencies=[runtime + "_contracts"], cluster="mindwell"
            ),
        ]
    steps = add_releases(steps)
    cfg = load_yaml("0/scheduling")
    cfg["test_pool_limits"]["transfer"] = (
        2  # Exercise residency independently of transfer throttling.
    )
    states, jobs = {}, {}

    def submit(s):
        s.update(job_id=str(len(jobs) + 1), status="submitted")
        jobs[s["job_id"]] = s["name"]

    def tick():
        return job_graph.advance(
            steps,
            settings=cfg,
            state=lambda j, **k: states.get(j),
            submit=submit,
            save=lambda: None,
        )

    tick()
    assert set(jobs.values()) == {"a_scratch", "b_scratch"}
    states.update({j: ("COMPLETED", "0:0") for j in jobs})
    tick()
    tick()  # Queued consumers retain both slots.
    assert "c_scratch" not in jobs.values() and "a_release" not in jobs.values()
    for _ in range(15):
        states.update(
            {
                j: ("FAILED", "1:0") if n == "a_contracts" else ("COMPLETED", "0:0")
                for j, n in jobs.items()
            }
        )
        result = tick()
        if result["all_terminal"]:
            break
    assert result["all_terminal"]
    assert {s["name"] for s in result["failures"]} == {"a_contracts"}
    assert next(s for s in steps if s["name"] == "c_pilot")["status"] == "completed"


@pytest.mark.parametrize("entrypoint", ["0_cpu.slurm", "B0_predictor_cpu.slurm",
                                      "prepare_tar.slurm", "prepare_tar_pca.slurm"])
def test_independent_job_does_not_block_runtime_release(monkeypatch, entrypoint):
    monkeypatch.setattr(paths, "on_vsc", lambda: True)
    monkeypatch.setattr(
        cap.subprocess,
        "check_output",
        lambda argv, **kw: (
            "321|decisionlift-exp0-cpu|/data/DecisionLift\n"
            if argv[0] == "squeue"
            else f"Command=/data/DecisionLift/scripts/slurm/{entrypoint} SubmitLine=sbatch script"
        ),
    )
    cap.require_runtime_idle("intern")


def test_publication_failure_blocks_new_staging_and_preserves_other_branches():
    steps = add_releases(
        [
            dict(name="a_scratch", dependencies=[], cluster="wice", job_id="1", status="completed"),
            dict(name="b_scratch", dependencies=[], cluster="wice"),
        ]
    )
    steps[-2].update(status="failed", job_id="2")
    result = job_graph.advance(
        steps,
        settings=load_yaml("0/scheduling"),
        state=lambda *a, **k: None,
        submit=lambda s: s.update(status="submitted", job_id="3"),
        save=lambda: None,
    )
    assert next(s for s in steps if s["name"] == "b_scratch")["status"] == "blocked"
    assert result["failures"][0]["name"] == "a_release"


def test_cloudflare_release_waits_for_all_encoder_consumers():
    from decisionlift.platform.vsc.experiment_zero import steps

    graph = steps("vsc")
    release = next(s for s in graph if s["name"] == "cloudflare_release")
    assert {s["name"] for s in graph if s["name"].startswith("embeddings_")} <= set(
        release["terminal_dependencies"]
    )
    assert "cloudflare_pilot" in release["terminal_dependencies"]


def test_missing_file_inside_existing_durable_tree_prevents_release(roots):
    durable, work = roots
    copied_assets(durable, work)
    (durable / "checkpoints/model.bin").unlink()
    with pytest.raises(ValueError, match="Missing durable input file"):
        cap.release("intern", apply=True)
    assert (work / "checkpoints/model.bin").exists()


def test_filesystem_capacity_guard_is_independent_of_quota_budget(roots, monkeypatch):
    durable, work = roots
    marker(durable, work)
    monkeypatch.setattr(cap.shutil, "disk_usage", lambda p: SimpleNamespace(free=0))
    with pytest.raises(OSError, match="filesystem"):
        cap.check_capacity(work, {}, durable / "containers/blackwell-cu130/intern")


@pytest.mark.parametrize("filename", ["__init__.py", "modeling_decision.py", "module.pyc"])
def test_generated_hf_module_cache_needs_no_durable_copy(roots, filename):
    durable, work = roots
    copied_assets(durable, work)
    generated = work / "checkpoints/huggingface/modules/transformers_modules/decision3" / filename
    generated.parent.mkdir(parents=True)
    generated.write_bytes(b"generated import cache")
    assert cap.release("intern")["status"] == "preview"
    assert generated.exists()
    assert cap.release("intern", apply=True)["applied"]
    assert not generated.exists()
    assert (durable / "checkpoints/model.bin").exists()


@pytest.mark.parametrize(
    "relative",
    [
        "checkpoints/huggingface/modules/model.safetensors",
        "checkpoints/decision_models/intern/modeling_decision.py",
        "data/raw/huggingface/modules/__init__.py",
    ],
)
def test_hf_cache_exception_does_not_bypass_original_asset_checks(roots, relative):
    durable, work = roots
    copied_assets(durable, work)
    original = work / relative
    original.parent.mkdir(parents=True, exist_ok=True)
    original.write_text("only scratch copy")
    with pytest.raises(ValueError, match="Missing durable input file"):
        cap.release("intern", apply=True)
    assert original.exists()
    assert (work / "checkpoints/model.bin").exists()


def test_only_identical_redundant_publication_snapshots_can_retire(roots):
    durable, work = roots
    copied_assets(durable, work)
    source = cache(work / "data/jev_cache/fixture.sqlite3")
    identical = work / ".publish-identical/data/jev_cache/fixture.sqlite3"
    stage.snapshot(source.path, identical)
    older = work / ".publish-older/data/jev_cache/fixture.sqlite3"
    stage.snapshot(source.path, older)
    with sqlite3.connect(older) as db:
        db.execute("DELETE FROM responses")
    unknown = work / ".publish-unknown/keep.bin"
    unknown.parent.mkdir()
    unknown.write_bytes(b"unknown evidence")
    result = cap.retire_publication_snapshots(work)
    assert [Path(x["path"]).name for x in result["retired"]] == [".publish-identical"]
    assert older.is_file() and unknown.is_file() and source.path.is_file()


def test_release_lists_array_tasks_and_defers_on_active_consumers(monkeypatch):
    from decisionlift.platform.vsc import scratch_capacity as capacity

    calls = []

    def scheduler(command):
        calls.append(command)
        if command[0] == "squeue":
            return "12345_7|decisionlift-benchmark|/data/DecisionLift\n" if "mindwell" in command[1] else ""
        return "JobId=12345 Command=/data/DecisionLift/scripts/slurm/benchmark_array.slurm"

    monkeypatch.setattr(capacity.paths, "on_vsc", lambda: True)
    monkeypatch.setattr(capacity, "_scheduler_read", scheduler)
    with pytest.raises(capacity.ScratchConsumerActive):
        capacity.require_runtime_idle("kev")
    assert all("--array" in c for c in calls if c[0] == "squeue")
    assert ["scontrol", "--clusters=mindwell", "show", "job", "12345_7", "-o"] in calls
    assert issubclass(capacity.ScratchConsumerActive, capacity.QueueCheckUnavailable)


def test_nested_unpublished_store_blocks_retirement(tmp_path):
    from decisionlift.platform.vsc.scratch_capacity import retire_published_mutable

    work = tmp_path / "DecisionLift"
    nested = work / "data/jev_cache/merge_backups/backup.sqlite3"
    nested.parent.mkdir(parents=True)
    nested.write_bytes(b"x")
    (work / "data/jev_cache/fixture.sqlite3").write_bytes(b"y")
    with pytest.raises(ValueError, match="Unpublished working file"):
        retire_published_mutable(work)
    assert nested.is_file()
