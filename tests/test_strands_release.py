"""C1 publication and C2 training/pilot regressions. All stores and model doubles are local fixtures."""

import json
import math
import sqlite3
import sys
from contextlib import closing, nullcontext
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest

from src.evaluation import strands_adaptation as sa
from src.jev import inputs
from src.jev import strands_hidden as sh
from src.utils.serialization import digest, file_sha256, write_json


@pytest.fixture
def hidden_store(tmp_path, monkeypatch):
    matrix = np.arange(3, 73, 2).reshape(7, 5)
    joint = set(matrix[:, -1].tolist())
    planned = sorted(matrix.ravel().tolist())
    monkeypatch.setattr(sh, "store_dir", lambda dataset_id: tmp_path)
    monkeypatch.setattr(sh, "_require_hidden_pilots", lambda *args: None)
    monkeypatch.setattr(sh, "_output_schema", lambda dataset_id: ("noul", 2))
    monkeypatch.setattr(sh, "input_plan", lambda dataset_id: (
        "inputs", {}, {"unique_inputs": len(planned)}, matrix, joint))
    (tmp_path / sh.HEAD).write_bytes(b"serialized head")
    recipe = {"schema": sh.SCHEMA, "dataset_id": "D", "hidden_size": 4, "input_set_id": "inputs", "settings_sha256": "native",
              "head_sha256": file_sha256(tmp_path / sh.HEAD), "code_sha256": file_sha256(sh.Path(sh.__file__))}
    positions = {"tokens": 10, "state_end": 1, "question_end": 4, "answer": 9, "options": [5, 6]}
    records = [sh.encode_record(i, "noul", positions, np.ones((6, 4)),
                                np.ones((2, 4)) if i in joint else None, [0.3, 0.7], 0.0002)
               for i in planned]
    checks = [(i, 0.0001) for i in planned[:sh.config()["extraction"]["engine_check_requests"]]]
    return tmp_path / sh.STORE, recipe, records, checks


@pytest.mark.parametrize("limit", [1, None])
def test_c1_requires_c0_even_for_a_bounded_production_write(tmp_path, monkeypatch, limit):
    from src.evaluation import design
    from src.jev import self_hosted

    version, = design.decision_versions(["strands"])
    settings = {"model": version["model"], "version": version["version"],
                "request_configuration": {"runtime_revision": version["runtime_revision"]}}
    monkeypatch.setattr(self_hosted, "inference_environment", lambda: None)
    monkeypatch.setattr(self_hosted, "SelfHostedClient", lambda *a, **kw: SimpleNamespace(settings=settings))
    monkeypatch.setattr(sh, "input_plan", lambda _: (None, None, None, None, None))
    monkeypatch.setattr(sh, "_pilot_paths", lambda _: (tmp_path, tmp_path / "missing.json"))
    production = tmp_path / "production"
    with pytest.raises(ValueError, match="requires a passing C0"):
        sh._extract("D", {}, limit, production, {"datasets": ["D"]}, pilot=False)
    assert not production.exists()


def test_c1_cannot_certify_an_older_store_using_current_pilots(hidden_store, tmp_path):
    store, recipe, records, checks = hidden_store
    sh.write_records(store, {**recipe, "code_sha256": "0" * 64}, records, checks)
    with pytest.raises(ValueError, match="different hidden-state extractor"):
        sh.finalize("D")
    assert not (tmp_path / "manifest.json").exists()


def test_c1_exact_reproduction_evidence_survives_resume_and_identity_is_stable(hidden_store, tmp_path):
    store, recipe, records, checks = hidden_store
    sh.write_records(store, recipe, records[:5], checks[:5])
    sh.write_records(store, recipe, records[5:], checks[5:])
    first = sh.finalize("D")
    original = (tmp_path / "manifest.json").read_bytes()
    assert first["engine_check"]["input_numbers"] == [n for n, _ in checks]
    assert first["engine_check"]["requests"] == 32
    assert sh.finalize("D") == sh.read_manifest("D") == first
    assert (tmp_path / "manifest.json").read_bytes() == original
    assert sh._artifact_identity(dict(first, created_utc="later")) == first["artifact_id"]


@pytest.mark.parametrize("changed", ["wrong_input", "wrong_joint", "missing_check", "wrong_check", "head"])
def test_c1_matching_counts_alone_do_not_qualify_a_store(hidden_store, changed, tmp_path):
    store, recipe, records, checks = hidden_store
    sh.write_records(store, recipe, records, checks)
    with closing(sqlite3.connect(store)) as db, db:
        if changed == "wrong_input":
            db.execute("UPDATE vectors SET input_no=10000 WHERE input_no=?", (records[-1][0],))
        elif changed == "wrong_joint":
            db.execute("UPDATE vectors SET options=CASE WHEN options IS NULL THEN X'00' ELSE NULL END "
                       "WHERE input_no IN (?,?)", (records[0][0], records[4][0]))
        elif changed == "missing_check":
            db.execute("DELETE FROM engine_checks WHERE input_no=?", (checks[0][0],))
        elif changed == "wrong_check":
            db.execute("UPDATE engine_checks SET input_no=? WHERE input_no=?", (records[-1][0], checks[0][0]))
        else:
            (tmp_path / sh.HEAD).write_bytes(b"changed")
    with pytest.raises(ValueError, match="inputs|reproduction|released head"):
        sh.finalize("D")
    assert not (tmp_path / "manifest.json").exists()


@pytest.mark.parametrize("assignment", [
    "block=zeroblob(length(block))", "sha256='changed'", "n_options=9", "kind='score'",
    "positions=replace(positions, '9', '8')", "deviation=-1",
])
def test_c1_damage_before_sealing_is_detected_outside_engine_sample(hidden_store, tmp_path, assignment):
    store, recipe, records, checks = hidden_store
    sh.write_records(store, recipe, records, checks)
    with closing(sqlite3.connect(store)) as db, db:
        db.execute(f"UPDATE vectors SET {assignment} WHERE input_no=?", (records[-1][0],))
    with pytest.raises(ValueError, match="vector"):
        sh.finalize("D")
    assert not (tmp_path / "manifest.json").exists()


def test_c1_sliced_reads_keep_row_ids_duplicate_inputs_and_missing_fields(tmp_path, monkeypatch):
    rows = 1013  # exercise more than one SQLite batch
    numbers = np.tile([[8, -1, 13], [5, 8, 24], [-1, -1, -1]], (338, 1))[:rows]
    slots = [{"representation": view} for view in ("per_column", "per_column", "joint")]
    monkeypatch.setattr(sh, "store_dir", lambda _: tmp_path)
    monkeypatch.setattr(sh, "read_manifest", lambda _: {"recipe": {"hidden_size": 2, "input_set_id": "id"},
                                                         "artifact_id": "sealed"})
    monkeypatch.setattr(sh, "input_plan", lambda _: ("id", {"slots": slots, "data_identity": "raw",
                                      "task_schema_sha256": "schema"}, {}, numbers, {13, 24}))
    ds, _ = _dataset(rows - 1, 1)
    positions = dict(tokens=8, state_end=1, question_end=3, answer=7, options=[4, 5])
    records = [sh.encode_record(n, "noul", positions, np.arange(12).reshape(6, 2) + n,
                               None, [0.2, 0.8], 0.0) for n in (5, 8, 13, 24)]
    sh.write_records(tmp_path / sh.STORE, {}, records)
    for view, expected in (("per_column", numbers[:, :2]), ("joint", numbers[:, 2:])):
        for pos, layer in sh.BLOCK:
            frame = sh.vector_frame(ds, view=view, position=pos, layer=layer)
            arr = expected[:, :, None] + np.arange(2) + sh.block_index(pos, layer) * 2
            want = np.where(expected[:, :, None] >= 0, arr, np.nan).reshape(rows, -1)
            np.testing.assert_array_equal(frame.to_numpy(), want)
            assert frame.index[-1] == f"csv:{rows - 1}"
            assert len(frame.attrs["embedding_groups"]) == expected.shape[1]
    with pytest.raises(ValueError, match="view"):
        sh.vector_frame(ds, view="unregistered", position="answer", layer=24)


def test_c0_head_cache_is_bounded_and_distinct_from_c1(tmp_path, monkeypatch):
    ds = "BIN_TEXT_FAKE_JOB_POSTING"
    monkeypatch.setattr(sh.paths, "group_c_dir", lambda phase, *p: tmp_path.joinpath(phase, *p))
    monkeypatch.setattr(sh.paths, "on_vsc", lambda: True)
    for name, value in (("SLURM_JOB_ID", "3"), ("SLURM_CLUSTER_NAME", "mindwell"),
                        ("SLURM_JOB_PARTITION", "gpu_b200")):
        monkeypatch.setenv(name, value)
    sample = dict(dataset_id=ds, checkpoint="seal", container_id="image", input_set_id="bank",
                  extractor=file_sha256(sh.Path(sh.__file__)), input_numbers=[2, 5])
    calls = []

    def extract(dataset, extraction, limit, folder, spec, *, pilot, training_sample):
        assert not pilot and limit is None and dataset == ds and training_sample == sample
        calls.append(folder)
        for name in (sh.STORE, sh.HEAD):
            (folder / name).write_bytes(name.encode())
        recipe = {key: sample[key] for key in ("dataset_id", "input_set_id", "checkpoint", "container_id")}
        manifest = {"status": "complete", "sample": sample,
                    "recipe": dict(recipe, training_sample=sample, code_sha256=sample["extractor"]),
                    "files": {name: file_sha256(folder / name) for name in (sh.STORE, sh.HEAD)}}
        write_json(folder / "manifest.json", {**manifest, "artifact_id": digest(manifest)})

    monkeypatch.setattr(sh, "_extract", extract)
    folder, sealed = sh.training_pilot_store(ds, sample, prepare=True)
    assert sh.training_pilot_store(ds, sample, prepare=True)[1] == sealed and calls == [folder]
    with pytest.raises(FileNotFoundError):
        sh.training_pilot_store(ds, {**sample, "input_numbers": [2, 7]})
    with pytest.raises(ValueError, match="bounded"):
        sh.training_pilot_store(ds, {**sample, "input_numbers": list(range(321))}, prepare=True)
    altered = {**sealed, "recipe": {**sealed["recipe"], "checkpoint": "different"}}
    write_json(folder / "manifest.json", {**altered, "artifact_id": sh._artifact_identity(altered)})
    with pytest.raises(ValueError, match="changed"):
        sh.training_pilot_store(ds, sample)
    write_json(folder / "manifest.json", sealed)
    (folder / sh.STORE).write_bytes(b"damaged")
    with pytest.raises(ValueError, match="changed"):
        sh.training_pilot_store(ds, sample, prepare=False)
    assert not (tmp_path / "C1").exists()


def test_c0_dashboard_counts_passes_and_requires_the_wine_stress_receipt(tmp_path, monkeypatch):
    from src.evaluation import study_audit

    monkeypatch.setattr(sh.paths, "manifests_dir", lambda phase: tmp_path)
    monkeypatch.setattr(study_audit, "strands_qualification",
                        lambda: pd.DataFrame({"local receipt": ["passed"] * 9, "current code": [True] * 9}))
    datasets = sh.load_yaml("C0")["hidden_pilots"]["datasets"]
    for dataset in datasets:
        write_json(tmp_path / "hidden_pilot" / f"{dataset}.json", {"dataset_id": dataset, "status": "failed"})
    assert study_audit.strands_pilot_summary() == ("partial", "Training 9/9, hidden 0/3, Wine pending")
    for dataset in datasets:
        write_json(tmp_path / "hidden_pilot" / f"{dataset}.json", {"dataset_id": dataset, "status": "passed",
                                                                   "code_sha256": file_sha256(sh.Path(sh.__file__))})
    assert study_audit.strands_pilot_summary()[0] == "partial"
    stress_path = tmp_path / "adaptation_pilot" / "wine_stress.json"
    write_json(stress_path, {**sa.wine_stress(), "status": "passed", "code_sha256": "older"})
    assert study_audit.strands_pilot_summary()[0] == "partial"
    write_json(stress_path, {**sa.wine_stress(), "status": "passed", "code_sha256": sa.training_code_id()})
    assert study_audit.strands_pilot_summary()[0] == "verified"


def test_overview_retains_passed_contracts_of_the_frozen_b0_revision():
    from src.visualize.overview import _b0_status

    contracts = pd.DataFrame({"contract_passed": [False], "current_evaluation_identity": [False],
                              "contract_status": ["predictor_contracts_passed_requires_full_fold_profile"]})
    profiles = pd.DataFrame({"passed": [0], "required": [4]})
    assert _b0_status(contracts, profiles) == ("partial", "Current 0/1 contracts, 0/4 profiles · 1 prior contract")
    contracts["current_evaluation_identity"] = None
    contracts["contract_status"] = "not found locally"
    assert _b0_status(contracts, profiles)[0] == "waiting"


def test_hidden_reproduction_refuses_broadcastable_reference(monkeypatch):
    monkeypatch.setattr(sh, "head_probabilities", lambda *args: np.array([0.5, 0.5]))
    with pytest.raises(ValueError, match="each rendered option"):
        sh.check_reproduction([1], [[1], [1]], {}, 1, [0.5], tolerance=0.005)


def test_ordinal_loss_masks_only_zero_target_mass():
    torch = pytest.importorskip("torch")
    fit = sa._Fit.__new__(sa._Fit)
    fit.torch, fit.cfg, fit.recipe = torch, {"regression_bins": 9}, {"ordinal_smoothing": 0.1}
    scores = torch.zeros(1, 10)
    scores[0, 9] = -torch.inf  # padding
    assert fit._loss(scores.log_softmax(-1), [4], "score", 10, [None]).item() == pytest.approx(math.log(9))
    scores[0, 3] = -torch.inf  # a neighbouring level has positive mass
    assert torch.isposinf(fit._loss(scores.log_softmax(-1), [4], "score", 10, [None]))


def test_c2_export_reads_verified_fits_and_skips_unprepared_datasets(tmp_path, monkeypatch):
    from src.data import selection
    from src.evaluation import group_c

    monkeypatch.setattr(selection, "selected_entries", lambda *args: [{"id": "missing"}, {"id": "ready"}])
    monkeypatch.setattr(sa, "bundle_dir", lambda dataset, fold, cell: tmp_path / dataset / str(fold) / cell)
    opened = []

    def dataset_split(dataset):
        opened.append(dataset)
        return "dataset", "split"

    def reject(dataset, split, fold, cell):
        assert (dataset, split, fold, cell) == ("dataset", "split", 0, "head_only")
        raise ValueError("changed fold file")

    monkeypatch.setattr(sa, "_dataset_split", dataset_split)
    monkeypatch.setattr(sa, "read_bundle", reject)
    write_json(sa.bundle_dir("ready", 0, "head_only") / "manifest.json", {"fits": []})
    with pytest.raises(ValueError, match="changed fold file"):
        group_c.fits_table()
    assert opened == ["ready"]


def test_hidden_file_hash_cache_tracks_replacement_and_refuses_a_moving_source(tmp_path, monkeypatch):
    from src.jev.checkpoint_hashes import signature

    path = tmp_path / "vectors"
    path.write_bytes(b"first")
    original = signature(path)
    calls = []

    def counting_hash(member):
        calls.append(member)
        return file_sha256(member)

    monkeypatch.setattr(sh, "file_sha256", counting_hash)
    assert sh._sealed_sha256(path, original) == sh._sealed_sha256(path, original) == file_sha256(path)
    assert calls == [path]
    replaced = tmp_path / "replacement"
    replaced.write_bytes(b"other")
    replaced.replace(path)
    assert sh._sealed_sha256(path, signature(path)) == file_sha256(path)
    assert calls == [path, path]
    path.write_bytes(b"intermediate version")
    before = signature(path)

    def moving_hash(member):
        result = file_sha256(member)
        member.write_bytes(b"changed while reading")
        return result

    monkeypatch.setattr(sh, "file_sha256", moving_hash)
    with pytest.raises(ValueError, match="during hidden-state verification"):
        sh._sealed_sha256(path, before)


def test_c0_pilot_has_no_path_from_test_outcomes_to_training_partitions():
    dataset, outer = _dataset(320, 130, kind="multiclass_classification")
    lengths = np.arange(1, len(dataset.frame) + 1)
    spec = sa.config()["pilot"]
    before = sa._pilot_partition(dataset, outer, spec, lengths)
    dataset.frame.loc[outer["folds"][0]["test"], "y"] = -100  # withheld labels unavailable
    assert sa._pilot_partition(dataset, outer, spec, lengths) == before


def test_regression_target_evidence_is_optimizer_only_even_after_resealing():
    dataset, _ = _dataset(20, 10)
    fit = np.arange(15)
    _, kind, width, edges = sa._targets(dataset, fit, fit, sa.config())
    report = {"kind": kind, "options": width, "bin_edges": edges}
    sa._verify_target_recipe(report, dataset, fit, sa.config())
    _, _, _, contaminated = sa._targets(dataset, fit, np.arange(30), sa.config())
    with pytest.raises(ValueError, match="optimizer"):
        sa._verify_target_recipe({**report, "bin_edges": contaminated}, dataset, fit, sa.config())


def test_c2_cpu_finalizer_cannot_train_or_leave_native_gpfs(monkeypatch, tmp_path):
    monkeypatch.setattr(sa.paths, "on_vsc", lambda: True)
    monkeypatch.setattr(sa.paths, "native_gpfs_project", lambda root: root == tmp_path)
    monkeypatch.setattr(sa.paths, "durable_project_override", lambda: tmp_path)
    monkeypatch.setenv("SLURM_CLUSTER_NAME", "mindwell")
    monkeypatch.setenv("SLURM_JOB_PARTITION", "batch_graniterapids")
    monkeypatch.setenv("SLURM_JOB_ID", "1")
    assert sa._execution_runtime(True) is None
    with pytest.raises(RuntimeError, match="B200"):
        sa._execution_runtime(False)
    with pytest.raises(ValueError, match="B200"):
        sa._train_bundle(None, {}, 0, "lora_only", tmp_path, {}, None, part=0)
    monkeypatch.setenv("SLURM_CLUSTER_NAME", "wice")
    with pytest.raises(RuntimeError, match="native"):
        sa._execution_runtime(True)


def test_training_receipts_change_when_the_shared_prompt_implementation_changes(tmp_path, monkeypatch):
    monkeypatch.setattr(sa.paths, "REPO_ROOT", tmp_path)
    for member in ("evaluation/strands_adaptation", "jev/strands_hidden", "jev/inputs", "jev/provider"):
        source = tmp_path / "src" / f"{member}.py"
        source.parent.mkdir(parents=True, exist_ok=True)
        source.write_text("version = 1\n", encoding="utf-8")
    old = sa.training_code_id()
    (tmp_path / "src/jev/strands_hidden.py").write_text("version = 2\n", encoding="utf-8")
    assert sa.training_code_id() != old


def test_wine_gate_recomputes_native_stress_inputs(monkeypatch, tmp_path):
    from src.utils import acceptance

    receipt = tmp_path / "adaptation_pilot" / "wine_stress.json"
    monkeypatch.setattr(sa.paths, "manifests_dir", lambda phase: tmp_path)
    monkeypatch.setattr(acceptance, "reviewed_acceptance", lambda *a, **k: {"evidence": [{}]})
    monkeypatch.setattr(acceptance, "evidence_path", lambda *args: receipt)
    lengths = np.arange(20) * 3
    monkeypatch.setattr(sa, "_pilot_token_lengths", lambda ds: lengths)
    sources = {"checkpoint": "weights", "container_id": "image", "input_set_id": "questions"}
    split = {"split_id": "fivefold", "folds": [{"train": list(range(10)), "test": list(range(10, 20))}]}
    rows = list(range(9, 1, -1))
    report = {**sa.wine_stress(), **sources, "status": "passed", "split_id": split["split_id"],
              "rows": rows, "joint_tokens": lengths[rows].tolist(), "peak_gpu_bytes": 1000,
              "code_sha256": sa.training_code_id()}
    write_json(receipt, report)
    sa._require_wine_stress(sources, split)
    for wrong in ({"input_set_id": "stale"}, {"rows": list(range(8))}, {"joint_tokens": [1] * 8}):
        write_json(receipt, {**report, **wrong})
        with pytest.raises(ValueError, match="stress evidence"):
            sa._require_wine_stress(sources, split)


def test_c0_hidden_pilot_selects_both_views_and_checks_native_readback(tmp_path):
    matrix = np.array([[0, -1, 2], [0, 1, 3], [4, 5, 7], [6, 8, 9]])
    slots = [{"representation": view} for view in ("per_column", "per_column", "joint")]
    sampled = sh.pilot_inputs(matrix, slots, 2)
    assert sampled == {"per_column": [0, 8], "joint": [2, 9]}
    planned = set(sampled["per_column"] + sampled["joint"])
    joint = set(sampled["joint"])
    recipe = {"hidden_size": 4, "pilot_inputs": sampled}
    positions = {"tokens": 40, "state_end": 1, "question_end": 4, "answer": 39, "options": list(range(5, 35))}
    records = [sh.encode_record(i, "choice", positions, np.ones((6, 4)),
                                np.ones((30, 4)) if i in joint else None, [1 / 30] * 30, 0.0002)
               for i in sorted(planned)]
    store = tmp_path / sh.STORE
    sh.write_records(store, recipe, records[:2], [(n[0], 0.0001) for n in records[:2]])
    assert sh.done_inputs(store) == {records[0][0], records[1][0]}
    with pytest.raises(ValueError, match="every planned request"):
        sh._pilot_readback(tmp_path, recipe, planned, joint, 0.005, 30, "choice")
    sh.write_records(store, recipe, records[2:], [(n[0], 0.0001) for n in records[2:]])
    assert sh._pilot_readback(tmp_path, recipe, planned, joint, 0.005, 30, "choice") == 0.0001
    with closing(sqlite3.connect(store)) as db, db:
        db.execute("UPDATE vectors SET positions=? WHERE input_no=2",
                   (json.dumps(dict(positions, options=[5] * 30)),))
    with pytest.raises(ValueError, match="token positions"):
        sh._pilot_readback(tmp_path, recipe, planned, joint, 0.005, 30, "choice")
    with closing(sqlite3.connect(store)) as db, db:
        db.execute("UPDATE vectors SET positions=? WHERE input_no=2", (json.dumps(positions),))
    np.testing.assert_array_equal(sh.read_vectors(store, planned, "answer", 24, 4)[0], np.ones(4))
    assert sh.read_training_vectors(store, joint, 4)[2][1].shape == (30, 4)
    with closing(sqlite3.connect(store)) as db, db:
        db.execute("UPDATE vectors SET options=substr(options,1,4) WHERE input_no=2")
    with pytest.raises(ValueError, match="option keys"):
        sh._pilot_readback(tmp_path, recipe, planned, joint, 0.005, 30, "choice")


def test_c1_hidden_pilot_receipts_are_bound_to_runtime_and_stored_bytes(tmp_path, monkeypatch):
    ds = "BIN_TEXT_FAKE_JOB_POSTING"
    receipt = tmp_path / "hidden_pilot.json"
    monkeypatch.setattr(sh, "_pilot_paths", lambda _: (tmp_path, receipt))
    slots = [{"representation": v} for v in ("per_column", "joint")]
    monkeypatch.setattr(sh, "input_plan", lambda _: ("active", {"slots": slots}, {},
                                                       np.array([[0, 2], [1, 3]]), {2, 3}))
    spec = {"datasets": [ds], "requests_per_view": 2}
    extraction = {"probability_tolerance": 0.005}
    views = {"per_column": [0, 1], "joint": [2, 3]}
    folder = sh._pilot_store(tmp_path, "active", "native", views, 0.005)
    assert folder != sh._pilot_store(tmp_path, "active", "another", views, 0.005)
    folder.mkdir()
    (folder / sh.HEAD).write_bytes(b"checked")
    recipe = dict(hidden_size=4, pilot_inputs=views, settings_sha256="native", input_set_id="active",
                  dataset_id=ds, head_sha256=file_sha256(folder / sh.HEAD), code_sha256=file_sha256(sh.Path(sh.__file__)))
    positions = dict(tokens=10, state_end=1, question_end=3, options=[4, 6], answer=9)
    records = [sh.encode_record(i, "noul", positions, np.ones((6, 4)), np.ones((2, 4)) if i >= 2 else None,
                                [0.4, 0.6], 0.0001) for i in range(4)]
    sh.write_records(folder / sh.STORE, recipe, records, [(i, 0.0001) for i in range(4)])
    report = {"status": "passed", "dataset_id": ds, "input_set_id": "active", "max_engine_difference": 0.0001,
              "settings_sha256": "native", "job_id": "11894573", "requests_per_view": 2,
              "checked_inputs": {"per_column": [0, 1], "joint": [2, 3]}, "stored": 4, "planned": 4,
              "probability_tolerance": 0.005, "code_sha256": file_sha256(sh.Path(sh.__file__)),
              "files": {name: file_sha256(folder / name) for name in (sh.STORE, sh.HEAD)}}
    with pytest.raises(ValueError, match="requires a passing"):
        sh._require_hidden_pilots("native", spec, extraction)
    write_json(receipt, report)
    sh._require_hidden_pilots("native", spec, extraction)
    write_json(receipt, dict(report, checked_inputs={"per_column": [0, 3], "joint": [1, 2]}))
    with pytest.raises(ValueError, match="substituted"):
        sh._require_hidden_pilots("native", spec, extraction)
    write_json(receipt, dict(report, stored=3))
    with pytest.raises(ValueError, match="Incomplete"):
        sh._require_hidden_pilots("native", spec, extraction)
    write_json(receipt, report)
    with pytest.raises(ValueError, match="current C1 inputs or runtime"):
        sh._require_hidden_pilots("another", spec, extraction)
    (folder / sh.STORE).write_bytes(b"changed")
    with pytest.raises(ValueError, match="current C1 inputs or runtime"):
        sh._require_hidden_pilots("native", spec, extraction)


def test_c1_legacy_aggregate_flag_cannot_supply_missing_input_evidence(hidden_store, tmp_path):
    store, recipe, records, _ = hidden_store
    sh.write_records(store, recipe, records)
    with closing(sqlite3.connect(store)) as db, db:
        db.execute("DROP TABLE engine_checks")
        db.execute("INSERT INTO meta VALUES ('engine_check', ?)", (json.dumps({"status": "passed"}),))
    with pytest.raises(ValueError, match="per-input engine checks"):
        sh.finalize("D")
    write_json(tmp_path / "manifest.json", {"schema": "jevpfn.strands_hidden.v1", "status": "complete"})
    with pytest.raises(ValueError, match="per-input evidence"):
        sh.read_manifest("D")


def test_bundled_c1_views_reuse_exact_identity_and_evict_on_view_or_store_change(monkeypatch, tmp_path):
    from src.evaluation import campaign
    from src.evaluation.features import HIDDEN, PER_COLUMN_PLUS_HIDDEN

    questions = tmp_path / "questions.sqlite3"
    with closing(sqlite3.connect(questions)) as db, db:
        inputs._schema(db)
        db.execute("CREATE TABLE question_banks (bank_id TEXT PRIMARY KEY, entry_json TEXT, entry_sha256 TEXT)")
        db.execute("INSERT INTO question_banks VALUES (?,?,?)", ("bank", "{}", digest({})))
        ids = []
        for variant in ("main", "reworded"):
            recipe = {"bank_id": "bank", "entry_sha256": digest({}), "question_variant": variant}
            ids.append(digest(recipe))
            db.execute("INSERT INTO input_sets VALUES (?,?,?,?)",
                       (ids[-1], json.dumps(recipe), json.dumps({"input_set_id": ids[-1]}), "fixture"))
    inputs.activate_input_set(questions, ids[0])
    monkeypatch.setattr(sh.paths, "dataset_question_path", lambda _: questions)
    seal = {"artifact_id": "first", "recipe": {"input_set_id": ids[0]}}
    monkeypatch.setattr(sh, "read_manifest", lambda *a, **kw: seal)
    first = {"dataset_id": "D", "feature_set": HIDDEN, "hidden_view": "per_column",
             "hidden_position": "answer", "hidden_layer": 24}
    second = {**first, "hidden_view": "joint"}
    loads = []

    def view(arm):
        key = campaign._retain_for_arm(arm)
        def load():
            loads.append((arm["hidden_view"], seal["artifact_id"]))
            return {"score": [1.0]}
        return campaign._cached(key, load)

    with campaign.task_cache():
        view(first)["score"].append(2.0)
        # C1b reuses the same unmodified view as C1a.
        assert view({**first, "feature_set": PER_COLUMN_PLUS_HIDDEN, "provider": "strands"}) == {"score": [1.0]}
        assert loads == [("per_column", "first")]
        view(second)
        assert [k[2] for k in campaign._TASK_CACHE if k[0] == "hidden"] == ["joint"]
        view(first)
        inputs.activate_input_set(questions, ids[1])
        with pytest.raises(ValueError, match="active prepared inputs"):
            view(first)
        seal.update(artifact_id="second", recipe={"input_set_id": ids[1]})
        view(first)
        assert loads == [("per_column", "first"), ("joint", "first"), ("per_column", "first"),
                         ("per_column", "second")]
        campaign._retain_for_arm({"dataset_id": "D", "feature_set": "non_text"})
        assert not any(k[0] == "hidden" for k in campaign._TASK_CACHE)


def _dataset(n_train, n_test, *, kind="regression", dataset_id="D"):
    classes = [] if kind == "regression" else list(range(3 if kind == "multiclass_classification" else 2))
    y = np.arange(n_train + n_test, dtype=float) if not classes else np.arange(n_train + n_test) % len(classes)
    dataset = SimpleNamespace(metadata=SimpleNamespace(dataset_id=dataset_id, target="y", fingerprint="schema",
                                                      task_type=kind, classes=classes, text_columns=["description"]),
                              source={"data_identity": "raw"}, frame=pd.DataFrame({"y": y, "description": "text"}))
    return dataset, {"split_id": "outer", "folds": [{"train": list(range(n_train)),
                                                     "test": list(range(n_train, n_train + n_test))}]}


class _FakeLoss:
    def __init__(self, weights, value):
        self.weights = weights
        self.value = value

    def detach(self):
        return self.value

    def __mul__(self, value):
        self.weights.append(value)
        return self

    def backward(self):
        pass


class _Scored:
    def __init__(self, values):
        self.values = values

    def exp(self):
        return self

    detach = float = cpu = exp

    def numpy(self):
        return self.values


@pytest.fixture
def native_double(monkeypatch):
    calls = SimpleNamespace(train=[], weights=[], training_loss=2.0, validation=1.0, peak_resets=[], optimizer=[], schedule=[],
                            score=[], casts=[])

    def autocast(device, *, dtype, enabled):
        calls.casts.append((device, dtype, enabled))
        return nullcontext()

    torch = SimpleNamespace(cuda=SimpleNamespace(reset_peak_memory_stats=lambda: calls.peak_resets.append(1),
                                                 synchronize=lambda: None, max_memory_allocated=lambda: 50),
                            no_grad=nullcontext, autocast=autocast, bfloat16="bf16",
                            nn=SimpleNamespace(utils=SimpleNamespace(clip_grad_norm_=lambda *a, **k: None)))
    monkeypatch.setitem(sys.modules, "torch", torch)

    class Fit:
        def __init__(self, cell, dataset, cfg, *, seed):
            self.model = self.head = SimpleNamespace(train=lambda: None, eval=lambda: None)
            self.checkpoint = "weights"

        def parameters(self):
            return []

        def optimizer(self, steps):
            calls.schedule.append(steps)
            return (SimpleNamespace(step=lambda: calls.optimizer.append(1), zero_grad=lambda **k: None),
                    SimpleNamespace(step=lambda: None))

        def prompt_batch(self, payloads, targets, kind, *, train, rng):
            assert all(list(p["state"]) == ["context", "row"] for p in payloads)
            payloads = [p["state"]["row"] for p in payloads]
            if train:
                calls.train.extend(zip(payloads, targets))
            elif targets is None:
                calls.score.extend(payloads)
            values = _Scored(np.full((len(payloads), 9), 1 / 9))
            return values, [None] * len(payloads), _FakeLoss(calls.weights, calls.training_loss) if train else calls.validation

    monkeypatch.setattr(sa, "_Fit", Fit)
    return calls


@pytest.mark.parametrize("n_train", [24, 57])
def test_c2_epoch_uses_every_optimizer_row_and_isolates_regression_bins(monkeypatch, native_double, n_train):
    calls = native_double
    dataset, split = _dataset(n_train, 10)
    joint = np.arange(len(dataset.frame))
    monkeypatch.setattr(sa, "_joint_inputs", lambda _: ("questions", joint))
    monkeypatch.setattr(inputs, "iter_prepared_inputs", lambda path, **kw: (
        {"input_no": n, "payload": {"state": {"row": n, "context": "text"}}} for n in sorted(kw["input_numbers"])))

    def run():
        return sa.train_fit(dataset, split, 0, 0, "lora_only", seed=5, max_epochs=1, input_set_id="questions")

    result = run()
    optimizer, val = result["optimizer_rows"], result["validation_rows"]
    assert sorted(row for row, _ in calls.train) == optimizer
    assert set(optimizer).isdisjoint(val)
    assert set(calls.score) == set(result["held_out_rows"] + split["folds"][0]["test"])
    steps = math.ceil(len(optimizer) / 32)
    assert result["history"][0]["examples"] == len(optimizer)
    assert result["history"][0]["training_loss"] == pytest.approx(2.0)
    assert result["history"][0]["optimizer_steps"] == len(calls.optimizer) == steps
    assert calls.schedule == [steps] and sum(calls.weights) == pytest.approx(steps)
    assert calls.peak_resets == [1] and result["peak_gpu_bytes"] == 50
    assert set(calls.casts) == {("cuda", "bf16", False)}
    original_train = list(calls.train)
    dataset.frame.loc[val, "y"] += 10000
    calls.train.clear()
    repeated = run()
    assert repeated["bin_edges"] == result["bin_edges"] and calls.train == original_train
    calls.validation = float("nan")
    with pytest.raises(ValueError, match="non-finite validation"):
        run()
    calls.validation, calls.training_loss = 1.0, float("inf")
    with pytest.raises(ValueError, match="non-finite training loss"):
        run()


def test_non_normalized_fits_cannot_cancel_in_test_average():
    train, test = np.arange(12), np.array([12])
    parts = train % 3
    predictions = []
    for k in range(3):
        values = np.full((13, 2), np.nan)
        values[train[parts == k]] = [0.5, 0.5]
        values[test] = [0.5, 0.5 + (k - 1) / 10]  # the mean sums to 1, two component fits do not
        predictions.append(values)
    with pytest.raises(ValueError, match="Each fit"):
        sa.assemble_fold(13, train, test, parts, predictions, [train[parts != k] for k in range(3)],
                         nonempty=np.ones(13, bool))


def test_native_adapter_dropout_and_gradient_checkpointing_follow_the_training_recipe():
    settings = sa.recipe_values()
    changes = []
    core = SimpleNamespace(is_gradient_checkpointing=True,
                           gradient_checkpointing_disable=lambda: changes.append("disabled"),
                           gradient_checkpointing_enable=lambda **opts: changes.append(opts))
    adapter = SimpleNamespace(lora_dropout=settings["lora_dropout"])
    torso = SimpleNamespace(peft_config={"default": adapter}, base_model=SimpleNamespace(model=core),
                            named_parameters=lambda: [("lora_A", SimpleNamespace(requires_grad=True))])
    cfg = SimpleNamespace(lora_targets=settings["lora_targets"], lora_alpha=96, lora_r=48)
    fit = sa._Fit.__new__(sa._Fit)
    fit.model, fit.recipe = SimpleNamespace(config=cfg, torso=torso), settings
    fit._check_adapter()
    fit.recipe["gradient_checkpointing"] = True
    fit._check_adapter()
    assert changes == ["disabled", {"gradient_checkpointing_kwargs": {"use_reentrant": False}}]
    adapter.lora_dropout = 0.0
    with pytest.raises(ValueError, match="LoRA dropout"):
        fit._check_adapter()


def _token_evidence(dataset_id, lengths, input_id):
    audit = {"provider": "strands", "fixture": True}
    audit_id = digest(audit)
    receipt = {"provider": "strands", "audit_id": audit_id, "status": "counted_all_inputs",
               "overflow_unique_inputs": 0, "datasets": [{"dataset_id": dataset_id, "input_set_id": input_id}]}
    write_json(sa.paths.manifests_dir("0") / "before_extraction" / "token_audit.json",
               {"self_hosted": [receipt]})
    counts = sa.paths.token_audit_dir() / f"strands_{audit_id}.sqlite3"
    counts.parent.mkdir(parents=True, exist_ok=True)
    with closing(sqlite3.connect(counts)) as db, db:
        db.execute("CREATE TABLE identity (id INTEGER PRIMARY KEY, recipe_json TEXT)")
        db.execute("INSERT INTO identity VALUES (1,?)", (json.dumps(audit),))
        db.execute("CREATE TABLE counts (dataset_id TEXT, input_no INTEGER, input_tokens INTEGER)")
        db.executemany("INSERT INTO counts VALUES (?,?,?)", [(dataset_id, n, int(val)) for n, val in enumerate(lengths)])


@pytest.mark.parametrize(("kind", "cell"), [(t, c) for t in sa.TASK_TYPES for c in sa.CELLS])
def test_c2_pilot_resumes_scores_seals_and_gates_only_matching_work(monkeypatch, kind, cell):
    dataset_id = sa.smallest_dataset(kind)
    dataset, outer = _dataset(280, 80, kind=kind, dataset_id=dataset_id)
    monkeypatch.setattr(sa, "_dataset_split", lambda _: (dataset, outer))
    joint = np.arange(len(dataset.frame))
    joint[[199, 299]] = -1  # missing in both outer partitions
    dataset.frame.loc[[199, 299], "description"] = [None, "  "]
    lengths = np.arange(1, len(joint) + 1)
    input_id = digest("questions")
    _token_evidence(dataset_id, lengths, input_id)
    monkeypatch.setattr(sa, "_joint_inputs", lambda _: (input_id, joint))
    runtime = {"container_id": digest("image"), "checkpoint": digest("weights")}
    monkeypatch.setattr(sa, "_require_native_runtime", lambda: runtime)
    monkeypatch.setenv("SLURM_JOB_ID", "fixture")
    from src.evaluation.design import decision_versions

    registered, = decision_versions(["strands"])
    sources = {**runtime, "input_set_id": input_id, "decision_model": registered}
    if cell == "head_only":
        sources["hidden_artifact"] = digest("vector-store")
        monkeypatch.setattr(sh, "read_manifest", lambda _: {"artifact_id": digest("vector-store")})
        def pilot_store(ds, sample, *, prepare=False):
            assert ds == dataset_id and not {-1, 199, 299}.intersection(sample["input_numbers"])
            assert 0 < len(sample["input_numbers"]) <= 320
            return sa.paths.group_c_dir("C0", "head_inputs", ds), {"artifact_id": digest(sample)}
        monkeypatch.setattr(sh, "training_pilot_store", pilot_store)
    monkeypatch.setattr(sa, "_source_assets", lambda dataset_id, cell: dict(sources))
    calls, interrupted = [], [False]

    def train(dataset, split, fold, part, cell, *, seed, max_epochs, input_set_id, hidden_store=None):
        assert input_set_id == input_id
        assert (hidden_store is not None) == (cell == "head_only")
        calls.append(part)
        if part == 1 and not interrupted[0]:
            interrupted[0] = True
            raise RuntimeError("fixture interruption")
        cfg = sa.config()
        train = np.array(split["folds"][fold]["train"])
        assignment = sa.crossfit_parts(train, dataset_id=dataset_id, split_id=split["split_id"], fold=fold,
                                       seed=cfg["crossfit"]["seed"])
        opt, val, held = sa._fit_rows(train, assignment, joint, part, dataset_id=dataset_id, fold=fold, cfg=cfg)
        width = cfg["regression_bins"] if kind == "regression" else len(dataset.metadata.classes)
        probabilities = np.full((len(dataset.frame), width), np.nan)
        scored = np.concatenate([held, split["folds"][fold]["test"]])
        probabilities[scored[joint[scored] >= 0]] = 1 / width
        _, target_kind, options, edges = sa._targets(dataset, opt, opt, cfg)
        return {"part": part, "cell": cell, "checkpoint": runtime["checkpoint"], "probabilities": probabilities,
                "kind": target_kind, "options": options, "bin_edges": edges,
                "optimizer_rows": opt.tolist(), "validation_rows": val.tolist(), "held_out_rows": held.tolist(),
                "best_validation_loss": 0.5, "seconds": 2.0, "peak_gpu_bytes": 100,
                "history": [{"examples": len(opt), "optimizer_steps": math.ceil(len(opt) / 32),
                             "validation_loss": 0.5 + i / 2, "train_seconds": 1.0}
                            for i in range(max_epochs or 1)]}

    monkeypatch.setattr(sa, "train_fit", train)
    cfg = {**sa.config(), "pilot_enabled": True}
    monkeypatch.setattr(sa, "config", lambda: cfg)
    assert not sa.pilot(task_type=kind, cell=cell)["execution"]
    with pytest.raises(FileNotFoundError):
        sa._qualified_pilot(kind, cell)
    with pytest.raises(RuntimeError, match="fixture interruption"):
        sa.pilot(execute=True, task_type=kind, cell=cell)
    def partial(i):
        return sa.pilot(execute=True, task_type=kind, cell=cell, part=i)
    assert partial(0)["status"] == "part_ready"
    assert partial(1)["sha256"] == partial(1)["sha256"]
    with pytest.raises(ValueError, match="missing cross-fit part 2"):
        sa.pilot(execute=True, task_type=kind, cell=cell, finalize_only=True)
    assert partial(2)["part"] == 2
    report = sa.pilot(execute=True, task_type=kind, cell=cell, finalize_only=True)
    assert partial(2)["status"] == "part_ready"
    assert calls == [0, 1, 1, 2] and report["parts"] == 3
    assert report["epochs_per_part"] == [2, 2, 2] and report["training_seconds"] == 6
    assert report["max_joint_tokens"] == {"train": 280, "test": 360}
    assert (report["train_rows"], report["test_rows"]) == (256, 64)
    dataset, split, recipe, folder, receipt = sa._pilot_inputs(dataset_id, cell)
    assert folder.name == digest(recipe)
    with pytest.raises(ValueError, match="reviewed"):
        sa._qualified_pilot(kind, cell)
    acceptance = receipt.parent / "approval.json"
    entry = {"path": receipt.name, "sha256": file_sha256(receipt)}
    write_json(acceptance, {"stage": "c2_adaptation_pilot", "accepted": True, "reviewed_by": "fixture",
                            "evidence": [entry]})
    cfg["pilot_acceptance"] = str(acceptance)
    assert sa._qualified_pilot(kind, cell) == report
    reloaded = sa._read_bundle(folder, recipe, dataset)
    selected = np.array(recipe["train"] + recipe["test"])
    assert np.isnan(reloaded["probabilities"][[199, 299]]).all()
    assert np.isfinite(reloaded["probabilities"][selected[joint[selected] >= 0]]).all()
    assert set(reloaded["files"]) == {"probabilities.npy", *(f"fit_{k}.{ext}" for k in range(3)
                                                               for ext in ("npy", "json"))}
    assert not (sa.bundle_dir(dataset_id, 0, cell) / "manifest.json").exists()
    assert sa.pilot(execute=True, task_type=kind, cell=cell) == report
    assert file_sha256(receipt) == entry["sha256"]
    assert calls == [0, 1, 1, 2]
    with pytest.raises(RuntimeError, match="training is disabled"):
        sa.run_fold(dataset_id, 0, cell, execute=True)
    cfg["training_enabled"] = True
    result = sa.run_fold(dataset_id, 0, cell, execute=True)
    assert calls[-3:] == [0, 1, 2]
    with monkeypatch.context() as cpu:
        cpu.setattr(sa, "_source_assets", lambda *args: pytest.fail("consumer tried to open producer assets"))
        cpu.setattr(sa, "_require_native_runtime", lambda: pytest.fail("consumer tried to select a GPU runtime"))
        assert sa.read_bundle(dataset, outer, 0, cell)["artifact_id"] == result["artifact_id"] != report["artifact_id"]
        with pytest.raises(ValueError, match="partition and recipe"):
            sa.read_bundle(dataset, {**outer, "split_id": "another split"}, 0, cell)
    sources["input_set_id"] = "changed"
    with pytest.raises(ValueError, match="pilot|partition and recipe"):
        sa.run_fold(dataset_id, 0, cell, execute=True)
    sources["input_set_id"] = input_id
    (folder / "fit_1.npy").write_bytes(b"changed after publication")
    with pytest.raises(ValueError, match="changed"):
        sa._qualified_pilot(kind, cell)
    production = sa.bundle_dir(dataset_id, 0, cell)
    values_file = production / "probabilities.npy"
    values = np.load(values_file)
    values[0] = np.roll(np.arange(1, values.shape[1] + 1), 1) / sum(range(1, values.shape[1] + 1))
    np.save(values_file, values)
    manifest = json.loads((production / "manifest.json").read_text())
    manifest["files"]["probabilities.npy"] = file_sha256(values_file)
    manifest["artifact_id"] = digest({k: v for k, v in manifest.items() if k != "artifact_id"})
    write_json(production / "manifest.json", manifest)
    with pytest.raises(ValueError, match="Published probabilities differ"):
        sa.read_bundle(dataset, outer, 0, cell)
    (production / "fit_1.npy").unlink()
    with pytest.raises(ValueError, match="file missing or changed"):
        sa.read_bundle(dataset, outer, 0, cell)


@pytest.mark.parametrize("value", [False, "false", "true", 1, None])
def test_c2_switches_require_boolean_true_before_selecting_a_runtime(monkeypatch, value):
    cfg = {**sa.config(), "training_enabled": value, "pilot_enabled": value}
    monkeypatch.setattr(sa, "config", lambda: cfg)
    monkeypatch.setattr(sa, "_require_native_runtime", lambda: pytest.fail("an invalid switch started a native job"))
    assert all(not row["execution_enabled"] for row in sa.training_plan())
    assert not sa.pilot()["execution"]
    with pytest.raises(RuntimeError, match="pilot is disabled"):
        sa.pilot(execute=True)
    with pytest.raises(RuntimeError, match="training is disabled"):
        sa.run_fold("fixture", 0, "head_only", execute=True)


def test_c2_recipe_pins_checkpoint_image_prepared_inputs_and_head_only_vectors(tmp_path, monkeypatch):
    from src.cluster import containers, runtime_profiles
    from src.jev import checkpoints

    raw_questions = tmp_path / "questions.sqlite3"
    raw_questions.touch()
    monkeypatch.setattr(sa.paths, "dataset_question_path", lambda _: raw_questions)
    dataset, split = _dataset(48, 12)
    prepared = {"dataset_id": "D", "data_identity": "raw", "task_schema_sha256": "schema", "row_count": 60}
    monkeypatch.setattr(inputs, "_read_set", lambda *args: ("questions", prepared, None, None))
    monkeypatch.setattr(checkpoints, "checkpoint_path", lambda _: tmp_path)
    from src.evaluation.design import decision_versions

    registered, = decision_versions(["strands"])
    weights = {"provider": "strands", "model": registered["model"], "revision": checkpoints.PINS["strands"],
               "base": {"revision": registered["base_model_revision"]}, "files": {"weights": "hash"}}
    write_json(tmp_path / "_JEVPFN_CHECKPOINT.json", weights)
    monkeypatch.setattr(containers, "container_dir", lambda *args, **kwargs: tmp_path)
    seal = {"provider": "strands", "runtime_profile": runtime_profiles.BLACKWELL, "files": {"image": "hash"}}
    seal["container_id"] = digest(seal)
    write_json(tmp_path / containers.MARKER, seal)
    hidden = {"recipe": {"input_set_id": "questions", "checkpoint": digest(weights), "decision_model": registered},
              "artifact_id": "vectors"}
    hidden["recipe"]["container_id"] = seal["container_id"]
    monkeypatch.setattr(sh, "read_manifest", lambda *a, **kw: hidden)
    assert sa.fold_recipe(dataset, split, 0, "head_only")["sources"] == {
        "input_set_id": "questions", "checkpoint": digest(weights), "container_id": seal["container_id"],
        "hidden_artifact": "vectors",
        "decision_model": registered}
    assert "hidden_artifact" not in sa.fold_recipe(dataset, split, 0, "lora_only")["sources"]
    weights["files"]["weights"] = "another"
    write_json(tmp_path / "_JEVPFN_CHECKPOINT.json", weights)
    with pytest.raises(ValueError, match="C2 head-only vectors"):
        sa.fold_recipe(dataset, split, 0, "head_only")
    seal["container_id"] = "stale"
    write_json(tmp_path / containers.MARKER, seal)
    with pytest.raises(ValueError, match="sealed B200 runtime"):
        sa.fold_recipe(dataset, split, 0, "lora_only")
    prepared["data_identity"] = "outdated"
    with pytest.raises(ValueError, match="different rows"):
        sa.fold_recipe(dataset, split, 0, "lora_only")


def test_hidden_capture_observes_single_publisher_forward_and_removes_hooks():
    from types import SimpleNamespace

    torch = pytest.importorskip("torch")

    class Torso(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.middle = torch.nn.Identity()

        def forward(self, input_ids):
            hidden = self.middle(input_ids.float().unsqueeze(-1).repeat(1, 1, 2))
            return SimpleNamespace(last_hidden_state=hidden + 100)

    class Head(torch.nn.Module):
        def forward(self, decide, options):
            return (decide.unsqueeze(1) * options).sum(-1)

    class Model(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.torso = Torso()
            self.head = Head()

        def forward(self, *, input_ids, attention_mask, opt_idx):
            hidden = self.torso(input_ids).last_hidden_state
            query = hidden[:, attention_mask.sum()-1]
            logits = self.head(query, hidden[:, opt_idx[0]])
            return {"log_probs": logits.log_softmax(-1)}

    model = Model()
    client = SimpleNamespace(torch=torch, model=SimpleNamespace(model=model))
    client.evaluate = lambda req: model(input_ids=torch.tensor([[1, 2, 3, 0]]),
                                        attention_mask=torch.tensor([[1, 1, 1, 0]]),
                                        opt_idx=torch.tensor([[0, 1]]))
    pos = dict(state_end=0, question_end=1, answer=2, options=[0, 1])
    args = (client, object(), model.torso.middle)
    block, keys, probs, response = sh.capture_engine_vectors(*args, [1, 2, 3], pos)
    assert block[:, 0].tolist() == [1, 101, 2, 102, 3, 103]
    assert keys[:, 0].tolist() == [101, 102]
    assert np.allclose(probs, response["log_probs"][0].exp().numpy())
    assert np.isclose(probs.sum(), 1)
    with pytest.raises(ValueError, match="audited request at token 1"):
        sh.capture_engine_vectors(*args, [1, 3, 2], pos)
    with pytest.raises(ValueError, match="Publisher option positions differ"):
        sh.capture_engine_vectors(*args, [1, 2, 3], {**pos, "options": [1, 2]})
    assert all(not m._forward_hooks and not m._forward_pre_hooks for m in model.modules())


def test_c2_sizing_scales_lora_by_audited_prompt_work_but_head_only_by_rows(monkeypatch):
    from src.data import loaders, selection

    entries = [{"id": name} for name in ("pilot", "long")]
    monkeypatch.setattr(loaders, "load_catalog", lambda: {})
    monkeypatch.setattr(selection, "selected_entries", lambda *_: entries)
    load = sa.load_yaml
    monkeypatch.setattr(sa, "load_yaml", lambda name: {"datasets": {
        e["id"]: {"task_type": "regression"} for e in entries
    }} if name == "dataset_semantics" else load(name))
    monkeypatch.setattr(sa, "_pilot_token_lengths", lambda name: np.full(100, 100 if name == "pilot" else 400))
    pilot = dict(status="passed", parts=3, task_type="regression", cell="lora_only", examples_per_second=1)
    with pytest.raises(ValueError, match="padded-token"):
        sa.size_jobs(pilot)
    a, b = sa.size_jobs({**pilot, "estimated_padded_train_tokens_per_example": 100})
    assert b["hours_per_fold_cell"] == 4 * a["hours_per_fold_cell"]
    a, b = sa.size_jobs({**pilot, "cell": "head_only"})
    assert b["hours_per_fold_cell"] == a["hours_per_fold_cell"]
    assert sa._expected_padded_tokens([1, 3], 2) == 2.5


def test_wine_stress_selects_eight_longest_training_rows_only():
    lengths = np.array([0, 3, 5, 6, 6, 7, 9, 12, 8, 1, 2000])
    assert sa._longest_training_rows(list(range(10)), lengths, 8) == [7, 6, 8, 5, 3, 4, 2, 1]
    assert sa.wine_stress() == dict(dataset_id="MUL_TEXT_WINE_REVIEW", fold=0,
                                    cell="lora_head", micro_batch_size=8, execution=False)


def test_c2_prompt_cache_is_bound_to_the_tokenizer_and_preserves_special_tokens():
    from types import SimpleNamespace
    calls = []

    def encode(text, *, add_special_tokens):
        calls.append((text, add_special_tokens))
        return SimpleNamespace(ids=[1, len(text)])

    reader = sa._state_encoder(SimpleNamespace(encode=encode))
    assert reader("state") == reader("state") == [1, 5]
    assert calls == [("state", True)]
    assert sa._state_encoder(SimpleNamespace(encode=encode))("state") == [1, 5]
    assert len(calls) == 2
