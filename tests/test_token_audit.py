"""No weights/network: resume, coverage, storage and opaque-hosted-tokenizer boundaries."""

import json
import sqlite3
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from threading import Event
from types import SimpleNamespace

import pandas as pd
import pytest

from decisionlift.core.metadata import LoadedDataset, extract_metadata
from decisionlift.core.utils import paths
from decisionlift.core.utils.config import load_yaml
from decisionlift.core.utils.locking import file_lock
from decisionlift.core.utils.serialization import file_sha256, write_json
from decisionlift.features.extraction import token_audit
from decisionlift.features.extraction.self_hosted import token_evidence
from decisionlift.features.questions.question_bank import build_question_bank, save_question_bank
from decisionlift.features.stores.inputs import iter_prepared_inputs, prepare_dataset_inputs
from decisionlift.models.decision.runtimes.registry import ExactCounter


def test_parallel_preparation_keeps_exact_cache_bytes_and_commits_with_counts(inputs, monkeypatch):
    from decisionlift.core.utils.serialization import digest
    from decisionlift.features.extraction import token_preparation as tp

    class Counter:
        identity = {"counter_id": "parallel-fixture"}
        limit = 100

        def attach_cache(self, db, *, writable):
            self.cache_db = db
            db.execute(
                "CREATE TABLE IF NOT EXISTS prepared_tokens (payload_sha256 TEXT PRIMARY KEY, prepared_sha256 TEXT, content BLOB)"
            )
            db.commit()

        def prepare(self, payload):
            return {
                "ids": list(range(len(payload["state"]["text"]["text"]))),
                "keys": ["false", "true"],
            }

        def count_many(self, payloads):
            return [len(self.prepare(p)["ids"]) for p in payloads]

    counter = Counter()
    fail = {"enabled": True}

    class Executor:
        calls = 0

        def __init__(self, **kwargs):
            assert kwargs["max_workers"] == 2
            monkeypatch.setattr(tp, "_counter", counter)

        def map(self, fn, batches):
            self.calls += 1
            if fail["enabled"] and self.calls == 2:
                raise RuntimeError("worker interrupted")
            return map(fn, batches)

        def shutdown(self, **kwargs):
            pass

    pool_type = tp.PreparedTokenPool
    monkeypatch.setattr(
        tp, "PreparedTokenPool", lambda p, c, n: pool_type(p, c, n, executor_factory=Executor)
    )
    with pytest.raises(RuntimeError, match="worker interrupted"):
        token_audit.audit_provider(
            "h2o", inputs, counter=counter, batch_size=2, preparation_workers=2
        )
    database = next(paths.token_audit_dir().glob("h2o_*.sqlite3"))
    with sqlite3.connect(database) as db:
        assert db.execute("SELECT COUNT(*) FROM counts").fetchone()[0] == 2
        assert db.execute("SELECT COUNT(*) FROM prepared_tokens").fetchone()[0] == 2
    fail["enabled"] = False
    report = token_audit.audit_provider(
        "h2o", inputs, counter=counter, batch_size=2, preparation_workers=2
    )
    assert report["unique_inputs"] == 3 and report["total_input_tokens"] == 15
    import zlib

    with sqlite3.connect(database) as db:
        for record in iter_prepared_inputs(inputs[0]["path"]):
            sha, content = db.execute(
                "SELECT prepared_sha256,content FROM prepared_tokens WHERE payload_sha256=?",
                (record["payload_sha256"],),
            ).fetchone()
            expected = counter.prepare(record["payload"])
            assert json.loads(zlib.decompress(content)) == expected
            assert sha == digest(expected)
    again = token_audit.audit_provider("h2o", inputs, counter=counter, preparation_workers=2)
    assert again["audit_id"] == report["audit_id"]


@pytest.fixture
def inputs(isolated_output):
    frame = pd.DataFrame(
        {"text": ["same", "same", "longer", "third", None], "target": [0, 1, 1, 0, 0]}
    )
    meta = extract_metadata(
        frame,
        {"task_type": "cls", "target": "target"},
        dataset_id="fixture",
        dataset_name="Fixture",
        text_columns=["text"],
    )
    dataset = LoadedDataset(frame, meta, {}, {"data_identity": "fixed"}, [])
    bank = build_question_bank([meta], load_yaml("question_design"))
    save_question_bank(bank)
    summary = prepare_dataset_inputs(dataset, bank, variant="accepted")
    return [
        {
            "dataset_id": "fixture",
            "path": str(summary["path"]),
            "input_set_id": summary["input_set_id"],
            "input_file_sha256": file_sha256(Path(summary["path"])),
            "source_rows": 5,
            "unique_inputs": 3,
        }
    ]


def test_exact_counts_resume_without_recounting_or_removing_rows(inputs):
    calls = []
    counter = SimpleNamespace(identity={"counter_id": "synthetic"}, limit=4)

    def count(payloads):
        calls.extend(payloads)
        return [len(p["state"]["text"]["text"]) for p in payloads]

    counter.count_many = count
    report = token_audit.audit_provider("liquid", inputs, counter=counter, batch_size=2)
    assert len(calls) == 3  # Repeated input and two representation slots count once.
    assert report["overflow_unique_inputs"] == 2 and report["overflow_source_rows"] == 2
    assert report["unique_inputs"] == 3 and report["total_input_tokens"] == 15
    assert not report["rows_removed"] and not report["inference_executed"]
    assert Path(report["counts_database"]).is_relative_to(paths.large_outputs_dir())
    assert list((paths.logs_dir("0") / "before_extraction").glob("*.log"))
    assert list((paths.manifests_dir("0") / "before_extraction").glob("*.json"))
    again = token_audit.audit_provider("liquid", inputs, counter=counter, batch_size=1)
    assert len(calls) == 3 and again["audit_id"] == report["audit_id"]
    assert inputs[0]["input_file_sha256"] == file_sha256(Path(inputs[0]["path"]))


def test_interrupted_token_audit_resumes_committed_batch(inputs):
    count = 0

    def interrupted(payloads):
        nonlocal count
        count += 1
        if count == 2:
            raise RuntimeError("interrupted")
        return [2] * len(payloads)

    counter = SimpleNamespace(
        identity={"counter_id": "synthetic"}, limit=10, count_many=interrupted
    )
    with pytest.raises(RuntimeError, match="interrupted"):
        token_audit.audit_provider("strands", inputs, counter=counter, batch_size=2)
    remaining = []
    counter.count_many = lambda rows: remaining.extend(rows) or [2] * len(rows)
    report = token_audit.audit_provider("strands", inputs, counter=counter)
    assert len(remaining) == 1 and report["unique_inputs"] == 3
    assert len(list(iter_prepared_inputs(inputs[0]["path"], after_input_no=1))) == 1


def test_duplicate_audit_cannot_count_or_write_while_first_writer_is_active(inputs):
    entered, release = Event(), Event()
    calls = []

    def count(rows):
        calls.extend(rows)
        entered.set()
        assert release.wait(10), "Test did not release the first writer"
        return [2] * len(rows)

    first = SimpleNamespace(identity={"counter_id": "same"}, limit=10, count_many=count)
    second = SimpleNamespace(
        identity=first.identity,
        limit=10,
        count_many=lambda _: pytest.fail("Duplicate writer reached tokenization"),
    )
    with ThreadPoolExecutor(max_workers=1) as pool:
        running = pool.submit(token_audit.audit_provider, "liquid", inputs, counter=first)
        try:
            assert entered.wait(10)
            with pytest.raises(RuntimeError, match="already running"):
                token_audit.audit_provider("liquid", inputs, counter=second)
            # Independent provider databases must remain usable in parallel.
            other = SimpleNamespace(
                identity=first.identity, limit=10, count_many=lambda rows: [2] * len(rows)
            )
            assert token_audit.audit_provider("intern", inputs, counter=other)["unique_inputs"] == 3
        finally:
            release.set()
        report = running.result(timeout=10)
    resumed = token_audit.audit_provider("liquid", inputs, counter=second)
    assert resumed["audit_id"] == report["audit_id"]
    assert resumed["total_input_tokens"] == 6 and len(calls) == 3


def test_second_cli_run_stops_before_tokenizer_loading(isolated_output, monkeypatch):
    paths.staging_root().mkdir(parents=True, exist_ok=True)
    monkeypatch.setenv("SLURM_JOB_ID", "fixture")
    monkeypatch.setattr("sys.argv", ["token_audit"])
    monkeypatch.setattr(
        token_audit, "check_tokenizers", lambda _: pytest.fail("Duplicate job loaded tokenizers")
    )
    with (
        file_lock(paths.token_audit_dir() / ".token_audit.lock"),
        pytest.raises(RuntimeError, match="already running"),
    ):
        token_audit.main()


def test_report_merge_waits_for_other_publisher(isolated_output):
    started = Event()
    report_path = paths.manifests_dir("0") / "before_extraction/token_audit.json"

    def publish():
        started.set()
        token_audit.save_reports([{"provider": "intern", "status": "counted_all_inputs"}])

    with ThreadPoolExecutor(max_workers=1) as pool:
        with file_lock(report_path.with_suffix(".lock")):
            future = pool.submit(publish)
            assert started.wait(10)
            with pytest.raises(TimeoutError):
                future.result(timeout=0.2)
            write_json(report_path, {"self_hosted": [{"provider": "liquid"}]})
        future.result(timeout=10)
    saved = json.loads(report_path.read_text(encoding="utf-8"))
    assert {r["provider"] for r in saved["self_hosted"]} == {"liquid", "intern"}


@pytest.mark.parametrize("provider", ["jev"])
def test_hosted_tokenizers_are_not_faked(provider):
    with pytest.raises(ValueError, match="unverified|unavailable"):
        ExactCounter(provider)


def test_bad_counter_result_cannot_be_saved_as_exact(inputs):
    counter = SimpleNamespace(
        identity={"counter_id": "broken"}, limit=10, count_many=lambda rows: [True] * len(rows)
    )
    with pytest.raises(ValueError, match="positive integer"):
        token_audit.audit_provider("liquid", inputs, counter=counter)


def test_gpu_gate_rejects_incomplete_detailed_counts(inputs):
    counter = SimpleNamespace(
        identity={"counter_id": "synthetic"}, limit=32768, count_many=lambda rows: [2] * len(rows)
    )
    report = token_audit.audit_provider("liquid", inputs, counter=counter)
    write_json(
        paths.manifests_dir("0") / "before_extraction" / "token_audit.json",
        {"self_hosted": [report]},
    )
    _, database = token_evidence("liquid", counter)
    with sqlite3.connect(database) as db:
        db.execute("DELETE FROM counts WHERE input_no=0")
    with pytest.raises(ValueError, match="incomplete"):
        token_evidence("liquid", counter)


def test_deleted_summary_recovers_from_counts_without_retokenizing(inputs):
    counter = SimpleNamespace(
        identity={"counter_id": "synthetic"}, limit=32768, count_many=lambda rows: [2] * len(rows)
    )
    report = token_audit.audit_provider("liquid", inputs, counter=counter)
    token_audit.save_reports([report])
    summary = paths.manifests_dir("0") / "before_extraction/token_audit.json"
    summary.unlink()
    with pytest.raises(ValueError, match="0_tokens.slurm"):
        token_evidence("liquid", counter)

    def no_recount(rows):
        pytest.fail("Matching saved counts must not be tokenized again")

    counter.count_many = no_recount
    recovered = token_audit.audit_provider("liquid", inputs, counter=counter)
    token_audit.save_reports([recovered])
    verified, database = token_evidence("liquid", counter)
    assert verified["audit_id"] == report["audit_id"]
    assert database == Path(report["counts_database"])
    assert inputs[0]["input_file_sha256"] == file_sha256(Path(inputs[0]["path"]))


def test_notebook_exact_counts_reject_changed_prepared_inputs(inputs, monkeypatch):
    counter = SimpleNamespace(
        identity={"counter_id": "synthetic"}, limit=10, count_many=lambda rows: [2] * len(rows)
    )
    report = token_audit.audit_provider("liquid", inputs, counter=counter)
    write_json(
        paths.manifests_dir("0") / "before_extraction" / "token_audit.json",
        {"self_hosted": [report], "created_utc": "fixture", "hosted_unverified": ["jev"]},
    )
    monkeypatch.setattr(token_audit, "selected_inputs", lambda: inputs)
    scope, table = token_audit.saved_exact_token_tables()
    assert scope["datasets"] == 1 and table.iloc[0].total_input_tokens == 6
    inputs[0]["input_file_sha256"] = "changed"
    scope, table = token_audit.saved_exact_token_tables()
    assert scope["status"] == "historical_inputs_changed" and table.empty

    def missing():
        raise FileNotFoundError("prepared input unavailable in this snapshot")

    monkeypatch.setattr(token_audit, "selected_inputs", missing)
    unavailable = token_audit.saved_request_audit()
    assert unavailable["status"] == "prepared_inputs_unavailable" and not unavailable["self_hosted"]


def test_notebook_includes_a_separately_signed_token_audit(inputs, monkeypatch):
    counter = SimpleNamespace(identity={"counter_id": "synthetic"}, limit=10, count_many=lambda rows: [2] * len(rows))
    report = token_audit.audit_provider("liquid", inputs, counter=counter)
    folder = paths.manifests_dir("0") / "before_extraction"
    write_json(folder / "token_audit.json", {"self_hosted": [report], "created_utc": "fixture"})
    extra = folder / "tokens_glide_reviewed.json"
    write_json(extra, {**report, "provider": "glide", "audit_id": "separate"})
    write_json(folder / "accepted_glide.json", {"provider": "glide", "accepted": True, "token_audit_id": "separate",
                                               "evidence": [{"path": extra.name, "sha256": file_sha256(extra)}]})
    monkeypatch.setattr(token_audit, "selected_inputs", lambda: inputs)
    scope, table = token_audit.saved_exact_token_tables()
    assert set(table.provider) == {"liquid", "glide"} and "glide" not in scope["pending_self_hosted"]
    dataset = inputs[0]["dataset_id"]
    assert scope["dataset_ids"] == [dataset]
    assert scope["evidence_files"]["glide"] == [str(folder / "accepted_glide.json"), str(extra)]
    from decisionlift.evaluations.A.comparison_report import model_profile

    write_json(paths.outputs_dir() / "compute_ledger.json", {"jobs": [
        {"stage": "decision_feature_creation", "decision_model": "glide", "state": "COMPLETED",
         "gpu_hours": 1.5, "dataset_id": dataset}]})
    profile = model_profile({"comparison": {"providers": ["glide"], "compute_ledger": "compute_ledger.json"}}).iloc[0]
    assert profile.request_audit_id == "separate" and profile.compute_status == "measured"
    assert profile.gpu_hours_per_1000_requests == pytest.approx(1500. / report["unique_inputs"])
    write_json(extra, {**report, "provider": "glide", "audit_id": "other"})
    with pytest.raises(ValueError, match="checksum"):
        token_audit.saved_exact_token_tables()


def test_missing_chat_template_dependency_fails_before_counting(isolated_output, monkeypatch):
    from unittest.mock import Mock

    paths.staging_root().mkdir(parents=True, exist_ok=True)
    monkeypatch.setenv("SLURM_JOB_ID", "fixture")
    counter = SimpleNamespace(count_many=Mock(side_effect=ImportError("jinja2 missing")))
    monkeypatch.setattr(token_audit, "ExactCounter", lambda _: counter)
    inputs, pool = Mock(), Mock()
    monkeypatch.setattr(token_audit, "selected_inputs", inputs)
    monkeypatch.setattr(token_audit, "ProcessPoolExecutor", pool)
    monkeypatch.setattr("sys.argv", ["token_audit", "--provider", "perplexity"])
    with pytest.raises(RuntimeError, match="Jinja2"):
        token_audit.main()
    inputs.assert_not_called()
    pool.assert_not_called()


def test_every_task_is_rendered_in_tokenizer_precheck(monkeypatch):
    seen = []
    counter = SimpleNamespace(
        identity={"counter_id": "test"},
        count_many=lambda rows: seen.extend(rows) or [5] * len(rows),
    )
    monkeypatch.setattr(token_audit, "ExactCounter", lambda _: counter)
    assert token_audit.check_tokenizers(["intern"])[0]["task_counts"] == [5, 5, 5]
    assert {r["question"]["kind"] for r in seen} == {
        "binary_probability",
        "choice",
        "ordered_choice",
    }


def test_completed_worker_report_survives_other_worker_failure(isolated_output, monkeypatch):
    from concurrent.futures import Future

    paths.staging_root().mkdir(parents=True)
    monkeypatch.setenv("SLURM_JOB_ID", "fixture")
    monkeypatch.setattr(token_audit, "selected_inputs", lambda: [])
    monkeypatch.setattr(token_audit, "check_tokenizers", lambda _: None)
    monkeypatch.setattr(
        "sys.argv", ["token_audit", "--provider", "liquid", "--provider", "perplexity"]
    )

    class Pool:
        def __init__(self, **kwargs):
            pass

        def __enter__(self):
            return self

        def __exit__(self, *args):
            pass

        def submit(self, function, provider, inputs):
            future = Future()
            if provider == "liquid":
                future.set_result({"provider": provider, "status": "counted_all_inputs"})
            else:
                future.set_exception(ValueError("fixture worker failure"))
            return future

    monkeypatch.setattr(token_audit, "ProcessPoolExecutor", Pool)
    with pytest.raises(RuntimeError, match="preserved"):
        token_audit.main()
    saved = json.loads(
        (paths.manifests_dir("0") / "before_extraction/token_audit.json").read_text()
    )
    assert saved["self_hosted"] == [{"provider": "liquid", "status": "counted_all_inputs"}]
