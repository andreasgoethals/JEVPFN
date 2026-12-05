"""B200 staging preserves durable caches, boundaries and SQLite WAL commits."""

import json
import sqlite3
from contextlib import closing
from pathlib import Path
from threading import Timer
from types import SimpleNamespace

import pytest
from test_cache_merge import cache, request, response

from decisionlift.core.utils import paths
from decisionlift.core.utils.serialization import file_sha256
from decisionlift.platform.vsc import scratch_stage as stage


@pytest.fixture
def roots(tmp_path, monkeypatch):
    durable, scratch = tmp_path / "lustre", tmp_path / "gpfs"
    durable.mkdir()
    scratch.mkdir()
    monkeypatch.delenv("VSC_DATA", raising=False)
    monkeypatch.setenv("DECISIONLIFT_DURABLE_ROOT", str(durable))
    monkeypatch.setenv("VSC_SCRATCH_GPFS1", str(scratch))
    monkeypatch.setenv("DECISIONLIFT_RUNTIME_PROFILE", "blackwell-cu130")
    # Tiny unit fixtures must not depend on a compute node's real /tmp free space.
    monkeypatch.setattr(stage.shutil, "disk_usage", lambda p: SimpleNamespace(free=10**15))
    config = tmp_path / "repo/config" / paths.phase_folder("0") / "scheduling.yaml"
    config.parent.mkdir(parents=True)
    config.write_bytes(paths.config_path("0/scheduling").read_bytes())
    monkeypatch.setattr(paths, "REPO_ROOT", tmp_path / "repo")
    return stage.roots("intern")


def marker(durable, work):
    work.mkdir(parents=True, exist_ok=True)
    (work / stage.MARKER).write_text(
        json.dumps(
            {
                "runtime": "intern",
                "durable_root": str(durable),
                "runtime_profile": "blackwell-cu130",
                "status": "staged_requires_b200_contracts",
                "files": {},
            }
        )
    )


def test_publication_unions_providers_without_overwriting_paid_local_response(roots):
    durable, work = roots
    marker(durable, work)
    destination = durable / "data/jev_cache/fixture.sqlite3"
    original = cache(destination)
    remote = cache(work / "data/jev_cache/fixture.sqlite3", request("intern"))
    assert stage.publish("intern")["decision_stores"] == 1
    assert original.get(request(), kind="verified_response") == response()
    assert original.get(request("intern"), kind="verified_response") == response()
    first = file_sha256(remote.path)
    stage.publish("intern")
    assert file_sha256(remote.path) == first
    assert remote.path.is_file()  # Recovery copy never deleted.


def test_conflict_keeps_both_originals(roots, monkeypatch):
    durable, work = roots
    marker(durable, work)
    destination = cache(durable / "data/jev_cache/fixture.sqlite3", value=0.7)
    source = cache(work / "data/jev_cache/fixture.sqlite3", value=0.9)
    monkeypatch.setattr(stage, "_PUBLISHED_ROWIDS", {})
    with pytest.raises(ValueError):
        stage.publish("intern")
    assert destination.get(request(), kind="verified_response") == response(0.7)
    assert source.get(request(), kind="verified_response") == response(0.9)
    assert not stage._PUBLISHED_ROWIDS


def test_periodic_publication_ignores_historical_backups_and_does_not_multiply_files(roots):
    durable, work = roots
    marker(durable, work)
    cache(durable / "data/jev_cache/fixture.sqlite3")
    remote = cache(work / "data/jev_cache/fixture.sqlite3", request("intern"))
    with remote._connect() as db:
        db.execute("CREATE TABLE extraction_jobs (request_key TEXT PRIMARY KEY,status TEXT)")
        db.execute("INSERT INTO extraction_jobs VALUES ('job','completed')")
    for root in (durable, work):
        historical = root / "data/jev_cache/merge_backups/historical.sqlite3"
        historical.parent.mkdir(parents=True)
        historical.write_bytes(b"Historical backup must not be treated as an active dataset")
    before_files = sorted(str(p) for p in durable.rglob("*.sqlite3"))
    for i in range(3):
        remote.put(request("intern", text=str(i)), response(), kind="verified_response")
        assert stage._publish(durable, work, periodic=True)["decision_stores"] == 1
    assert sorted(str(p) for p in durable.rglob("*.sqlite3")) == before_files
    assert (work / "data/jev_cache/merge_backups/historical.sqlite3").exists()
    with sqlite3.connect(durable / "data/jev_cache/fixture.sqlite3") as db:
        assert db.execute("SELECT COUNT(*) FROM imported_extraction_records").fetchone() == (1,)


def test_unchanged_store_is_not_republished_but_any_new_write_is(roots, monkeypatch):
    durable, work = roots
    marker(durable, work)
    cache(durable / "data/jev_cache/fixture.sqlite3")
    remote = cache(work / "data/jev_cache/fixture.sqlite3", request("intern"))
    monkeypatch.setattr(stage, "_PUBLISHED_IDENTITIES", {})
    merges = []
    real = stage._merge_decision_delta
    monkeypatch.setattr(stage, "_merge_decision_delta",
                        lambda *a: merges.append(a) or real(*a))
    assert stage._publish(durable, work, periodic=True)["decision_stores"] == 1
    again = stage._publish(durable, work)  # Final publication after an idle interval.
    assert again["decision_stores"] == 1 and again["unchanged_skipped"] == 1 and len(merges) == 1
    remote.put(request("intern", text="new"), response(), kind="verified_response")
    after = stage._publish(durable, work)
    assert after["unchanged_skipped"] == 0 and len(merges) == 2
    assert cache(durable / "data/jev_cache/fixture.sqlite3").get(
        request("intern", text="new"), kind="verified_response") == response()


def test_store_unchanged_since_staging_is_not_reunioned_until_it_is_written(roots, monkeypatch):
    """Qualification jobs that add nothing must not re-union every multi-GB store at exit."""
    durable, work = roots
    marker(durable, work)
    cache(durable / "data/jev_cache/fixture.sqlite3", request("intern"))
    remote = cache(work / "data/jev_cache/fixture.sqlite3", request("intern"))
    receipt = json.loads((work / stage.MARKER).read_text())
    receipt["files"] = {"data/jev_cache/fixture.sqlite3": file_sha256(remote.path)}
    (work / stage.MARKER).write_text(json.dumps(receipt))
    monkeypatch.setattr(stage, "_PUBLISHED_IDENTITIES", {})
    monkeypatch.setattr(stage, "_DIVERGED_FROM_STAGE", set())
    merges = []
    real = stage._merge_decision_delta
    monkeypatch.setattr(stage, "_merge_decision_delta", lambda *a: merges.append(a) or real(*a))
    first = stage._publish(durable, work)
    assert first["decision_stores"] == 1 and first["unchanged_skipped"] == 1 and merges == []
    remote.put(request("intern", text="new"), response(), kind="verified_response")
    assert stage._publish(durable, work)["unchanged_skipped"] == 0 and len(merges) == 1
    assert cache(durable / "data/jev_cache/fixture.sqlite3").get(
        request("intern", text="new"), kind="verified_response") == response()
    # A durable destination that vanished is always republished, staged hash or not.
    (durable / "data/jev_cache/fixture.sqlite3").unlink()
    monkeypatch.setattr(stage, "_DIVERGED_FROM_STAGE", set())
    receipt["files"] = {"data/jev_cache/fixture.sqlite3": file_sha256(remote.path)}
    (work / stage.MARKER).write_text(json.dumps(receipt))
    stage._publish(durable, work)
    assert (durable / "data/jev_cache/fixture.sqlite3").is_file()


def test_unchanged_skip_never_applies_to_a_missing_destination(roots, monkeypatch):
    durable, work = roots
    marker(durable, work)
    cache(work / "data/jev_cache/fixture.sqlite3", request("intern"))
    monkeypatch.setattr(stage, "_PUBLISHED_IDENTITIES", {})
    stage._publish(durable, work)
    (durable / "data/jev_cache/fixture.sqlite3").unlink()
    assert stage._publish(durable, work)["unchanged_skipped"] == 0
    assert (durable / "data/jev_cache/fixture.sqlite3").is_file()


def test_periodic_busy_target_does_not_block_another_dataset(roots):
    from decisionlift.core.utils.locking import file_lock
    from decisionlift.core.utils.serialization import digest

    durable, work = roots
    marker(durable, work)
    cache(work / "data/jev_cache/busy.sqlite3")
    cache(work / "data/jev_cache/ready.sqlite3")
    lock = durable / ".publication-locks" / (digest("data/jev_cache/busy.sqlite3") + ".lock")
    with file_lock(lock, timeout=0):
        result = stage._publish(durable, work, periodic=True)
    assert result["busy_skipped"] == 1
    assert result["decision_stores"] == 1
    assert not (durable / "data/jev_cache/busy.sqlite3").exists()
    assert (durable / "data/jev_cache/ready.sqlite3").is_file()
    # Final publication subsequently includes the deferred target.
    assert stage._publish(durable, work)["decision_stores"] == 2


def test_dataset_publication_does_not_scan_another_jobs_store(roots, monkeypatch):
    durable, work = roots
    marker(durable, work)
    cache(work / "data/jev_cache/fixture.sqlite3")
    (work / "data/jev_cache/unrelated.sqlite3").write_bytes(b"not a readable fixture")
    original = stage.snapshot

    def native_snapshot(source, destination):
        assert destination.is_relative_to(work)
        return original(source, destination)

    monkeypatch.setattr(stage, "snapshot", native_snapshot)
    result = stage._publish(durable, work, dataset_id="fixture")
    assert result["decision_stores"] == 1
    assert not (durable / "data/jev_cache/unrelated.sqlite3").exists()


def test_delta_union_validates_incoming_rows_and_includes_durable_wal(roots):
    """Only new scratch rows are unioned; each is validated; durable WAL commits count."""
    durable, work = roots
    marker(durable, work)
    target = cache(durable / "data/jev_cache/fixture.sqlite3")
    remote = cache(work / "data/jev_cache/fixture.sqlite3", request("intern"))
    with sqlite3.connect(remote.path) as db:
        db.execute("INSERT INTO responses SELECT 'invalid',kind,payload_json,settings_json,response_json,created_at "
                   "FROM responses LIMIT 1")
    before = file_sha256(target.path)
    with pytest.raises(ValueError, match="identity"):
        stage.publish("intern")
    assert file_sha256(target.path) == before  # A rejected union writes nothing durable.
    with sqlite3.connect(remote.path) as db:
        db.execute("DELETE FROM responses WHERE request_key='invalid'")
    with sqlite3.connect(target.path) as db:
        db.execute("PRAGMA journal_mode=WAL")
        db.execute("DELETE FROM responses")  # Committed only in durable's WAL.
        db.commit()
        stage.publish("intern")
        assert db.execute("SELECT COUNT(*) FROM responses").fetchone() == (1,)
    assert target.get(request("intern"), kind="verified_response") == response()
    assert not list(work.glob(".delta-*")) and not list(work.glob(".union-*"))


def test_delta_reads_artifacts_while_no_writer_holds_the_delta(roots, monkeypatch):
    """Campaign jobs failed with 'database is locked' reading artifacts mid-write (24-11-2026)."""
    from test_cache_merge import feature

    from decisionlift.features.stores import features

    durable, work = roots
    marker(durable, work)
    cache(durable / "data/jev_cache/fixture.sqlite3")
    remote = cache(work / "data/jev_cache/fixture.sqlite3")
    with stage.staging_environment(work):
        ids = {feature(remote, "intern"), feature(remote, "jev")}
    real = features.load_block

    def guarded(path, artifact_id):
        # Any open write transaction on this file makes an immediate writer fail at once.
        with closing(sqlite3.connect(path, timeout=0)) as db:
            db.execute("BEGIN IMMEDIATE")
            db.rollback()
        return real(path, artifact_id)

    monkeypatch.setattr(features, "load_block", guarded)
    stage._publish(durable, work)
    with closing(sqlite3.connect(durable / "data/jev_cache/fixture.sqlite3")) as db:
        assert {r[0] for r in db.execute("SELECT artifact_id FROM feature_artifacts")} == ids


def test_delta_union_skips_warm_rows_already_durable(roots, monkeypatch):
    """Rows staged from durable are not re-copied; only post-stage rows are compared."""
    durable, work = roots
    target = cache(durable / "data/jev_cache/fixture.sqlite3", request("intern"))
    remote = cache(work / "data/jev_cache/fixture.sqlite3", request("intern"))
    marker(durable, work)
    receipt = json.loads((work / stage.MARKER).read_text())
    receipt["staged_rowids"] = {"data/jev_cache/fixture.sqlite3": stage._store_rowids(remote.path)}
    (work / stage.MARKER).write_text(json.dumps(receipt))
    monkeypatch.setattr(stage, "_PUBLISHED_ROWIDS", {})
    remote.put(request("intern", text="new"), response(), kind="verified_response")
    seen = []
    real = stage.merge_cache
    def counting(source, destination, **kwargs):
        with closing(sqlite3.connect(source)) as db:
            seen.append(db.execute("SELECT COUNT(*) FROM responses").fetchone()[0])
        return real(source, destination, **kwargs)

    monkeypatch.setattr(stage, "merge_cache", counting)
    stage._publish(durable, work)
    assert seen == [1]
    assert target.get(request("intern", text="new"), kind="verified_response") == response()
    remote.put(request("intern", text="newer"), response(), kind="verified_response")
    stage._publish(durable, work)
    assert seen == [1, 1]  # The second pass starts above the first pass's rowids.


def test_publication_readback_detects_valid_sqlite_with_changed_content(roots, monkeypatch):
    durable, work = roots
    marker(durable, work)
    source = cache(work / "data/jev_cache/fixture.sqlite3", request("intern"))
    target = durable / "data/jev_cache/fixture.sqlite3"
    original = stage.snapshot

    def changed_readback(incoming, destination):
        result = original(incoming, destination)
        if incoming == target and destination.name == "published_readback.sqlite3":
            with closing(sqlite3.connect(destination)) as db, db:
                db.execute("UPDATE responses SET created_at='changed'")
        return result

    monkeypatch.setattr(stage, "snapshot", changed_readback)
    with pytest.raises(ValueError, match="readback differs"):
        stage.publish("intern")
    assert source.get(request("intern"), kind="verified_response") == response()


def test_provider_warm_cache_keeps_only_matching_responses_origins_and_features(roots):
    from test_cache_merge import feature

    from decisionlift.platform.vsc.scratch_capacity import provider_cache_bound

    durable, work = roots
    marker(durable, work)
    source = cache(durable / "data/jev_cache/fixture.sqlite3")
    feature(source, "intern")
    feature(source, "jev")
    before = file_sha256(source.path)
    target = work / "warm.sqlite3"
    stage._provider_cache(source.path, target, "intern")
    assert file_sha256(source.path) == before
    with sqlite3.connect(target) as db:
        assert {json.loads(r[0])["provider"] for r in db.execute("SELECT settings_json FROM responses")} == {"intern"}
        assert {json.loads(r[0])["identity"]["provider"] for r in db.execute("SELECT manifest_json FROM feature_artifacts")} == {"intern"}
        assert not db.execute("SELECT 1 FROM origins WHERE request_key NOT IN (SELECT request_key FROM responses)").fetchone()
    assert target.stat().st_size <= provider_cache_bound(source.path, "intern")


def test_incremental_warm_retains_new_origin_and_old_artifact_dependency(roots):
    from test_cache_merge import feature

    durable, work = roots
    source = cache(durable / "data/jev_cache/fixture.sqlite3", request("glide"))
    work.mkdir(parents=True, exist_ok=True)
    rowids = {}
    stage._provider_cache(source.path, work / "first.sqlite3", "glide", rowids=rowids)
    source.get(request("glide", row="csv:extra"), kind="verified_response")
    artifact = feature(source, "glide")
    increment = work / "increment.sqlite3"
    stage._provider_cache(source.path, increment, "glide", after=rowids)
    with closing(sqlite3.connect(increment)) as db:
        assert (artifact,) in list(db.execute("SELECT artifact_id FROM feature_artifacts"))
        assert db.execute("SELECT count(*) FROM responses").fetchone() == (1,)
        origins = [json.loads(v) for v, in db.execute("SELECT provenance_json FROM origins")]
        assert [row["row_id"] for row in origins] == ["csv:extra"]


def test_old_marker_publishes_new_origin_on_earlier_response(roots):
    durable, work = roots
    marker(durable, work)
    relative = "data/jev_cache/fixture.sqlite3"
    cache(durable / relative, request("intern"))
    source = cache(work / relative, request("intern"))
    with source._connect() as db:
        db.execute("UPDATE responses SET created_at='2000-01-01T00:00:00+00:00'")
        db.execute("UPDATE origins SET first_seen_at='2000-01-01T00:00:00+00:00'")
    source.get(request("intern", row="csv:new"), kind="verified_response")
    stage._publish(durable, work)
    with closing(sqlite3.connect(durable / relative)) as db:
        assert db.execute("SELECT count(*) FROM origins").fetchone() == (2,)


def test_periodic_publish_defers_a_held_extraction_lock(roots):
    from decisionlift.core.utils.locking import file_lock

    durable, work = roots
    marker(durable, work)
    relative = "data/jev_cache/fixture.sqlite3"
    original = cache(durable / relative)
    cache(work / relative, request("intern"))
    with file_lock(original.path.with_suffix(".extraction.lock"), timeout=0):
        assert stage._publish(durable, work, periodic=True)["busy_skipped"] == 1
    assert stage._publish(durable, work)["decision_stores"] == 1
    assert original.get(request("intern"), kind="verified_response") == response()


def test_periodic_delta_releases_live_reader_between_batches_and_retries_late_rows(roots, monkeypatch):
    durable, work = roots
    marker(durable, work)
    relative = Path("data/jev_cache/fixture.sqlite3")
    target = cache(durable / relative)
    live = cache(work / relative, request("glide", text="first"))
    live.put(request("glide", text="second"), response(), kind="verified_response")
    late = request("glide", text="after captured high water")
    monkeypatch.setattr(stage, "PUBLICATION_BATCH_ROWS", 1)
    monkeypatch.setattr(stage, "_live_snapshot", lambda *args: pytest.fail("ordinary tick copied whole store"))
    real = sqlite3.connect
    batches = []

    class ConcurrentWriter(sqlite3.Connection):
        def executemany(self, sql, rows):
            if sql.startswith("INSERT INTO responses VALUES"):
                batches.append(len(rows))
                if len(batches) == 1:
                    # This independent rollback-mode connection must commit while
                    # publication is still writing its first local response batch.
                    with closing(real(live.path, timeout=0)) as writer, writer:
                        assert writer.execute("PRAGMA journal_mode").fetchone() == ("delete",)
                        writer.execute("BEGIN EXCLUSIVE")
                        writer.execute("INSERT INTO responses VALUES (?,?,?,?,?,?)", (
                            late.cache_key, "verified_response", late.payload_json, late.settings_json,
                            json.dumps(response()), "2099-01-01T00:00:00+00:00"))
                        live._trace(writer, late, "verified_response")
            return super().executemany(sql, rows)

    def connect(path, *args, **kwargs):
        if isinstance(path, Path) and path.parent.name.startswith(".delta-"):
            kwargs["factory"] = ConcurrentWriter
        return real(path, *args, **kwargs)

    monkeypatch.setattr(sqlite3, "connect", connect)
    assert stage._publish(durable, work, periodic=True)["decision_stores"] == 1
    assert batches == [1, 1]
    assert target.get(late, kind="verified_response") is None
    info = live.path.stat()
    key = (str(target.path), str(live.path), info.st_dev, info.st_ino)
    assert stage._PUBLISHED_ROWIDS[key]["responses"] == 2
    # A busy live writer defers just this checkpoint, keeping the successful marks.
    with closing(real(live.path, timeout=0)) as writer:
        writer.execute("BEGIN EXCLUSIVE")
        assert stage._publish(durable, work, periodic=True)["busy_skipped"] == 1
    assert stage._PUBLISHED_ROWIDS[key]["responses"] == 2
    assert stage._publish(durable, work)["decision_stores"] == 1
    assert target.get(late, kind="verified_response") == response()
    assert stage._PUBLISHED_ROWIDS[key]["origins"] == 3
    stage._publish(durable, work)
    with closing(real(target.path)) as db:
        assert {key for key, in db.execute("SELECT request_key FROM responses")} == {
            request().cache_key, request("glide", text="first").cache_key,
            request("glide", text="second").cache_key, late.cache_key,
        }


def test_mutable_ledger_snapshot_releases_reader_and_restarts_after_concurrent_commit(roots, monkeypatch):
    durable, work = roots
    marker(durable, work)
    relative = Path("data/jev_cache/fixture.sqlite3")
    target = cache(durable / relative)
    live = cache(work / relative)
    entry = request("glide")
    live.put(entry, {**response(), "padding": "x" * 2**20}, kind="verified_response")
    with live._connect() as db:
        db.execute("CREATE TABLE extraction_jobs (request_key TEXT PRIMARY KEY, status TEXT)")
        db.execute("INSERT INTO extraction_jobs VALUES ('job', 'running')")
    info = live.path.stat()
    key = (str(target.path), str(live.path), info.st_dev, info.st_ino)
    with monkeypatch.context() as budget:
        budget.setattr(stage, "PERIODIC_BACKUP_SECONDS", 0)
        assert stage._publish(durable, work, periodic=True)["busy_skipped"] == 1
    assert key not in stage._PUBLISHED_ROWIDS
    assert target.get(entry, kind="verified_response") is None
    real = stage.snapshot
    steps = []

    def snapshot(source, destination, *, progress=None):
        if source != live.path:
            return real(source, destination, progress=progress)

        def write_between_pages(status, remaining, total):
            if remaining and not steps:
                with closing(sqlite3.connect(live.path, timeout=0)) as writer, writer:
                    writer.execute("BEGIN EXCLUSIVE")
                    writer.execute("UPDATE extraction_jobs SET status='completed'")
            steps.append(remaining)
            progress(status, remaining, total)

        return real(source, destination, progress=write_between_pages)

    monkeypatch.setattr(stage, "snapshot", snapshot)
    assert stage._publish(durable, work, periodic=True)["decision_stores"] == 1
    assert len(steps) > 1 and steps[0] > 0 and steps[-1] == 0
    with closing(sqlite3.connect(target.path)) as db:
        payload, = db.execute("SELECT record_json FROM imported_extraction_records "
                              "WHERE table_name='extraction_jobs'").fetchone()
        assert json.loads(payload)["status"] == "completed"
    assert target.get(entry, kind="verified_response")["padding"] == "x" * 2**20


def test_periodic_batch_waits_for_a_short_exclusive_writer(roots, monkeypatch):
    durable, work = roots
    marker(durable, work)
    relative = Path("data/jev_cache/fixture.sqlite3")
    target = cache(durable / relative)
    entry = request("glide", text="brief exclusive commit")
    live = cache(work / relative, entry)
    real = sqlite3.connect
    with closing(real(live.path, check_same_thread=False)) as writer:
        unblock = Timer(0.1, writer.commit)

        class Reader(sqlite3.Connection):
            def execute(self, sql, *args):
                if sql.startswith("SELECT * FROM responses WHERE rowid"):
                    assert 0 < self.execute("PRAGMA busy_timeout").fetchone()[0] <= 2000
                    # Keep this lock across the start of the real source query.
                    writer.execute("BEGIN EXCLUSIVE")
                    unblock.start()
                return super().execute(sql, *args)

        def connect(path, *args, **kwargs):
            if path == live.path.resolve().as_uri() + "?mode=ro":
                kwargs["factory"] = Reader
            return real(path, *args, **kwargs)

        monkeypatch.setattr(sqlite3, "connect", connect)
        try:
            assert stage._publish(durable, work, periodic=True)["decision_stores"] == 1
        finally:
            if unblock.ident is not None:
                unblock.join()
    assert target.get(entry, kind="verified_response") == response()


def test_publication_marks_belong_to_the_actual_source_file(roots):
    durable, first_work = roots
    second_work = first_work.parents[1] / "glide" / "DecisionLift"
    relative = Path("data/jev_cache/fixture.sqlite3")
    marker(durable, first_work)
    marker(durable, second_work)
    first_request, second_request = request("intern"), request("glide")
    first = cache(first_work / relative, first_request)
    cache(second_work / relative, second_request)
    assert stage._publish(durable, first_work, periodic=True)["decision_stores"] == 1
    info = first.path.stat()
    assert stage._PUBLISHED_ROWIDS[
        (str(durable / relative), str(first.path), info.st_dev, info.st_ino)
    ]["responses"] == 1
    assert stage._publish(durable, second_work, periodic=True)["decision_stores"] == 1
    with closing(sqlite3.connect(durable / relative)) as db:
        assert {key for key, in db.execute("SELECT request_key FROM responses")} == {
            first_request.cache_key, second_request.cache_key,
        }


def test_incremental_warm_reads_only_durable_rows_added_since_the_previous_warm(roots):
    durable, work = roots
    source = cache(durable / "data/jev_cache/fixture.sqlite3", request("intern"))
    rowids = {}
    first = work / "first.sqlite3"
    first.parent.mkdir(parents=True, exist_ok=True)
    stage._provider_cache(source.path, first, "intern", rowids=rowids)
    assert rowids["responses"] == stage._store_rowids(source.path)["responses"]
    source.put(request("intern", text="later"), response(), kind="verified_response")
    source.put(request("jev", text="other model"), response(), kind="verified_response")
    second = work / "second.sqlite3"
    stage._provider_cache(source.path, second, "intern", after=rowids)
    with closing(sqlite3.connect(second)) as db:
        keys = [json.loads(r[0]) for r in db.execute("SELECT payload_json FROM responses")]
    assert len(keys) == 1  # Only the later row of this provider.


def test_provider_size_reserves_utf8_bytes_and_covers_filtered_sqlite(roots):
    from decisionlift.platform.vsc.scratch_capacity import provider_cache_bound

    durable, work = roots
    bounds = []
    for number, char in enumerate(("x", "😀")):
        source = cache(durable / f"source_{number}.sqlite3", request("intern", text=char * 160_000))
        # A different provider must not determine this provider's scratch reserve.
        source.put(request("jev", text="unrelated" * 3_000_000), response(), kind="verified_response")
        destination = work / f"filtered_{number}.sqlite3"
        destination.parent.mkdir(parents=True, exist_ok=True)
        stage._provider_cache(source.path, destination, "intern")
        estimate = provider_cache_bound(source.path, "intern")
        assert destination.stat().st_size <= estimate < source.path.stat().st_size
        bounds.append(estimate)
    assert bounds[1] > bounds[0]  # Equal character counts have different UTF-8 storage costs.


def test_provider_capacity_waits_for_publisher_before_opening_database(roots, monkeypatch):
    from concurrent.futures import ThreadPoolExecutor
    from threading import Event

    from decisionlift.core.utils.locking import file_lock
    from decisionlift.platform.vsc import scratch_capacity

    durable, _ = roots
    source = cache(durable / "data/jev_cache/fixture.sqlite3", request("intern"))
    entered, reading = Event(), Event()
    original = scratch_capacity._provider_cache_bound_locked

    def checked(*args):
        reading.set()
        return original(*args)

    def estimate():
        entered.set()
        return scratch_capacity.provider_cache_bound(source.path, "intern")

    monkeypatch.setattr(scratch_capacity, "_provider_cache_bound_locked", checked)
    with ThreadPoolExecutor(max_workers=1) as pool:
        with file_lock(source.path.with_suffix(".extraction.lock")), closing(sqlite3.connect(source.path)) as db:
            db.execute("BEGIN EXCLUSIVE")
            future = pool.submit(estimate)
            assert entered.wait(5)
            assert not reading.wait(.2)
            db.rollback()
        assert future.result(timeout=10) > 0
    assert reading.is_set()


def test_provider_warm_cache_waits_for_publisher_before_reading_identity(roots, monkeypatch):
    from concurrent.futures import ThreadPoolExecutor
    from threading import Event

    from decisionlift.core.utils.locking import file_lock

    durable, work = roots
    marker(durable, work)
    source = cache(durable / "data/jev_cache/fixture.sqlite3", request("intern"))
    entered, reading = Event(), Event()
    original = stage._provider_cache_locked

    def checked(*args):
        reading.set()
        return original(*args)

    def warm():
        entered.set()
        return stage._provider_cache(source.path, work / "warm.sqlite3", "intern")

    monkeypatch.setattr(stage, "_provider_cache_locked", checked)
    with ThreadPoolExecutor(max_workers=1) as pool:
        with file_lock(source.path.with_suffix(".extraction.lock")), closing(sqlite3.connect(source.path)) as db:
            db.execute("BEGIN EXCLUSIVE")
            future = pool.submit(warm)
            assert entered.wait(5)
            assert not reading.wait(.2)  # It must not even open the live source yet.
            db.rollback()
        result = future.result(timeout=10)
    assert reading.is_set()
    assert cache(result).get(request("intern"), kind="verified_response") == response()


def test_publication_discards_each_store_snapshot_before_starting_the_next(roots, monkeypatch):
    durable, work = roots
    marker(durable, work)
    for name in ("one", "two"):
        cache(work / "data/jev_cache" / (name + ".sqlite3"))
    real = stage._merge_decision_delta

    def bounded(*args):
        assert not list(work.glob(".delta-*")) and not list(work.glob(".publish-*"))
        return real(*args)

    monkeypatch.setattr(stage, "_merge_decision_delta", bounded)
    assert stage.publish("intern")["decision_stores"] == 2


def test_wice_publication_merges_on_node_local_disk_not_cross_mounted_gpfs(roots, monkeypatch, tmp_path):
    durable, work = roots
    marker(durable, work)
    source = cache(work / "data/jev_cache/fixture.sqlite3", request("intern"))
    local = tmp_path / "node-local"
    local.mkdir()
    monkeypatch.setenv("SLURM_CLUSTER_NAME", "wice")
    monkeypatch.setenv("SLURM_JOB_ID", "cpu-fixture")
    monkeypatch.setenv("SLURM_TMPDIR", str(local))
    real = stage.merge_cache

    def node_merge(incoming, destination, **kwargs):
        assert incoming.is_relative_to(local) and destination.is_relative_to(local)
        return real(incoming, destination, **kwargs)

    monkeypatch.setattr(stage, "merge_cache", node_merge)
    assert stage.publish("intern")["decision_stores"] == 1
    assert cache(durable / "data/jev_cache/fixture.sqlite3").get(
        request("intern"), kind="verified_response") == response()
    assert source.path.is_file() and not list(local.iterdir())


def test_mindwell_publication_uses_native_scratch_when_node_disk_cannot_hold_union(roots, monkeypatch, tmp_path):
    durable, work = roots
    marker(durable, work)
    source = cache(work / "data/jev_cache/fixture.sqlite3", request("intern"))
    local = tmp_path / "node-local"
    local.mkdir()
    fallback = work.parents[2] / "decisionlift-transfers" / "publication-temporary"
    monkeypatch.setenv("SLURM_CLUSTER_NAME", "mindwell")
    monkeypatch.setenv("SLURM_JOB_ID", "4242")
    monkeypatch.setenv("VSC_SCRATCH_NODE", str(local))
    # The shared node disk is nearly full; native scratch has room.
    monkeypatch.setattr(stage.shutil, "disk_usage", lambda p: SimpleNamespace(
        free=1024 if Path(p).is_relative_to(local) else 10**15))
    real = stage.merge_cache

    def scratch_merge(incoming, destination, **kwargs):
        assert incoming.is_relative_to(fallback / "4242") and destination.is_relative_to(fallback / "4242")
        return real(incoming, destination, **kwargs)

    monkeypatch.setattr(stage, "merge_cache", scratch_merge)
    assert stage.publish("intern")["decision_stores"] == 1
    assert cache(durable / "data/jev_cache/fixture.sqlite3").get(
        request("intern"), kind="verified_response") == response()
    # This job's directory is removed after publication; scratch stays clear.
    assert source.path.is_file() and not list(fallback.iterdir()) and not list(local.iterdir())


def test_publication_readback_retries_on_scratch_after_node_disk_fills(roots, monkeypatch, tmp_path):
    durable, work = roots
    marker(durable, work)
    source = cache(work / "data/jev_cache/fixture.sqlite3", request("intern"))
    local = tmp_path / "node-local"
    local.mkdir()
    monkeypatch.setenv("SLURM_CLUSTER_NAME", "mindwell")
    monkeypatch.setenv("SLURM_JOB_ID", "4242")
    monkeypatch.setenv("VSC_SCRATCH_NODE", str(local))
    real_snapshot = stage.snapshot
    readbacks = []

    def snapshot(source_path, destination):
        if destination.name == "published_readback.sqlite3":
            readbacks.append(destination)
            if destination.is_relative_to(local):
                error = sqlite3.OperationalError("database or disk is full")
                error.sqlite_errorcode = sqlite3.SQLITE_FULL
                raise error
        return real_snapshot(source_path, destination)

    monkeypatch.setattr(stage, "snapshot", snapshot)
    assert stage.publish("intern")["decision_stores"] == 1
    fallback = work.parents[2] / "decisionlift-transfers" / "publication-temporary"
    first, second = readbacks
    assert first.is_relative_to(local) and second.is_relative_to(fallback / "4242")
    assert cache(durable / "data/jev_cache/fixture.sqlite3").get(
        request("intern"), kind="verified_response") == response()
    assert source.path.is_file() and not list(fallback.iterdir()) and not list(local.iterdir())


def test_copy_snapshots_committed_wal_without_copying_open_journal(tmp_path):
    source = tmp_path / "source.sqlite3"
    with sqlite3.connect(source) as db:
        db.execute("PRAGMA journal_mode=WAL")
        db.execute("CREATE TABLE x (value)")
        db.execute("INSERT INTO x VALUES ('committed')")
        db.commit()
        target = tmp_path / "native/copy.sqlite3"
        stage._copy(source, target)
        with sqlite3.connect(target) as copied:
            assert copied.execute("SELECT * FROM x").fetchall() == [("committed",)]


def test_immutable_prepared_inputs_preserve_exact_audited_bytes(tmp_path):
    source = tmp_path / "source.sqlite3"
    with sqlite3.connect(source) as db:
        db.execute("CREATE TABLE x (value)")
        db.execute("INSERT INTO x VALUES ('committed')")
        db.commit()
    db.close()
    destination = tmp_path / "native/input.sqlite3"
    stage._copy(source, destination, snapshot_sqlite=False)
    assert file_sha256(source) == file_sha256(destination)


def test_publisher_lockfiles_are_immutable_assets_not_runtime_locks(tmp_path):
    folder = tmp_path / "model"
    folder.mkdir()
    (folder / "uv.lock").write_text("pinned dependency lock")
    (folder / "model.safetensors").write_bytes(b"weights")
    (folder / ".cache").mkdir()
    (folder / ".cache/download.lock").write_text("transient")
    assert {p.name for p in stage._regular_files(folder, immutable_assets=True)} == {
        "uv.lock",
        "model.safetensors",
    }
    assert {p.name for p in stage._regular_files(folder)} == {"model.safetensors"}


def test_runtime_paths_cannot_escape_or_select_other_projects(roots):
    with pytest.raises(ValueError, match="Unknown runtime"):
        stage.roots("../CreditPFN")
    durable, work = roots
    assert work.parent.name == "intern"
    assert work.name == durable.name == "DecisionLift"


def test_wrong_publication_destination_refused(roots):
    durable, work = roots
    marker(durable / "wrong", work)
    with pytest.raises(ValueError, match="destination"):
        stage.publish("intern")


def test_restage_cannot_publish_to_a_different_durable_root(roots):
    durable, work = roots
    marker(durable / "wrong", work)
    source = cache(work / "data/jev_cache/fixture.sqlite3", request("intern"))
    before = file_sha256(source.path)
    with pytest.raises(ValueError, match="publication destination"):
        stage.stage("intern")
    assert file_sha256(source.path) == before
    assert not (durable / "data/jev_cache/fixture.sqlite3").exists()


@pytest.mark.parametrize("action", ["run", "publish"])
def test_runtime_marker_is_checked_after_admitting_workspace_lease(roots, monkeypatch, action):
    from contextlib import contextmanager

    durable, work = roots
    marker(durable, work)
    monkeypatch.setenv("DECISIONLIFT_STAGING_ROOT", str(work.parent))

    @contextmanager
    def changed_before_lock(*args, **kwargs):
        marker(durable / "changed", work)
        yield

    monkeypatch.setattr(stage, "workspace_lease", changed_before_lock)
    with pytest.raises(ValueError, match="identity|destination"):
        if action == "run":
            stage.run("intern", ["must-not-execute"])
        else:
            stage.publish("intern")


def test_stage_requires_blackwell_and_retains_original_queue(roots, monkeypatch):
    durable, work = roots
    monkeypatch.setenv("DECISIONLIFT_RUNTIME_PROFILE", "legacy-cu126")
    with pytest.raises(ValueError, match="blackwell"):
        stage.stage("intern")
    assert not work.exists()


def test_gpu_failure_still_publishes_and_leaves_working_set(roots, monkeypatch):
    import sys

    durable, work = roots
    marker(durable, work)
    source = cache(work / "data/jev_cache/fixture.sqlite3", request("intern"))
    monkeypatch.setenv("DECISIONLIFT_STAGING_ROOT", str(work.parent))
    assert stage.run("intern", [sys.executable, "-c", "raise SystemExit(7)"]) == 7
    assert source.path.is_file()
    assert (durable / "data/jev_cache/fixture.sqlite3").is_file()


def test_symlink_root_rejected(tmp_path):
    outside, linked = tmp_path / "other", tmp_path / "linked"
    outside.mkdir()
    (outside / "sensitive.txt").write_text("private")
    try:
        linked.symlink_to(outside, target_is_directory=True)
    except OSError:
        pytest.skip("Local account cannot create directory links")
    with pytest.raises(ValueError, match="Linked"):
        list(stage._regular_files(linked))


def test_derived_workspace_link_is_rejected_before_marker_or_lock_writes(roots):
    _, work = roots
    outside = work.parents[3] / "outside"
    outside.mkdir()
    work.parent.mkdir(parents=True)
    try:
        work.symlink_to(outside, target_is_directory=True)
    except OSError:
        pytest.skip("Local account cannot create directory links")
    with pytest.raises(ValueError, match="Linked"):
        stage.roots("intern")
    assert list(outside.iterdir()) == []


def test_cpu_staging_includes_tokenizers_and_adapter_base(roots, monkeypatch):
    from decisionlift.features.extraction import checkpoints
    from decisionlift.platform.vsc import containers

    durable, _ = roots
    source = durable / "data/decision_inputs/fixture.sqlite3"
    source.parent.mkdir(parents=True)
    with sqlite3.connect(source) as db:
        db.execute("CREATE TABLE inputs (id)")
    for name in ("nimble", "nimble_base"):
        model = durable / "checkpoints/decision_models" / name
        model.mkdir(parents=True)
        (model / "model.safetensors").write_bytes(b"fixture")
    tokenizer = durable / "checkpoints/tokenizers/nimble"
    tokenizer.mkdir(parents=True)
    (tokenizer / "tokenizer.json").write_text("{}")
    image = durable / "containers/blackwell-cu130/nimble"
    image.mkdir(parents=True)
    (image / "_JEVPFN_CONTAINER.json").write_text("{}")
    monkeypatch.setattr(containers, "relocate", lambda *args: None)
    observed = []
    monkeypatch.setattr(
        checkpoints, "verify_checkpoint", lambda p: observed.append(paths.tokenizer_dir(p))
    )
    result = stage.stage("nimble")
    work = Path(result["working_root"])
    assert (work / "checkpoints/decision_models/nimble_base/model.safetensors").exists()
    assert observed == [work / "checkpoints/tokenizers/nimble"]
    assert result["scratch_is_backup"] is False


def test_restage_unions_active_dataset_db_on_native_root_and_preserves_its_queue(
    roots, monkeypatch
):
    from decisionlift.features.extraction import checkpoints
    from decisionlift.platform.vsc import containers

    durable, work = roots
    source = durable / "data/decision_inputs/fixture.sqlite3"
    source.parent.mkdir(parents=True)
    with sqlite3.connect(source) as db:
        db.execute("CREATE TABLE inputs (id)")
    image = durable / "containers/blackwell-cu130/intern"
    image.mkdir(parents=True)
    (image / "_JEVPFN_CONTAINER.json").write_text("{}")
    monkeypatch.setattr(containers, "relocate", lambda *args: None)
    monkeypatch.setattr(checkpoints, "verify_checkpoint", lambda *args: None)
    monkeypatch.setenv("DECISIONLIFT_STAGING_ROOT", str(durable.parent))
    original = cache(durable / "data/jev_cache/fixture.sqlite3")
    backup = durable / "data/jev_cache/merge_backups/historical.sqlite3"
    backup.parent.mkdir()
    backup.write_bytes(b"Never stage this backup")
    stage.stage("intern")
    active = cache(work / "data/jev_cache/fixture.sqlite3", request("intern"))
    with active._connect() as db:
        db.execute("CREATE TABLE extraction_policy (id INTEGER PRIMARY KEY, settings_json TEXT)")
        db.execute("INSERT INTO extraction_policy VALUES (1, ?)", ('{"budget": 17}',))
    original.put(request("liquid"), response(), kind="verified_response")
    stage.stage("intern")
    assert active.get(request("intern"), kind="verified_response") == response()
    for provider in ("jev", "liquid"):
        assert active.get(request(provider), kind="verified_response") is None
        assert original.get(request(provider), kind="verified_response") == response()
    with active._connect() as db:
        assert json.loads(
            db.execute("SELECT settings_json FROM extraction_policy").fetchone()[0]
        ) == {"budget": 17}
    assert not (work / "data/jev_cache/merge_backups").exists()
    assert sorted(p.name for p in backup.parent.iterdir()) == ["historical.sqlite3"]


@pytest.mark.parametrize(
    "phase", ["0", "B1", "B2", "B3", "B4", "B6", "B5"]
)
def test_fresh_predictor_workspace_reuses_durable_folds_and_unions_later_results(
    roots, monkeypatch, tmp_path, phase
):
    from types import SimpleNamespace

    import numpy as np
    import pandas as pd

    from decisionlift.core.metadata import LoadedDataset, extract_metadata
    from decisionlift.evaluations.common.predictions import database, read_predictions, recipes
    from decisionlift.evaluations.common.protocol import evaluate_cv, shared_splits
    from decisionlift.platform.vsc import containers

    durable, _ = roots
    monkeypatch.setattr(stage, "roots", lambda runtime: (durable, roots[1].parent.parent / runtime / "DecisionLift"))
    # Real source/config paths, isolated DATA/PROJECT output paths.
    monkeypatch.setattr(paths, "REPO_ROOT", Path(stage.__file__).resolve().parents[3])
    monkeypatch.setenv("VSC_DATA", str(tmp_path / "data"))
    source = durable / "data/decision_inputs/fixture.sqlite3"
    source.parent.mkdir(parents=True)
    with sqlite3.connect(source) as db:
        db.execute("CREATE TABLE inputs (id)")
    image = durable / "containers/blackwell-cu130/linear"
    image.mkdir(parents=True)
    (image / containers.MARKER).write_text("{}")
    monkeypatch.setattr(containers, "relocate", lambda *args: None)

    frame = pd.DataFrame({"text": ["sample"] * 20, "x": np.arange(20.0), "y": np.arange(20.0)})
    official = {"target": "y", "task_type": "reg"}
    metadata = extract_metadata(
        frame, official, dataset_id="fixture", dataset_name="Fixture", text_columns=["text"]
    )
    dataset = LoadedDataset(frame, metadata, official, {"data_identity": "fixed"}, [])
    matrix = frame[["x"]].set_axis([f"csv:{i}" for i in range(20)])
    options = dict(
        specification=shared_splits(dataset),
        model_id="linear",
        checkpoint_id="synthetic",
        feature_set="non_text",
        allow_model_runs=True,
        estimator_settings={},
        feature_artifact_ids=[],
        phase=phase,
    )

    def factory():
        return SimpleNamespace(fit=lambda x, y: None, predict=lambda x: x.x.to_numpy() + 0.1)

    def no_refit():
        pytest.fail("A durable completed fold must be reused, not fitted again")

    # The first workspace has no durable prediction database to warm from.
    with monkeypatch.context() as initial:
        initial.setattr(stage, "roots", lambda runtime: (durable, tmp_path / "initial" / "DecisionLift"))
        cold = Path(stage.stage("linear")["working_root"])
        with stage.staging_environment(cold):
            assert not database("fixture", phase).exists()
            original = evaluate_cv(dataset, matrix, factory, fold_numbers=[0], **options)
        with stage.staging_environment(durable):
            assert not database("fixture", phase).exists()
        stage._publish(durable, cold, periodic=True, dataset_id="fixture")
    work = Path(stage.stage("linear")["working_root"])
    with stage.staging_environment(work):
        reused = evaluate_cv(dataset, matrix, no_refit, fold_numbers=[0], **options)
        assert reused[0].database.is_relative_to(work)
        assert paths.results_dir("splits", phase=phase).is_relative_to(work)
        assert paths.results_dir("cv_locks", phase=phase).is_relative_to(work)
        if phase == "B6":
            assert paths.results_dir("group_b", phase=phase).is_relative_to(durable)
        assert [r.key for r in reused] == [r.key for r in original]
        meta = json.loads(reused[0].read_text())["metadata"]
        assert (meta["data_identity"], meta["split_id"], meta["checkpoint_id"], meta["prediction_role"]) == (
            "fixed", options["specification"]["split_id"], "synthetic", "outer_test"
        )
        pd.testing.assert_frame_equal(read_predictions(original[0]), read_predictions(reused[0]))
        new = evaluate_cv(dataset, matrix, factory, fold_numbers=[1], **options)
    with stage.staging_environment(durable):
        assert {recipe["outer_fold"] for recipe in recipes(phase)} == {0}
    for _ in range(2):
        stage._publish(durable, work, periodic=True, dataset_id="fixture")
    # Another completed durable fold must be unioned, not replace scratch progress.
    with stage.staging_environment(durable):
        published = evaluate_cv(dataset, matrix, no_refit, fold_numbers=[1], **options)
        assert published[0].key == new[0].key
        pd.testing.assert_frame_equal(read_predictions(new[0]), read_predictions(published[0]))
        evaluate_cv(dataset, matrix, factory, fold_numbers=[2], **options)
    stage.stage("linear")
    with stage.staging_environment(work):
        evaluate_cv(dataset, matrix, no_refit, fold_numbers=[0, 1, 2], **options)
    stage.publish("linear")
    with stage.staging_environment(durable):
        assert len(list(recipes(phase))) == 3
    assert len(list((work / "output").glob("**/results/evaluation/*.sqlite3"))) == 1


def test_native_gpfs_predictor_stage_omits_durable_representation_inputs(roots, monkeypatch):
    durable, _ = roots
    monkeypatch.setattr(paths, "native_gpfs_project", lambda root: True)
    monkeypatch.setenv("DECISIONLIFT_SHARED_IMMUTABLES", "1")
    monkeypatch.setattr(paths, "REPO_ROOT", Path(stage.__file__).resolve().parents[3])
    (durable / "data/decision_inputs").mkdir(parents=True)
    inputs = [
        "data/jev_cache/dataset.sqlite3",
        "data/text_embeddings/dataset.sqlite3",
        "output/5. experiment_2/results/pca/e5_small_v2/dataset.sqlite3",
    ]
    for relative in inputs:
        source = durable / relative
        source.parent.mkdir(parents=True)
        source.write_bytes(b"unused by staging")
    result = stage.stage("linear")
    work = Path(result["working_root"])
    assert not set(inputs) & json.loads((work / stage.MARKER).read_text())["files"].keys()
    assert all(not (work / name).exists() for name in inputs)


def test_interrupted_publication_resumes_verified_dataset_and_preserves_new_rows(roots, monkeypatch):
    durable, work = roots
    marker(durable, work)
    first = cache(work / "data/jev_cache/one.sqlite3", request("intern"))
    cache(work / "data/jev_cache/two.sqlite3", request("intern"))
    original = stage._merge_decision_delta
    calls = []

    def interrupt(*args):
        calls.append(args[1].name)
        if args[1].name == "two.sqlite3":
            raise TimeoutError("fixture timeout")
        return original(*args)

    monkeypatch.setattr(stage, "_merge_decision_delta", interrupt)
    with pytest.raises(TimeoutError, match="fixture timeout"):
        stage._publish(durable, work, resume=True)
    assert calls == ["one.sqlite3", "two.sqlite3"]

    def record(*args):
        calls.append(args[1].name)
        return original(*args)

    monkeypatch.setattr(stage, "_merge_decision_delta", record)
    calls.clear()
    assert stage._publish(durable, work, resume=True)["decision_stores"] == 2
    assert calls == ["two.sqlite3"]
    new = request("intern", text="later response")
    first.put(new, response(), kind="verified_response")
    calls.clear()
    assert stage._publish(durable, work, resume=True)["decision_stores"] == 2
    assert calls == ["one.sqlite3"]
    with closing(sqlite3.connect(durable / "data/jev_cache/one.sqlite3")) as db:
        assert db.execute("SELECT COUNT(*) FROM responses").fetchone() == (2,)


def test_unchanged_union_avoids_rewriting_durable_database(roots):
    durable, work = roots
    marker(durable, work)
    target = durable / "data/jev_cache/fixture.sqlite3"
    cache(target)
    cache(work / "data/jev_cache/fixture.sqlite3")
    before = stage._closed_db_identity(target)
    assert stage._publish(durable, work, resume=True)["decision_stores"] == 1
    assert stage._closed_db_identity(target) == before

def test_scoped_stage_filters_completed_stores_before_capacity_check(roots, monkeypatch):
    from decisionlift.features.extraction import checkpoints
    from decisionlift.platform.vsc import containers, scratch_capacity
    durable, work = roots
    for dataset in ('fixture', 'finished'):
        source = durable / 'data/decision_inputs' / (dataset + '.sqlite3')
        source.parent.mkdir(parents=True, exist_ok=True)
        with sqlite3.connect(source) as db:
            db.execute('CREATE TABLE inputs (id)')
        cache(durable / 'data/jev_cache' / (dataset + '.sqlite3'), request('intern'))
    before = file_sha256(durable / 'data/jev_cache/finished.sqlite3')
    image = durable / 'containers/blackwell-cu130/intern'
    image.mkdir(parents=True)
    (image / '_JEVPFN_CONTAINER.json').write_text('{}')
    monkeypatch.setattr(containers, 'relocate', lambda *a: None)
    monkeypatch.setattr(checkpoints, 'verify_checkpoint', lambda *a: None)
    observed = []
    monkeypatch.setattr(scratch_capacity, 'check_capacity', lambda work, candidates, *a, **k:
                        observed.extend(p.as_posix() for p in candidates))
    result = stage.stage('intern', datasets=['fixture'])
    assert result['datasets'] == ['fixture']
    assert 'data/jev_cache/fixture.sqlite3' in observed
    assert 'data/jev_cache/finished.sqlite3' not in observed
    assert not (work / 'data/jev_cache/finished.sqlite3').exists()
    assert file_sha256(durable / 'data/jev_cache/finished.sqlite3') == before
    assert cache(work / 'data/jev_cache/fixture.sqlite3').get(request('intern'), kind='verified_response') == response()
    with pytest.raises(ValueError, match='distinct prepared'):
        stage.stage('intern', datasets=['unknown'])


def test_scoped_workspace_rejects_unstaged_dataset_before_child(roots, monkeypatch):
    durable, work = roots
    marker(durable, work)
    body = json.loads((work / stage.MARKER).read_text())
    body['datasets'] = ['fixture']
    (work / stage.MARKER).write_text(json.dumps(body))
    monkeypatch.setenv('DECISIONLIFT_STAGING_ROOT', str(work.parent))
    monkeypatch.setenv('DECISIONLIFT_PUBLISH_DATASET', 'finished')
    with pytest.raises(ValueError, match='outside the staged'):
        stage.run('intern', ['never-start-this'])


def test_new_benchmark_phases_are_restored_into_fresh_workspaces():
    """B3 refits, B6 and B5 fold stores are resume inputs like the original arms."""
    import inspect

    from decisionlift.platform.vsc import scratch_stage

    source = inspect.getsource(scratch_stage.stage)
    for phase in ("B6", "B5"):
        assert f'"{phase}"' in source
