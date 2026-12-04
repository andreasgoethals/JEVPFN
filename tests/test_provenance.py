"""Run identities come from declared config versions, never from source paths or checksums."""

import importlib.util
import shutil
import subprocess
from pathlib import Path

import pandas as pd
import pytest

from decisionlift.core import provenance
from decisionlift.core.utils import paths
from decisionlift.core.utils.config import load_yaml
from study import legacy_identity

GIT = shutil.which("git")


def test_run_identity_holds_declared_versions_commit_and_dirty_flag():
    run = provenance.run_identity("B1", "B1/protocol", "B1/models", "A2/meaning_swap", "feature_creation")
    assert set(run) == {"versions", "commit", "dirty"}
    assert run["versions"] == {"B1": 1, "B1/protocol": 1, "B1/models": 1, "A2/meaning_swap": 1,
                               "feature_creation": 1}
    assert run["commit"] is None or len(run["commit"]) == 40
    assert run["dirty"] in (None, True, False)
    assert provenance.version_label("A2", "A2/meaning_swap") == "A2=1,A2/meaning_swap=1"


def test_every_experiment_and_identity_stage_starts_at_version_one():
    for name in ("A0", "A1", "A2", "A3", "B0", "B1", "B2", "B3", "B4", "B5", "B6", "audit",
                 "feature_creation", "feature_creation/text_embeddings", "synthesis/analysis",
                 "A1/response_bias", "A2/meaning_swap", "B1/protocol"):
        assert provenance.config_version(name) == 1


def test_sections_inherit_the_file_version_and_unversioned_configs_are_refused(monkeypatch):
    # B6/text_column_refits and B1/models declare no version of their own.
    assert provenance.config_version("B6/text_column_refits") == provenance.config_version("B6")
    assert provenance.config_version("B1/models") == provenance.config_version("B1")
    with pytest.raises(ValueError, match="declares no integer version"):
        provenance.config_version("jev_smoke")  # A string API version is not a run version.
    with pytest.raises(ValueError, match="declares no integer version"):
        provenance.config_version("question_preparation")


def test_integer_version_is_not_configuration_content():
    # Config content digests stay unchanged when only the run version is bumped.
    assert "version" not in load_yaml("B2")
    assert "version" not in load_yaml("B1/protocol")
    assert load_yaml("jev_smoke")["version"] == "1.14.0"


def test_identity_is_path_independent_but_the_legacy_formula_was_not(tmp_path):
    from decisionlift.features.pca import pca_cache

    source = Path(pca_cache.__file__)
    moved = tmp_path / "elsewhere" / "renamed_pca_cache.py"
    moved.parent.mkdir()
    shutil.copyfile(source, moved)
    spec = importlib.util.spec_from_file_location("renamed_pca_cache", moved)
    copy = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(copy)
    assert copy.implementation_identity() == pca_cache.implementation_identity()
    # The removed path-keyed identity changed when identical source moved.
    original = tmp_path / "a" / "src/example.py"
    relocated = tmp_path / "b" / "decisionlift/evaluations/common/example.py"
    for path in (original, relocated):
        path.parent.mkdir(parents=True)
        path.write_text("x = 1\n", encoding="utf-8")
    assert (legacy_identity.code_identity(["src/example.py"], root=tmp_path / "a")
            != legacy_identity.code_identity(["decisionlift/evaluations/common/example.py"], root=tmp_path / "b"))


def test_a_copied_checkout_has_the_same_versions(tmp_path, monkeypatch):
    names = ("A1", "A2/meaning_swap", "B1/protocol", "B5")
    expected = provenance.versions(*names)
    shutil.copytree(paths.REPO_ROOT / "config", tmp_path / "copy" / "config")
    monkeypatch.setattr(paths, "REPO_ROOT", tmp_path / "copy")
    assert provenance.versions(*names) == expected


def test_version_bump_refuses_resume_of_an_older_record(isolated_output, monkeypatch):
    import json

    from sklearn.dummy import DummyClassifier

    from decisionlift.evaluations.common import protocol
    from decisionlift.evaluations.common.predictions import all_recipes
    from decisionlift.evaluations.common.predictor_contracts import feature_cases, fixtures
    from decisionlift.evaluations.common.records import completed_fold

    data = next(iter(fixtures()))
    _, matrix, _ = next(feature_cases(data, "linear"))
    matrix.attrs["decision_artifact_checksums"] = {}
    fits = []

    def factory():
        fits.append(1)
        return DummyClassifier()

    def evaluate():
        return protocol.evaluate_cv(data, matrix, factory, specification=protocol.shared_splits(data),
                                    model_id="linear", checkpoint_id="test", feature_set="non_text", phase="B0",
                                    allow_model_runs=True, fold_numbers=[1], binary_threshold_policy="fixed_0_5",
                                    estimator_settings={"versions": {"B1": 1}})

    first = evaluate()
    assert len(fits) == 1
    record = json.loads(first[0].read_text(encoding="utf-8"))
    assert record["run"]["versions"] == {"B1/protocol": 1, "B1": 1}
    assert evaluate() and len(fits) == 1  # Same versions: the completed fold is reused.
    declared = provenance.config_version
    monkeypatch.setattr(provenance, "config_version", lambda name: declared(name) + (name == "B1/protocol"))
    bumped = evaluate()
    assert len(fits) == 2  # The older-version record is refused for resume; the fold is refitted.
    assert json.loads(bumped[0].read_text(encoding="utf-8"))["run"]["versions"]["B1/protocol"] == 2
    recipes = {r["protocol_versions"]["B1/protocol"]: r for r in all_recipes("B0")}
    assert set(recipes) == {1, 2}
    # Each recipe reuses only its own record; the old one is kept, never overwritten.
    assert [str(r) for r in completed_fold(recipes[1], "B0")] == [str(r) for r in first]
    assert [str(r) for r in completed_fold(recipes[2], "B0")] == [str(r) for r in bumped]


def test_changed_since_degrades_gracefully(monkeypatch):
    assert provenance.changed_since(None) == "unavailable"
    assert provenance.changed_since([]) == "unavailable"
    assert provenance.changed_since(["abc", None]) == "unavailable"
    assert provenance.changed_since(["0" * 40]) == "unavailable"  # Not in this repository.

    def missing(*args, **kwargs):
        raise FileNotFoundError("git")

    monkeypatch.setattr(subprocess, "run", missing)
    assert provenance.changed_since(["a" * 40]) == "unavailable"


@pytest.mark.skipif(GIT is None, reason="git is not installed")
def test_changed_since_lists_source_files_changed_after_a_commit(tmp_path, monkeypatch):
    repo = tmp_path / "repo"
    (repo / "src").mkdir(parents=True)
    (repo / "notes").mkdir()

    def git(*args):
        return subprocess.run([GIT, "-c", "user.name=test", "-c", "user.email=test@example.invalid",
                               "-c", "commit.gpgsign=false", *args], cwd=repo, check=True,
                              capture_output=True, text=True).stdout.strip()

    git("init", "-q")
    (repo / "src/a.py").write_text("x = 1\n", encoding="utf-8")
    (repo / "notes/n.txt").write_text("n\n", encoding="utf-8")
    git("add", ".")
    git("commit", "-q", "-m", "fixture")
    commit = git("rev-parse", "HEAD")
    monkeypatch.setattr(paths, "REPO_ROOT", repo)
    assert provenance.changed_since([commit]) == []
    (repo / "src/a.py").write_text("x = 2\n", encoding="utf-8")
    (repo / "notes/n.txt").write_text("changed\n", encoding="utf-8")
    assert provenance.changed_since([commit, commit]) == ["src/a.py"]


def test_export_manifest_records_run_and_non_blocking_source_changes(tmp_path):
    from decisionlift.evaluations.common import study_export

    run = provenance.run_identity("B1")
    target = study_export.write_export(tmp_path / "x.zip", {"t": pd.DataFrame({"a": [1]})}, schema="s",
                                       identity="i", origin="test", run=run, commits=[None])
    frames, receipt = study_export.read_export(target, schema="s", tables=("t",), identity="i")
    assert receipt["run"] == run
    assert receipt["source_changes"] == "unavailable"
    assert study_export.input_commits([{"run": run}, {}, "x"]) == [run["commit"], None]


def test_legacy_identities_are_imported_only_by_tests():
    users = [p for p in (paths.REPO_ROOT / "src").rglob("*.py")
             if "legacy_identity" in p.read_text(encoding="utf-8") and p.name != "legacy_identity.py"]
    assert users == []


def test_legacy_sources_name_the_historical_paths_of_the_tag():
    """The removed identity is path-keyed: its source lists must be the pre-restructure paths."""
    tag = subprocess.run([GIT, "rev-parse", "--verify", "-q", "pre-decisionlift^{commit}"], cwd=paths.REPO_ROOT,
                         capture_output=True, text=True, check=False) if GIT else None
    if tag is None or tag.returncode:
        pytest.skip("The pre-decisionlift tag is not available in this checkout")
    for name, files in legacy_identity.OLD_SOURCES.items():
        for file in files:
            found = subprocess.run([GIT, "cat-file", "-e", f"pre-decisionlift:{file}"], cwd=paths.REPO_ROOT,
                                   capture_output=True, check=False)
            assert found.returncode == 0, (name, file)
