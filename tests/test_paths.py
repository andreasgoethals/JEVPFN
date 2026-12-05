"""`decisionlift/core/utils/paths.py` — the resolver. Tested because every other module trusts it.

The interesting cases are the ones that only happen on the cluster, so they are forced with
environment variables rather than left untested until a job hits them.
"""

from __future__ import annotations

from pathlib import Path

import pytest

from decisionlift.core.utils import paths


def test_repo_root_is_the_repository() -> None:
    """Resolved from `__file__`, so it is the same from any working directory."""
    assert (paths.REPO_ROOT / "pyproject.toml").is_file()
    assert (paths.REPO_ROOT / "decisionlift" / "core" / "utils" / "paths.py").is_file()


@pytest.mark.real_repository_roots
def test_off_cluster_everything_collapses_into_the_repo(monkeypatch) -> None:
    """No cluster, no overrides: one tree, inside the repository."""
    for var in ("VSC_DATA", "VSC_SCRATCH", "VSC_PROJECT_LUSTRE1", *paths.STAGING_ENV_VARS):
        monkeypatch.delenv(var, raising=False)
    assert paths.on_vsc() is False
    assert paths.outputs_dir() == paths.REPO_ROOT / "output"
    # results/ is a plain subdirectory locally; the tier split is invisible off-cluster.
    assert paths.results_dir() == paths.notebook_cache_dir("exploration", "results")
    assert paths.checkpoints_dir() == paths.REPO_ROOT / "checkpoints"


@pytest.mark.real_repository_roots
def test_on_cluster_output_splits_across_two_tiers(tmp_path, monkeypatch) -> None:
    """Large artifacts stay on PROJECT; compact operational records stay on DATA."""
    monkeypatch.setenv("VSC_DATA", str(tmp_path / "data"))
    monkeypatch.setenv(paths.STAGING_ENV_VARS[0], str(tmp_path / "staging"))

    assert paths.on_vsc() is True
    assert paths.outputs_dir() == tmp_path / "data" / paths.PROJECT_NAME / "output"
    assert (
        paths.results_dir(phase="B1")
        == tmp_path
        / "staging"
        / paths.PROJECT_NAME
        / "output"
        / "B"
        / "B1"
        / "results"
    )
    # Figures and complete reports can be large; only compact records belong on DATA.
    assert paths.logs_dir("B1").is_relative_to(tmp_path / "data")
    assert paths.figures_dir("B/B1").is_relative_to(paths.REPO_ROOT)
    assert paths.reports_dir("B/B1").is_relative_to(paths.REPO_ROOT)
    assert paths.all_results_path().is_relative_to(paths.REPO_ROOT)
    assert paths.captions_path().is_relative_to(paths.REPO_ROOT)
    assert paths.manifests_dir("B1").is_relative_to(tmp_path / "data")


@pytest.mark.real_repository_roots
def test_project_name_is_inserted_only_on_shared_tiers(tmp_path, monkeypatch) -> None:
    """A shared tier needs a `<Project>/` component; the repo root already IS the project. Without
    this the cluster path would be `<Project>/<Project>/output`."""
    monkeypatch.setenv("VSC_DATA", str(tmp_path))
    assert paths.outputs_dir() == tmp_path / paths.PROJECT_NAME / "output"

    monkeypatch.delenv("VSC_DATA")
    monkeypatch.delenv(paths.STAGING_ENV_VARS[0], raising=False)
    assert paths.outputs_dir() == paths.REPO_ROOT / "output"


def test_staging_override_works_off_cluster(tmp_path, monkeypatch) -> None:
    """The override has to work on a laptop — that is where it is used, to keep big files
    off the repository disk, and it is how these tests reach the staging branch at all."""
    monkeypatch.delenv("VSC_DATA", raising=False)
    monkeypatch.setenv(paths.STAGING_ENV_VARS[0], str(tmp_path / "external"))
    assert paths.on_vsc() is False
    assert paths.checkpoints_dir().is_relative_to(tmp_path / "external")


def test_figures_dir_is_per_notebook() -> None:
    root = paths.outputs_dir()
    figures = paths.figures_dir()
    assert figures == root / "figures"  # ONE figures folder, one sub-folder per notebook.
    data = figures / "general" / "1_data_and_questions"
    assert paths.figures_dir("general/1_data_and_questions") == data
    assert paths.figures_dir("some_notebook") == data / "some_notebook"
    assert paths.captions_path() == figures / "CAPTIONS.md"
    assert paths.all_results_path() == root / "All_Results.md"
    assert paths.archive_dir() == root.parent / "archive"
    assert paths.figures_dir(phase="B1") == figures / "B" / "B1"
    assert paths.figures_dir("B1/models") == figures / "B" / "B1" / "models"
    assert paths.notebook_artifacts("B/B1", kind="logs") == root / "B" / "B1" / "logs" / "notebook"
    assert paths.notebook_artifacts("B1", kind="logs") == paths.notebook_artifacts("B/B1", kind="logs")


def test_phase_notebook_ids_keep_output_layout_and_cannot_escape():
    import pytest

    assert paths.figures_dir("feature_creation/03_feature_creation").parts[-3:] == (
        "general", "2_feature_creation", "03_feature_creation")
    assert paths.reports_dir("B2/01_results").name == "_report.txt"
    assert paths.notebook_phase("B2/01_results") == "B2"
    with pytest.raises(ValueError):
        paths.notebook_phase("experiment_2/01_results")  # Earlier phase IDs are not accepted.
    for name in ("../escape", "exploration/../escape", "/escape", "C:/escape", "exploration\\bad"):
        with pytest.raises(ValueError):
            paths.figures_dir(name)


def test_config_path_appends_the_suffix_once() -> None:
    assert paths.config_path("example").name == "example.yaml"
    assert paths.config_path("example.yaml").name == "example.yaml"


def test_numbered_phases_keep_logical_config_ids_and_valid_folder_numbers(monkeypatch):
    import pytest

    assert paths.phase_folder("question_preparation") == "general/1_data_and_questions"
    assert paths.phase_folder("synthesis") == "general/4_synthesis"
    for retired in ("experiment_5", "experiment_6"):
        with pytest.raises(ValueError, match="Unknown research phase"):
            paths.phase_folder(retired)
    assert paths.notebook_phase("question_preparation/01_prepare_questions") == "question_preparation"
    assert paths.config_path("question_preparation") == paths.config_path(
        "question_preparation/question_preparation")
    assert paths.config_path("audit").is_file()
    monkeypatch.setenv("DECISIONLIFT_PHASE", "0")
    assert paths.phase_name() == "0"
    monkeypatch.setenv("DECISIONLIFT_PHASE", "general/0")
    assert paths.phase_name() == "0"
    for old in ("3. experiment_0", "experiment_0"):
        with pytest.raises(ValueError, match="Unknown research phase"):
            paths.phase_name(old)


def test_data_search_paths_look_in_the_repo_first(tmp_path, monkeypatch) -> None:
    """Repo first so a laptop with the data checked out needs no configuration; staging
    second so the same code finds it on the cluster."""
    monkeypatch.setenv(paths.STAGING_ENV_VARS[0], str(tmp_path / "staging"))
    roots = paths.data_search_paths("raw")
    assert roots[0] == paths.REPO_ROOT / "data" / "raw"
    assert len(roots) == 2


def test_resolve_writable_probes_with_a_real_write(tmp_path) -> None:
    """`mkdir(exist_ok=True)` is not enough: a directory can exist and be unwritable."""
    good = tmp_path / "writable"
    assert paths.resolve_writable(good, fallback=tmp_path / "fallback") == good
    assert not (good / ".write_probe").exists()  # the probe cleans up after itself


def test_unavailable_project_storage_never_falls_back_to_personal_data(tmp_path):
    import pytest

    blocked = tmp_path / "file_not_a_dir"
    blocked.write_text("in the way", encoding="utf-8")
    fallback = tmp_path / "fallback"
    with pytest.raises(OSError):
        paths.resolve_writable(blocked, fallback=fallback)
    assert not fallback.exists()


def test_ensure_creates_the_parent_for_a_file_path(tmp_path) -> None:
    target = paths.ensure(tmp_path / "a" / "b" / "thing.csv")
    assert target.parent.is_dir() and not target.exists()
    assert paths.ensure(tmp_path / "c" / "d").is_dir()


def test_describe_reports_every_root() -> None:
    """Logged at job start, so a run records where it actually wrote."""
    info = paths.describe()
    for key in ("project", "on_vsc", "repo_root", "staging_root", "outputs_dir", "results_dir"):
        assert key in info and info[key]


def test_touch_tree_refreshes_access_times(tmp_path) -> None:
    """Scratch is purged on ACCESS time, and `mv`/`rsync -a` do not count as an access."""
    nested = tmp_path / "a" / "b"
    nested.mkdir(parents=True)
    f = nested / "x.txt"
    f.write_text("x", encoding="utf-8")
    import os

    old = 10_000_000
    os.utime(f, (old, old))
    paths.touch_tree(tmp_path)
    assert Path(f).stat().st_atime > old


def test_phases_separate_large_results_and_small_logs(isolated_output):
    assert paths.results_dir(phase="B1").parts[-3:] == ("B", "B1", "results")
    assert "staging" in str(paths.results_dir(phase="B1"))
    assert "vsc_data" in str(paths.logs_dir("0"))
    assert paths.figures_dir("feature_creation/03_feature_creation").parts[-4:] == (
        "figures",
        "general",
        "2_feature_creation",
        "03_feature_creation",
    )
    assert paths.reports_dir("01_data_exploration").parts[-6:] == (
        "general",
        "1_data_and_questions",
        "results",
        "notebook",
        "01_data_exploration",
        "_report.txt",
    )


def test_unapproved_experiment_numbers_are_rejected():
    import pytest

    with pytest.raises(ValueError):
        paths.notebook_phase("experiment_12/comparison")
    with pytest.raises(ValueError):
        paths.results_dir(phase="experiment_12")
    with pytest.raises(ValueError):
        paths.results_dir(phase="../raw")


def test_existing_project_folder_is_not_inserted_twice(tmp_path, monkeypatch):
    monkeypatch.setenv("VSC_DATA", str(tmp_path / "personal"))
    monkeypatch.setenv("DECISIONLIFT_STAGING_ROOT", str(tmp_path / "project" / "DecisionLift"))
    assert paths.checkpoints_dir() == tmp_path / "project" / "DecisionLift" / "checkpoints"
    assert (
        paths.dataset_question_path("sample")
        == tmp_path / "project" / "DecisionLift" / "data" / "decision_inputs" / "sample.sqlite3"
    )
    assert paths.token_audit_dir().is_relative_to(tmp_path / "project" / "DecisionLift" / "output")
    assert paths.logs_dir("0").is_relative_to(
        tmp_path / "personal" / "DecisionLift" / "output"
    )


def test_large_writes_reject_a_project_root_inside_personal_data(tmp_path, monkeypatch):
    import pytest

    monkeypatch.setenv("VSC_DATA", str(tmp_path / "personal"))
    monkeypatch.setenv("DECISIONLIFT_STAGING_ROOT", str(tmp_path / "personal" / "fake_project"))
    with pytest.raises(ValueError, match="personal DATA"):
        paths.require_project_output(paths.token_audit_dir())


def test_windows_extended_alias_preserves_storage_boundaries(isolated_output):
    import os

    import pytest

    if os.name != "nt":
        pytest.skip("Windows extended path aliases require the Windows filesystem")
    target = paths.results_dir("evaluation", "dataset.sqlite3", phase="B1")
    extended = Path("\\\\?\\" + str(target))
    assert paths.require_project_output(extended) == target.resolve()
    # Alias normalization must not allow personal DATA or a sibling of PROJECT.
    for forbidden in [paths.outputs_dir() / "large.sqlite3",
                      paths.staging_root().with_name("staging_sibling") / "large.sqlite3"]:
        with pytest.raises(ValueError, match="Large outputs"):
            paths.require_project_output(Path("\\\\?\\" + str(forbidden)))


def test_non_experiment_outputs_never_create_output_phase_folders(isolated_output):
    assert paths.results_dir(phase="exploration").is_relative_to(paths.notebook_cache_dir())
    assert paths.results_dir(phase="feature_creation").is_relative_to(paths.notebook_cache_dir())
    # Preparation folders get no report index; experiment folders index the one report.
    assert paths.report_index_path("exploration") is None
    assert paths.report_index_path("feature_creation") is None
    assert paths.report_index_path("0") == (
        paths.notebook_outputs_dir() / "general/0" / "manifests" / "reports.json")
    assert paths.report_index_path("B/B0") == (
        paths.notebook_outputs_dir() / "B/B0" / "manifests" / "reports.json")
    assert (
        paths.logs_dir("feature_creation") == paths.outputs_dir() / "general/2_feature_creation" / "logs"
    )


def test_project_root_aliases_and_explicit_native_working_set(tmp_path, monkeypatch):
    monkeypatch.setenv("VSC_DATA", str(tmp_path / "data"))
    monkeypatch.setenv("VSC_PROJECT_ROOT", str(tmp_path / "shared"))
    assert paths.checkpoints_dir() == tmp_path / "shared" / "DecisionLift" / "checkpoints"
    monkeypatch.setenv("DECISIONLIFT_PROJECT_ROOT", str(tmp_path / "allocated"))
    assert paths.checkpoints_dir() == tmp_path / "allocated" / "DecisionLift" / "checkpoints"
    # B200 native working-set override must not be redirected to cross-mounted PROJECT.
    monkeypatch.setenv("DECISIONLIFT_STAGING_ROOT", str(tmp_path / "gpfs-working"))
    assert paths.checkpoints_dir() == tmp_path / "gpfs-working" / "DecisionLift" / "checkpoints"


def test_direct_research_results_do_not_repeat_the_research_folder():
    for group, folder in (("A1", "A/A1"), ("B6", "B/B6")):
        assert paths.result_relative(group) == Path(folder) / "results"
