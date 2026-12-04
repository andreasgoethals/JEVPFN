"""DecisionLift framework contracts: registries, gate checks, extension without dispatch edits,
evaluations, suites, the CLI and the local platform. No data, weights, network or paid calls.

Toy plug-ins are written to a temporary folder that is appended to the registered package's
`__path__`; nothing under `decisionlift/` is edited, which is the point of these tests.
"""

from __future__ import annotations

import json
import sys
import textwrap

import pytest

from decisionlift import cli, suites
from decisionlift.core import capabilities, interfaces, registry
from decisionlift.core.utils import structure
from decisionlift.core.utils.config import load_yaml
from decisionlift.evaluations.gates import checks

KINDS = ("datasets", "decision", "embedders", "encoders", "predictors", "native", "evaluations")

TOY_DATASET = '''
from decisionlift.core.interfaces import ClassMeaning, DatasetMeta


class ToyDataset:
    order = 999
    meta = DatasetMeta(
        name="BIN_TEXT_TOY_REVIEWS", display_name="Toy reviews", collection="toy",
        source="tests", revision="1", task_type="binary_classification", target="label",
        text_columns=("review",),
        classes=(ClassMeaning(0, "negative review"), ClassMeaning(1, "positive review")),
        licence="CC0-1.0", selected=False)

    def load(self, *, allow_download=False):
        raise RuntimeError("toy dataset has no rows")


DATASET = ToyDataset()
'''

TOY_DECISION_MODEL = '''
from decisionlift.core.capabilities import HiddenStates
from decisionlift.core.interfaces import Resources


class ToyDecisionModel:
    name = "toy_decider"
    kind = "open_weight"
    family = "toy"
    provider = "Tests"
    model = "tests/toy-decider"
    version = "0" * 40
    resources = Resources(gpu=None, torch=None)
    order = 999
    access = "open_weight"
    training = "zero_shot"
    capabilities = frozenset({"hidden_states"})
    hidden_states = HiddenStates(layers="last", token="last", pooling="none", dimension=8)

    def counter(self):
        return None

    def asset_urls(self):
        return {}

    def stage_tokenizer(self):
        return None

    def load(self, folder, counter, candidate, torch):
        raise RuntimeError("toy model has no weights")

    def predict(self, client, payload, question):
        return {}

    def predict_many(self, client, payloads, questions, counts):
        return [{} for _ in payloads]


MODEL = ToyDecisionModel()
'''

TOY_EMBEDDER = '''
class ToyEmbedder:
    name = "toy_embedder"
    model = "tests/toy-embedder"
    revision = "0" * 40
    dimension = 8
    order = 999
    access = "open_weight"
    training = "zero_shot"


EMBEDDER = ToyEmbedder()
'''

TOY_ENCODER = '''
class ToyAdaptedDecisionModel:
    """A label-trained encoder built on a decision model (the future adapted-decision slot)."""

    name = "toy_adapted_decider"
    source = "decision_model"
    base = "toy_decider"
    order = 999
    access = "open_weight"
    training = "label_trained"
    variants = ("head", "lora", "head_lora")

    def fit(self, dataset, fold):
        raise RuntimeError("toy encoder is never fitted in tests")

    def read_bundle(self, dataset, split, fold):
        raise RuntimeError("toy encoder has no trained bundle")

    def control(self, estimator, dataset, split, bundles, arm):
        return estimator

    def representation(self, arm, cfg):
        return {"encoder_id": self.name}

    def validate_dataset(self, dataset):
        return {"encoder_id": self.name, "dataset_id": dataset.metadata.dataset_id}


ENCODER = ToyAdaptedDecisionModel()
'''


@pytest.fixture
def plugin_folder(tmp_path, monkeypatch):
    """Add toy plug-in modules to registered packages without touching their source."""
    added = []

    def add(kind: str, module: str, source: str):
        package_name = registry.PACKAGES[kind][0]
        package = sys.modules.get(package_name) or __import__(package_name, fromlist=["_"])
        folder = tmp_path / kind
        folder.mkdir(exist_ok=True)
        (folder / f"{module}.py").write_text(textwrap.dedent(source), encoding="utf-8")
        if str(folder) not in package.__path__:
            monkeypatch.setattr(package, "__path__", [*package.__path__, str(folder)])
        added.append(f"{package_name}.{module}")
        registry.refresh()

    yield add
    for name in added:
        sys.modules.pop(name, None)
    registry.refresh()


# -- registries and gate checks -------------------------------------------------------------
def test_every_registered_plugin_satisfies_its_interface_and_names_are_unique():
    assert checks.run(KINDS) == []
    for kind in KINDS:
        found = registry.discover(kind)
        assert found, kind
        assert len(found) == len(set(found)), kind


def test_the_release_registries():
    assert len(registry.datasets()) == 20 and len(registry.datasets(selected=True)) == 18
    assert list(registry.embedders()) == list(load_yaml("feature_creation/embedding_models")["models"])
    assert list(registry.encoders()) == load_yaml("B3")["encoders"] == ["e5_small_v2_tar"]
    assert registry.encoder("e5_small_v2_tar").source in interfaces.ENCODER_SOURCES
    assert set(registry.predictors("text")) == set(registry.native_systems())


def test_no_release_decision_model_declares_hidden_states():
    assert not [n for n, m in registry.decision_models().items() if capabilities.declared(m)]


def test_capability_declarations_are_validated():
    class Bad:
        name = "bad"
        capabilities = frozenset({"hidden_states", "telepathy"})

    problems = capabilities.validate(Bad(), "decision")
    assert any("telepathy" in p for p in problems)
    assert any("without a HiddenStates declaration" in p for p in problems)
    assert capabilities.validate(Bad(), "embedder")
    with pytest.raises(ValueError):
        capabilities.HiddenStates(layers="explicit", token="last", pooling="mean", dimension=4)


def test_gate_checks_reject_inconsistent_dataset_metadata():
    from decisionlift.core.interfaces import ClassMeaning, DatasetMeta

    class Broken:
        order = 1
        meta = DatasetMeta(name="X", display_name="X", collection="c", source="s", revision="r",
                           task_type="binary_classification", target="y", text_columns=("t", "t"),
                           classes=(ClassMeaning(0, "a"), ClassMeaning(1, ""), ClassMeaning(2, "c")))

        def load(self, *, allow_download=False):
            return None

    problems = checks.dataset_metadata([Broken()])
    assert any("duplicate text columns" in p for p in problems)
    assert any("3 classes" in p for p in problems)
    assert any("sourced meaning" in p for p in problems)
    assert checks.unique_names("datasets", [Broken(), Broken()])


def test_a_toy_dataset_and_decision_model_are_discovered_and_pass_the_gates(plugin_folder):
    plugin_folder("datasets", "toy_reviews", TOY_DATASET)
    plugin_folder("decision", "toy_decider", TOY_DECISION_MODEL)
    assert "BIN_TEXT_TOY_REVIEWS" in registry.datasets()
    assert "BIN_TEXT_TOY_REVIEWS" not in registry.datasets(selected=True)
    assert registry.decision_model("toy_decider").hidden_states.dimension == 8
    for gate in ("0", "A0"):
        assert registry.evaluation(gate).plan() == {"problems": []}
    assert "toy_decider" in registry.evaluation("A1").components()["decision"]


def test_a_broken_toy_decision_model_fails_the_gates(plugin_folder):
    plugin_folder("decision", "toy_broken", "class Broken:\n    name = 'toy_broken'\n\n\nMODEL = Broken()\n")
    problems = registry.evaluation("0").plan()["problems"]
    assert any("toy_broken" in p for p in problems)


def test_duplicate_plugin_names_are_refused(plugin_folder):
    plugin_folder("embedders", "toy_copy", TOY_EMBEDDER.replace("toy_embedder", "e5_small_v2"))
    with pytest.raises(ValueError, match="share the name"):
        registry.embedders()


# -- B2 / B3 iterate over the registries ----------------------------------------------------
def test_a_toy_embedder_and_label_trained_encoder_enter_b2_and_b3_without_dispatch_edits(plugin_folder):
    plugin_folder("embedders", "toy_embedder", TOY_EMBEDDER)
    plugin_folder("encoders", "toy_adapted_decider", TOY_ENCODER)
    assert checks.run(("embedders", "encoders")) == []
    from decisionlift.evaluations.common import features

    b2 = registry.evaluation("B2").plan()
    b3 = registry.evaluation("B3").plan()
    assert "toy_embedder" in b2["embedders"] and "toy_adapted_decider" in b3["label_trained"]
    b2_embedders = {a.get("encoder") for a in b2["arms"] if a["feature_set"] in features.EMBEDDING_FEATURE_SETS}
    assert "toy_embedder" in b2_embedders
    b3_trained = {a.get("encoder") for a in b3["arms"] if a["feature_set"] == features.TAR}
    assert b3_trained == {"e5_small_v2_tar", "toy_adapted_decider"}
    combined = {a.get("encoder") for a in b3["arms"] if a["feature_set"] == features.TAR_PLUS_DECISION}
    assert combined == {"e5_small_v2_tar", "toy_adapted_decider"}
    probes = {a.get("encoder") for a in b3["arms"] if a["feature_set"] == features.SUPERVISED_PROBE}
    assert "toy_embedder" in probes


def test_the_release_b2_and_b3_plans_use_exactly_the_reviewed_components():
    b2 = registry.evaluation("B2").plan()
    b3 = registry.evaluation("B3").plan()
    assert b2["embedders"] == list(load_yaml("feature_creation/embedding_models")["models"])
    assert b3["label_trained"] == load_yaml("B3")["encoders"]
    assert {a["encoder"] for a in b3["arms"] if a["feature_set"] == "non_text_plus_tar"} == {"e5_small_v2_tar"}


def test_evaluation_code_hard_codes_no_embedder_or_encoder_lists():
    from decisionlift.core.utils import paths

    roots = [paths.REPO_ROOT / "decisionlift" / "evaluations"]
    names = [*registry.embedders(), *registry.encoders()]
    offenders = []
    for root in roots:
        for path in root.rglob("*.py"):
            text = path.read_text(encoding="utf-8")
            for line in text.splitlines():
                quoted = [n for n in names if f'"{n}"' in line or f"'{n}'" in line]
                if len(quoted) >= 2:  # a literal list/tuple of components
                    offenders.append(f"{path.name}: {line.strip()}")
    assert not offenders, "\n".join(offenders)


# -- evaluations, A2 studies, suites --------------------------------------------------------
def test_every_gate_and_experiment_is_one_registered_evaluation():
    reg = structure.registry()
    expected = {e.id for e in reg.entries if e.group in {"A", "B"} and e.config} | {"0"}
    found = registry.evaluations()
    assert set(found) == expected
    titles = {e.id: e.title for e in reg.entries}
    for name, evaluation in found.items():
        assert isinstance(evaluation, interfaces.Evaluation)
        assert evaluation.title == titles[name]
        assert evaluation.group == ("gates" if name in {"0", "A0", "B0"} else name[0])
        assert set(evaluation.requires) <= set(registry.PACKAGES) - {"evaluations"}
    from decisionlift.core import provenance

    declared = provenance.declared_versions()
    assert {n: e.version() for n, e in found.items() if n != "0"} == declared


def test_the_a2_study_registry():
    from decisionlift.evaluations.A import A2, robustness

    assert list(A2.studies()) == ["replay", "wording", "field_order", "option_order", "meaning_swap"]
    assert list(robustness.A2_FACTORS) == ["wording", "field_order", "option_order"]
    assert registry.evaluation("A2").plan()["studies"] == list(A2.studies())


def test_the_default_suite_matches_the_selected_datasets():
    suite = suites.load()
    assert suite.name == "decisionlift-v1" and suite.schema == "decisionlift.score/1"
    assert list(suite.datasets) == list(registry.datasets(selected=True))
    assert set(suite.gates) | set(suite.evaluations) == set(registry.evaluations())
    with pytest.raises(ValueError, match="Unknown suite"):
        suites.load("nope")


def test_a_suite_refuses_unregistered_datasets(tmp_path, monkeypatch):
    text = (suites.SUITES_DIR / "decisionlift-v1.yaml").read_text(encoding="utf-8")
    (tmp_path / "broken.yaml").write_text(
        text.replace("name: decisionlift-v1", "name: broken").replace("BIN_TEXT_FAKE_JOB_POSTING", "MISSING"),
        encoding="utf-8")
    monkeypatch.setattr(suites, "SUITES_DIR", tmp_path)
    with pytest.raises(ValueError, match="unregistered or duplicate datasets"):
        suites.load("broken")


# -- uniform capabilities ------------------------------------------------------------------
FOLD_METHODS = TOY_ENCODER[TOY_ENCODER.index("    def fit("):TOY_ENCODER.index("ENCODER =")]
ADAPTED_DECISION_MODEL = TOY_DECISION_MODEL.replace('name = "toy_decider"', 'name = "toy_lora_decider"').replace(
    'training = "zero_shot"', 'training = "label_trained"').replace(
    "    def counter(self):", FOLD_METHODS + "    def counter(self):")


def test_every_model_component_declares_access_and_training():
    for kind in ("decision", "embedders", "encoders", "predictors", "native"):
        for name, plugin in registry.discover(kind).items():
            assert capabilities.flags(plugin)["access"] in capabilities.ACCESS, name
            assert capabilities.flags(plugin)["training"] in capabilities.TRAINING, name
    assert registry.decision_model("jev").access == "api"
    assert set(registry.select("encoders", training="label_trained")) == {"e5_small_v2_tar"}
    assert not registry.select("decision", training="label_trained")
    assert not registry.select("decision", hidden_states=True)


def test_a_label_trained_decision_model_enters_b3_and_leaves_b1(plugin_folder):
    from decisionlift.evaluations.common import design, features

    plugin_folder("decision", "toy_lora_decider", ADAPTED_DECISION_MODEL)
    assert checks.run(("decision",)) == []
    assert "toy_lora_decider" in registry.evaluation("B3").components()["label_trained"]
    assert "toy_lora_decider" not in registry.evaluation("B1").components()["decision"]
    assert "toy_lora_decider" not in design.decision_providers("all")
    arms = registry.evaluation("B3").plan()["arms"]
    assert "toy_lora_decider" in {a.get("encoder") for a in arms if a["feature_set"] == features.TAR}


def test_a_label_trained_component_without_fit_fails_the_gates(plugin_folder):
    plugin_folder("encoders", "toy_unfit", TOY_ENCODER.replace("toy_adapted_decider", "toy_unfit").replace(
        "    def fit(self, dataset, fold):", "    def unused(self, dataset, fold):"))
    assert any("needs fit" in p for p in checks.run(("encoders",)))


# -- external plug-ins (no edits inside decisionlift/) --------------------------------------
EXTERNAL_EVALUATION = """
from decisionlift.evaluations.common import spec
from decisionlift.evaluations.common.spec import EvaluationSpec

EVALUATION = EvaluationSpec(name="X1", group="X", title="X1: toy external evaluation",
                            selects=(spec.DATASETS, spec.ZERO_SHOT_DECISION), config=None)
"""
EXTERNAL_SUITE = """
SUITE = {"name": "toy-suite", "version": 1, "schema": "decisionlift.score/1", "gates": ["0"],
         "evaluations": ["X1"], "datasets": ["BIN_TEXT_TOY_REVIEWS"]}
"""


def _external(folder):
    folder.mkdir(parents=True, exist_ok=True)
    (folder / "toy_reviews.py").write_text(textwrap.dedent(TOY_DATASET), encoding="utf-8")
    (folder / "toy_decider.py").write_text(textwrap.dedent(TOY_DECISION_MODEL), encoding="utf-8")
    (folder / "toy_evaluation.py").write_text(textwrap.dedent(EXTERNAL_EVALUATION), encoding="utf-8")
    (folder / "toy_suite.py").write_text(textwrap.dedent(EXTERNAL_SUITE), encoding="utf-8")
    (folder / "_helper.py").write_text("MODEL = None\n", encoding="utf-8")  # private: ignored
    return folder


@pytest.fixture
def clean_registry():
    registry.refresh()
    yield
    registry.refresh()


def _assert_toys_registered():
    assert "BIN_TEXT_TOY_REVIEWS" in registry.datasets()
    assert "toy_decider" in registry.decision_models()
    assert registry.evaluation("X1").components()["decision"][-1] == "toy_decider"
    assert suites.load("toy-suite").evaluations == ("X1",)
    assert checks.run(KINDS) == []
    assert registry.evaluation("0").plan() == {"problems": []}


def test_include_path_plugins_via_the_environment(tmp_path, monkeypatch, clean_registry):
    folder = _external(tmp_path / "ext")
    monkeypatch.setenv(registry.INCLUDE_ENV, str(folder))
    registry.refresh()
    _assert_toys_registered()
    assert registry.origin("decision", "toy_decider").startswith("include path")


def test_include_path_plugins_end_to_end_through_the_cli(tmp_path):
    import subprocess

    from decisionlift.core.utils import paths

    folder = _external(tmp_path / "ext")
    env = {k: v for k, v in __import__("os").environ.items() if k != registry.INCLUDE_ENV}
    result = subprocess.run([sys.executable, "-m", "decisionlift", "--include", str(folder), "list", "--json"],
                            cwd=paths.REPO_ROOT, env=env, capture_output=True, text=True, check=True)
    listing = json.loads(result.stdout)
    assert "BIN_TEXT_TOY_REVIEWS" in {r["name"] for r in listing["datasets"]}
    toy = next(r for r in listing["decision"] if r["name"] == "toy_decider")
    assert toy["origin"].startswith("include path") and toy["training"] == "zero_shot"
    assert "X1" in {r["name"] for r in listing["evaluations"]}
    assert {"name": "toy-suite"} in listing["suites"]
    gate = subprocess.run([sys.executable, "-m", "decisionlift", "--include", str(folder), "run", "0", "--plan"],
                          cwd=paths.REPO_ROOT, env=env, capture_output=True, text=True, check=True)
    assert json.loads(gate.stdout) == {"problems": []}


def test_entry_point_plugins_from_an_installed_distribution(tmp_path, monkeypatch, clean_registry, capsys):
    site = tmp_path / "site"
    _external(site / "toy_subtext")
    (site / "toy_subtext" / "__init__.py").write_text("", encoding="utf-8")
    info = site / "toy_subtext-0.1.dist-info"
    info.mkdir()
    (info / "METADATA").write_text("Metadata-Version: 2.1\nName: toy-subtext\nVersion: 0.1\n", encoding="utf-8")
    (info / "entry_points.txt").write_text("[decisionlift.plugins]\ntoy = toy_subtext\n", encoding="utf-8")
    monkeypatch.syspath_prepend(str(site))
    registry.refresh()
    try:
        _assert_toys_registered()
        assert registry.origin("datasets", "BIN_TEXT_TOY_REVIEWS").startswith("entry point toy")
        assert cli.main(["list", "--json"]) == 0
        listing = json.loads(capsys.readouterr().out)
        assert "toy_decider" in {r["name"] for r in listing["decision"]}
    finally:
        for name in [m for m in sys.modules if m == "toy_subtext" or m.startswith("toy_subtext.")]:
            sys.modules.pop(name)


def test_external_name_collisions_fail_loudly(tmp_path, monkeypatch, clean_registry):
    folder = tmp_path / "ext"
    folder.mkdir()
    (folder / "liquid_copy.py").write_text(
        textwrap.dedent(TOY_DECISION_MODEL).replace('name = "toy_decider"', 'name = "liquid"'), encoding="utf-8")
    monkeypatch.setenv(registry.INCLUDE_ENV, str(folder))
    registry.refresh()
    with pytest.raises(ValueError, match="share the name 'liquid'.*built in.*include path"):
        registry.decision_models()


# -- CLI and local platform -----------------------------------------------------------------
def test_cli_list_reports_every_kind(capsys):
    assert cli.main(["list", "--json"]) == 0
    listing = json.loads(capsys.readouterr().out)
    assert set(listing) == set(cli.LIST_KINDS)
    assert {r["name"] for r in listing["encoders"]} == {"e5_small_v2_tar"}
    assert len(listing["datasets"]) == 20 and listing["suites"] == [{"name": "decisionlift-v1"}]
    assert cli.main(["list", "evaluations"]) == 0
    assert "B3 " in capsys.readouterr().out


def test_cli_run_plan_runs_nothing(capsys, monkeypatch):
    import subprocess

    monkeypatch.setattr(subprocess, "run", lambda *a, **k: pytest.fail("run --plan must not execute"))
    assert cli.main(["run", "A2", "--plan"]) == 0
    assert json.loads(capsys.readouterr().out)["studies"][-1] == "meaning_swap"


def test_cli_run_passes_arguments_after_the_separator(monkeypatch):
    import subprocess

    seen = {}

    class Done:
        returncode = 0

    monkeypatch.setattr(subprocess, "run", lambda command, check: seen.setdefault("c", command) and Done())
    assert cli.main(["run", "A2", "--", "--pilot", "--plan"]) == 0
    assert seen["c"][1:] == ["-m", "decisionlift.evaluations.A.hosted_robustness", "--pilot", "--plan"]


def test_cli_collect_on_fresh_results_root(tmp_path):
    import json

    assert cli.main(["--root", str(tmp_path), "collect", "--suite", "decisionlift-v1"]) == 0
    receipt = tmp_path / "decisionlift-v1" / "summaries" / "sources.json"
    assert json.loads(receipt.read_text(encoding="utf-8"))["records"] == 0


def test_the_local_platform_runs_without_a_cluster(monkeypatch):
    from decisionlift.core import platform
    from decisionlift.core.utils import paths

    monkeypatch.setenv("DECISIONLIFT_PLATFORM", "decisionlift.platform.local")
    assert paths.platform_module().__name__ == "decisionlift.platform.local"
    assert platform.executor().name == "local"
    assert platform.check_if_present() == {"frozen": False, "stage": "local"}
    assert platform.storage_policy_failures() == []
    with platform.staging_environment("x") as root:
        assert root == "x"


def test_group_a_exports_are_first_class_scoring_inputs():
    from decisionlift.core import registry
    from decisionlift.evaluations.A.score_exports import checked_export

    assert all(callable(registry.evaluation(name).score_export) for name in ("A1", "A2", "A3"))
    assert registry.evaluation("B1").score_export is None

    def incomplete(suite, checks):
        checks.append({"check": "frozen comparison", "equal": False})
        return []

    with pytest.raises(ValueError, match="frozen comparison"):
        checked_export(incomplete)("decisionlift-v1")


def test_component_plan_distinguishes_stale_failed_and_current_cells(tmp_path):
    from dataclasses import replace

    from decisionlift.results.schema import Component, DatasetRef
    from tests.test_results_schema import record

    dataset = "BIN_TEXT_FAKE_JOB_POSTING"
    row = record(component=Component("decision", "liquid", registry.decision_models()["liquid"].version),
                 dataset=DatasetRef(dataset, registry.datasets()[dataset].meta.revision))

    def cell():
        return next(c for c in cli.plan_cells("decisionlift-v1", "liquid", tmp_path, "B1")
                    if c["dataset"] == dataset)

    assert cell()["state"] == "missing"
    row.write(tmp_path)
    assert cell()["present"]
    replace(row, evaluation_version=0).write(tmp_path)
    assert cell()["state"] == "stale" and not cell()["present"]
    replace(row, configurations=(replace(row.configurations[0], status="error"),)).write(tmp_path)
    assert cell()["state"] == "incomplete" and not cell()["present"]


def test_slurm_dependencies_use_the_numeric_id_of_the_selected_cluster():
    from decisionlift.platform.executors import SlurmExecutor

    executor = SlurmExecutor()
    assert "--dependency=afterok:42:43_2" in executor.command(
        ["run.slurm"], resources={"clusters": "mindwell"}, dependencies=["42;mindwell", "43_2"])
    with pytest.raises(ValueError, match="selected cluster"):
        executor.command(["run.slurm"], resources={"clusters": "mindwell"}, dependencies=["42;wice"])


def test_vsc_custom_cell_uses_sealed_cpu_wrapper_and_preserves_args(tmp_path, monkeypatch):
    from decisionlift.platform import executors

    monkeypatch.setattr(executors.paths, "outputs_dir", lambda: tmp_path)
    argv, resources = executors.SlurmExecutor().cell_job(
        ["/container/internal/python", "-m", "decisionlift", "--root", "/folder with spaces", "cell"], "example")
    assert argv[0].endswith("framework_cell.slurm")
    assert argv[1:] == ["--root", "/folder with spaces", "cell"]
    assert resources["job_name"] == "example" and resources["output"].endswith("%x_%j.log")
    assert not list(tmp_path.iterdir())
