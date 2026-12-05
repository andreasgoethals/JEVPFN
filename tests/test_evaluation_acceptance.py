"""B0 approval stays valid across activation, not across untested pipeline changes."""

import copy

import pytest

from decisionlift.core.utils.acceptance import reviewed_acceptance
from decisionlift.core.utils.serialization import file_sha256, write_json
from decisionlift.evaluations.common import acceptance


@pytest.fixture
def configuration(monkeypatch):
    original = acceptance.load_yaml
    names = [
        "B1",
        "B1/models",
        "B1/protocol",
        "B2",
        "B3",
        "B4",
        "feature_creation/embedding_models",
        "A2",
        "A3",
        "A0",
        "B0",
        *acceptance.GROUP_B_CONFIGS,
    ]
    configs = {name: copy.deepcopy(original(name)) for name in names}
    monkeypatch.setattr(acceptance, "load_yaml", lambda name: configs[name])
    return configs


def test_execution_switch_and_acceptance_path_do_not_change_0b_identity(configuration):
    before = acceptance.evaluation_identity()
    for cfg in configuration.values():
        cfg["enabled"] = True
        cfg["gate_acceptance"] = "/new/reviewed.json"
    for cfg in configuration["feature_creation/embedding_models"]["models"].values():
        cfg["enabled"] = True
    assert acceptance.evaluation_identity() == before


@pytest.mark.parametrize("change", ["checkpoint", "seed", "pca", "classes", "encoder"])
def test_untested_recipes_invalidate_0b_identity(configuration, change):
    before = acceptance.evaluation_identity()
    if change == "checkpoint":
        configuration["B1/models"]["models"]["tabpfn_3_5"]["runtime"]["checkpoints"][
            "binary_classification"
        ]["sha256"] = "different-checkpoint"
    elif change == "seed":
        configuration["B2"]["random_seed"] = 4
    elif change == "pca":
        configuration["B2"]["pca_grid"]["joint"] = [7]
    elif change == "classes":
        configuration["B1/protocol"]["evaluation"]["binary"]["positive_class"] = "first"
    else:
        configuration["feature_creation/embedding_models"]["models"]["e5_small_v2"]["revision"] = (
            "other"
        )
    assert acceptance.evaluation_identity() != before


def test_optional_paid_selectors_preserve_open_review_and_shared_predictor_contracts(configuration):
    from decisionlift.evaluations.common.design import decision_providers

    shared = acceptance.evaluation_identity()
    open_providers, paid = decision_providers("open_weight"), decision_providers("paid")
    open_identity = acceptance.decision_input_identity(open_providers)
    paid_identity = acceptance.decision_input_identity(paid)
    for name in ("B1", *acceptance.GROUP_B_CONFIGS):
        configuration[name].setdefault("feature_selectors", {})["jev"] = {"version": "new"}
        configuration[name].setdefault("dataset_feature_artifacts", {})["data"] = {"jev": {"joint": "new"}}
    assert acceptance.evaluation_identity() == shared
    assert acceptance.decision_input_identity(open_providers) == open_identity
    assert acceptance.decision_input_identity(paid) != paid_identity
    configuration["B1"]["feature_selectors"]["strands"] = {"version": "new"}
    assert acceptance.decision_input_identity(open_providers) != open_identity


def test_versions_and_frozen_sources_not_first_party_edits_change_0b_identity(configuration, monkeypatch, tmp_path):
    from decisionlift.core import provenance

    root = tmp_path / "workspace"
    vendor = root / "decisionlift/models/encoders/vendor"
    vendor.mkdir(parents=True)
    (root / "src/jev").mkdir(parents=True)
    (root / "decisionlift/datasets/upstream").mkdir(parents=True)
    (vendor / "SOURCE.json").write_text('{"commit": "pinned"}\n', encoding="utf-8")
    frozen = vendor / "tar_model.py"
    frozen.write_text("pass\n", encoding="utf-8")
    questions = root / "config/A/A2_question_versions.csv"
    questions.parent.mkdir(parents=True)
    questions.write_text("dataset,original\nexample,Sentence?\n", encoding="utf-8")
    source = root / "decisionlift/evaluations/common/protocol.py"
    source.parent.mkdir(parents=True)
    source.write_text("pass\n", encoding="utf-8")
    (root / "pyproject.toml").write_text("[project]\n", encoding="utf-8")
    declared = dict.fromkeys(acceptance.PIPELINE_VERSIONS, 1)
    monkeypatch.setattr(provenance, "config_version", lambda name: declared[name])
    monkeypatch.setattr(acceptance.paths, "REPO_ROOT", root)
    before = acceptance.evaluation_identity()
    source.write_bytes(b"pass\r\n")
    assert acceptance.evaluation_identity() == before
    # First-party code is identified by declared versions only: edits, new modules and a
    # module copied elsewhere change nothing until the owning version is bumped.
    for name in ("src/jev/new_paid_adapter.py", "decisionlift/evaluations/common/gains.py", "decisionlift/evaluations/common/predictors.py",
                 "decisionlift/features/questions/templates.py", "src/elsewhere/protocol.py"):
        (root / name).parent.mkdir(parents=True, exist_ok=True)
        (root / name).write_text("# different implementation\n", encoding="utf-8")
    assert acceptance.evaluation_identity() == before
    declared["B1/protocol"] = 2
    bumped = acceptance.evaluation_identity()
    assert bumped != before
    # Frozen third-party code keeps its content checksum.
    frozen.write_text("changed = True\n", encoding="utf-8")
    assert acceptance.evaluation_identity() != bumped


def test_checksums_alone_do_not_authorize_a_different_pipeline(tmp_path):
    report = tmp_path / "0b.json"
    write_json(report, {"status": "passed"})
    signed = tmp_path / "accepted.json"
    body = {
        "accepted": True,
        "stage": "B0",
        "reviewed_by": "reviewer",
        "evaluation_identity": "tested",
        "evidence": [{"path": str(report), "sha256": file_sha256(report)}],
    }
    write_json(signed, body)
    assert reviewed_acceptance(
        signed, stage="B0", expected={"evaluation_identity": "tested"}
    )["accepted"]
    with pytest.raises(ValueError, match="current runtime/inputs"):
        reviewed_acceptance(
            signed, stage="B0", expected={"evaluation_identity": "changed"}
        )
    del body["evaluation_identity"]
    write_json(signed, body)
    with pytest.raises(ValueError, match="current runtime/inputs"):
        reviewed_acceptance(
            signed, stage="B0", expected={"evaluation_identity": "tested"}
        )


def test_version_bumps_not_source_edits_invalidate_exports_and_fit_qualification(monkeypatch):
    from decisionlift.core import provenance
    from study import group_b_export as benchmark_export

    def identities():
        return (acceptance.evaluation_identity(), benchmark_export.analysis_identity("B1"))

    before = identities()
    hash_source = provenance.source_hash

    def changed(path):
        return "f" * 64 if path.as_posix().endswith("/evaluation/group_b.py") else hash_source(path)

    # Editing first-party source without a version bump changes no identity.
    monkeypatch.setattr(provenance, "source_hash", changed)
    monkeypatch.setattr(acceptance, "source_hash", changed)
    assert identities() == before
    declared = provenance.config_version

    def bumped(names):
        return lambda name: declared(name) + (name in names)

    # A synthesis-only bump leaves both; a B1 bump changes the export and the fit identity.
    monkeypatch.setattr(provenance, "config_version", bumped({"synthesis/analysis"}))
    assert identities() == before
    monkeypatch.setattr(provenance, "config_version", bumped({"B1"}))
    after = identities()
    assert all(old != new for old, new in zip(before, after))


@pytest.mark.parametrize("recorded_root", ["output", "output_JEVPFN"])
def test_imported_absolute_vsc_receipt_reopens_the_exact_signed_bytes(tmp_path, recorded_root):
    from decisionlift.core.utils.acceptance import evidence_path

    manifests = tmp_path / "output" / "general/0" / "manifests"
    review = manifests / "before_extraction" / "accepted.json"
    original = manifests / "question_audit.json"
    write_json(original, {"source": "desktop audit"})
    source = manifests / "native_audit.json"
    write_json(source, {"source": "signed native audit"})
    sha = file_sha256(source)
    imported = manifests / "imported_revisions" / "evidence" / (sha + ".json")
    imported.parent.mkdir(parents=True)
    source.replace(imported)
    item = {"path": f"/data/account/DecisionLift/{recorded_root}/general/0/manifests/question_audit.json", "sha256": sha}
    write_json(review, {"accepted": True, "stage": "before_extraction", "reviewed_by": "reviewer",
                        "evidence": [item]})
    assert evidence_path(review, item) == imported
    assert reviewed_acceptance(review, stage="before_extraction")["accepted"] is True
    write_json(imported, {"source": "changed"})
    with pytest.raises(ValueError, match="missing or changed"):
        reviewed_acceptance(review, stage="before_extraction")


def test_direct_production_cli_requires_a_freeze_before_checking_evidence(monkeypatch):
    import sys

    from decisionlift.evaluations.common import campaign
    from decisionlift.platform.vsc import freeze

    arm = {"phase": "B1", "dataset_id": "fixture", "model": "linear",
           "feature_set": "non_text", "provider": None}
    monkeypatch.setattr(campaign, "benchmark_plan", lambda **kwargs: [arm])
    monkeypatch.setattr(campaign, "load_yaml", lambda name: {"candidates": {}, "enabled": True})
    monkeypatch.setattr("decisionlift.evaluations.common.qualification.benchmark_evidence",
                        lambda *args: pytest.fail("Qualification must follow the production freeze"))
    monkeypatch.setattr(sys, "argv", ["campaign", "--dataset", "fixture", "--execute"])
    assert not freeze.receipt_path().exists()
    with pytest.raises(ValueError, match="Freeze the reviewed source"):
        campaign.main()


def test_campaign_refuses_stale_0b_before_loading_models(tmp_path, monkeypatch):
    from decisionlift.evaluations.common import campaign
    from decisionlift.platform.vsc import freeze

    report = tmp_path / "report.json"
    write_json(report, {"status": "passed"})
    reviewed = tmp_path / "accepted.json"
    write_json(
        reviewed,
        {
            "accepted": True,
            "stage": "B0",
            "reviewed_by": "reviewer",
            "evaluation_identity": "old",
            "evidence": [{"path": str(report), "sha256": file_sha256(report)}],
        },
    )
    monkeypatch.setattr(freeze, "check_if_present", lambda: {"frozen": True})
    monkeypatch.setattr(acceptance, "evaluation_identity", lambda: "current")
    monkeypatch.setattr(
        campaign,
        "load_yaml",
        lambda *a: {"enabled": True, "gate_acceptance": str(reviewed)},
    )
    with pytest.raises(ValueError, match="current runtime/inputs"):
        campaign.run_arm({"phase": "B1"}, allow_model_runs=True)
