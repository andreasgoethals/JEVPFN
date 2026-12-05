"""Fixed benchmark input pins, including filenames resolved by the offline publisher."""
import hashlib
from pathlib import Path

import pytest

from decisionlift.core.utils.config import load_yaml
from decisionlift.platform.vsc.predictor_inputs import stage


def test_staged_inputs_reuse_verified_bytes_and_detect_changes(tmp_path):
    revision = "a" * 40
    folder = Path("predictors/test") / revision
    filename = folder / "model.bin"
    content = b"reviewed checkpoint"
    expected = hashlib.sha256(content).hexdigest()
    pin = {"path": filename.as_posix(), "sha256": expected}
    source = {"kind": "hub", "repository": "publisher/test", "revision": revision}
    config = {"asset_sources": [source], "runtime": {"checkpoints": {"regression": pin}}}
    candidate = tmp_path / "predictor_setup_sources/weights/test" / revision / "model.bin"
    candidate.parent.mkdir(parents=True)
    candidate.write_bytes(content)
    assert stage(tmp_path, "test", config)["verified_files"] == 1
    assert (tmp_path / filename).samefile(candidate)
    assert stage(tmp_path, "test", config)["verified_files"] == 1
    candidate.write_bytes(b"other")
    with pytest.raises(ValueError, match="differs"):
        stage(tmp_path, "test", config)


def test_native_publisher_cache_pins_checkpoint_and_text_encoder():
    runtime = load_yaml("B1/models")["models"]["contexttab"]["runtime"]
    basename = runtime["checkpoint_filename"]
    assert basename == Path(basename).name
    names = [entry["path"] for entry in runtime["assets"]]
    assert sum(name.endswith("/" + basename) for name in names) == 1
    assert sum(name.endswith("/refs/main") for name in names) == 2
    assert any("sentence-transformers--all-MiniLM-L6-v2" in name and name.endswith("model.safetensors")
               for name in names)


def test_controller_checks_run_from_source_while_image_tools_run_in_scratch():
    script = (Path(__file__).resolve().parents[1] / "scripts/build_decision_container.sh").read_text()
    scope = 'decisionlift_assemble_image() (\n    cd "$DECISIONLIFT_BUILD_WORK"\n    bash "$@"\n)'
    assert scope in script and 'cd "$DECISIONLIFT_BUILD_WORK"' not in script.replace(scope, "")
    assert script.count('decisionlift_assemble_image "$DECISIONLIFT_PRIVATE_WRAPPER/frontends/') == 2


def test_ag_mm_arrow_pin_agrees_with_framework_and_publisher():
    import tomllib

    from packaging.requirements import Requirement
    from packaging.specifiers import SpecifierSet

    root = Path(__file__).resolve().parents[1]
    project = tomllib.loads((root / "pyproject.toml").read_text())["project"]
    base, = (Requirement(s) for s in project["dependencies"] if s.startswith("pyarrow"))
    extra, = (Requirement(s) for s in project["optional-dependencies"]["ag-mm"] if s.startswith("pyarrow"))
    version = load_yaml("B1/models")["models"]["ag_mm"]["runtime"]["packages"]["pyarrow"]
    assert str(extra.specifier) == f"=={version}"
    assert version in base.specifier and version in SpecifierSet(">=23.0.1,<25.0.0")
    assert "25.0.1" in base.specifier  # Sealed controller runtime.
