"""Bind live checks to normalized code/configuration and pinned runtime artifacts."""

from decisionlift.core.utils import paths
from decisionlift.core.utils.serialization import digest, file_sha256
from decisionlift.platform.vsc.freeze import runtime_pins, source_snapshot


def current_identity():
    return {
        "source_sha256": source_snapshot()["source_sha256"],
        "runtime_pins_sha256": digest(runtime_pins()),
        "prepared_inputs_sha256": digest(
            {p.name: file_sha256(p) for p in sorted(paths.decision_inputs_dir().glob("*.sqlite3"))}
        ),
    }
