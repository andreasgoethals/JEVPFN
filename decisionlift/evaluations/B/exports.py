"""The compact Group B exports: one checksummed ZIP per experiment, and the phases it reads.

The ZIPs are built on a CPU job (`study.group_b_export`); notebooks and reports read nothing
else. Keys are the experiment names (phase ID = config = output folder = notebook).
"""

STUDIES = {
    "B1": {"phase": "B1", "file": "b1_decision_features.zip", "phases": ("B1",)},
    "B2": {"phase": "B2", "file": "b2_frozen_embeddings.zip", "phases": ("B1", "B2")},
    "B3": {"phase": "B3", "file": "b3_label_trained.zip", "phases": ("B1", "B3")},
    # B6 moderates the decision, beyond-embedding and beyond-TAR contrasts (3 December 2026).
    "B6": {"phase": "B6", "file": "b6_when_text_helps.zip", "phases": ("B1", "B2", "B3", "B6")},
    "B5": {"phase": "B5", "file": "b5_data_efficiency.zip", "phases": ("B5",)},
    "B4": {"phase": "B4", "file": "b4_native_text.zip", "phases": ("B1", "B4")},
}
#: B2 and B3 compare decision features with an alternative representation family.
REPRESENTATION_STUDIES = ("B2", "B3")
