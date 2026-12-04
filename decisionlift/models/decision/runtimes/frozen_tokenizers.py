"""The frozen-tokenizer compatibility shim: the ONE framework module that imports `src`.

`src/jev/tokenization.py` and `src/jev/decision_tokenization.py` are preserved byte for byte
while audits use their fingerprints, so they keep their historical location and import names
(`src.jev`, whose alias finder maps their own old imports onto `decisionlift`). Runtimes that
need the historical counters import them from here, never from `src` directly
(`tests/test_import_boundaries.py`).
"""

from src.jev import decision_tokenization, tokenization

ExactCounter = tokenization.ExactCounter

__all__ = ["ExactCounter", "decision_tokenization", "tokenization"]
