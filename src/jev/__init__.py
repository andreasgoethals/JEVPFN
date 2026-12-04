"""Byte-frozen, fingerprinted tokenizer sources; the only package left under `src/`.

`tokenization.py` and `decision_tokenization.py` must stay byte-for-byte identical while token
audits use their fingerprints (AGENTS.md), and each hashes its OWN repository path
(`src/jev/<name>.py`) into its counter identity. They therefore stay here, outside the
`decisionlift` package (layout v6, 4 December 2026).

Their unchanged import statements name modules that moved twice (layout v5 on 3 December 2026,
layout v6 on 4 December 2026). `FROZEN_IMPORTS` resolves exactly those names, and only for
these two files; active code imports `decisionlift` directly. The old parent packages
(`src.cluster`, `src.utils`) are empty shims, not aliases of current packages: importing
`src.cluster.preflight` binds `preflight` on its parent, and on a current package that would
shadow a real sub-module (endless recursion, seen once through the storage-policy hook).
"""

from __future__ import annotations

import importlib
import importlib.abc
import importlib.util
import sys
import types

#: Import name used inside the frozen files -> current module.
FROZEN_IMPORTS = {
    "src.jev.provider": "decisionlift.features.questions.provider",
    "src.jev.requests": "decisionlift.features.questions.requests",
    "src.cluster.preflight": "decisionlift.core.platform",
    "src.utils.paths": "decisionlift.core.utils.paths",
    "src.utils.config": "decisionlift.core.utils.config",
    "src.utils.serialization": "decisionlift.core.utils.serialization",
}
#: Old parent packages of those names: empty shims, so the import system's parent binding
#: never lands on a current package.
FROZEN_PACKAGES = ("src.cluster", "src.utils")


class _FrozenImportAlias(importlib.abc.MetaPathFinder, importlib.abc.Loader):
    """Resolve a frozen import name to the already-importable current module."""

    def __init__(self):
        self._specs = {}

    def find_spec(self, fullname, path=None, target=None):
        if fullname not in FROZEN_IMPORTS and fullname not in FROZEN_PACKAGES:
            return None
        return importlib.util.spec_from_loader(fullname, self)

    def create_module(self, spec):
        if spec.name in FROZEN_PACKAGES:
            shim = types.ModuleType(spec.name, "Empty parent of frozen import names (src.jev).")
            shim.__path__ = []
            return shim
        module = importlib.import_module(FROZEN_IMPORTS[spec.name])
        # The import system overwrites `__spec__` of the module it receives; keep the real one.
        self._specs[spec.name] = module.__spec__
        return module

    def exec_module(self, module):
        original = self._specs.pop(module.__spec__.name, None)
        if original is not None:
            module.__spec__ = original


if not any(isinstance(finder, _FrozenImportAlias) for finder in sys.meta_path):
    sys.meta_path.insert(0, _FrozenImportAlias())
