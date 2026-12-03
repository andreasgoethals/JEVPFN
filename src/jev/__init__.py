"""Byte-frozen, fingerprinted tokenizer sources; nothing else lives here.

`tokenization.py` and `decision_tokenization.py` must stay byte-for-byte identical while token
audits use their fingerprints (AGENTS.md), and each hashes its OWN repository path
(`src/jev/<name>.py`) into its counter identity. They therefore cannot move to
`src/models/decision/` without changing those identities, so this package keeps them.

Their unchanged import statements name modules that moved on 3 December 2026 (layout v5).
`FROZEN_IMPORTS` resolves exactly those names, and only for these two files; active code
imports the current modules directly. The old package `src.cluster` is an empty shim, not an
alias of `src.platform`: importing `src.cluster.preflight` binds `preflight` on its parent, and
on `src.platform` that would shadow the real `src.platform.preflight` (endless recursion).
"""

from __future__ import annotations

import importlib
import importlib.abc
import importlib.util
import sys
import types

#: Import name used inside the frozen files -> current module.
FROZEN_IMPORTS = {
    "src.jev.provider": "src.benchmark.questions.provider",
    "src.jev.requests": "src.benchmark.questions.requests",
    "src.cluster.preflight": "src.benchmark.platform",
}
#: Old parent packages of those names: empty shims, so the import system's parent binding
#: never lands on a current package.
FROZEN_PACKAGES = ("src.cluster",)


class _FrozenImportAlias(importlib.abc.MetaPathFinder, importlib.abc.Loader):
    """Resolve a frozen import name to the already-importable current module."""

    def find_spec(self, fullname, path=None, target=None):
        if fullname not in FROZEN_IMPORTS and fullname not in FROZEN_PACKAGES:
            return None
        return importlib.util.spec_from_loader(fullname, self)

    def create_module(self, spec):
        if spec.name in FROZEN_PACKAGES:
            shim = types.ModuleType(spec.name, "Empty parent of frozen import names (src.jev).")
            shim.__path__ = []
            return shim
        return importlib.import_module(FROZEN_IMPORTS[spec.name])

    def exec_module(self, module):
        return None


if not any(isinstance(finder, _FrozenImportAlias) for finder in sys.meta_path):
    sys.meta_path.insert(0, _FrozenImportAlias())
