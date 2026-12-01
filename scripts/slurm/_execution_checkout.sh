#!/bin/bash
# Source at the start of a B/C job. Git stays on DATA and concurrent releases keep separate freezes.
jevpfn_main="$(realpath -e -- "${VSC_DATA:?}/JEVPFN")" || return 2
jevpfn_run_root="$(realpath -e -- "${JEVPFN_EXECUTION_ROOT:-$jevpfn_main}")" || return 2
if [[ "$jevpfn_run_root" != "$jevpfn_main" ]]; then
    jevpfn_commit="${jevpfn_run_root##*/}"
    if [[ "${jevpfn_run_root%/*}" != "$jevpfn_main/output_JEVPFN/manifests/execution_sources" ||
          ! "$jevpfn_commit" =~ ^[0-9a-f]{40}$ ||
          "$(git -C "$jevpfn_run_root" rev-parse HEAD)" != "$jevpfn_commit" ]]; then
        echo "Expected a frozen JEVPFN DATA release" >&2
        return 2
    fi
fi
cd "$jevpfn_run_root" || return 2
export JEVPFN_STORAGE_CONFIG="${JEVPFN_STORAGE_CONFIG:-$jevpfn_main/.vsc-storage.local.json}"
source scripts/storage_environment.sh
