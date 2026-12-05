#!/bin/bash
# Source at the start of a qualification or benchmark job. Git stays on DATA and concurrent releases keep separate freezes.
decisionlift_main="$(realpath -e -- "${VSC_DATA:?}/DecisionLift")" || return 2
decisionlift_run_root="$(realpath -e -- "${DECISIONLIFT_EXECUTION_ROOT:-$decisionlift_main}")" || return 2
if [[ "$decisionlift_run_root" != "$decisionlift_main" ]]; then
    decisionlift_commit="${decisionlift_run_root##*/}"
    if [[ "${decisionlift_run_root%/*}" != "$decisionlift_main/output/manifests/execution_sources" ||
          ! "$decisionlift_commit" =~ ^[0-9a-f]{40}$ ||
          "$(git -C "$decisionlift_run_root" rev-parse HEAD)" != "$decisionlift_commit" ]]; then
        echo "Expected a frozen DecisionLift DATA release" >&2
        return 2
    fi
fi
cd "$decisionlift_run_root" || return 2
export DECISIONLIFT_STORAGE_CONFIG="${DECISIONLIFT_STORAGE_CONFIG:-$decisionlift_main/.vsc-storage.local.json}"
source scripts/storage_environment.sh
