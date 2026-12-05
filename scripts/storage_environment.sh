#!/bin/bash
# Explicit private deployment selection; never infer an allocation from the cluster.
if [[ -n "${DECISIONLIFT_DURABLE_ROOT:-${DECISIONLIFT_PROJECT_ROOT:-${VSC_PROJECT_ROOT:-}}}" ]]; then
    export DECISIONLIFT_DURABLE_ROOT="${DECISIONLIFT_DURABLE_ROOT:-${DECISIONLIFT_PROJECT_ROOT:-$VSC_PROJECT_ROOT}}"
    export DECISIONLIFT_PROJECT_ROOT="$DECISIONLIFT_DURABLE_ROOT"
    if [[ "$DECISIONLIFT_DURABLE_ROOT" == /gpfs*/project/* ]]; then export DECISIONLIFT_SHARED_IMMUTABLES=1; fi
    return 0
fi
decisionlift_storage_exports="$(/usr/bin/python3 -I "${BASH_SOURCE[0]%/*}/../decisionlift/platform/vsc/storage_config.py")" || return
eval "$decisionlift_storage_exports"
if [[ "$DECISIONLIFT_DURABLE_ROOT" == /gpfs*/project/* ]]; then export DECISIONLIFT_SHARED_IMMUTABLES=1; fi
unset decisionlift_storage_exports
