#!/bin/bash -l
decisionlift_script_dir="$(cd -- "$(dirname -- "${BASH_SOURCE[0]//\\//}")" && pwd)"
source "$decisionlift_script_dir/storage_environment.sh" || return 2 2>/dev/null || exit 2
# One resumable launcher for all open-weight setup/testing branches; no extraction.
# Preview: bash scripts/test_all.sh
# Run:     bash scripts/test_all.sh --execute --watch
set -euo pipefail
cd "${VSC_DATA:?}/DecisionLift"
export DECISIONLIFT_STAGING_ROOT="${DECISIONLIFT_STAGING_ROOT:-${DECISIONLIFT_DURABLE_ROOT:?Select the allocated durable PROJECT root}}"
export DECISIONLIFT_RUNTIME_PROFILE=blackwell-cu130
export DECISIONLIFT_CONDA_ENV=DecisionLift
source scripts/activate_conda.sh
exec "${DECISIONLIFT_PYTHON:?}" -u -m decisionlift.platform.vsc.setup_extractors --all "$@"
