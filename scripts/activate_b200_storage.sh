#!/bin/bash
decisionlift_script_dir="$(cd -- "$(dirname -- "${BASH_SOURCE[0]//\\//}")" && pwd)"
source "$decisionlift_script_dir/storage_environment.sh" || return 2 2>/dev/null || exit 2
# Host bootstrap; no downloads/copies occur while a GPU waits.
if [[ "${DECISIONLIFT_STORAGE_MODE:-}" == tar_preparation ]]; then
    [[ "${SLURM_CLUSTER_NAME:-}" == mindwell && "${DECISIONLIFT_CONDA_ENV:-}" == e5_tar && "${DECISIONLIFT_DURABLE_ROOT:-}" == /gpfs*/project/* ]] || { echo 'TAR requires its sealed Mindwell runtime and native GPFS PROJECT.' >&2; return 2; }
    export DECISIONLIFT_SHARED_IMMUTABLES=1 DECISIONLIFT_RUNTIME_PROFILE=blackwell-cu130
    export DECISIONLIFT_STAGING_ROOT="$DECISIONLIFT_DURABLE_ROOT"
    # Fold-specific immutable bundles publish atomically; Trainer checkpoints use native scratch.
elif [[ "${DECISIONLIFT_STORAGE_MODE:-}" == native_fixture ]]; then
    [[ "${SLURM_CLUSTER_NAME:-}" == mindwell && "${SLURM_JOB_PARTITION:-}" == gpu_b200 &&
       "${DECISIONLIFT_DURABLE_ROOT:-}" == /gpfs*/project/* &&
       "${DECISIONLIFT_PHASE:-}" == B0 && -n "${DECISIONLIFT_MODEL:-}" ]] || {
        echo 'Native fixtures require a bounded B0 predictor job on Mindwell B200.' >&2
        return 2
    }
    # Fixtures publish to their own run namespace on GPFS.
    export DECISIONLIFT_SHARED_IMMUTABLES=1 DECISIONLIFT_RUNTIME_PROFILE=blackwell-cu130
    export DECISIONLIFT_STAGING_ROOT="$DECISIONLIFT_DURABLE_ROOT"
elif [[ "${DECISIONLIFT_STORAGE_MODE:-}" == a0_pilot || "${DECISIONLIFT_STORAGE_MODE:-}" == a2_replay ]]; then
    [[ "${SLURM_CLUSTER_NAME:-}" == mindwell && "${SLURM_JOB_PARTITION:-}" == gpu_b200 &&
       "${DECISIONLIFT_DURABLE_ROOT:-}" == /gpfs*/project/* &&
       ( "${DECISIONLIFT_STORAGE_MODE}:${DECISIONLIFT_PHASE:-}" == a0_pilot:A0 || "${DECISIONLIFT_STORAGE_MODE}:${DECISIONLIFT_PHASE:-}" == a2_replay:A2 ) ]] || {
        echo 'Replay requires the matching A0 or A2 phase, Mindwell B200 and native GPFS PROJECT.' >&2
        return 2
    }
    export DECISIONLIFT_SHARED_IMMUTABLES=1 DECISIONLIFT_RUNTIME_PROFILE=blackwell-cu130
    export DECISIONLIFT_STAGING_ROOT="$DECISIONLIFT_DURABLE_ROOT"
    # Each model/dataset replay writes its own locked A0 or A2 database.
elif [[ "${SLURM_CLUSTER_NAME:-}" == mindwell && ( "${SLURM_JOB_PARTITION:-}" == gpu* || "${DECISIONLIFT_STORAGE_MODE:-}" == scratch_mirror ) ]]; then
    export DECISIONLIFT_STORAGE_MODE=scratch_mirror DECISIONLIFT_RUNTIME_PROFILE=blackwell-cu130
    export DECISIONLIFT_DURABLE_ROOT="${DECISIONLIFT_DURABLE_ROOT:-${DECISIONLIFT_PROJECT_ROOT:-${VSC_PROJECT_ROOT:-${DECISIONLIFT_PROJECT_ROOT:?Select the allocated durable PROJECT root}}}}"
    if [[ "$DECISIONLIFT_DURABLE_ROOT" == /gpfs*/project/* ]]; then
        export DECISIONLIFT_SHARED_IMMUTABLES=1
    fi
    DECISIONLIFT_SAVED_RUNTIME="${DECISIONLIFT_CONDA_ENV:?}"
    export DECISIONLIFT_SCRATCH_RUNTIME="${DECISIONLIFT_SAVED_RUNTIME##*/}"
    export DECISIONLIFT_CONDA_ENV=DecisionLift
    source scripts/activate_conda.sh || return
    DECISIONLIFT_NATIVE_ROOT="$("${DECISIONLIFT_PYTHON:?}" -m decisionlift.platform.vsc.scratch_stage path --runtime "$DECISIONLIFT_SCRATCH_RUNTIME")" || return
    export DECISIONLIFT_STAGING_ROOT="$DECISIONLIFT_NATIVE_ROOT"
    export DECISIONLIFT_CONDA_ENV="$DECISIONLIFT_SCRATCH_RUNTIME"
    [[ -f "$DECISIONLIFT_STAGING_ROOT/DecisionLift/_JEVPFN_WORKSPACE.json" ]] || { echo 'Run the CPU GPFS staging job first.' >&2; return 2; }
fi

decisionlift_run() {
    if [[ "${DECISIONLIFT_STORAGE_MODE:-}" == scratch_mirror ]]; then
        "${DECISIONLIFT_MONITOR_PYTHON:?}" -m decisionlift.platform.vsc.scratch_stage run --runtime "${DECISIONLIFT_SCRATCH_RUNTIME:?}" -- "$@"
    else
        "$@"
    fi
}
