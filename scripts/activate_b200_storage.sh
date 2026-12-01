#!/bin/bash
jevpfn_script_dir="$(cd -- "$(dirname -- "${BASH_SOURCE[0]//\\//}")" && pwd)"
source "$jevpfn_script_dir/storage_environment.sh" || return 2 2>/dev/null || exit 2
# Host bootstrap; no downloads/copies occur while a GPU waits.
if [[ "${JEVPFN_STORAGE_MODE:-}" == tar_preparation ]]; then
    [[ "${SLURM_CLUSTER_NAME:-}" == mindwell && "${JEVPFN_CONDA_ENV:-}" == e5_tar && "${JEVPFN_DURABLE_ROOT:-}" == /gpfs*/project/* ]] || { echo 'TAR requires its sealed Mindwell runtime and native GPFS PROJECT.' >&2; return 2; }
    export JEVPFN_SHARED_IMMUTABLES=1 JEVPFN_RUNTIME_PROFILE=blackwell-cu130
    export JEVPFN_STAGING_ROOT="$JEVPFN_DURABLE_ROOT"
    # Fold-specific immutable bundles publish atomically; Trainer checkpoints use native scratch.
elif [[ "${JEVPFN_STORAGE_MODE:-}" == strands_study ]]; then
    [[ "${SLURM_CLUSTER_NAME:-}" == mindwell && "${SLURM_JOB_PARTITION:-}" == gpu_b200 &&
       "${JEVPFN_DURABLE_ROOT:-}" == /gpfs*/project/* && "${JEVPFN_PROVIDER:-}" == strands &&
       ( "${JEVPFN_PHASE:-}" == C1 || "${JEVPFN_PHASE:-}" == C2 ) ]] || {
        echo 'Strands study jobs require C1/C2, Mindwell B200 and native GPFS PROJECT.' >&2
        return 2
    }
    # Each dataset/fit has its own locked output. No feature-creation workspace is a dependency.
    export JEVPFN_SHARED_IMMUTABLES=1 JEVPFN_RUNTIME_PROFILE=blackwell-cu130
    export JEVPFN_STAGING_ROOT="$JEVPFN_DURABLE_ROOT"
elif [[ "${JEVPFN_STORAGE_MODE:-}" == native_fixture ]]; then
    [[ "${SLURM_CLUSTER_NAME:-}" == mindwell && "${SLURM_JOB_PARTITION:-}" == gpu_b200 &&
       "${JEVPFN_DURABLE_ROOT:-}" == /gpfs*/project/* &&
       ( "${JEVPFN_PHASE:-}:${JEVPFN_PROVIDER:-}" == C0:strands ||
         ( "${JEVPFN_PHASE:-}" == B0 && -n "${JEVPFN_MODEL:-}" ) ) ]] || {
        echo 'Native fixtures require a bounded B0 predictor or C0 Strands job on Mindwell B200.' >&2
        return 2
    }
    # Fixtures publish to their own run or dataset/cell namespace on GPFS.
    export JEVPFN_SHARED_IMMUTABLES=1 JEVPFN_RUNTIME_PROFILE=blackwell-cu130
    export JEVPFN_STAGING_ROOT="$JEVPFN_DURABLE_ROOT"
elif [[ "${JEVPFN_STORAGE_MODE:-}" == a0_pilot || "${JEVPFN_STORAGE_MODE:-}" == a2_replay ]]; then
    [[ "${SLURM_CLUSTER_NAME:-}" == mindwell && "${SLURM_JOB_PARTITION:-}" == gpu_b200 &&
       "${JEVPFN_DURABLE_ROOT:-}" == /gpfs*/project/* &&
       ( "${JEVPFN_STORAGE_MODE}:${JEVPFN_PHASE:-}" == a0_pilot:A0 || "${JEVPFN_STORAGE_MODE}:${JEVPFN_PHASE:-}" == a2_replay:A2 ) ]] || {
        echo 'Replay requires the matching A0 or A2 phase, Mindwell B200 and native GPFS PROJECT.' >&2
        return 2
    }
    export JEVPFN_SHARED_IMMUTABLES=1 JEVPFN_RUNTIME_PROFILE=blackwell-cu130
    export JEVPFN_STAGING_ROOT="$JEVPFN_DURABLE_ROOT"
    # Each model/dataset replay writes its own locked A0 or A2 database.
elif [[ "${SLURM_CLUSTER_NAME:-}" == mindwell && ( "${SLURM_JOB_PARTITION:-}" == gpu* || "${JEVPFN_STORAGE_MODE:-}" == scratch_mirror ) ]]; then
    export JEVPFN_STORAGE_MODE=scratch_mirror JEVPFN_RUNTIME_PROFILE=blackwell-cu130
    export JEVPFN_DURABLE_ROOT="${JEVPFN_DURABLE_ROOT:-${JEVPFN_PROJECT_ROOT:-${VSC_PROJECT_ROOT:-${JEVPFN_PROJECT_ROOT:?Select the allocated durable PROJECT root}}}}"
    if [[ "$JEVPFN_DURABLE_ROOT" == /gpfs*/project/* ]]; then
        export JEVPFN_SHARED_IMMUTABLES=1
    fi
    JEVPFN_SAVED_RUNTIME="${JEVPFN_CONDA_ENV:?}"
    export JEVPFN_SCRATCH_RUNTIME="${JEVPFN_SAVED_RUNTIME##*/}"
    export JEVPFN_CONDA_ENV=JEVPFN
    source scripts/activate_conda.sh || return
    JEVPFN_NATIVE_ROOT="$("${JEVPFN_PYTHON:?}" -m src.cluster.scratch_stage path --runtime "$JEVPFN_SCRATCH_RUNTIME")" || return
    export JEVPFN_STAGING_ROOT="$JEVPFN_NATIVE_ROOT"
    export JEVPFN_CONDA_ENV="$JEVPFN_SCRATCH_RUNTIME"
    [[ -f "$JEVPFN_STAGING_ROOT/JEVPFN/_JEVPFN_WORKSPACE.json" ]] || { echo 'Run the CPU GPFS staging job first.' >&2; return 2; }
fi

jevpfn_run() {
    if [[ "${JEVPFN_STORAGE_MODE:-}" == scratch_mirror ]]; then
        "${JEVPFN_MONITOR_PYTHON:?}" -m src.cluster.scratch_stage run --runtime "${JEVPFN_SCRATCH_RUNTIME:?}" -- "$@"
    else
        "$@"
    fi
}
