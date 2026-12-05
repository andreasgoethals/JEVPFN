#!/bin/bash
decisionlift_script_dir="$(cd -- "$(dirname -- "${BASH_SOURCE[0]//\\//}")" && pwd)"
source "$decisionlift_script_dir/storage_environment.sh" || return 2 2>/dev/null || exit 2
# Select sealed model/CPU images; retain the explicit legacy route for custom prefixes.
DECISIONLIFT_REQUESTED_ENV="${DECISIONLIFT_CONDA_ENV:-DecisionLift}"
DECISIONLIFT_RUNTIME_NAME="${DECISIONLIFT_REQUESTED_ENV##*/}"
if [[ "$DECISIONLIFT_RUNTIME_NAME" == tabstar-v1p1 ]]; then DECISIONLIFT_RUNTIME_NAME=tabstar; fi
DECISIONLIFT_RUNTIME_IMAGE="$DECISIONLIFT_RUNTIME_NAME"
if [[ "$DECISIONLIFT_RUNTIME_NAME" == tabstar ]]; then DECISIONLIFT_RUNTIME_IMAGE=tabstar-v1p1; fi
DECISIONLIFT_RUNTIME_BASE="${DECISIONLIFT_STAGING_ROOT:-${DECISIONLIFT_PROJECT_ROOT:-${VSC_PROJECT_ROOT:-${DECISIONLIFT_PROJECT_ROOT:?Select the allocated durable PROJECT root}}}}/DecisionLift"
if [[ "${DECISIONLIFT_SHARED_IMMUTABLES:-0}" == 1 ]]; then DECISIONLIFT_RUNTIME_BASE="$DECISIONLIFT_DURABLE_ROOT/DecisionLift"; fi
if [[ "${SLURM_CLUSTER_NAME:-}" == mindwell ]]; then
    export DECISIONLIFT_RUNTIME_PROFILE="${DECISIONLIFT_RUNTIME_PROFILE:-blackwell-cu130}"
    [[ "$DECISIONLIFT_RUNTIME_PROFILE" == blackwell-cu130 ]] || { echo 'Mindwell requires blackwell-cu130.' >&2; return 2; }
else
    export DECISIONLIFT_RUNTIME_PROFILE="${DECISIONLIFT_RUNTIME_PROFILE:-legacy-cu126}"
fi
case "$DECISIONLIFT_RUNTIME_PROFILE" in
    legacy-cu126) DECISIONLIFT_PACKED_ENV="$DECISIONLIFT_RUNTIME_BASE/containers/$DECISIONLIFT_RUNTIME_IMAGE" ;;
    blackwell-cu130) DECISIONLIFT_PACKED_ENV="$DECISIONLIFT_RUNTIME_BASE/containers/blackwell-cu130/$DECISIONLIFT_RUNTIME_IMAGE" ;;
    *) echo 'Unknown runtime profile.' >&2; return 2 ;;
esac
unset DECISIONLIFT_CONTAINER_PROVIDER DECISIONLIFT_CONTAINER_ID DECISIONLIFT_MONITOR_PYTHON DECISIONLIFT_NVIDIA_SMI
case "$DECISIONLIFT_RUNTIME_NAME" in
    cloudflare|intern|liquid|liquid_lfm3|strands|perplexity|h2o|sii|kev|decision3|nimble|glide|mammoth|drex_max|knowline|sieve|catboost|tabpfn_3_5|tabicl_v2|limix_2|kumo_tabular|linear|lightgbm|tabstar|contexttab|ag_mm|e5_tar)
        if [[ "$DECISIONLIFT_REQUESTED_ENV" == "$DECISIONLIFT_RUNTIME_NAME" ]]; then
            DECISIONLIFT_REQUESTED_ENV="$DECISIONLIFT_RUNTIME_BASE/environments/$DECISIONLIFT_RUNTIME_NAME"
            export DECISIONLIFT_CONDA_ENV="$DECISIONLIFT_REQUESTED_ENV"
        fi
        if [[ ( "$DECISIONLIFT_REQUESTED_ENV" == "$DECISIONLIFT_RUNTIME_BASE/environments/$DECISIONLIFT_RUNTIME_NAME" || "$DECISIONLIFT_REQUESTED_ENV" == "$DECISIONLIFT_PACKED_ENV" ) && -f "$DECISIONLIFT_PACKED_ENV/_JEVPFN_CONTAINER.json" ]]; then
            export DECISIONLIFT_CONDA_ENV=DecisionLift
            source scripts/activate_conda.sh || return
            DECISIONLIFT_RUNTIME_EXPORTS="$("${DECISIONLIFT_PYTHON:?}" -m decisionlift.platform.vsc.containers verify "$DECISIONLIFT_RUNTIME_NAME" --shell)" || return
            eval "$DECISIONLIFT_RUNTIME_EXPORTS"
            # Keep telemetry in the CPU controller, separate from the model interpreter.
            export DECISIONLIFT_MONITOR_PYTHON="$DECISIONLIFT_PYTHON"
            export DECISIONLIFT_NVIDIA_SMI="$(type -P nvidia-smi || true)"
            export DECISIONLIFT_CONDA_ENV="$DECISIONLIFT_REQUESTED_ENV"
            # Clear the WHOLE host activation stack before the image initializes Conda.
            # Leaving CONDA_SHLVL=2 without CONDA_PREFIX makes its activator dereference None.
            for DECISIONLIFT_HOST_CONDA_VARIABLE in ${!CONDA_@} ${!_CONDA_@}; do
                unset "$DECISIONLIFT_HOST_CONDA_VARIABLE"
            done
            unset _CE_M _CE_CONDA
            unset -f conda __conda_activate __conda_exe __conda_reactivate __conda_hashr
            export PATH="$DECISIONLIFT_PACKED_ENV/bin:$PATH"
            export DECISIONLIFT_PYTHON="$DECISIONLIFT_PACKED_ENV/bin/python"
            if [[ "${SLURM_GPUS_ON_NODE:-0}" != 0 || "${SLURM_JOB_PARTITION:-}" == gpu* ]]; then
                export APPTAINER_NV=1 SINGULARITY_NV=1
            fi
            hash -r
            "$DECISIONLIFT_PYTHON" -I -c 'import sys; assert sys.version_info[:2] == (3,12); print("DecisionLift packed Python:", sys.executable)' || return
            if [[ "${SLURM_CLUSTER_NAME:-}" == mindwell && "${SLURM_JOB_PARTITION:-}" == gpu* ]]; then
                "$DECISIONLIFT_PYTHON" -m decisionlift.platform.vsc.runtime_profiles --check-gpu || return
            fi
            return
        fi
        if [[ "$DECISIONLIFT_RUNTIME_PROFILE" == blackwell-cu130 ]]; then
            echo "No sealed Blackwell runtime: $DECISIONLIFT_PACKED_ENV. Build or stage it before submission." >&2
            return 2
        fi
        ;;
esac
source scripts/activate_conda.sh || return
export DECISIONLIFT_MONITOR_PYTHON="$DECISIONLIFT_PYTHON"
export DECISIONLIFT_NVIDIA_SMI="$(type -P nvidia-smi || true)"
