#!/bin/bash
jevpfn_script_dir="$(cd -- "$(dirname -- "${BASH_SOURCE[0]//\\//}")" && pwd)"
source "$jevpfn_script_dir/storage_environment.sh" || return 2 2>/dev/null || exit 2
# Select sealed model/CPU images; retain the explicit legacy route for custom prefixes.
JEVPFN_REQUESTED_ENV="${JEVPFN_CONDA_ENV:-JEVPFN}"
JEVPFN_RUNTIME_NAME="${JEVPFN_REQUESTED_ENV##*/}"
if [[ "$JEVPFN_RUNTIME_NAME" == tabstar-v1p1 ]]; then JEVPFN_RUNTIME_NAME=tabstar; fi
JEVPFN_RUNTIME_IMAGE="$JEVPFN_RUNTIME_NAME"
if [[ "$JEVPFN_RUNTIME_NAME" == tabstar ]]; then JEVPFN_RUNTIME_IMAGE=tabstar-v1p1; fi
JEVPFN_RUNTIME_BASE="${JEVPFN_STAGING_ROOT:-${JEVPFN_PROJECT_ROOT:-${VSC_PROJECT_ROOT:-${JEVPFN_PROJECT_ROOT:?Select the allocated durable PROJECT root}}}}/JEVPFN"
if [[ "${JEVPFN_SHARED_IMMUTABLES:-0}" == 1 ]]; then JEVPFN_RUNTIME_BASE="$JEVPFN_DURABLE_ROOT/JEVPFN"; fi
if [[ "${SLURM_CLUSTER_NAME:-}" == mindwell ]]; then
    export JEVPFN_RUNTIME_PROFILE="${JEVPFN_RUNTIME_PROFILE:-blackwell-cu130}"
    [[ "$JEVPFN_RUNTIME_PROFILE" == blackwell-cu130 ]] || { echo 'Mindwell requires blackwell-cu130.' >&2; return 2; }
else
    export JEVPFN_RUNTIME_PROFILE="${JEVPFN_RUNTIME_PROFILE:-legacy-cu126}"
fi
case "$JEVPFN_RUNTIME_PROFILE" in
    legacy-cu126) JEVPFN_PACKED_ENV="$JEVPFN_RUNTIME_BASE/containers/$JEVPFN_RUNTIME_IMAGE" ;;
    blackwell-cu130) JEVPFN_PACKED_ENV="$JEVPFN_RUNTIME_BASE/containers/blackwell-cu130/$JEVPFN_RUNTIME_IMAGE" ;;
    *) echo 'Unknown runtime profile.' >&2; return 2 ;;
esac
unset JEVPFN_CONTAINER_PROVIDER JEVPFN_CONTAINER_ID JEVPFN_MONITOR_PYTHON JEVPFN_NVIDIA_SMI
case "$JEVPFN_RUNTIME_NAME" in
    cloudflare|intern|liquid|liquid_lfm3|strands|perplexity|h2o|sii|kev|decision3|nimble|glide|mammoth|drex_max|knowline|sieve|catboost|tabpfn_3_5|tabicl_v2|limix_2|kumo_tabular|linear|lightgbm|tabstar|contexttab|ag_mm|e5_tar)
        if [[ "$JEVPFN_REQUESTED_ENV" == "$JEVPFN_RUNTIME_NAME" ]]; then
            JEVPFN_REQUESTED_ENV="$JEVPFN_RUNTIME_BASE/environments/$JEVPFN_RUNTIME_NAME"
            export JEVPFN_CONDA_ENV="$JEVPFN_REQUESTED_ENV"
        fi
        if [[ ( "$JEVPFN_REQUESTED_ENV" == "$JEVPFN_RUNTIME_BASE/environments/$JEVPFN_RUNTIME_NAME" || "$JEVPFN_REQUESTED_ENV" == "$JEVPFN_PACKED_ENV" ) && -f "$JEVPFN_PACKED_ENV/_JEVPFN_CONTAINER.json" ]]; then
            export JEVPFN_CONDA_ENV=JEVPFN
            source scripts/activate_conda.sh || return
            JEVPFN_RUNTIME_EXPORTS="$("${JEVPFN_PYTHON:?}" -m decisionlift.platform.vsc.containers verify "$JEVPFN_RUNTIME_NAME" --shell)" || return
            eval "$JEVPFN_RUNTIME_EXPORTS"
            # Keep telemetry in the CPU controller, separate from the model interpreter.
            export JEVPFN_MONITOR_PYTHON="$JEVPFN_PYTHON"
            export JEVPFN_NVIDIA_SMI="$(type -P nvidia-smi || true)"
            export JEVPFN_CONDA_ENV="$JEVPFN_REQUESTED_ENV"
            # Clear the WHOLE host activation stack before the image initializes Conda.
            # Leaving CONDA_SHLVL=2 without CONDA_PREFIX makes its activator dereference None.
            for JEVPFN_HOST_CONDA_VARIABLE in ${!CONDA_@} ${!_CONDA_@}; do
                unset "$JEVPFN_HOST_CONDA_VARIABLE"
            done
            unset _CE_M _CE_CONDA
            unset -f conda __conda_activate __conda_exe __conda_reactivate __conda_hashr
            export PATH="$JEVPFN_PACKED_ENV/bin:$PATH"
            export JEVPFN_PYTHON="$JEVPFN_PACKED_ENV/bin/python"
            if [[ "${SLURM_GPUS_ON_NODE:-0}" != 0 || "${SLURM_JOB_PARTITION:-}" == gpu* ]]; then
                export APPTAINER_NV=1 SINGULARITY_NV=1
            fi
            hash -r
            "$JEVPFN_PYTHON" -I -c 'import sys; assert sys.version_info[:2] == (3,12); print("JEVPFN packed Python:", sys.executable)' || return
            if [[ "${SLURM_CLUSTER_NAME:-}" == mindwell && "${SLURM_JOB_PARTITION:-}" == gpu* ]]; then
                "$JEVPFN_PYTHON" -m decisionlift.platform.vsc.runtime_profiles --check-gpu || return
            fi
            return
        fi
        if [[ "$JEVPFN_RUNTIME_PROFILE" == blackwell-cu130 ]]; then
            echo "No sealed Blackwell runtime: $JEVPFN_PACKED_ENV. Build or stage it before submission." >&2
            return 2
        fi
        ;;
esac
source scripts/activate_conda.sh || return
export JEVPFN_MONITOR_PYTHON="$JEVPFN_PYTHON"
export JEVPFN_NVIDIA_SMI="$(type -P nvidia-smi || true)"
