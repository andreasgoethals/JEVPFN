#!/bin/bash
decisionlift_script_dir="$(cd -- "$(dirname -- "${BASH_SOURCE[0]//\\//}")" && pwd)"
source "$decisionlift_script_dir/storage_environment.sh" || return 2 2>/dev/null || exit 2
# Source from a login/setup shell or a Slurm job. This never installs packages.
# Keep interpreter selection identical before installation and during experiments.
decisionlift_activate_conda() {
    unset DECISIONLIFT_PYTHON  # A rejected control image must not leave a previous interpreter selected.
    local control_root="${DECISIONLIFT_DURABLE_ROOT:-${DECISIONLIFT_PROJECT_ROOT:-${VSC_PROJECT_ROOT:-${DECISIONLIFT_PROJECT_ROOT:?Select the allocated durable PROJECT root}}}}/DecisionLift/containers"
    if [[ "${DECISIONLIFT_CONTROL_LEGACY:-0}" != 1 && ( "${DECISIONLIFT_CONTROL_TEST:-0}" == 1 || -f "$control_root/control.active.json" ) && "${DECISIONLIFT_CONDA_ENV:-DecisionLift}" == DecisionLift ]]; then
        local control_image="${DECISIONLIFT_STAGING_ROOT:-${control_root%/DecisionLift/containers}}/DecisionLift/containers/control-v1"
        if [[ "${DECISIONLIFT_SHARED_IMMUTABLES:-0}" == 1 ]]; then control_image="$control_root/control-v1"; fi
        source scripts/activate_control.sh "$control_image"
        return $?
    fi
    if declare -F deactivate >/dev/null; then deactivate || return; fi
    unset VIRTUAL_ENV PYTHONHOME PYTHONPATH
    export PYTHONNOUSERSITE=1
    source "${VSC_DATA:?}/miniconda3/etc/profile.d/conda.sh" || return
    conda activate "${DECISIONLIFT_CONDA_ENV:-DecisionLift}" || return
    # Aliases/functions can shadow even a correctly ordered PATH in interactive shells.
    unalias python python3 pip pip3 2>/dev/null || true
    unset -f python python3 pip pip3 2>/dev/null || true
    export PATH="${CONDA_PREFIX:?}/bin:$PATH"
    hash -r
    # DATA can have both /data and /vsc-hard-mounts spellings; compare real locations.
    "$CONDA_PREFIX/bin/python" -I -c 'import os,sys; from pathlib import Path; assert Path(sys.prefix).resolve() == Path(os.environ["CONDA_PREFIX"]).resolve(), "Wrong Conda interpreter"; assert sys.version_info[:2] == (3,12), "DecisionLift requires Python 3.12"; print("DecisionLift Python:", sys.executable)' || return
    export DECISIONLIFT_PYTHON="$CONDA_PREFIX/bin/python"
}

decisionlift_activate_conda
