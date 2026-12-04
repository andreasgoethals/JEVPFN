#!/bin/bash -l
#SBATCH --job-name=jevpfn-tar
#SBATCH --account=lp_verbekelab
#SBATCH --clusters=mindwell
#SBATCH --partition=gpu_b200
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --gpus-per-node=1
#SBATCH --time=24:00:00
#SBATCH --array=0-4
#SBATCH --output="output/B/B3/logs/%x_%A_%a.log"
#SBATCH --error="output/B/B3/logs/%x_%A_%a.log"
set -euo pipefail
source "${JEVPFN_EXECUTION_ROOT:-${VSC_DATA:?}/JEVPFN}/scripts/slurm/_execution_checkout.sh"
export JEVPFN_PHASE=B3
export JEVPFN_STORAGE_MODE=tar_preparation
export JEVPFN_CONDA_ENV=e5_tar
export JEVPFN_RUNTIME_PROFILE=blackwell-cu130
export JEVPFN_STAGING_ROOT="${JEVPFN_DURABLE_ROOT:?Select the allocated GPFS PROJECT root}"
source scripts/slurm/_activate_env.sh
export TMPDIR="$XDG_CACHE_HOME/trainer"
mkdir -p "$TMPDIR"
jevpfn_run "${JEVPFN_MONITOR_PYTHON:?}" -m decisionlift.platform.vsc.monitor --host-step -- "${JEVPFN_PYTHON:?}" -m decisionlift.models.encoders.tar --dataset "${1:?Dataset ID}" --fold "${SLURM_ARRAY_TASK_ID:?}" --execute
