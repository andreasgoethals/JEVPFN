#!/bin/bash -l
# Validate the actual native B200 filesystem on two CPU nodes, without loading CUDA.
# One hour: the exit publication of a staged store can take ~15 min (job 11839489, 21-11-2026).
#SBATCH --job-name=decisionlift-exp0-storage-gpfs
#SBATCH --account=lp_verbekelab
#SBATCH --clusters=mindwell
#SBATCH --partition=batch_graniterapids
#SBATCH --nodes=2
#SBATCH --ntasks=2
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=1
#SBATCH --time=01:00:00
#SBATCH --output="output/general/0/logs/%x_%j.log"
#SBATCH --error="output/general/0/logs/%x_%j.log"
set -euo pipefail
source "${VSC_DATA:?}/DecisionLift/scripts/storage_environment.sh"
cd "${VSC_DATA:?}/DecisionLift"
export DECISIONLIFT_PHASE=0
export DECISIONLIFT_CONDA_ENV=DecisionLift
export DECISIONLIFT_STORAGE_MODE=scratch_mirror
export DECISIONLIFT_RUNTIME_PROFILE=blackwell-cu130
export DECISIONLIFT_DURABLE_ROOT="${DECISIONLIFT_DURABLE_ROOT:-${DECISIONLIFT_PROJECT_ROOT:-${VSC_PROJECT_ROOT:-${DECISIONLIFT_PROJECT_ROOT:?Select the allocated durable PROJECT root}}}}"
export DECISIONLIFT_STORAGE_RUNTIME="${1:?Pass a staged runtime}"
source scripts/activate_conda.sh
DECISIONLIFT_STAGING_ROOT="$("${DECISIONLIFT_PYTHON:?}" -m decisionlift.platform.vsc.scratch_stage path --runtime "$DECISIONLIFT_STORAGE_RUNTIME")"
export DECISIONLIFT_STAGING_ROOT
export SLURM_EXPORT_ENV=ALL
export PYTHONUNBUFFERED=1 PYTHONDONTWRITEBYTECODE=1
"$DECISIONLIFT_PYTHON" -m decisionlift.platform.vsc.freeze
"$DECISIONLIFT_PYTHON" -m decisionlift.platform.vsc.scratch_stage run --runtime "$DECISIONLIFT_STORAGE_RUNTIME" -- "$DECISIONLIFT_PYTHON" -m decisionlift.platform.vsc.storage_contracts --execute
