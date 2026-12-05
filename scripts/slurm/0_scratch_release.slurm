#!/bin/bash -l
# Publish committed results, then remove only reproducible GPFS input/image copies.
#SBATCH --job-name=decisionlift-scratch-release
#SBATCH --account=lp_verbekelab
#SBATCH --clusters=mindwell
#SBATCH --partition=batch_graniterapids
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=2
#SBATCH --time=12:00:00
#SBATCH --output="output/general/0/logs/%x_%j.log"
#SBATCH --error="output/general/0/logs/%x_%j.log"
set -euo pipefail
source "${VSC_DATA:?}/DecisionLift/scripts/storage_environment.sh"
export DECISIONLIFT_PHASE=feature_creation
cd "${VSC_DATA:?}/DecisionLift"
export DECISIONLIFT_STAGING_ROOT="${DECISIONLIFT_DURABLE_ROOT:-${DECISIONLIFT_PROJECT_ROOT:-${VSC_PROJECT_ROOT:-${DECISIONLIFT_PROJECT_ROOT:?Select the allocated durable PROJECT root}}}}"
export DECISIONLIFT_DURABLE_ROOT="$DECISIONLIFT_STAGING_ROOT"
export DECISIONLIFT_RUNTIME_PROFILE=blackwell-cu130
export DECISIONLIFT_CONDA_ENV=DecisionLift
source scripts/activate_conda.sh
selection=(--runtime "${1:?Pass a runtime or all}")
if [[ "$1" == all ]]; then selection=(--all); fi
"${DECISIONLIFT_PYTHON:?}" -m decisionlift.platform.vsc.scratch_capacity "${selection[@]}" "${@:2}"
