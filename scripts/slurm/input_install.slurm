#!/bin/bash -l
#SBATCH --job-name=decisionlift-input-install
#SBATCH --account=lp_verbekelab
#SBATCH --clusters=mindwell
#SBATCH --partition=batch_graniterapids
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=2
#SBATCH --time=00:30:00
#SBATCH --output="output/general/0/logs/%x_%j.log"
#SBATCH --error="output/general/0/logs/%x_%j.log"
set -euo pipefail
source "${VSC_DATA:?}/DecisionLift/scripts/storage_environment.sh"
cd "${VSC_DATA:?}/DecisionLift"
export DECISIONLIFT_CONDA_ENV=DecisionLift
export DECISIONLIFT_STAGING_ROOT="${DECISIONLIFT_PROJECT_ROOT:-${DECISIONLIFT_PROJECT_ROOT:?Select the allocated durable PROJECT root}}"
source scripts/activate_conda.sh
"$DECISIONLIFT_PYTHON" -m decisionlift.platform.vsc.input_transfer install "$DECISIONLIFT_STAGING_ROOT/DecisionLift/uploads/decision_inputs_v3.zip" --writers-stopped
