#!/bin/bash -l
# Full extraction requires explicit reviewed acceptance in self_hosted.yaml.
#SBATCH --job-name=decisionlift-features
#SBATCH --account=lp_verbekelab
#SBATCH --clusters=mindwell
#SBATCH --partition=gpu_b200
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --gpus-per-node=1
#SBATCH --time=24:00:00
#SBATCH --output="output/general/2_feature_creation/logs/%x_%j.log"
#SBATCH --error="output/general/2_feature_creation/logs/%x_%j.log"
set -euo pipefail
source "${VSC_DATA:?}/DecisionLift/scripts/storage_environment.sh"
export DECISIONLIFT_PHASE=feature_creation
# Arguments survive KU Leuven's clean batch environment; submitting-shell exports do not.
export DECISIONLIFT_PROVIDER="${1:?Usage: sbatch script.slurm PROVIDER [ENV_PREFIX] [PROJECT_ROOT]}"
export DECISIONLIFT_STAGING_ROOT="${3:-${DECISIONLIFT_DURABLE_ROOT:-${DECISIONLIFT_PROJECT_ROOT:-${VSC_PROJECT_ROOT:-${DECISIONLIFT_PROJECT_ROOT:?Select the allocated durable PROJECT root}}}}}"
export DECISIONLIFT_CONDA_ENV="${2:-$DECISIONLIFT_STAGING_ROOT/DecisionLift/environments/$DECISIONLIFT_PROVIDER}"
cd "${VSC_DATA:?}/DecisionLift"
source scripts/slurm/_provider_memory.sh
source scripts/slurm/_activate_env.sh
DECISIONLIFT_FEATURE_ARGS=(--provider "$DECISIONLIFT_PROVIDER" --execute --full)
if [[ -n "${4:-}" ]]; then
    DECISIONLIFT_FEATURE_ARGS+=(--dataset "$4")
    export DECISIONLIFT_PUBLISH_DATASET="$4"
fi
decisionlift_run "${DECISIONLIFT_MONITOR_PYTHON:?}" -m decisionlift.platform.vsc.monitor -- "${DECISIONLIFT_PYTHON:?}" -m decisionlift.features.extraction.self_hosted "${DECISIONLIFT_FEATURE_ARGS[@]}"
