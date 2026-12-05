#!/bin/bash -l
#SBATCH --job-name=decisionlift-exp0-predictor
#SBATCH --account=lp_verbekelab
#SBATCH --clusters=mindwell
#SBATCH --partition=gpu_b200
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --gpus-per-node=1
#SBATCH --time=04:00:00
#SBATCH --output="output/B/B0/logs/%x_%j.log"
#SBATCH --error="output/B/B0/logs/%x_%j.log"
set -euo pipefail
source "${DECISIONLIFT_EXECUTION_ROOT:-${VSC_DATA:?}/DecisionLift}/scripts/slurm/_execution_checkout.sh"
export DECISIONLIFT_PHASE=B0
export DECISIONLIFT_MODEL="${1:?Usage: sbatch script.slurm MODEL ENV_PREFIX [PROJECT_ROOT]}"
export DECISIONLIFT_CONDA_ENV="${2:?Pass the isolated predictor environment prefix}"
export DECISIONLIFT_STAGING_ROOT="${3:-${DECISIONLIFT_DURABLE_ROOT:-${DECISIONLIFT_PROJECT_ROOT:-${VSC_PROJECT_ROOT:-${DECISIONLIFT_PROJECT_ROOT:?Select the allocated durable PROJECT root}}}}}"
source scripts/slurm/_activate_env.sh
if [[ "${4:-}" == packing ]]; then
    "${DECISIONLIFT_PYTHON:?}" -m decisionlift.platform.vsc.benchmark_jobs --check-gpu-packing --model "$DECISIONLIFT_MODEL"
    exit
fi
decisionlift_run "${DECISIONLIFT_MONITOR_PYTHON:?}" -m decisionlift.platform.vsc.monitor -- "${DECISIONLIFT_PYTHON:?}" -m decisionlift.evaluations.common.predictor_contracts --model "$DECISIONLIFT_MODEL" --execute
