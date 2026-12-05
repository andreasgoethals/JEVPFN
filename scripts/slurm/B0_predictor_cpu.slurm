#!/bin/bash -l
#SBATCH --job-name=decisionlift-exp0-predictor-cpu
#SBATCH --account=lp_verbekelab
#SBATCH --clusters=mindwell
#SBATCH --partition=batch_graniterapids
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --time=04:00:00
#SBATCH --output="output/B/B0/logs/%x_%j.log"
#SBATCH --error="output/B/B0/logs/%x_%j.log"
set -euo pipefail
source "${DECISIONLIFT_EXECUTION_ROOT:-${VSC_DATA:?}/DecisionLift}/scripts/slurm/_execution_checkout.sh"
export DECISIONLIFT_PHASE=B0
export DECISIONLIFT_MODEL="${1:?Usage: sbatch script.slurm MODEL ENV_PREFIX [PROJECT_ROOT]}"
export DECISIONLIFT_CONDA_ENV="${2:?Pass the isolated predictor environment prefix}"
export DECISIONLIFT_STAGING_ROOT="${3:-${DECISIONLIFT_DURABLE_ROOT:-${DECISIONLIFT_PROJECT_ROOT:-${VSC_PROJECT_ROOT:-${DECISIONLIFT_PROJECT_ROOT:?Select the allocated durable PROJECT root}}}}}"
case "$DECISIONLIFT_MODEL" in catboost|linear|lightgbm) ;; *) echo "Use the GPU predictor script for this model." >&2; exit 2 ;; esac
source scripts/slurm/_activate_env.sh
decisionlift_run "${DECISIONLIFT_MONITOR_PYTHON:?}" -m decisionlift.platform.vsc.monitor --host-step -- "${DECISIONLIFT_PYTHON:?}" -m decisionlift.evaluations.common.predictor_contracts --model "$DECISIONLIFT_MODEL" --execute
