#!/bin/bash -l
# Use the validated command emitted by decisionlift.platform.vsc.benchmark_jobs.
#SBATCH --job-name=decisionlift-benchmark
#SBATCH --account=lp_verbekelab
#SBATCH --clusters=mindwell
#SBATCH --partition=batch_graniterapids
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --time=24:00:00
set -euo pipefail
source "${DECISIONLIFT_EXECUTION_ROOT:-${VSC_DATA:?}/DecisionLift}/scripts/slurm/_execution_checkout.sh"
DECISIONLIFT_MANIFEST="${1:?Pass manifest}"
DECISIONLIFT_MANIFEST_HASH="${2:?Pass manifest hash}"
export DECISIONLIFT_CONDA_ENV="${3:?Pass runtime}"
export DECISIONLIFT_STAGING_ROOT="${4:?Pass native project allocation}"
export DECISIONLIFT_PHASE="${5:?Pass output phase}"
source scripts/slurm/_activate_env.sh
# Periodic and final publication cover only this array item's dataset.
DECISIONLIFT_PUBLISH_DATASET="$("$DECISIONLIFT_PYTHON" -m decisionlift.platform.vsc.benchmark_jobs --dataset-for-index --run-manifest "$DECISIONLIFT_MANIFEST" --sha256 "$DECISIONLIFT_MANIFEST_HASH" --index "${SLURM_ARRAY_TASK_ID:?}")"
export DECISIONLIFT_PUBLISH_DATASET
decisionlift_run "${DECISIONLIFT_MONITOR_PYTHON:?}" -m decisionlift.platform.vsc.monitor -- "${DECISIONLIFT_PYTHON:?}" -m decisionlift.platform.vsc.benchmark_jobs --run-manifest "$DECISIONLIFT_MANIFEST" --sha256 "$DECISIONLIFT_MANIFEST_HASH" --index "${SLURM_ARRAY_TASK_ID:?}"
