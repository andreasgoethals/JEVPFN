#!/bin/bash -l
# Exercise the replacement CPU controller and its staged model image on a real B200.
# This is migration evidence; full provider acceptance still requires frozen Experiment 0.
#SBATCH --job-name=decisionlift-control-b200
#SBATCH --account=lp_verbekelab
#SBATCH --clusters=mindwell
#SBATCH --partition=gpu_b200
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --gpus-per-node=1
#SBATCH --time=00:10:00
#SBATCH --output="output/general/0/logs/%x_%j.log"
#SBATCH --error="output/general/0/logs/%x_%j.log"
set -euo pipefail
source "${VSC_DATA:?}/DecisionLift/scripts/storage_environment.sh"
cd "${VSC_DATA:?}/DecisionLift"
export DECISIONLIFT_PHASE=0 DECISIONLIFT_CONDA_ENV=cloudflare
export DECISIONLIFT_DURABLE_ROOT="${DECISIONLIFT_PROJECT_ROOT:-${DECISIONLIFT_PROJECT_ROOT:?Select the allocated durable PROJECT root}}"
source scripts/slurm/_activate_env.sh
"${DECISIONLIFT_MONITOR_PYTHON:?}" -I -c 'import os; from decisionlift.platform.vsc.control_runtime import verify; print("NATIVE_CONTROL_VERIFIED", verify(os.environ["DECISIONLIFT_CONTROL_IMAGE"])["container_id"])'
decisionlift_run "${DECISIONLIFT_MONITOR_PYTHON:?}" -m decisionlift.platform.vsc.monitor -- "${DECISIONLIFT_PYTHON:?}" -m decisionlift.platform.vsc.control_runtime gpu-test
