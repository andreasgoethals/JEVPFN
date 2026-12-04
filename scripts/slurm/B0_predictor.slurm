#!/bin/bash -l
#SBATCH --job-name=jevpfn-exp0-predictor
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
source "${JEVPFN_EXECUTION_ROOT:-${VSC_DATA:?}/JEVPFN}/scripts/slurm/_execution_checkout.sh"
export JEVPFN_PHASE=B0
export JEVPFN_MODEL="${1:?Usage: sbatch script.slurm MODEL ENV_PREFIX [PROJECT_ROOT]}"
export JEVPFN_CONDA_ENV="${2:?Pass the isolated predictor environment prefix}"
export JEVPFN_STAGING_ROOT="${3:-${JEVPFN_DURABLE_ROOT:-${JEVPFN_PROJECT_ROOT:-${VSC_PROJECT_ROOT:-${JEVPFN_PROJECT_ROOT:?Select the allocated durable PROJECT root}}}}}"
source scripts/slurm/_activate_env.sh
if [[ "${4:-}" == packing ]]; then
    "${JEVPFN_PYTHON:?}" -m decisionlift.platform.vsc.benchmark_jobs --check-gpu-packing --model "$JEVPFN_MODEL"
    exit
fi
jevpfn_run "${JEVPFN_MONITOR_PYTHON:?}" -m decisionlift.platform.vsc.monitor -- "${JEVPFN_PYTHON:?}" -m decisionlift.evaluations.common.predictor_contracts --model "$JEVPFN_MODEL" --execute
