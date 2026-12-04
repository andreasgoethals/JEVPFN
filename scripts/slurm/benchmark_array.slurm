#!/bin/bash -l
# Use the validated command emitted by decisionlift.platform.vsc.benchmark_jobs.
#SBATCH --job-name=jevpfn-benchmark
#SBATCH --account=lp_verbekelab
#SBATCH --clusters=mindwell
#SBATCH --partition=batch_graniterapids
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --time=24:00:00
set -euo pipefail
source "${JEVPFN_EXECUTION_ROOT:-${VSC_DATA:?}/JEVPFN}/scripts/slurm/_execution_checkout.sh"
JEVPFN_MANIFEST="${1:?Pass manifest}"
JEVPFN_MANIFEST_HASH="${2:?Pass manifest hash}"
export JEVPFN_CONDA_ENV="${3:?Pass runtime}"
export JEVPFN_STAGING_ROOT="${4:?Pass native project allocation}"
export JEVPFN_PHASE="${5:?Pass output phase}"
source scripts/slurm/_activate_env.sh
# Periodic and final publication cover only this array item's dataset.
JEVPFN_PUBLISH_DATASET="$("$JEVPFN_PYTHON" -m decisionlift.platform.vsc.benchmark_jobs --dataset-for-index --run-manifest "$JEVPFN_MANIFEST" --sha256 "$JEVPFN_MANIFEST_HASH" --index "${SLURM_ARRAY_TASK_ID:?}")"
export JEVPFN_PUBLISH_DATASET
jevpfn_run "${JEVPFN_MONITOR_PYTHON:?}" -m decisionlift.platform.vsc.monitor -- "${JEVPFN_PYTHON:?}" -m decisionlift.platform.vsc.benchmark_jobs --run-manifest "$JEVPFN_MANIFEST" --sha256 "$JEVPFN_MANIFEST_HASH" --index "${SLURM_ARRAY_TASK_ID:?}"
