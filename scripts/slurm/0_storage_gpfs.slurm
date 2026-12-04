#!/bin/bash -l
# Validate the actual native B200 filesystem on two CPU nodes, without loading CUDA.
# One hour: the exit publication of a staged store can take ~15 min (job 11839489, 21-11-2026).
#SBATCH --job-name=jevpfn-exp0-storage-gpfs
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
source "${VSC_DATA:?}/JEVPFN/scripts/storage_environment.sh"
cd "${VSC_DATA:?}/JEVPFN"
export JEVPFN_PHASE=0
export JEVPFN_CONDA_ENV=JEVPFN
export JEVPFN_STORAGE_MODE=scratch_mirror
export JEVPFN_RUNTIME_PROFILE=blackwell-cu130
export JEVPFN_DURABLE_ROOT="${JEVPFN_DURABLE_ROOT:-${JEVPFN_PROJECT_ROOT:-${VSC_PROJECT_ROOT:-${JEVPFN_PROJECT_ROOT:?Select the allocated durable PROJECT root}}}}"
export JEVPFN_STORAGE_RUNTIME="${1:?Pass a staged runtime}"
source scripts/activate_conda.sh
JEVPFN_STAGING_ROOT="$("${JEVPFN_PYTHON:?}" -m decisionlift.platform.vsc.scratch_stage path --runtime "$JEVPFN_STORAGE_RUNTIME")"
export JEVPFN_STAGING_ROOT
export SLURM_EXPORT_ENV=ALL
export PYTHONUNBUFFERED=1 PYTHONDONTWRITEBYTECODE=1
"$JEVPFN_PYTHON" -m decisionlift.platform.vsc.freeze
"$JEVPFN_PYTHON" -m decisionlift.platform.vsc.scratch_stage run --runtime "$JEVPFN_STORAGE_RUNTIME" -- "$JEVPFN_PYTHON" -m decisionlift.platform.vsc.storage_contracts --execute
