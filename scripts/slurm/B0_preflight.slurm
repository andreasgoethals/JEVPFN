#!/bin/bash -l
#SBATCH --job-name=jevpfn-exp0-after
#SBATCH --account=lp_verbekelab
#SBATCH --clusters=mindwell
#SBATCH --partition=batch_graniterapids
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --time=01:00:00
#SBATCH --output="output_JEVPFN/B/B0/logs/%x_%j.log"
#SBATCH --error="output_JEVPFN/B/B0/logs/%x_%j.log"
set -euo pipefail
source "${JEVPFN_EXECUTION_ROOT:-${VSC_DATA:?}/JEVPFN}/scripts/slurm/_execution_checkout.sh"
export JEVPFN_PHASE=B0
export JEVPFN_CONDA_ENV=JEVPFN
export JEVPFN_STAGING_ROOT="${1:-${JEVPFN_DURABLE_ROOT:-${JEVPFN_PROJECT_ROOT:-${VSC_PROJECT_ROOT:-${JEVPFN_PROJECT_ROOT:?Select the allocated durable PROJECT root}}}}}"
source scripts/slurm/_activate_env.sh
python -m src.platform.preflight --stage B0 --verify-data --tests --cohort "${2:-open_weight}"
