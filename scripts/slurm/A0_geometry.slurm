#!/bin/bash -l
#SBATCH --job-name=decisionlift-A0-geometry
#SBATCH --account=lp_verbekelab
#SBATCH --clusters=mindwell
#SBATCH --partition=batch_graniterapids
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=32000M
#SBATCH --time=02:00:00
#SBATCH --output="output/A/A0/logs/%x_%j.log"
#SBATCH --error="output/A/A0/logs/%x_%j.log"
set -euo pipefail
cd "${VSC_DATA:?}/DecisionLift"
source scripts/storage_environment.sh
export DECISIONLIFT_PHASE=A0 DECISIONLIFT_CONDA_ENV=DecisionLift
export DECISIONLIFT_STAGING_ROOT="${DECISIONLIFT_DURABLE_ROOT:?}"
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
export PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1
source scripts/activate_conda.sh
"$DECISIONLIFT_PYTHON" -m decisionlift.platform.vsc.freeze
"$DECISIONLIFT_PYTHON" -m decisionlift.evaluations.A.geometry_study --pilot --cohort open_weight --dataset "${1:?Pass dataset ID}"
