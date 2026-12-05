#!/bin/bash -l
# Bounded native-storage cutover QA, no model inference or API calls.
#SBATCH --job-name=decisionlift-migration-cpu
#SBATCH --account=lp_verbekelab
#SBATCH --clusters=mindwell
#SBATCH --partition=batch_graniterapids
#SBATCH --nodes=2
#SBATCH --ntasks=2
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=4
#SBATCH --time=01:00:00
#SBATCH --output="output/general/2_feature_creation/manifests/storage_migration/cpu_%j.log"
#SBATCH --error="output/general/2_feature_creation/manifests/storage_migration/cpu_%j.log"
set -euo pipefail
cd "${VSC_DATA:?}/DecisionLift"
source scripts/storage_environment.sh
export DECISIONLIFT_STAGING_ROOT="$DECISIONLIFT_DURABLE_ROOT"
export DECISIONLIFT_PHASE=0 DECISIONLIFT_CONDA_ENV=DecisionLift DECISIONLIFT_RUNTIME_PROFILE=blackwell-cu130
source scripts/slurm/_activate_env.sh
python -m decisionlift.platform.vsc.control_runtime test
python -m decisionlift.platform.vsc.storage_contracts --execute
python -m decisionlift.platform.vsc.preflight --verify-data
python -m pytest -q tests/test_project_migration.py tests/test_storage_migration.py tests/test_file_lock.py tests/test_cache_merge.py tests/test_scratch_stage.py tests/test_scratch_capacity.py tests/test_feature_admission.py tests/test_freeze.py tests/test_feature_acceptance.py
python -m decisionlift.platform.vsc.storage_migration cpu-accept
