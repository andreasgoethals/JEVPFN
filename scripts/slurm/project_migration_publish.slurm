#!/bin/bash -l
# Publish all stopped native recovery stores to the verified GPFS authority.
#SBATCH --job-name=decisionlift-migration-publish
#SBATCH --account=lp_verbekelab
#SBATCH --clusters=mindwell
#SBATCH --partition=batch_graniterapids
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --time=12:00:00
#SBATCH --output="output/general/2_feature_creation/manifests/storage_migration/publish_%j.log"
#SBATCH --error="output/general/2_feature_creation/manifests/storage_migration/publish_%j.log"
set -euo pipefail
cd "${VSC_DATA:?}/DecisionLift"
source scripts/storage_environment.sh
export DECISIONLIFT_STAGING_ROOT="$DECISIONLIFT_DURABLE_ROOT"
export DECISIONLIFT_PHASE=feature_creation DECISIONLIFT_CONDA_ENV=DecisionLift DECISIONLIFT_RUNTIME_PROFILE=blackwell-cu130
unset DECISIONLIFT_STORAGE_MODE DECISIONLIFT_SCRATCH_RUNTIME
source scripts/slurm/_activate_env.sh
DECISIONLIFT_MIGRATION_QA_CONTEXT="$(python -c 'import json,os; from decisionlift.core.utils import paths; print(json.dumps(dict(cluster=os.environ["SLURM_CLUSTER_NAME"],job_id=os.environ["SLURM_JOB_ID"],gpfs_scratch=os.environ["VSC_SCRATCH_GPFS1"],node_scratch=os.environ["VSC_SCRATCH_NODE"],retained_root=str(paths.results_dir("storage_migration","publication_qa",phase="feature_creation")))))')"
export DECISIONLIFT_MIGRATION_QA_CONTEXT
python -m pytest -q tests/test_closed_publication.py tests/test_scratch_stage.py tests/test_scratch_capacity.py tests/test_storage_migration.py
unset DECISIONLIFT_MIGRATION_QA_CONTEXT
python -m decisionlift.platform.vsc.storage_migration publish-workspaces
python -m decisionlift.platform.vsc.storage_migration numeric-backup
