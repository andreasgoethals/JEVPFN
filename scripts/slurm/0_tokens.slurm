#!/bin/bash -l
# Submit from $VSC_DATA/DecisionLift after decisionlift.platform.vsc.setup and tokenizer staging.
#SBATCH --job-name=decisionlift-exp0-tokens
#SBATCH --account=lp_verbekelab
#SBATCH --clusters=mindwell
#SBATCH --partition=batch_graniterapids
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --time=04:00:00
#SBATCH --output="output/general/0/logs/%x_%j.log"
#SBATCH --error="output/general/0/logs/%x_%j.log"
set -euo pipefail
source "${VSC_DATA:?}/DecisionLift/scripts/storage_environment.sh"
export DECISIONLIFT_PHASE=0
export DECISIONLIFT_CONDA_ENV=DecisionLift
export DECISIONLIFT_STAGING_ROOT="${1:-${DECISIONLIFT_DURABLE_ROOT:-${DECISIONLIFT_PROJECT_ROOT:-${VSC_PROJECT_ROOT:-${DECISIONLIFT_PROJECT_ROOT:?Select the allocated durable PROJECT root}}}}}"
cd "${VSC_DATA:?}/DecisionLift"
source scripts/slurm/_activate_env.sh
# d1-2B needs the same Transformers 5.19 renderer on CPU and GPU; older counters
# retain their existing 5.17 environment and audit identities. No GPU is requested.
if [[ "${2:-}" == liquid_lfm3 ]]; then
    export DECISIONLIFT_CONDA_ENV=liquid_lfm3
    export DECISIONLIFT_RUNTIME_PROFILE=blackwell-cu130
    source scripts/activate_runtime.sh
elif [[ "${2:-}" == glide || "${2:-}" == mammoth || "${2:-}" == drex_max || "${2:-}" == knowline || "${2:-}" == sieve ]]; then
    # GLiDE requires tokenizers 0.23.2, separate from all historical counter identities.
    export DECISIONLIFT_CONDA_ENV="$2"
    export DECISIONLIFT_RUNTIME_PROFILE=blackwell-cu130
    source scripts/activate_runtime.sh
fi
if [[ "${3:-}" == prepare ]]; then
    python -m decisionlift.features.extraction.token_shards --provider "${2:?}" --prepare
elif [[ "${3:-}" == merge ]]; then
    python -m decisionlift.features.extraction.token_shards --provider "${2:?}" --shards "${4:?}" --merge
elif [[ -n "${3:-}" ]]; then
    python -m decisionlift.features.extraction.token_shards --provider "${2:?}" --index "$3" --shards "${4:?}"
elif [[ -n "${2:-}" ]]; then
    python -m decisionlift.features.extraction.token_audit --provider "$2" --independent
else
    python -m decisionlift.features.extraction.token_audit
fi
