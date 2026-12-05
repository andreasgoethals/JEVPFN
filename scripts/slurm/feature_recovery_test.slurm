#!/bin/bash -l
# Operational recovery QA only: no inference, API calls or accepted-report replacement.
#SBATCH --job-name=decisionlift-feature-recovery-qa
#SBATCH --account=lp_verbekelab
#SBATCH --clusters=mindwell
#SBATCH --partition=batch_graniterapids
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=3
#SBATCH --time=01:00:00
#SBATCH --output="output/general/2_feature_creation/logs/%x_%j.log"
#SBATCH --error="output/general/2_feature_creation/logs/%x_%j.log"
set -euo pipefail
# A separately published DATA checkout permits QA while the old publisher finishes.
cd "${1:-${VSC_DATA:?}/DecisionLift}"
case "$(pwd -P)/" in
    "$(cd "${VSC_DATA:?}" && pwd -P)/"*) ;;
    *) echo 'Recovery QA checkout must be on this account DATA.' >&2; exit 2 ;;
esac
source scripts/storage_environment.sh
export DECISIONLIFT_PHASE=feature_creation
export DECISIONLIFT_STAGING_ROOT=${DECISIONLIFT_PROJECT_ROOT:?Select the allocated durable PROJECT root}
export DECISIONLIFT_DURABLE_ROOT="$DECISIONLIFT_STAGING_ROOT"
export DECISIONLIFT_RUNTIME_PROFILE=blackwell-cu130
export DECISIONLIFT_CONDA_ENV=DecisionLift
source scripts/activate_conda.sh
"${DECISIONLIFT_PYTHON:?}" -m pytest -q tests/test_feature_campaign.py tests/test_feature_admission.py tests/test_scratch_stage.py tests/test_scratch_capacity.py tests/test_cache_merge.py tests/test_parallel_diagnostics.py tests/test_freeze.py tests/test_shell_environment.py
"$DECISIONLIFT_PYTHON" - <<'PY'
import json, os, sqlite3, subprocess, sys, tempfile
from pathlib import Path
from decisionlift.platform.vsc.freeze import source_snapshot
from decisionlift.platform.vsc.scratch_stage import _publish, _provider_cache
from decisionlift.core.utils import paths
from decisionlift.core.utils.serialization import write_json

# Synthetic helpers on real isolated GPFS files; production stores stay untouched.
sys.path.insert(0, str(paths.REPO_ROOT / "tests"))
from test_cache_merge import cache, request, response
unchanged = [
    'decisionlift/features/extraction/self_hosted.py', 'decisionlift/models/decision/runtimes/extended.py', 'decisionlift/features/catalog.py',
    'decisionlift/features/extraction/checkpoints.py', 'src/jev/tokenization.py', 'src/jev/decision_tokenization.py',
    'decisionlift/models/decision/runtimes/registry.py', 'decisionlift/features/questions/provider.py', 'decisionlift/features/questions/requests.py', 'decisionlift/features/stores/inputs.py',
    'decisionlift/features/questions/question_bank.py', 'decisionlift/features/stores/merge.py',
    'decisionlift/features/extraction/text_embeddings.py',
]
reference = os.environ.get("DECISIONLIFT_RECOVERY_COMPARE_REF")
if reference:
    reference = subprocess.check_output(
        ['git', 'rev-parse', '--verify', '--end-of-options', reference + '^{commit}'], text=True
    ).strip()
    for name in unchanged:
        old = subprocess.check_output(['git', 'show', reference + ':' + name])
        assert old.replace(b'\r\n', b'\n') == Path(name).read_bytes().replace(b'\r\n', b'\n'), name
    # The only feature-module change closes read-only SQLite handles explicitly.
    import ast
    before = ast.parse(subprocess.check_output(['git', 'show', reference + ':decisionlift/features/stores/features.py']))
    after = ast.parse(Path('decisionlift/features/stores/features.py').read_text())
    def construction(tree):
        return [ast.dump(node, include_attributes=False) for node in tree.body
                if not isinstance(node, (ast.Import, ast.ImportFrom))
                and getattr(node, 'name', None) not in {'load_block', 'feature_inventory'}]
    assert construction(before) == construction(after), 'Feature construction changed'

project = paths.results_dir('recovery_qa', phase='feature_creation')
project.mkdir(parents=True, exist_ok=True)
with (
    tempfile.TemporaryDirectory(prefix='fixture-', dir=project) as durable_tmp,
    tempfile.TemporaryDirectory(prefix='decisionlift-recovery-', dir=os.environ['VSC_SCRATCH_GPFS1']) as native_tmp,
):
    durable, work = Path(durable_tmp) / 'DecisionLift', Path(native_tmp) / 'DecisionLift'
    target = cache(durable / 'data/jev_cache/fixture.sqlite3', request('liquid'))
    source = cache(work / 'data/jev_cache/fixture.sqlite3', request('intern'))
    first = _publish(durable, work, dataset_id='fixture')
    again = _publish(durable, work, dataset_id='fixture')
    assert first['decision_stores'] == again['decision_stores'] == 1
    assert target.get(request('liquid'), kind='verified_response') == response()
    assert target.get(request('intern'), kind='verified_response') == response()
    warmed = work / 'warm.sqlite3'
    _provider_cache(target.path, warmed, 'intern')
    with sqlite3.connect(warmed) as db:
        assert db.execute('PRAGMA integrity_check').fetchone()[0] == 'ok'
        assert db.execute('SELECT COUNT(*) FROM responses').fetchone()[0] == 1
    assert source.path.exists()
report = {'status': 'operational_recovery_checks_passed', 'job_id': os.environ['SLURM_JOB_ID'],
          'source': source_snapshot(), 'comparison_revision': reference, 'unchanged_scientific_files': unchanged if reference else [],
          'native_publication': first, 'idempotent_publication': again,
          'warm_cache_integrity': True, 'production_caches_modified': False,
          'meaning': 'Synthetic GPFS recovery QA; no new inference or new Experiment 0 acceptance'}
destination = paths.manifests_dir('feature_creation') / ('recovery_qa_' + os.environ['SLURM_JOB_ID'] + '.json')
write_json(destination, report)
print(json.dumps({'status': report['status'], 'report': str(destination)}))
PY
