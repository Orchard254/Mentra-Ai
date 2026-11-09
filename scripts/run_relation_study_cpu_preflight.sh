#!/usr/bin/env bash
# Read-only CPU research checks. No learner training and no GitHub Actions.
set -euo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT"
export PYTHONPATH="$ROOT${PYTHONPATH:+:$PYTHONPATH}"
export OMP_NUM_THREADS="${OMP_NUM_THREADS:-2}"
export MKL_NUM_THREADS="${MKL_NUM_THREADS:-2}"
python - <<'PY'
import sys
try:
    import torch
except ImportError as exc:
    raise SystemExit('CPU_PRECHECK_TORCH_REQUIRED') from exc
print('CPU_PRECHECK', 'python='+sys.version.split()[0], 'torch='+torch.__version__, 'cuda_used=false')
PY
# Explicit allowlist. Never import/run the Foundation training harness here.
for module in \
  test_shared_relation_inducer.py \
  test_relational_student_static.py \
  test_relational_student_forward.py \
  test_relation_study_v2.py \
  test_relation_study_v2_tensors.py \
  test_relation_study_v2_trial.py \
  test_relation_study_v2_dev_scoring.py \
  test_relation_study_v2_controls.py \
  test_relation_study_v2_dryrun.py; do
  python -m unittest discover -s tests -p "$module" -q
done
python -m mentra.relation_study_v2_trial
printf '\nCPU_RESEARCH_READ_ONLY_PREFLIGHT_COMPLETE\n'
