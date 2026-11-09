#!/usr/bin/env bash
# Standard-library-only read-only test entrypoint. No GitHub Actions or optimizer.
set -euo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT"
export PYTHONPATH="$ROOT${PYTHONPATH:+:$PYTHONPATH}"
for suite in test_intervention_grounding.py test_intervention_drift.py test_semantic_anchor_repair.py; do
  python -m unittest discover -s tests -p "$suite" -v
done
printf '\nSEMANTIC_DRIFT_RESEARCH_SCOPED_TESTS_COMPLETE\n'
