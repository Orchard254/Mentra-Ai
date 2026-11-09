#!/usr/bin/env bash
# Reproducible standard-library CPU run; never executes GitHub Actions.
set -euo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT"
export PYTHONPATH="$ROOT${PYTHONPATH:+:$PYTHONPATH}"
python -m unittest discover -s tests -p 'test_intervention_grounding.py' -v
python -m mentra.intervention_grounding_study --seeds 9121 9122 9123 \
    --output "$ROOT/docs/research/INTERVENTION_GROUNDING_DEV_RESULTS_2026-11-09.json"
# The five prospective seeds are NOT run by this script automatically.
