#!/usr/bin/env bash
# Offline, no optimizer; keeps the V1 study reproducible and tests new guard.
set -euo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
export PYTHONPATH="$ROOT${PYTHONPATH:+:$PYTHONPATH}"
python -m unittest discover -s "$ROOT/tests" -p 'test_concept_*.py' -v
python -m mentra.concept_guard_study
