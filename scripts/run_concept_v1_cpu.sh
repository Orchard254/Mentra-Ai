#!/usr/bin/env bash
set -euo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
export PYTHONPATH="$ROOT${PYTHONPATH:+:$PYTHONPATH}"
python -m unittest discover -s "$ROOT/tests" -p "test_concept_beliefs.py" -v
python -m mentra.concept_v1_study
