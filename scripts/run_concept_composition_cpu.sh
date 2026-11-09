#!/usr/bin/env bash
# Scoped local standard-library Concept Formation tests; never use GitHub Actions.
set -euo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT"
export PYTHONPATH="$ROOT${PYTHONPATH:+:$PYTHONPATH}"
python -m unittest discover -s tests -p 'test_concept_*.py' -v
python -m mentra.concept_composition_study
