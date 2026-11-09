#!/usr/bin/env bash
# CPU / standard library only. Run concept tests and explicitly requested study.
set -euo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT"
export PYTHONPATH="$ROOT${PYTHONPATH:+:$PYTHONPATH}"
python -m unittest discover -s tests -p 'test_concept_*.py' -v
python -m mentra.concept_reuse_study "$@"
