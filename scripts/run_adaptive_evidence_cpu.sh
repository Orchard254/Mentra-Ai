#!/usr/bin/env bash
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
cd "$ROOT"
export PYTHONPATH="$ROOT"
python -m unittest discover -s tests -p 'test_adaptive_evidence.py' -v
python -m mentra.adaptive_evidence_study --seeds 13801 13802 13803 13804 13805 --output "${1:-/tmp/mentra_adaptive_evidence_fresh.json}"
