#!/usr/bin/env bash
# Separate no-gradient CPU research. Does not dispatch Actions or touch Foundation.
set -euo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT"
export PYTHONPATH="$ROOT${PYTHONPATH:+:$PYTHONPATH}"
python -m unittest discover -s tests -p test_active_semantic_probes.py -v
python -m mentra.active_semantic_probe_study --seeds 11601 11602 11603 \
  --output "${1:-/tmp/mentra_active_semantic_probe_development.json}"
