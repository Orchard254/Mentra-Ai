#!/usr/bin/env bash
set -euo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
export PYTHONPATH="$ROOT${PYTHONPATH:+:$PYTHONPATH}"
python -m unittest discover -s "$ROOT/tests" -p 'test_causal_triangulation.py' -v
python -m mentra.causal_triangulation_study --phase development \
  --output "$ROOT/docs/research/CAUSAL_TRIANGULATION_V3_DEV_RESULTS_2026-11-09.json"
# Fresh-seed evaluation is a separate explicit step *after* prereg and code commit.
