#!/usr/bin/env bash
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
export PYTHONPATH="$ROOT${PYTHONPATH:+:$PYTHONPATH}"
python -m unittest discover -v -s "$ROOT/tests" -p test_causal_evidence.py
python -m mentra.causal_evidence_study --phase development --output "$ROOT/docs/research/CAUSAL_EVIDENCE_DEV_RESULTS_2026-11-09.json"
