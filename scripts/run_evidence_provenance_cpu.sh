#!/usr/bin/env bash
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
export PYTHONPATH="$ROOT${PYTHONPATH:+:$PYTHONPATH}"
python -m unittest discover -v -s "$ROOT/tests" -p test_evidence_provenance.py
python -m mentra.evidence_provenance_study --phase development --output "$ROOT/docs/research/UPSTREAM_PROVENANCE_V2_DEV_RESULTS_2026-11-09.json"
