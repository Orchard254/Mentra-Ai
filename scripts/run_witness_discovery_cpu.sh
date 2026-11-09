#!/usr/bin/env bash
set -euo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
export PYTHONPATH="$ROOT${PYTHONPATH:+:$PYTHONPATH}"
python -m unittest discover -s "$ROOT/tests" -p 'test_witness_discovery.py' -v
python -m mentra.witness_discovery_study --phase development --output "$ROOT/docs/research/WITNESS_DISCOVERY_DEV_RESULTS.json"
# Fresh seeds run only after protocol and code are committed with hash checks.
