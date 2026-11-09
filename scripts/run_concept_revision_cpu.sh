#!/usr/bin/env bash
set -euo pipefail
root="$(cd "$(dirname "$0")/.." && pwd)"
cd "$root"
export PYTHONPATH="$root"
python -m unittest tests.test_concept_revision -v
python -m mentra.concept_revision_study --seeds 12701 12702 12703 12704 12705 --modes OR AND IMPLIES UNCHANGED --output "${1:-/tmp/mentra_concept_revision_fresh.json}"
