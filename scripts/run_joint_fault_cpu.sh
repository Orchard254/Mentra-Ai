#!/usr/bin/env bash
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
cd "$ROOT"
export PYTHONPATH="$ROOT"
python -m unittest discover -s tests -p test_joint_fault_diagnosis.py -v
python -m mentra.joint_fault_study --seeds 13601 13602 13603 13604 13605 --output "${1:-/tmp/mentra_joint_fault_fresh.json}"
