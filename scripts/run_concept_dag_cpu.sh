#!/usr/bin/env bash
set -euo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT"
export PYTHONPATH="$ROOT${PYTHONPATH:+:$PYTHONPATH}"
python -m unittest discover -s tests -p test_concept_dag.py -v
python -m mentra.concept_dag_study
printf '\nMENTRA_COMPACT_DAG_DEVELOPMENT_COMPLETE\n'
# Fresh replication seeds are intentionally not called by this script.
