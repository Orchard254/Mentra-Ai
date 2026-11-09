#!/usr/bin/env bash
set -euo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
export PYTHONPATH="$ROOT${PYTHONPATH:+:$PYTHONPATH}"
cd "$ROOT"
python -m unittest discover -s tests -p test_concept_graph.py -v
python -m mentra.concept_graph_chain_study
printf '\nCONCEPT_GRAPH_PUBLIC_DEVELOPMENT_COMPLETE\n'
# No replication switch and no GitHub Actions invocation in this script.
