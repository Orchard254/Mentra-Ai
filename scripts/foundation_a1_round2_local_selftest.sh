#!/usr/bin/env bash
# Run only from an EXACT checkout, with final 40-character commit SHA.
set -euo pipefail
if [[ "$#" -ne 1 || ! "$1" =~ ^[0-9a-f]{40}$ ]]; then
  echo "USAGE: bash scripts/foundation_a1_round2_local_selftest.sh FULL_SHA" >&2
  exit 2
fi
test "$(git rev-parse --is-inside-work-tree)" = true
if [[ -n "$(git status --porcelain)" ]]; then
  echo "FAIL_DIRTY_CHECKOUT" >&2
  exit 2
fi
echo "git rev-parse HEAD: $(git rev-parse HEAD)"
if [[ "$(git rev-parse HEAD)" != "$1" ]]; then
  echo "FAIL_SHA_MISMATCH" >&2
  exit 2
fi
echo "ZERO_OPTIMIZER_NO_BASELINE"
for f in test_foundation_harness.py test_foundation_a1.py test_foundation_a1_round2.py test_foundation_a2_round3.py; do
  echo "git rev-parse HEAD: $(git rev-parse HEAD)"
  echo "RUN: python -m unittest discover -s tests -p $f -v"
  python -m unittest discover -s tests -p "$f" -v
done
echo "git rev-parse HEAD: $(git rev-parse HEAD)"
echo "RUN: injected pipefail exit 41"
if (set -euo pipefail; python3 -c 'raise SystemExit(41)' | tee /dev/null); then
  echo "BROKEN_PIPEFAIL" >&2
  exit 1
else
  echo "EXPECTED_GATE_FAILURE_CAUGHT"
fi
echo "git rev-parse HEAD: $(git rev-parse HEAD)"
echo "RUN: python mentra/foundation_a1_ambiguity_preflight.py"
python mentra/foundation_a1_ambiguity_preflight.py
echo "git rev-parse HEAD: $(git rev-parse HEAD)"
echo "SELFTEST_COMPLETE_NO_TRAINING"
