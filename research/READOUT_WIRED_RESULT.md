# Readout wired into real inference path — RESULT (2026-11-24)

The verified frozen-base readout is now loadable through the project's real inference API:
`mentra.inference.language.load_readout()` and `copy_with_readout()` (added to the existing
`language.py`, within the inference domain; default `sample()` unchanged). The unregistered
`readout.py` was removed; architecture tests pass; full suite **320 passed**.

## Gates (pre-registered in READOUT_ADAPTER_CHECK_PLAN.md)
| Gate | Result |
|---|---|
| Adapter parent weights SHA matches accepted student | PASS (`c91a3c2d…`) |
| No COPY cue → identical to default `sample()` | PASS |
| Novel-word copy through real `copy_with_readout()` | exact 1.000, termination 1.000 |
| Base checkpoint file SHA unchanged | PASS |
| **ALL** | PASS |

Raw result: `research/READOUT_WIRED_RESULT.json`.

## What this is / is not
The accepted student `c91a3c2d…` remains the ledger student, byte-identical; default inference is
unchanged. With an explicit `COPY ` cue, a neural position-addressed readout emits a token sequence
containing IDs never trained as outputs — copied from the prompt. Zero forgetting by construction.
This is a bounded, opt-in capability, not default behaviour and not promotion.

Still NOT achieved (milestone ≠ goal): unmarked-span selection (both content-addressed attempts
failed — `SPAN_SELECTION_RESULT.md`, `SPAN_SELECTION_BYTE_ONLY_RESULT.md`), variable-length copy,
composing novel sentences, transfer (unmeasured), uncertainty-driven learning beyond one loop.

## Next justified steps (design before code)
1. Token-embedding-matching START pointer (airplane geometry / stealth signature,
   `CROSS_DOMAIN_SPAN_INSPIRATION.md`) — falsify on byte-only held words.
2. Proportional matched-control transfer test (correct the ~6h estimate to ~22h; use a cheap
   single-seed-pair first stage with a fixed decision rule).
3. Persist the wired capability only via an explicit artifact/ledger decision — not from research.
