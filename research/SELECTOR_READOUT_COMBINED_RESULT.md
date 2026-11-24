# Combined selector + readout — RESULT (2026-11-24)

Pre-registered in `SELECTOR_READOUT_COMBINED_PLAN.md`. Scratch, frozen accepted base `c91a3c2d…`,
verified readout adapter (strict parent/tokenizer checks), no promotion, no ledger change.

## Result: ALL fixed gates pass — 3/3 seeds
| Seed | held exact | shuffled null | const-position | termination |
|---|---:|---:|---:|---:|
| 4321 | 1.000 | 0.000 | 0.260 | 1.000 |
| 777 | 1.000 | 0.000 | 0.240 | 1.000 |
| 999 | 1.000 | 0.000 | 0.255 | 1.000 |

Bar: held ≥0.95, shuffled <0.20, const <0.30, term 1.0 — ALL PASS.

## What was combined
- **Selector** (`SPAN_LOCATION_CONTROLLED_RESULT.md`): full-sequence cosine over the frozen base's
  raw token embeddings locates a cued nonce word in an UNMARKED passage (multi-word, distractors,
  variable context, duplicate-token stress). Shuffled null 0.0 → content-based, not positional.
- **Readout** (`READOUT_ADAPTER_RESULT.md`): position-addressed copy emits token IDs never trained
  as outputs, via the verified adapter with mandatory parent/tokenizer compatibility checks.
- Direct token-ID path used (no text roundtrip — BPE decode→encode is not idempotent, checked).

## What this establishes / does not
Establishes in scratch: the two verified pieces compose into a capability neither had — locate an
unfamiliar word by content in an unmarked passage AND emit its exact token sequence. This closes
the specific gap the marked-source copier left (finding vs producing information).
Does NOT establish: integration into the student's default inference, natural-language prompts,
choosing WHAT to answer, or reasoning. It copies a cued span. A milestone, not the goal. No
checkpoint/ledger change; accepted student `c91a3c2d…` protected; adapter still separate.

## Next (design before code, not run)
Design a proper adapter that exposes this as an opt-in pathway with fixed gates and retention
checks; verify through the real `load_readout`/inference path; only consider any ledger decision
after that with owner direction. Until then, keep student and adapter separate.
