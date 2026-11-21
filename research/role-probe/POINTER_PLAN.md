# Copy/pointer emission mechanism — pre-registered, pre-test in progress (2026-11-21)

Status: **design complete; read-only pre-test underway; no source change made.**
Grounded in the emission-ceiling finding (EMISSION_CEILING.md) and the architect design.

## Decision (architect): Candidate B, Tier 1 — zero-new-parameter pointer readout
The failure is emission-specific: the model binds unseen tokens (word classes 1.00)
but cannot emit them. The answer noun appears verbatim in the passage, so a pointer
that copies the attended source token can bypass byte-composition. Implement first
as an INFERENCE-TIME readout on existing attention (no weight change, no new params),
using the model's own attention (neural), not a hardcoded answer.

Rejected: A (untie head — +1.05M params, new lineage, re-learns the same failing
mapping), C (byte-composition head — byte-decomp 0.8625 rejected, constrained decode
garbled), D (6×6 expansion — capacity not the bottleneck, new lineage, highest cost).

## Gates (pre-registered, fixed before scoring)
Read-only pre-test on accepted 98cec6c3 with disjoint novel vocab:
- **R1** source-position argmax ≥0.85 on FAILURE items — a head points at the source.
- **R2** simulated pointer decode lifts role_novel to ≥0.90 with guards unchanged.
- **R3** reproduce cos(h,e_correct)<cos(h,e_winner) as mechanism check.
- **R4** if attention non-discriminative or decode garbles → B fails, document negative.
Promotion (only after R1-R3 pass): T1 role_novel ≥0.95; T2 all guards ≥0.95;
T3 retention ≤+0.40; T4 termination 1.0; T5 param_count/config unchanged.
Tier 1 changes no weights, so accepted lineage and restore stay intact.

## Read-only pre-test results so far
**pointer_readout.py (R1): PASS.** 60/60 agent questions have a layer whose head
attention argmax lands on the correct source noun token. Attention DOES identify the
source at the answer position — a copy path is viable on current weights. (Aggregate
attention mass 0.62 was non-discriminative; per-head argmax is discriminative.)

## Pre-test results — COMPLETE: candidate B FAILS (R4)
- **R1 PASS:** per-head attention argmax lands on a source token in 60/60 questions
  (pointer_readout.py). Attention does identify the source.
- **R2 FAIL (re-verified after adversarial fix):** an adversarial review found the
  pointer harness appended `\nThe ` to the prompt while expecting `The medo.`, which
  looked like it invalidated R2. I corrected the prompt to the official path (model
  emits "The " itself) and re-ran: **identical** result, 0/120 at all gates (0/0.3/0.5/0.7),
  same garbling (`muter.`, `duncle.`, `muchase the ado.`). Sanity check confirmed the
  official `exam()` also gives 0/120 on the same 120 agent questions for the accepted
  parent — so the harness and the official exam agree; R2 failure is real.
- **Verdict (R4):** B fails. The bottleneck is multi-byte composition, not source
  identification. Do NOT add a pointer path. No source change was made.

## Next justified step
Both data/method arms and now the zero-param pointer mechanism are exhausted. Per
owner's full authorization and research map, the remaining candidates are A (untie
head, +1.05M params) and D (6×6 expansion, new lineage) — both need a NEW LINEAGE and
a full re-train with fixed gates, and both are higher cost. Before committing, the
honest question is whether this small student can emit arbitrary novel byte strings
AT ALL. A cheap decisive test: train a tiny scratch model from scratch on pure
byte-emission of novel nouns (no role task) — if even that fails, the limit is the
tokenizer/tied-head architecture, not the curriculum. Defer that decision; first
record this negative and keep accepted 98cec6c3 intact.

## Tokenization discipline (learned from a retracted probe)
Use "The " (token 295), not "The" ([286,105]); measure at the noun-prediction
position, not the article position. Any probe violating this is invalid by precedent.

## If pre-test passes
Add opt-in attention exposure (src/mentra/modeling/language.py Attention.forward L75,
LanguageBlock.forward L99, LanguageModel.forward L124 — return attn weights, no weights
added) and a fixed-gate pointer mix in src/mentra/inference/language.py:56-68:
`p = (1-g)·softmax(logits) + g·p_copy`, p_copy = attention-over-prompt at answer step.
Gate g = 0 → identical behavior (rollback). Preserve sample() return contract, UTF-8
guard (L61-64), spec masking (L59-60). BUT: editing these files changes
engine_fingerprint (hashes modeling/language.py) and breaks exact recovery — must
apply the fingerprint-preserving fix (store pre-edit bytes) or accept it as a
documented lineage constraint before any source edit.

## If pre-test fails (R4)
Document negative; fall back to A/C with rationale; keep accepted student 98cec6c3.
