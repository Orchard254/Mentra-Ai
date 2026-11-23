# Mentra generalization investigation — final synthesis (2026-11-23)

## The honest bottom line
After ~14 distinct, evidence-tested avenues, **no promoted checkpoint generalizes to
unfamiliar words in the answer position.** The accepted student remains
`V2/comprehension/uncertainty-repair` (`98cec6c3…`). This document records what IS achieved,
what is conclusively NOT, and the genuine options — so the project can decide from evidence.

## What IS achieved (ledger-accepted, reproducible)
1. Two-fact verification (`c9d34705…`) — 95% exam / 97.5% fresh-seed.
2. Familiar-word abstention (`508a4420…`) — 99.2% / 97.5%; original failing input abstains.
3. Retention repair (`98cec6c3…`) — patient 0→100%, two-fact 76→100%, retention −0.049.
4. Uncertainty-guided selection — the accepted lesson's content was chosen by the student's
   own errors (UNCERTAINTY_LOOP_EVIDENCE.md).

## The precise capability boundary (VOCAB_GENERALIZATION_MAP.md, measured)
The student is **output-vocabulary-bound**, not vocabulary-bound:
- It **can** bind and reason about genuinely unseen words (word classes 1.00 on nonce words;
  novel-subject fact lookup 1.00; fixed phrases/greetings 1.00; abstention refusals 0.85).
- It **cannot emit** an unseen token string under greedy argmax — every skill whose answer
  must itself be a novel token scores 0.00 (agent/patient roles, transformations,
  construction, paragraph, novel-purpose facts, answerable abstention).

The DATA_FLOW_TRACE localizes this to one operation: the tied output head's argmax at the
final position, where a frequent merged token wins the dot product (`narwhal→nurse`).

## What is conclusively NOT a fix (all recorded with numbers)
| Avenue | Result |
|---|---|
| 6 data/curriculum arms | 63–88%, all rejected at the 95% gate |
| Byte-decomposition (single-byte answers) | 0.8625, rejected |
| Staged in-lineage byte curriculum (34k drills) | natural_novel 0.03, retention +0.54, rejected |
| Copy/pointer readout | 0/120 |
| Untied head / 6×6 expansion | no help in scarce regime |
| Zero-merge byte tokenizer (260) | train 1.00 / held 0.00 |
| Scaling N=100k | peak 0.71, never 0.95 |
| Decoding fixes (anti-repeat, EOS-bias) | max 0.81 |
| Scheduled sampling / prefix recovery | 0.56 / 0.42, below 0.73 baseline |
| Error-selected byte minimal pairs | no gain over replay control |
| Lookahead auxiliary objective (3 budgets × 3 seeds × 2 λ) | beat baseline per-seed but never cleared the fixed 0.85 bar robustly |

The lookahead line is now CLOSED: at 5000 steps seed 999 λ0.3 even collapsed to 0.322. More
steps/λ tuning is post-hoc and is not being pursued.

## A bounded observation (NOT a confirmed mechanism)
A shuffle-controlled, held-word layerwise probe (LOOKAHEAD_FOLLOWUP_PLAN.md Part 1) measured a
modest baseline decline (L1 0.256 → final 0.168). The earlier "persistence confirmed" reading
was RETRACTED on review: the aux0.3 probe's 1.000 is expected because the aux loss trains that
very readout, and the probe is a synthetic letter-classification proxy. Nothing links it to
greedy emission. This is retained as a bounded observation only — not evidence of a mechanism,
not a capability gain, and not a basis for the Option A decision (which rests on the direct
emission measurements above).

## The genuine options (a decision, not a silent pivot)
**Option A — honest scope refinement (no new lineage).** Treat the demonstrated closed-set
generalization as the project's reusable-representation result and record arbitrary novel-token
emission as an architectural boundary of the 4-layer tied-head student. This is defensible:
the objective's "learn reusable representations rather than memorize examples" IS met on the
closed-set skills; what fails is a specific output-layer operation. Cost: none; accepted
lineage preserved.

**Option B — new-lineage architecture change.** To emit arbitrary novel strings reliably needs
a mechanism the 14 avenues did not provide: a real copy/pointer pathway or an output addressing
scheme (untying the head alone failed; expansion alone failed). This means a NEW student
(fresh init + full curriculum re-run + all retention gates), losing the accepted continuity,
with real CPU cost and no guarantee of success. Owner has authorized improvements in general,
but this is a material direction choice with a real cost, so it is presented for a decision
rather than started unilaterally.

## Decision (owner, 2026-11-23)
**Option A (scope refinement) ADOPTED.** Recorded as an authoritative owner decision in
[`docs/product/LEARNING_CONTRACT.md`](../docs/product/LEARNING_CONTRACT.md). The demonstrated
closed-set generalization is the project's reusable-representation result; arbitrary novel-token
emission is a measured architectural boundary, not a near-term gate. No gate widened, no new
lineage, no relabeling of failure as success. Option B remains a costed future direction,
NOT authorized or started. Do not re-run the 14 failed avenues or tune the closed lookahead line.

## State
Accepted student `98cec6c3…` intact, SHA verified; all negatives, corrections, probes, and
pre-registrations preserved in research/. No gate widened, no new lineage, no overclaim.
