# Track A synthesis — learning capability (2026-11-24)

Read-only agents investigated (1) transfer evidence and (2) representation/retention. No training,
no ledger change; accepted student `c91a3c2d…` protected.

## 1. Relationship learning — achieved, with a known limit
Accepted lessons established category relations (5093732c), two-hop (5921b1b0) and three-hop
(c91a3c2d) on unseen nonce entities/phrasings, 3/3 seeds each. Design principles proven: balanced
minimal pairs + same-family hard negatives + cover-balanced templates + broken-chain training +
frozen exam + 3000 abstain rows (`CATEGORY_V3_RESULT.md`, `TWO_HOP_V1_RESULT.md`, `THREE_HOP_V1_RESULT.md`).
Broken-chain 1.0 shows chain tracking, not slot memoization.
Limit: `CATEGORY_RELATION_RESULT.md` zero-shot two-hop yes-recall 0.2766 — rejection-heavy until
taught. No clean held-form/held-entity isolation yet; `relational-transfer/HIGHER_ORDER_DESIGN.md`
was designed, not implemented.

## 2. Transfer — NOT demonstrated (confirmed, with negative verdicts preserved)
- `research/INDEX.md:13`: V0.46-a2 6/6 completed seeds faster but **INCONCLUSIVE_PRETRAIN**
  (4/10 incomplete, larger total exposures).
- `research/INDEX.md:14`: V0.45 **NEGATIVE_TRANSFER_CONFIRMED** (pretrained slower than scratch).
- `research/positive-transfer/MATCHED_CONTROL_PLAN.md:64`: matched control **DESIGN INVALIDATED
  before running** (control emitted `Student: f`, not `The {noun}.`); `:78-80` `positive_transfer=False`.
- `docs/product/CONTRACT_GAP_ANALYSIS.md:9`: "Positive transfer — the central unmeasured claim."
- Accepted lessons proved accumulation/retention, never causal acceleration of a new skill. Only
  zero-shot probes (two-hop) preceded a lesson; no prior-trained-vs-matched-control acquisition curve.

Cheapest decisive test (NOT run): four-hop yes/no continuation from `c91a3c2d` vs a matched-cost
control (fresh init through equal-cost irrelevant-prior yes/no curriculum, same format/answer vocab),
identical new lesson and seeds, frozen disjoint exam. Gates: sealed ≥0.95 with per-class ≥0.95,
held/broken ≥0.90, termination 1.0, all prior ≥0.95, letter Δ≤+0.40, and A reaches 95% in fewer
steps on ≥2/3 pairs. No promotion. **Cost ≈6 h CPU.** Ancestor-as-control (~2 h) is suggestive only.

## 3. Representation / retention (what is actually known)
`DATA_FLOW_TRACE.md:44-46`: representation survives the blocks; the broken step was the tied-head
argmax. `VOCAB_GENERALIZATION_MAP.md:47`: "not vocabulary-bound; OUTPUT-vocabulary-bound." (Now
superseded by pointer v4 scratch proof — the output decision was fixable, see `POINTER_V4_RESULT.md`.)
`CONCEPTUAL_MODEL.md:28-29`: "Representation availability and successful use are different problems."
`COORDINATION_DISCRIMINATOR.md`: SUPPORTS (offset2 0.200 vs shuffle 0.039) but "not a clean oracle."
RETRACTED: `LOOKAHEAD_FOLLOWUP_PLAN.md` "persistence CONFIRMED" — over-stated; aux0.3's 1.000 was
the trained readout. `CAUSAL_AVAILABILITY.md` confounded/unsupported.

## 4. Cheap read-only diagnostic (NOT run)
On accepted `c91a3c2d`: hooks at all 4 blocks + final norm; ridge probes from final-position hidden
states to intermediate category C and superfamily S; fit on train-disjoint words, score on held nonce
entities/phrasings with a shuffled-label control. **Falsifier:** C/S decoding at chance with control
passing, or present early but absent at final → no reusable composed relation reaching the readout.
**Cost:** a few minutes CPU (probe fits only, no gradient).

## Priority order for Track A
1. Pointer v4 gives a real emission mechanism (scratch) — decide its integration path (separate track).
2. Representation probe (cheap, read-only) — establishes whether relations are composed/reusable.
3. Matched-control transfer test (~6 h) — the central unmeasured claim; run only with fixed gates.
