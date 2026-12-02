# Uncertainty-guided retention repair — pre-registered

Status: **accepted at time** (2026-11-21, `V2/comprehension/uncertainty-repair`, `98cec6c3…`). Written before any candidate was trained. **Not current accepted identity:** current accepted is verified from `output/academy/ledger/accepted.json` + `accepted()`, currently `output/character-cvc-assembly-v1/seed-42/step-00000720.pt` `cd29634…` on `main`; see [`docs/operations/CURRENT_ACCEPTED_CHECKPOINT.md`](../operations/CURRENT_ACCEPTED_CHECKPOINT.md).

## Evidence (read-only probe of the accepted student)

Probe of `V2/comprehension/abstention-contrast` (`508a4420…`), 80 fresh cases
per skill, seed 31337:

| Skill | Accuracy | Note |
|---|---:|---|
| Agent role, taught nouns, all 5 verbs | 93.8% | retained |
| Agent role, taught nouns, "chased" | 98.8% | retained |
| Agent role, extended nouns | 11.3% | known open gap |
| Capitalised / plural agent | 0% / 0% | known representational gap |
| **Patient question** (`Who did the X chase?`) | **0%** | regression |
| Two-fact verification (fresh seeds) | 76–79% | regression from 97.5% |

Root cause of the two regressions: the accepted abstention lesson taught the
student to answer `I do not know.` to a broad question family, which now fires
on patient questions even though the passage contains the answer; and its
rehearsal did not include two-fact verification rows, so that skill decayed.
Its guard exams covered only agent questions (`agent_only=True`) and single-fact
verification, so neither regression was caught.

This is a measured failure where the student's **uncertainty signal is
miscalibrated** (abstains when evidence is present) — the adjudication's idea F/H
evidence, addressed here at the curriculum level, with no architecture change.

## Mechanism: the model's own uncertainty selects the lesson

1. Probe the accepted parent on two large pools with teacher labels:
   - patient questions → select rows the model answers `I do not know.`
     (false uncertainty: the answer is present in the passage);
   - two-fact verification → select rows the model answers incorrectly.
2. Build the next lesson's training rows **only from the selected errors**,
   using minimal pairs so the discriminating token is explicit, plus full
   rehearsal of every accepted skill.
3. Train from the exact accepted parent with a fresh AdamW, same architecture
   and frozen tokenizer. No new parameters, no reserved modules.
4. Verify on separate held-out sets that were never probed.

## Acceptance criteria (fixed before training)

| Check | Bar |
|---|---:|
| Patient questions, held-out pairs | ≥ 95% exact match |
| Two-fact verification, held-out items | ≥ 95% |
| Abstention (familiar absent noun), held-out pairs | ≥ 95% |
| Agent role, passages, facts, construction, paragraph, transformations, word classes, greetings, cue-free, G1–G4 | each ≥ 95% |
| Termination | 1.0 on every exam |
| Retention | inside +0.40 (pathway scope) |
| Native update, full budget, exact parent lineage | required |

## Outcome (2026-11-21)

**Accepted at time (2026-11-21):** `V2/comprehension/uncertainty-repair`, weights `98cec6c3…`,
checkpoint `output/uncertainty-guided/step-00003500.pt`, ledger
`accepted_development`. **Not current accepted:** current accepted on `main` is `output/character-cvc-assembly-v1/seed-42/step-00000720.pt` `cd29634…`, verified `accepted.json` + `accepted()`; this historical outcome is not rewritten. The student's own answers selected the lesson: 300
patient false-abstentions and 108 two-fact errors from the parent probe. The
first run (error-selected rows only) was rejected — verify 83.3% because 108
items were too few to carry the two-fact skill. The accepted run added a full
3,000-item two-fact contrast rehearsal while keeping the error selection.

| Check | Before (parent) | After |
|---|---:|---:|
| Patient questions | 0% | **99%** (exam), 100% full battery |
| Two-fact verification | 76–79% | **100%** (exam and battery) |
| Abstention | 97.5% | 97.5% retained |
| All other guards | ≥95% | ≥95% |
| Retention | — | −0.049 (improved) |

Full-battery `diagnose_checkpoint.py` on the accepted student confirms both
regressions are gone. The unseen-noun role gap remains open (15%) with the
specific-token prior intact (correct top-1 0%, top-5 6%) — addressed next by
the pre-registered frequency-crossed experiment.

No parameters, tokenizer, config or architecture were changed; the accepted
student is protected and the lineage is exact.

## Method constraints and honest scope

- Start from `accepted()` in the ledger, never a hardcoded checkpoint.
- Deterministic local labels; no teacher model; the probe selects data but
  contributes no gradients; no held-out exam item enters training.
- The extended-noun and capital/plural role gaps are **out of scope** — they are
  known representational limits needing owner authorization, not rehearsal fixes.
- Isolated output directory; a rejected candidate is recorded and the accepted
  student is protected. All prior negative results remain untouched.
