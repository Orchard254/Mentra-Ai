# Pre-registered integration design — position-addressed readout into the V2 lineage (2026-11-24)

Status: **pre-registered design, NOT RUN, NOT APPROVED for execution.** Depends on the readout
validation completing with all 3 seeds passing `READOUT_VALIDATION_PLAN.md`. Accepted student
`c91a3c2d…` protected; this document only designs the next bounded step.

## Why an in-lineage adapter, not a new lineage (Rule 3: best design)
The readout is an ADDITIVE pathway: pos_key embedding, step embedding, wq/wk projections. It does not
replace the tied head or the transformer weights. Therefore it can be added to the accepted
checkpoint as a bounded continuation (parent `c91a3c2d…`), preserving lineage and all prior skills,
rather than restarting the curriculum. This is smaller and reversible compared with a new lineage.
Rationale documented per `AGENTS.md:48-49` — owner has granted full authorization to pursue the goal.

## DESIGN REFINEMENT (2026-11-24, Rule 3): freeze the base, train readout only
The validated readout's keys are pure POSITION embeddings (no token-content path), so its query only
needs the SEP-position summary from the base. Therefore the accepted base can be FROZEN and only the
small readout trained on precomputed SEP summaries. Advantages over the original joint-training plan:
- **Zero forgetting by construction** — base weights never change, so every prior skill is bit-identical;
  no rehearsal mix or 3-seed base retraining needed.
- **Much cheaper** — summaries precomputed once; fitting a ~260k-param readout takes minutes, not ~2 h.
- **Strict schema safe** — `state['model']` (LanguageModel state) is unchanged; readout tensors are a
  separate sidecar/top-level key, so `restore_model(strict=True)` and `weights_digest` stay valid.
This is the smallest design the evidence supports. Falsified first in `frozen_base_readout.py`:
if held exact <0.95 on any seed, the frozen approach fails and the joint plan remains.

## Mechanism (unchanged from validated v4)
- KEY = learned position embedding of source positions (no token-content path → generalizes to
  unseen token IDs, proven in `POINTER_V4_RESULT.md` and the real-BPE validation).
- QUERY = learned step coordinate added to the SEP-position summary.
- One-pass read; generation independent of emitted tokens.
- **Opt-in only:** inference activates the readout only when a COPY cue is present in the prompt.
  Default decoding (`mentra.inference.language.sample`) and all existing skills are untouched — the
  cue selects a pathway, it does not hardcode an answer. The selection remains neural (readout
  argmax over source positions).

## Lesson design
- Continue from `c91a3c2d…`, answer-masked, frozen 4096 tokenizer, CPU.
- New skill: copy a novel word (token-ID sequence containing held merge IDs) from a passage into the
  answer, using the readout. Minimal pairs, cover-balanced templates, held token IDs and held forms.
- **Full rehearsal** of all accepted skills + 3000 abstain rows (the proven anti-regression recipe).
- Readout params initialized fresh; base weights continue from the accepted checkpoint.

## FIXED gates (pre-registered, before running)
| Gate | Threshold |
|---|---|
| Novel-word copy, sealed exam (held token IDs) | exact ≥0.95 AND per-token accuracy ≥0.95 |
| Held-out template copy | exact ≥0.90 |
| Constant-position control | <0.20 |
| Retention: category/twohop/threehop/roles/twofact/abstain/facts | each ≥0.95 |
| Letter loss delta | ≤ +0.40 |
| Termination | 1.000 |
| Lineage | parent == `c91a3c2d…`; base weights digest unchanged except added readout params |
| Seed robustness | ≥2 of 3 seeds (27182, 16180, 43219) pass ALL gates |

## Decision rule (fixed now)
- ALL pass → promote child via canonical `record_decision` with gates re-verified; re-run full suite;
  refresh handoff. This is a bounded capability gain (read novel words from context), NOT general
  intelligence.
- Any gate fails → keep `c91a3c2d…`, record negative, rollback; no gate widening.

## Honest limitation to record even on success
The readout copies a marked span. It does not yet compose novel sentences or choose *which* span to
copy from an unstructured passage — that is the next design question, not claimed here. Per the
objective, this milestone is not the goal.

## Cost
3 seeds × ~40 min ≈ 2 h CPU. No hosted CI. Not started; awaiting validation result + go-ahead.
