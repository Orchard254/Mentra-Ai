# Frequency-crossed role minimal pairs — pre-registered, not started

## Why this mechanism (corrected by measurement)

An earlier version of this plan proposed freezing early layers to preserve a
"mid-layer encoding lost at the output". Read-only measurement disproved that:
at the correct token position the tied head ranks the correct agent above the
patient for **0.983 of taught nouns and 0.79–0.86 of unseen nouns**
(`research/role-probe/READOUT_THEORY.md`). The information is present and the
head reads it; the two "basis-alignment" results that suggested otherwise were
position/tokenisation artifacts.

What actually wins the argmax for unseen nouns is a **frequent-noun output
prior**: top-5 predictions are `baker`, `dog`, `teacher`, `neighbour`,
`cousin` or byte fragments. The correct noun is absent from top-5; the winner
leads by ~2.5 logits, with equal embedding norms. For taught nouns the identity
signal overrides the prior; for unfamiliar nouns it does not.

This is the same failure shape as every other task this week: correct
information, wrong prior winning at the decision point. Every successful fix
made the task evidence the only reliable signal with a minimal pair. The
analogous pair here must cross **noun frequency**.

## Hypothesis (falsifiable)

If role training pairs an uncommon agent with a common patient and a common
agent with an uncommon patient — holding the frame fixed — then the model
cannot default to the frequent noun, and role selection on held-out nouns will
improve. No new parameters, no architecture change.

## Design

- Start from `accepted()` in the ledger; never hardcode.
- Build minimal pairs on `semantic_roles.NOUNS` vocabulary split into a high-
  frequency set ( nouns appearing often as role answers, e.g. dog, cat, boy,
  girl, teacher, farmer ) and a low-frequency set ( rarer taught nouns ). For
  each passage emit both directions:
  - uncommon agent + common patient → answer the uncommon agent
  - common agent + uncommon patient → answer the common agent
- Both agent and patient questions (`Who chased the B?` / `Who did the A chase?`).
- Plain surface forms first; capital/plural are a separate measured gap.
- Full rehearsal of every accepted skill (see `TRAINING_METHODOLOGY.md`); all
  minimal-pair sources in TRAIN, all exam items held out.
- Standard answer-masked loss, fresh AdamW, bounded steps, CPU, frozen tokenizer.

## Gates (fixed before any run)

| Check | Bar |
|---|---:|
| Role selection on held-out nouns, both directions | ≥ 95% |
| All accepted skills including patient, two-fact verify, abstain | each ≥ 95% |
| Termination | 1.0 |
| Retention | inside +0.40 |
| Native update, exact parent lineage, accepted student protected | required |

## Decision rule

- Pass → promote through the ledger with the recorded mechanism.
- Role stays low but guards hold → the prior is not frequency-driven; record the
  negative and stop. Do not add parameters.
- Guards degrade → reduce the share of role data; do not widen retention.
- In all cases, measure the top-5 at the noun position again after training: if
  the prior is genuinely suppressed, uncommon nouns should enter the top-5.

## Status

Not started. Shares CPU with the running retention-repair experiment; must not
run concurrently. Pre-registered so the gate cannot move after seeing results.
