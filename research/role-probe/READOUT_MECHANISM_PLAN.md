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

## Result (2026-11-21) — rejected, mechanism partially confirmed

`V2/comprehension/frequency-crossed`, weights `020bcf87…`, checkpoint
`output/frequency-crossed/step-00003500.pt`, ledger **rejected**.

| Signal | Parent | Candidate |
|---|---:|---:|
| role_heldout exam | 15% | **63.3%** |
| roles_unseen_noun (battery) | 0.15 | **0.65** |
| frequent-noun wins | 0.33 | **0.02** |
| single-char byte wins | 0.43 | 0.38 |
| correct in top-1 / top-5 | 0.00 / 0.06 | 0.07 / 0.13 |

All guards held ≥95% (verify 100%, abstain 95.8%, roles 99.5%, G1–G4 100%),
termination 1.0, retention +0.15 inside +0.40. No regression; rejected only
because role_heldout 63.3% < 95%.

**Interpretation:** frequency-crossing did what the theory predicted — it
removed the specific-token frequent-noun prior (0.33 → 0.02) and nearly
quadrupled unseen-noun accuracy (15% → 65%). So that prior was a real cause.
It was not the only cause: byte-fragment fallback (0.38) is now the dominant
remaining failure, with correct-in-top-5 still only 0.13. The model still
cannot reliably land the full noun token for an unfamiliar word.

**Next justified step:** do NOT widen the gate or promote this candidate. The
accepted student is unchanged. Either (a) add a second contrast that suppresses
byte-fragment fallback (train full-token completion for unfamiliar nouns), or
(b) measure positive transfer first (the contract's central unmeasured claim)
and return with that evidence. Both are data/curriculum changes; no parameters
added. The negative result and its mechanism numbers are preserved.

### Refined mechanism (read-only generation trace, 2026-11-21)

The "single-char wins 0.38" figure conflated two things. Greedy generation from
this checkpoint shows it emits **complete familiar nouns**, not literal fragments:
`otter`→`The tree.`, `parrot`→`The boat.`/`The markett.`, `octopus`→`The otieno.`,
`pencil`→`The friend.`, `mountain`→`The man.`. Words that are already familiar as
whole tokens (even multi-token: `nurse`=[114,365,373]→correct, `mother`=[1738,598]→correct)
succeed. So the single-char top-1 at the noun position is the *first byte token* of
an unknown word, and greedy decoding then follows its most likely completion into
a known word.

**The real bottleneck:** the student was never taught to compose a novel multi-token
noun from the frozen byte-BPE tokenizer — it snaps to the nearest known whole word.
This is exactly the contract's defining principle (§68–75: teach the operation
through varied operands so it becomes reusable, not a lookup table). A fix is a
data-design change: train emission of full token sequences for unfamiliar nouns
with varied operands, then verify on withheld nouns. No architecture change. Do
not claim this works until pre-registered and gated.
