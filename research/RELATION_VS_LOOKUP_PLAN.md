# Pre-registered: relation vs lookup — decisive test (2026-11-25)

Status: **pre-registered, NOT RUN.** Addresses the review's core concern: plant/artifact success may
be a memorized word→position association, not a learned category→superfamily RELATION. Evidence for
this concern: when animal had 6 categories, the mapping broke (0.0–0.48) — a lookup breaks when the
word changes, a relation should not.

## Hypothesis (falsifiable)
If the projection learned the RELATION (category→superfamily), it will answer "Which is an animal?"
when the passage uses a held-out animal category (e.g. `bird`) never used as the animal example in
training. If it learned a LOOKUP (animal→mammal-statement position), it will fail on held-out
categories.

## Design (cheap, scratch, frozen base)
- Train: one category per superfamily — mammal→animal, tree→plant, tool→artifact.
- Held-out test: DIFFERENT categories, same superfamilies — bird→animal, flower→plant,
  garment→artifact. Test passage: `"w0 is a bird. w1 is a flower. w2 is a garment."`
  Question: `"Which is an animal?"` → w0 (bird). These category words never paired with their
  superfamily in training.
- Sanity control: same-format exam with TRAINED categories (mammal/tree/tool) — must stay ≥0.95,
  otherwise the projection didn't learn at all and the held-out result is uninformative.
- Shuffled-statement null; 3 seeds; frozen base; verified readout emits the word.

## FIXED gates (pre-registered)
- Sanity (trained categories) exact ≥0.95.
- **Held-out categories exact ≥0.95** on all 3 seeds; per-superfamily ≥0.95.
- Shuffled null ≤0.38 (3-way chance 0.333 + margin).
- ALL pass → the projection learned a reusable relation, not a lookup (genuine knowledge-driven
  answering). Fail → it was a lookup; record that honestly and stop tweaking this mechanism.
- No promotion, no gate widening, base `c91a3c2d…` frozen.
