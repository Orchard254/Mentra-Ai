# Preregistered diagnostic — novel-label comprehension vs emission (2026-11-29)

**Status:** selected design, held for review. Read-only; no training, no edit, no promotion.

## Why this experiment

The accepted student generalizes relational reasoning to unseen entity names but fails on unseen
**label strings**: composed chains with real labels yes-recall 1.000 vs novel labels 0.222, and the
novel-label lesson ended in memorized "no" answers. Output-token emission is also bounded at zero
for never-trained tokens. Those two failures may have different causes. This diagnostic separates
them before another teaching run is designed.

**Question:** can the student answer about a novel label when the answer is a trained token
(`yes`/`no`), and does it fail only when it must emit the novel label itself?

## Fixed conditions

- **Trained-label baseline:** known category labels, unseen subject names, both answer modes.
- **Novel-label forced choice:** `Is {subject} a {novel_label}?` with `yes.` / `no.` answers, using
  novel label strings that never appeared in training receipts.
- **Novel-label emission:** `What is {subject}?` with the novel label as the expected answer.
- **Shuffle control:** novel labels reassigned randomly to subjects; forced-choice accuracy must
  fall toward chance if the student is using the taught relation rather than a response bias.
- Balanced yes/no, subject-disjoint train/test, unseen subjects and unseen phrasings, fixed seeds.

## Fixed gates

- Trained-label forced choice ≥0.90 on unseen subjects — the exam is valid.
- Novel-label forced choice compared with its shuffle control and with trained-label baseline.
- Novel-label emission recorded separately; it is not mixed into the comprehension score.
- All scores reported with per-subject breakdowns; no single aggregate is used to claim a capability.

## Interpretation rule

- Forced choice high, emission low → the bottleneck is output-token emission, so the next learning
  experiment must target expression, not relation learning.
- Forced choice at shuffle level → the bottleneck is comprehension of novel labels, so the next
  lesson must target the label relation itself.
- Both high → novel-label composition is possible under a simpler format than previously tested;
  a new teaching run could then be preregistered from that evidence.

## Boundaries

No training run, weight edit, promotion or threshold change. Accepted `c91a3c2d…` frozen.
A teaching experiment is a separate, later preregistration that must follow this result.
