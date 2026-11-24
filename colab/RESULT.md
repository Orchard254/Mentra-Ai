# Mentra — result sheet (plain language)

What was verified, lesson by lesson. Each lesson was trained, then tested on
examples it had never seen. A lesson was kept only if it passed its unseen test.

## Final accepted student

`mentra-final.pt` — lesson `V2/comprehension/two-hop-chaining`, weights `5921b1b0…`.
File SHA-256: `2284a6a14b4545e27c78668dbd82827c79fae047f803d5f1fdbfed04179f2850`.
Stable weight digest: `467141b03615ceef2519ef6bd8176c01f6a7d6ac52b64f2a1249970f6d304666`.

This checkpoint continues the accepted lineage: … → `98cec6c3…` (uncertainty repair) →
`5093732c…` (category relations, generalizations to unseen words and phrasings) → `5921b1b0…`
(two-hop relational chaining, combining two facts). See `research/CATEGORY_V3_RESULT.md` and
`research/TWO_HOP_V1_RESULT.md`.

This checkpoint is the descendant of the full accepted V2 chain:
greetings → roles → word classes → transformations → theme construction →
paragraphs → passage lookup → multi-fact passages → single-fact verification →
abstention → role generalization → **two-fact verification** → **familiar-word abstention**.

| Check | Unseen test on the final model | Result |
|---|---:|---|
| Answer **without** the `Student:` cue (four formats, new words) | 99.2% | PASS |
| G1 — simple sentence | 100% | PASS |
| G2 — short paragraph | 100% | PASS |
| G3 — short composition | 97.4% | PASS |
| G4 — short SMS | 100% | PASS |
| Verify a stated fact in a two-sentence passage | 95.0% (exam) / 97.5% (fresh words) | PASS |
| Say "I do not know." when the queried noun is absent | 97.5% (exam) / 97.5% (fresh pairs) | PASS |

The runner's `prompt_suffix` is just `"\n"` — the `Student:` cue is not needed.

### What the last two lessons changed

- **Two-fact verification.** Earlier, the student guessed (53%) when asked
  whether a fact was stated in a two-sentence passage. Training on minimal pairs
  (same subject and question frame; own purpose → `yes.`, other fact's purpose →
  `no.`) lifted this to 95% on the fixed exam and 97.5% on a fresh set.
- **Familiar-word abstention.** The student used to answer with an agent even
  when the queried noun was absent (`The cat chased the mat. Who chased the cow?`
  → `The cat.`). Minimal pairs where only the queried noun changed — in the
  passage → agent, absent → `I do not know.` — fixed the decision: that input
  now returns `I do not know.`, and the answerable control still returns `The cat.`.

## Honest boundaries

- These are **fixed-format answers** (a specific pattern with new words filled in). Mentra generalizes to words it never saw — real learning — but does not write freely.
- It answers cleanly only in the formats it was taught, and only when the prompt ends with a newline. A completely bare prompt with no trailing newline can produce an empty answer.
- Role selection still fails for nouns outside the taught vocabulary (28.3% / 0% / 30.8% across three attempted curriculum arms). A read-only probe showed the role information **is** encoded in mid-layer activations (0.82 held-out vs ~0.5 shuffled control) but is not read out by the language head. Whole-model readout micro-updates were tried and rejected; a readout-specific mechanism would need owner authorization.
- Broader surface-form independence (arbitrary rewordings and argument shapes) was attempted twice and **failed**; both candidates were rejected by the ledger and are kept as evidence.
- Retention of earlier skills stayed inside the +0.40 policy for both recent lessons (+0.125 and +0.318). The full local suite passes (319 tests).
- No larger model was used. No broad internet text was used. Training was local, one verified lesson at a time. Hosted CI was not used or claimed.

## What was tried and failed (kept as honest record)

- First/last-character identification: rejected (could not generalize).
- Two broad surface-form lessons: rejected (wording generalization stalled at ~65–68%; one also broke retention).
- Readout micro-updates at 5e-4, 1e-4 and 500-step budget: rejected (role stayed 1.7–5.8%, guards degraded).
- Two-fact verification with a generic question form: rejected (53% — essentially guessing).
- Two-fact mirrored question only: rejected (83%, with 8/10 errors being "no" answered "yes").
- Abstention contrast with extended nouns and surface variants: rejected (confounded exam — answerable cases required an already-failed surface-form skill).
- Abstention contrast with more steps instead of more data diversity: rejected (accuracy improved but retention consumed the budget).
