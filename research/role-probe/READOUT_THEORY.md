# Readout theory — corrected by measurement (2026-11-21)

## The lesson from this investigation

Two plausible theories were disproved by read-only measurement before any code
was written. Both had seemed compelling and both would have led to wrong
mechanisms. This is recorded so the reasoning, not just the result, is preserved.

## Theory 1 (WRONG): "identity is not in the basis the tied head reads"

The head is tied to the token embedding. A probe with a *learned* linear map
scored 0.82–0.87 on held-out nouns, while scoring the hidden state directly
against candidate embeddings gave 0.36–0.47 — below chance. It looked like a
basis-alignment failure: the information exists but the fixed tied head cannot
read it.

**Why it was wrong:** the measurement was taken at the position that predicts
the article "The", not the noun. At that position the model is not choosing
agent vs patient at all, so neither candidate should win. The "below chance"
number was an artifact of measuring the wrong token position.

## Theory 2 (WRONG, same root cause): "identity is memorised per noun"

Repeating the flawed measurement on taught vs unseen nouns gave 0.45 vs 0.37,
suggesting the head only reads identity for memorised nouns. Same positional
bug; same invalid conclusion.

## Corrected measurement

The answer tokenises as `[295="The ", 1389=noun, 50="."]`. The decision occurs
at the position **after** "The " has been emitted. Measuring there, scoring the
final hidden state against candidate embeddings (the head's actual operation):

| Vocabulary | Tied-head pairwise accuracy |
|---|---:|
| Taught role nouns | **0.983** |
| Extended nouns | 0.792 |
| Held-out dev nouns | 0.858 |

These match behaviour on taught nouns (98.8%) and reveal that for unseen nouns
the head *does* rank the correct noun above the patient ~80% of the time.

## What actually goes wrong

Top-5 at the noun position for unseen-noun role questions is dominated by
**high-frequency taught nouns** (`baker`, `dog`, `teacher`, `neighbour`,
`cousin`) or partial byte fragments (`o`, `m`, `j`). The correct noun is absent
from the top-5. The correct noun is not top-1 in 81/200 cases; the winner leads
by ~2.5 logits. Embedding norms are nearly equal (1.994 vs 2.030), so this is
not an under-trained-embedding magnitude effect.

**Mechanism:** the final hidden state carries a global prior toward frequent
noun tokens. For taught nouns the identity signal is strong enough to override
it; for unfamiliar nouns it is not, and the prior wins the argmax.

## The general pattern across all failures this week

| Task | Prior that won | Fix that worked |
|---|---|---|
| Single-fact verification | (solved earlier) | minimal pairs |
| Two-fact verification | template match | purpose minimal pair |
| Familiar-word abstention | word familiarity | in-passage minimal pair |
| Patient questions | false-abstention prior | error-selected rehearsal |
| Unseen-noun role selection | **frequent-noun output prior** | NOT YET FIXED |

Five of six failures share one shape: **the right information is present, but
a learned prior wins at the decision point**. Every fix that worked made the
task evidence the only reliable signal. The remaining role gap is the same kind
of problem at the *output* layer, so the analogous experiment is a minimal pair
that crosses noun frequency — uncommon agent with common patient and vice versa
— so the model cannot default to the frequent noun. This is a curriculum/data
design change, not an architecture change.

## Consequences for how to proceed

- Do not add parameters or a readout adapter on the basis of the disproved
  basis-alignment theory.
- Probe at the exact position where the target token is predicted; verify the
  tokenisation of the answer prefix (`"The"` ≠ `"The "`).
- A measurement that conveniently confirms a favourite theory is a reason to
  check the measurement, not to write the mechanism.
