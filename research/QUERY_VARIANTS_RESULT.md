# Query-driven retrieval variants — RESULTS (2026-11-24)

Pre-registered in `LEARNED_QUERY_FALSIFICATION_PLAN.md`. Frozen `c91a3c2d…`, scratch, no promotion.

## Variant A (function-word exclusion): FAIL — 0/3 seeds
Exact 0.0, shuffled 0.0. Debug: the content query `mammal` DOES discriminate the correct statement
window — measured window scores: target "mammal" statement 1.0 vs distractor "is a" windows 0.69/0.72.
But my selector scored the WORD window (3 tokens) against the category query, while the category
token lives in the adjacent statement ("glot is a mammal."), so the word window never matched.
This is a test-design fault (wrong window), not a machine limit (Rule 6). The signal EXISTS in the
frozen embedding geometry — a correct selector that scores statement windows should work.

## Variant B (learned query projection): NOT YET RUN
The genuine hypothesis: train a small query projection on the frozen base so a question maps to a
query vector that selects the right statement window. The measured 1.0-vs-0.7 discrimination above
suggests even a simple content query can work if scored at the right window — so B should be tested
with a CORRECT window scorer before concluding a learned projection is needed.

## What stands
Literal-cue retrieval remains valid (`TEXT_INTERFACE_RESULT.md`). Question-driven retrieval is NOT
demonstrated — two failed tests, both with diagnosed design faults (function words; wrong window).
No gate widened, no promotion. Accepted student `c91a3c2d…` frozen.

## Next (pre-registered before code)
Correct Variant A: score the whole statement window ("w is a cat.") against the content query,
with the word-span start derived from the statement. Fixed bar unchanged. If that passes, the simple
content query works and no learned projection is needed; if it fails, run B. Record honestly.
