# Mentra V0.6 — First unseen-span extraction experiment

**Research checkpoint only; not promoted over the official V0.3 model.**

## Objective

Test whether the separate V0.5 copying skill can be taught to select an unfamiliar actor or action directly from a short sentence, rather than just echoing the full prompted string.

The assistant authored the curriculum and implemented the training loop; a local validation controller prioritized the weaker extraction skill. No external teacher-model API was called.

## Protocol

- Starting weights: V0.5 copy-specialist student; original 254,592-parameter model, 64-byte context, byte-level tokenizer.
- Synthetic sentence form: \`abcd did efgh.\` followed by \`Who?\` or \`Action?\`, with the requested span as the exact answer.
- Actors and actions: unique 3–4-letter sequences from \`abcdefghi\`. Every split has distinct complete actor/action tokens; values used in earlier V0.5 copy **train/validation/test** pools are excluded.
- Generated vocabulary: 200 actor terms and 200 action terms for training; 45 each for validation; 45 each for final test. 120 training prompts per skill; 45 validation and 45 final-test prompts per skill. The 90 prompts at each evaluation split reuse 45 source sentences with two questions, and are **not independent samples**.
- Training: 600 optimizer steps, batch size 20, AdamW lr 0.00035, seed 606, CPU. Evaluation and checkpoint selection after steps 150, 300, 450, 600.
- Training mix: 60% targeted span training; 20% legacy QA; 10% V0.5 copying; 10% V0.2 language rehearsal. Weakest validation span skill gets most span lessons.
- Promotion gates: improve mean new-skill validation accuracy and keep prior QA within 10 percentage points, prior copy validation within 10 percentage points, and old language validation loss increase below 0.15.
- Final new-skill test inspected **only after checkpoint selection**, then compared with the original V0.5 student post hoc.

## Result

| Metric | V0.5 before new training | V0.6 selected checkpoint |
|---|---:|---:|
| New actor extraction, final test | **0/45** | **24/45 (53.3%)** |
| New action extraction, final test | **0/45** | **24/45 (53.3%)** |
| Total new-skill exact match | **0/90** | **48/90 (53.3%)** |
| Old QA: Who? held-out | 12/12 | 12/12 |
| Old QA: Action? held-out | 12/12 | 11/12 |
| V0.5 copy held-out | 89/90 | 88/90 |
| Old language validation loss | 0.27006 | 0.25372 |

Best checkpoint: **step 600**. New-skill validation at step 600: Who 37/45 and Action 27/45. All 43 local tests passed.

## Post-hoc structure shift (not a new promotion benchmark)

Testing the same held-out lexemes under changed sentences exposed fragility:

- \`At dawn, abcd did efgh.\` → **0/45** for either skill.
- \`abcd now does efgh.\` → **11/45** for Who? and **0/45** for Action?.
- \`efgh was done by abcd.\` → **0/45** for either skill.

These diagnostic cases were examined only after selecting the student and should not be reused for future model promotion.

## Decision

**A real narrow improvement occurred:** the student learned partial extraction of previously excluded strings in one fixed sentence format. But 53% accuracy, a one-example regression in old QA/copy, and near-zero transfer to changed syntax are not sufficient for an official general-student promotion. Keep V0.3 as the official stable checkpoint. Preserve V0.5 and V0.6 separately as research weights.

Next step: teach invariance to sentence structure with multiple varied templates, better balance and a fresh *unseen* test split, comparing with fixed-curriculum training at equal cost. The teacher should focus on the failure mechanism rather than adding unrelated capabilities.

## Reproduction

\`\`\`bash
python -m pytest -q
python -m mentra.span_curriculum --init-from checkpoints/mentra-v0.5-copy.pt --steps 600 --eval-every 150 --batch-size 20 --threads 2
\`\`\`

Run outputs: \`reports/span_v0.6.json\`, \`reports/span_v0.6_posthoc_syntax.json\` and \`checkpoints/mentra-v0.6-span.pt\`. Checkpoint files are excluded from Git; the archive accompanying this report contains the weights.
