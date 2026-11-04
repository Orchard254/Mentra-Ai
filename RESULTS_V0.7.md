# Mentra V0.7 — transfer to unseen sentence structures

**Status: research only. No model promotion.** The official stable student is V0.3. This experiment continues the separate research lineage V0.3 → V0.5 → V0.6 → V0.7.

## Question

Can a 254,592-parameter original decoder-only Transformer, trained on several short sentence structures, reliably extract **unfamiliar actor/action strings** from structurally unseen sentences, while retaining earlier capabilities?

## Protocol

- Starting checkpoint: V0.6 experimental span-extraction weights; byte-level tokenizer and 64-byte context; original V0.3 weights unchanged.
- Vocabulary: 3–4 character words from the shared nine-letter alphabet "abcdefghi". Every V0.7 actor/action lexeme is unique across training, validation and test, and excludes the full V0.5 copy corpus and generated V0.6 vocabulary.
- Structures: 4 training templates; 2 different validation templates never used for gradient updates; 3 separate final-test templates.
- Training: 1,200 AdamW steps, batch 20, learning rate 0.00035, seed 707, CPU (two threads). 70% targeted extraction training, 10% old QA, 10% old copy and 10% language rehearsal.
- Dataset sizes: 300 training lexemes per role and 320 actor/action sentence pairs; 48 validation and 48 test pairs. Each pair is queried with "Who?" and "Action?" and multiplied by stage-specific templates.
- Validation selects the best checkpoint subject to old QA, copy and language-loss regression budgets. Final-test structures and words were evaluated **only after checkpoint selection**.

### Distinct sentence structures

| Training | Validation | Final test |
|---|---|---|
| "{actor} did {action}." | "For {actor}, task {action}." | "{actor} completed {action}." |
| "Today {actor} did {action}." | "Task {action}; agent {actor}." | "Work {action} assigned to {actor}." |
| "{action} was done by {actor}." | — | "At dawn {actor} chose {action}." |
| "Log {actor}: {action}." | — | — |

## Results

| Metric | V0.6 starting checkpoint | V0.7 experimental checkpoint |
|---|---:|---:|
| Validation on untrained structures | 0/192 | **2/192 (1.0%)** |
| Final unseen structure: Who? | 5/144 | **30/144 (20.8%)** |
| Final unseen structure: Action? | 0/144 | **6/144 (4.2%)** |
| Final combined (two skills, three structures) | **5/288 (1.7%)** | **36/288 (12.5%)** |
| Old Who?/Action? final | — | **24/24** |
| Old copy final | — | **90/90** |
| Original language validation loss (lower is better) | 0.2472 | **0.2626** |

The selected research checkpoint was at **step 1200**. Earlier checkpoints were ineligible due to failing regression gates or not improving validation. The source checkpoint was scored on final test examples only after selection. Final-test cases share the same 48 lexical pairs across structures and are *correlated*, not 288 independent subjects.

### Post-selection diagnostic: unfamiliar words with familiar grammar

The *same validation words* were tested in the four trained sentence formats, without any new weight updates:

| Training structure, unseen validation words | Who? | Action? |
|---|---:|---:|
| "{actor} did {action}." | 36/48 | 42/48 |
| "Today {actor} did {action}." | 18/48 | 43/48 |
| "{action} was done by {actor}." | 37/48 | 37/48 |
| "Log {actor}: {action}." | 22/48 | 42/48 |
| **Total** | **113/192** | **164/192** |

**277/384 (72.1%) on familiar structures with unfamiliar words** contrasts with **2/192 (1.0%) on unfamiliar structures with unfamiliar words**. This isolates a serious structure-transfer weakness. It is a diagnostic contrast, not a causal estimate: the number and type of structures differ.

## Decision

**Do not promote V0.7 to replace V0.3.** The model acquired some transfer, but it is too unreliable across held-out constructions. Preserve the V0.7 model and JSON reports as research artifacts. This does not prove general language understanding, teacher superiority, or statistical significance. The next hypothesis is to train with compositional grammar components rather than a small set of fixed complete templates, then evaluate a *new* untouched structural test at multiple seeds.

## Reproduction

Requires external checkpoint handoff files, because weights and machine reports are excluded by .gitignore. See ARTIFACT_HANDOFF.md.

~~~
python -m pytest -q
python -m mentra.syntax_curriculum --steps 1200 --eval-every 300 --batch-size 20 --threads 2
python -m mentra.syntax_diagnostics --checkpoint checkpoints/mentra-v0.7-syntax.pt
~~~

Local test suite: **50 tests passed**. Code: mentra/syntax_curriculum.py and mentra/syntax_diagnostics.py. Machine reports: reports/syntax_v0.7.json and reports/syntax_v0.7_diagnostic.json. Model artifact: checkpoints/mentra-v0.7-syntax.pt (SHA256: 0a4740ac08e25fa8f6cbb8dc61acfae4359f4de4d3b5eba8c8d927743eed2cfe).
