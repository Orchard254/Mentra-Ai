# Mentra V0.5 — Learning a constrained copying primitive

**Status: research checkpoint, not official model promotion.** The assistant designed the teacher lesson and code; the PyTorch student learned through training. No paid external teacher-model API was used.

## Teaching hypothesis

Previous robustness testing showed that Mentra could not output unseen actors or actions (0/12 on each extraction task). A prerequisite may be learning to reproduce unfamiliar input content rather than selecting answers from a memorized list.

V0.5 investigates a much narrower task: **Copy: [string] / Answer: [string]**. The strings contain 2–4 characters from the nine-letter alphabet **abcdefghi**. This does NOT require locating a name in a natural-language sentence.

## Experimental protocol

- Student: original **254,592-parameter** V0.3 decoder-only Transformer; byte tokenizer; 64-byte context.
- Deterministic pools: **1,500 training / 90 validation / 90 final-test strings**, seeded 202605, disjoint by exact full strings. All splits share alphabet and string lengths; most strings have four characters.
- Training: 800 AdamW updates, batch 20, learning rate 0.0005, seed 52, CPU (2 threads), evaluating every 200 steps.
- Rehearsal mixture: 70% copying, 20% old question-answering and 10% language training.
- Selection: highest validation exact copying accuracy, with each old QA validation skill dropping no more than 10 percentage points and language validation loss increasing no more than 0.15.
- The final copying test is evaluated only after selecting the best checkpoint. A known previous stress audit is used **only post-hoc**, never for selection.

## Results

| Measurement | Official V0.3 | V0.5 selected |
|---|---:|---:|
| Copy validation exact | **0/90** | **88/90 (97.8%)** |
| Copy test exact | **0/90** (post-selection) | **89/90 (98.9%)** |
| Old QA validation: Who? | 12/12 | 11/12 |
| Old QA validation: Action? | 12/12 | 12/12 |
| Old QA final test: Who? | 12/12 | 12/12 |
| Old QA final test: Action? | 12/12 | 12/12 |
| Earlier language validation loss | 0.28434 | **0.27006** |

Selected checkpoint: **step 800**. Checkpoints at steps 200, 400 and 600 learned much of the copying task but failed one or both regression gates. **38 automated tests passed locally**.

Examples from held-out strings:

~~~text
Copy: biab
Answer: biab

Copy: beei
Answer: beei
~~~

## Post-hoc transfer diagnostic

| Extraction of unfamiliar content from a sentence | Official V0.3 | V0.5 |
|---|---:|---:|
| New actor, Who? | 0/12 | **0/12** |
| New action, Action? | 0/12 | **0/12** |

**Conclusion:** An input-copying primitive improved dramatically for short strings in a tiny character vocabulary, but **did not spontaneously transfer** to novel-name or action extraction. Do not promote this checkpoint as a broadly improved language model.

## Next experiment

Keep V0.3 as official. Preserve the V0.5 copy-specialist weights for a future controlled experiment that teaches extraction of arbitrary answer spans from short sentences. Use fully new independent test content, several seeds, wider alphabets and varied sentence structures before any general model promotion.

## Reproduction

~~~bash
python -m pytest -q
python -m mentra.copy_curriculum --init-from checkpoints/mentra-v0.3.pt \
  --steps 800 --batch-size 20 --eval-every 200 --threads 2
~~~

Reports: reports/copy_v0.5.json and reports/copy_v0.5_posthoc_diagnostic.json. Checkpoint: checkpoints/mentra-v0.5-copy.pt (excluded from Git; included in the downloadable archive). This is a single-seed, small synthetic evaluation without statistical certainty or matched-compute proof of teaching efficiency.
