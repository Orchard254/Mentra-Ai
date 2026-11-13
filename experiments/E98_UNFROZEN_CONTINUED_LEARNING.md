# Mentra E98 — Continue training without freezing; recoverable backups

**Research status: partial improvement, harder test FAIL (<95%). No accepted Mentra weights were changed.**

## What was done

1. Reconstructed **E96 all-word-POS** original sentence classifier for each of five known seeds; confirmed its **E97 80-decision predictions exactly matched previous records before any retraining**.
2. Wrote a full original model **backup for every seed, before modifying weights**, then verified round-trip serialization and SHA-256 model hashes. Checkpoints contain the alphabet weights as well as grammar weights.
3. Cloned each checkpoint into three continued-learning arms, **unfreezing all 21,347 parameters including alphabet embeddings**. Backups remained byte-for-byte equivalent to the original model fingerprints.
4. Supplied **1,530 new labeled input-output examples** using 51 additional noun/verb sentence templates over the same 30 ambiguous stems, focused on contextual noun-vs-verb discrimination.
5. Compared (a) 160 updates on **old examples only**; (b) 160 updates on **new examples only**; (c) 160 updates mixing **new examples with replay of old sentences**. We selected checkpoints on development examples only, **never using E97 or the newly held-out exam for checkpoint selection**.
6. Tested on the previous E97 diagnostic (80 decisions/seed), E96 original train/dev/heldout examples, and **300 withheld new-template examples/seed**. The new heldout sentences contain no exact sentence overlap with the new training examples or E97 examples.

## Results (five seeds)

| Condition | Previously failed E97 exam (400 decisions) | New template exam (1,500 decisions) | Original E96 heldout templates | Original E96 training |
|---|---:|---:|---:|---:|
| Original backed-up model | 387/400 (96.75%) | 76.40% | 97.83% | 99.42% |
| Extra practice: old data only | 379/400 (94.75%) | 81.53% | 95.58% | 100.00% |
| Extra practice: new data only | 400/400 (100.00%) | 88.80% | 99.92% | 100.00% |
| New examples + old revision | 400/400 (100.00%) | 90.53% | 99.75% | 100.00% |

**New + old revision** was the strongest heldout alternative: 76.4% → **90.53%** new-template performance and 387/400 → **400/400** on prior E97 diagnostic. Original E96 heldout noun/verb accuracy was 97.83% → **99.75%**. These are synthetic, small-template studies.

### Per-seed new exam and preservation
| Seed | Before new exam | Old-data-only | New-data-only | New + replay | Original E96 heldout (before → after new + replay) |
|---|---:|---:|---:|---:|---:|
| 20261113 | 81.3% | 89.7% | 90.0% | 90.0% | 92.9% → 100.0% |
| 20261114 | 81.3% | 88.0% | 97.0% | 95.0% | 97.9% → 100.0% |
| 20261115 | 69.3% | 70.7% | 81.0% | 89.7% | 99.2% → 99.2% |
| 20261116 | 89.3% | 89.3% | 91.0% | 92.0% | 100.0% → 100.0% |
| 20261117 | 60.7% | 70.0% | 85.0% | 86.0% | 99.2% → 99.6% |

**Control warning:** extra old-only practice raised new-exam accuracy from 76.4% to 81.53%, but regressed the previous E97 diagnostic from 387/400 to 379/400 and old E96 heldout from 97.83% to 95.58%. Thus simply training longer does not guarantee retention or increased contextual discrimination.

## Important remaining mistakes (new, never-trained exam)

After new + replay, the new exam still yielded **142 mistakes out of 1,500 decisions**: **129 nouns classified as verbs**, and **13 verbs classified as nouns**.

| Sentence (target emphasized) | Expected | Predicted | Failing seeds |
|---|---|---|---:|
| my **answer** might change today | NOUN | VERB | 5/5 |
| my **change** might change today | NOUN | VERB | 5/5 |
| my **help** might change today | NOUN | VERB | 5/5 |
| my **light** might change today | NOUN | VERB | 5/5 |
| my **record** might change today | NOUN | VERB | 5/5 |
| my **report** might change today | NOUN | VERB | 5/5 |
| my **rest** might change today | NOUN | VERB | 5/5 |
| my **smile** might change today | NOUN | VERB | 5/5 |
| my **visit** might change today | NOUN | VERB | 5/5 |
| my **walk** might change today | NOUN | VERB | 5/5 |
| my **water** might change today | NOUN | VERB | 5/5 |
| my **work** might change today | NOUN | VERB | 5/5 |
| my **book** might change today | NOUN | VERB | 4/5 |
| my **cook** might change today | NOUN | VERB | 4/5 |
| my **dance** might change today | NOUN | VERB | 4/5 |

The recurring **“my [noun] might change today”** template was misclassified in many seeds even though the continued training included other noun contexts with *my*, *might* and *change*. This may reflect a fragile interaction among position, auxiliaries and lexical context. We must inspect what representation is actually being learned; more repetitions alone may not solve it.

## Methodological cautions

- The old **E97** examination is a **diagnostic, not a blind test**. Its errors were inspected before crafting the E98 curriculum; exact E97 sentence strings were excluded from fine-tuning, but the failure categories informed training.
- The 300-case novel exam is **synthetic** and includes only ten template forms (five noun and five verb) across the same 30 trained stems. A single template contributes many highly correlated errors; this is not an independent measure of general English ability.
- The learner receives the *index of the word to classify*. It is not being asked to autonomously find every noun or verb in the sentence.
- Original E96 model states were **not stored**; they were reconstructed from deterministic code and seeds. E98 backs up and preserves those reconstructed original models as real recoverable `.pt` files.
- The alphabet representations used here are an **experimental E94 toy foundation**, not the official accepted Mentra F1/CODE→F2/COPY checkpoint. We verified earlier toy weights changed in continued-learning arms because you explicitly asked not to freeze, and originals remain in backup.
- Unfreezing all weights is not a proof that the system has solved catastrophic forgetting. The old noun/verb tasks retained high accuracy here; much longer task sequences require stronger tests.
- Different sources of supervision and repeated template structures may explain some gains. These results do not establish conceptual understanding of *noun*, and 90.53% is insufficient for our 95% gate.

## Recovery and replication

The downloadable ZIP contains `final_run/backup_E96_all_word_tags_seed*.pt` (five untouched original reconstructions), `final_run/continued_new_plus_replay_seed*.pt` (five improved models), plus the two control continuations. Each restored model has verified hashes. No original backup was overwritten.

```bash
python e98_continue_unfrozen.py --output final_run
python -m pytest test_e98_continue_unfrozen.py -q
```

Five focused tests passed locally. GitHub Actions and the full official Mentra test suite were not run.

**Decision:** Keep all artifacts experimental and draft. The new + replay continuation is promising but **not graduated**. The next best teaching investigation is the “my [noun] might change” failure family and a truly separated, human-reviewed examination.