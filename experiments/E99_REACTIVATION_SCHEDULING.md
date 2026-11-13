# E99 — Knowledge reactivation before teaching
**Status: exploratory. The hypothesis that reading or training on old knowledge *before* new examples is best was NOT supported consistently. Do not merge.**

## Question
Should Mentra reactivate older grammatical knowledge *before* learning new sentence patterns to improve transfer and reduce forgetting?

We restored **actual saved E98 backups** of the earlier E96 all-word noun/verb classifier (not the E98 continued versions), five fixed seeds. All parameters, including learned letter representations, were **trainable** in every active-learning condition. Original backups were never modified (verified with SHA-256).

## Matched protocol
- Previously learned examples: 480 synthetic English sentences per seed.
- New examples: 1,530 labeled sentences focused on previously troublesome arrangements.
- New evaluation: 300 withheld examples per seed (1,500 decisions total); old held-out exam: 240 per seed (1,200 decisions); earlier E97 80-item exam as a diagnostic only.
- Same network initialization, fixed gradient optimizer settings (fresh Adam .0025, batch 96), five seeds.
- **New only**: 160 new-data updates. **Passive read**: read 40 batches of old examples without updating weights, then perform the *same* 160 new-data updates.
- **Old first**: 40 old updates, then 120 new. **Interleave**: three new + one old, 40 cycles. **Old last**: 120 new, then 40 old.
- **120-new control**: 120 new updates without old training.
- Old first, interleave and old last each use the **exact same list of 40 old and 120 new mini-batches**; the only manipulated variable is schedule/order.
- No training on held-out tests, no model selection using held-out test or E97 outcomes.

## Five-seed aggregate exact noun/verb accuracy

| Condition | New withheld test | Old withheld test | Old all-token POS | New seeds >=95% |
|---|---:|---:|---:|---:|
| Before continuation | 76.40% | 97.83% | 75.95% | 0/5 |
| 160 new updates | 92.80% | 100.00% | 89.80% | 1/5 |
| Forward-only old read + 160 new | **92.80%** | 100.00% | 89.80% | 1/5 |
| **40 old first + 120 new** | **93.87%** | 100.00% | 90.90% | 2/5 |
| 120 new and 40 old interleaved | 92.60% | 100.00% | 92.24% | 1/5 |
| **120 new then 40 old** | **95.07%** | **99.42%** | **94.26%** | 3/5 |
| 120 new only | 92.53% | 100.00% | 88.21% | 1/5 |

Per-seed new accuracy (baseline / new160 / old-first / interleaved / old-last):
- 20261113: 81.33 / 90.00 / 90.67 / 90.00 / 90.00%.
- 20261114: 81.33 / 100.00 / 99.67 / 100.00 / 100.00%.
- 20261115: 69.33 / 90.33 / 90.00 / 90.00 / 100.00%.
- 20261116: 89.33 / 93.67 / 99.00 / 93.00 / 95.33%.
- 20261117: 60.67 / 90.00 / 90.00 / 90.00 / 90.00%.

### Interpretation
- **Read-only neural activation has no lasting effect in this GRU model**: the final weights for passive read and new-only are identical across all five seeds. This architecture has no persistent state between examples. A stateful or neuromodulated learner could behave differently.
- **Active old-example training can help**, but old-first was not the best mean. Old-last improved new accuracy most and all-word POS retention, while causing **7 old noun/verb mistakes in one seed**. Five seeds do not support a universal ordering rule.
- **No graduation**: best mean passes 95%, but only three of five seeds meet the 95% per-seed gate, and one seed shows old-skill regression.
- All **74 errors** in the best condition on the newer exam were **nouns classified as verbs**, concentrated in the synthetic pattern “my water/help/work might change today”.
- This is **not proof of eliminating catastrophic forgetting**, general neural-memory reactivation, or understanding the noun concept.

## Reproducibility
The separately provided **mentra_experiment_99.zip** includes: E99 runnable Python source, eight focused tests, full per-seed predictions/errors/results, **five original backed-up states** and **30 continued states** (all verified reloadable), and original E96/E97/E98 support files.

**Eight focused tests passed locally**, including after independently extracting and rerunning from the ZIP. Full repository CI not checked. Source and checkpoints are in the ZIP; this GitHub draft records the research findings and must remain unmerged.

## Limitations
Synthetic English sentence templates; known 30 target stems; the model is explicitly shown the highlighted token index; exams had previously been used in earlier experiments; prior errors guided the curriculum; only five seeds. Future definitive evaluation needs new independent data, per-seed retention gates, and trials on a model that can store state after read-only retrieval.

**Do not modify accepted Mentra F1/CODE, F2/COPY, or N2.1; keep E99 draft/unmerged.**
