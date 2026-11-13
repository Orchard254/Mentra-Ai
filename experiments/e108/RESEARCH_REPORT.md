# E108 — Teach POS from never-seen words, then adapt on familiar unlabeled words

**Date:** 2026-11-14. **Status:** executed exploratory negative result; **do not merge/promote**.

## User hypothesis

Reverse E107's lesson. Teach a noun/verb distinction using **labeled words not encountered by the previously frozen word-recognition network**; then expose it to **familiar words it previously recognized, but which carry no POS labels in this experiment**. Can the learned distinction transfer to the familiar words, or improve through unlabeled exposure, without overwriting prior knowledge?

## Exact lineage and supervision

- Parent: **three actual E106 experimental surrogate** source-and-word-recognition checkpoint pairs (seeds 1301/1302/1303) from the verified E107 bundle. This is **NOT the absent E105 model, nor an official accepted Academy student**. No E107 noun/verb head is loaded.
- Original E106: 110 word identities trained, with 63,181 frozen parameters in source and recognition head. Source word list is verified against the original E106 split. Frozen source SHA and original recognition output vectors are checked before and after each experiment.
- Stage A: 20 candidate words from the E106 **never-taught OOV test pool** (10 NOUN and 10 VERB, isolated conventional POS labels). Per split, **16 labeled examples** (8 nouns and 8 verbs) train one fresh 5,698-parameter POS head for **600 optimizer steps**. Four remaining new words (2+2) are test-only for that split; no development tuning or protected independent final test exists.
- Stage B: 36 familiar E106 words (18/18), **none ever assigned POS labels in E108 training**. Split into **24 unlabeled adaptation words** and **12 familiar word types omitted even from Stage B**. Stage A's newly learned POS head is frozen. Only a **new 4,274-parameter residual adapter** trains for **200 steps**, using no gold POS labels: the frozen Stage A head's pseudo-labels and letter-corruption consistency training. The Stage B function accepts only a list of bare strings and rejects `(word, label)` tuples. Gold labels from the familiar evaluation CSV are used only by separate evaluation code after the adaptation run.
- All models are saved separately. Source, old recognition head and Stage A POS head remain unchanged throughout Stage B. A failed adapter can be discarded, restoring exact Stage A predictions.
- Six completed trials: 3 parent checkpoints × 2 fixed POS word-split seeds (17, 29). CPU only; Python 3.13.5, PyTorch 2.10.0. Research weights remain off GitHub, bundled with this report.

## Observed results (aggregate across six runs)

| Exam | Before unlabeled adaptation (Stage A) | After unlabeled adaptation (Stage B) |
|---|---:|---:|
| POS labels taught directly (16/run) | **96/96 (100.0%)** | **71/96 (74.0%)** |
| New E106-unseen words withheld from POS teaching (4/run) | **20/24 (83.3%)** | **10/24 (41.7%)** |
| Familiar unlabeled adaptation words (24/run) | **71/144 (49.3%)** | **70/144 (48.6%)** |
| Familiar words NOT exposed even without labels in Stage B (12/run) | **43/72 (59.7%)** | **39/72 (54.2%)** |

**Strong simple controls (post hoc diagnostics, not preregistered gates):** on the 12-word familiar inductive test, a random frozen neural representation with the same classifier scored **47/72 (65.3%)** and a nearest labeled-word edit-distance baseline scored **60/72 (83.3%)**. On the four-word E106-unseen POS exam, both controls scored **18/24 (75.0%)**. The Stage A 83.3% novel result is only 2 correct responses above those controls across repeatedly evaluated words.

**Important measurement limits:** The six runs share the same word lists; 72 familiar test cases are not 72 independent types. The 4 novel heldout items per run are small. E106's historical OOV exam words were deliberately used as Stage A *new training data*, so that earlier E106 OOV exam must no longer be considered sealed for this lineage. Stage B's high-confidence pseudo labels were produced by Stage A itself; their average accuracy on familiar adaptation words was roughly chance (71/144 = 49.3%). That gives a plausible explanation for why self-training reinforced errors. This is a retrospective diagnosis, not a proven cause. Many English words are legitimate nouns AND verbs depending on context, yet this exam gives each isolated spelling one conventional label.

## Verdict

**FROZEN-WEIGHT INTEGRITY: PASS.** New Stage-A supervised label learning: 100% taught-word recall, but limited unseen-word evidence. **GENERALIZATION: FAIL / NOT ESTABLISHED.** On familiar unlabelled words the model stayed near chance. **STAGE-B UNSUPERVISED ADAPTATION: NEGATIVE.** The extra adapter made novel-word and familiar-word exams worse and is not eligible for promotion. No previously frozen weights changed; only the composite adapted predictions degraded.

## Reproduction

From extracted archive root, in an environment with `torch` and `pytest`:

```bash
cd e108
python e108_novel_to_familiar.py --source-root ../e106/results --output results --teach-steps 600 --adapt-steps 200
python -m pytest test_e108_novel_to_familiar.py -q
```

Expected: `6 passed`, and the exact totals above. The archive contains the actual input CSVs, frozen E106 sources and parent model files, all Stage A and B checkpoints, predictions, run logs, and SHA-256 file manifest. Execute in a trusted environment; all serialized model files should be loaded only with `weights_only=True` and verified provenance.

## Next scientific change (NOT executed here)

The pure spelling classifier has no external source of grammar *meaning*. If continuing, preregister a contextual, independently verified sentence experiment where a word is a noun or verb according to its role in the sentence, prevent leakage of word types and sentence templates, and compare frozen learned representations to random frozen and simple lexical baselines. Do not tune on the current heldout word labels, claim discovery from self-labeled examples, or call this Academy progression.