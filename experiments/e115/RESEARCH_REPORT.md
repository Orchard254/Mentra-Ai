# E115 — Verified-feedback help gate: safer, more useful than E114, but still misses genuine repairs

**Research status: NOT PROMOTABLE; draft only.** Local CPU experiment on 2026-11-14. This is the E106 *surrogate* neural checkpoint lineage (E108–E114 research components), **not the unavailable original E105 checkpoint or an accepted Mentra Academy single-student model**.

## Research question

Can a new neural gate learn from successful fixes *and* harmful corrections suggested by an older skill, generalize its decision on word identities absent from its own training, and preserve all earlier abilities? The desired outcome is not just safe abstention: it should also correct previously observed **natural** E109 errors.

## Model, training and safeguards

All **149,039 inherited parameters per lineage are frozen**, covering saved E106 word recognition, E108 POS, E109 reverse, E110 COPY/REVERSE instruction router, E111 cloze and E112 known-word memory. The failed E108 self-training adapter and E112 unfamiliar-character head are not used. The old model fingerprints and previous outputs were checked unchanged before/after local training.

Two distinct neural candidates were trained and saved *separately* for each of seeds 1301,1302,1303:

- **E115-A, two-step request + acceptance gate:** 1,922 new parameters; 400 AdamW updates; correction positives weighted 2.5, harmful corrections 6.0, other negatives 1.0. Both decisions must say yes.
- **E115-B, direct feedback acceptance gate:** 401 new parameters; 400 AdamW updates; correction positives weighted 2.0, harmful 5.0, other negatives 2.0. The frozen E112 memory proposer is queried; the direct gate accepts or rejects it.

Inputs are read-only E109 token probabilities and E112 candidate probabilities/confidence, not the correct target string. Positive/negative **labels** for teaching are computed using verified correct outputs; there is no target leak into model inference. The one-position E113 candidate-generation routine remains hand-written. Both model thresholds selected using E114 **development** split only. E115-B selected a conservative threshold of 0.95 in all three lineages.

### Teaching data

The same E114 gate-level 64 known + 290 out-of-bank word identities for training; 24 known + 105 OOV for development; 26 known + 127 OOV for the first exam. Original E112 memory had already memorized every *known* identity; the gate did not see the held-out known identities' correction feedback. Three runs each used **1,544 training examples**, of which **314/315/318 successful correction** feedbacks and **139/140/140 harmful-correction** feedbacks. Most correctable errors were **deliberate single-character substitutions sampled from frozen E109 logits**; they are *not natural* greedy E109 errors.

### Primary heldout results (3 lineages pooled; repeated word identities)

| Probe | E113 fixed rule | E114 learned gate | E115-A 2-step | E115-B direct |
|---|---:|---:|---:|---:|
| Familiar word identities, artificial errors | **457/468 (97.6%)** | 382/468 (81.6%) | 367/468 (78.4%) | **446/468 (95.3%)** |
| Different perturbations, same 26 identities | **306/312 (98.1%)** | 259/312 (83.0%) | 248/312 (79.5%) | **297/312 (95.2%)** |
| Natural E109 original real + nonce exam | **798/810** | 796/810 | 796/810 | **796/810** |
| Harmful changes on E114 OOV confirmation | **5** | **0** | **0** | **0** |

**E115-B outperformed E114 on artificially induced correction cases:** 446 vs 382 on the held-out familiar bank set (+64/468), still 11 below E113. Both E115 gates preserved correct OOV items in the original E114 confirmation set. E115-A underperformed E114 and is not recommended.

The two genuine historical E109 errors remained **unrepaired by both E115 variants**:

- Seed 1302: `noitarepsaxe` → frozen E109 `eaasperation`; correct `exasperation`. E112 proposed the right answer but E115-B rejected it.
- Seed 1303: `ylevisnepxe` → frozen E109 `eepensively`; correct `expensively`. E112 proposed the right answer but E115-B rejected it.

This failure matters more than the induced-error improvements because the lesson is supposed to transfer to real source-model mistakes.

### Newly prepared word-identity confirmation (model weights/thresholds fixed before evaluation)

A further 270 real-word identities and 80 genuine real-word one-substitution lookalikes of the E112 memory bank were selected after saving both E115 gates. **None** occurred in E114's train, dev, test or OOV confirmation. Three saved E109 seeds, **one natural greedy output plus three intentionally induced errors per word**, yielded 4,200 observations: 3,240 new-real + 960 near-bank items.

- **Neither E115 learned gate made any damaging correction or any change at all** on these OOV sets. E114 also abstained safely. E113 changed 118 outputs (3 on real, 115 near-bank), but none became newly correct; these were *unnecessary* changes, not evidence of repair.
- Importantly, **all four methods had identical accuracy on this set**: 811/3,240 for new-real and 240/960 for near-bank, because about three quarters were deliberately corrupted and not correctable by a frozen 114-word memory bank. The 25% number is an artifact of the challenge construction, **not a general spelling ability score**.
- This confirmation is independently disjoint from gate training data **but not externally sealed/blind**, and E115 methods were explored using earlier E114 results.

### Interpretation and controls

The new direct-feedback gate learns to accept more successful E112 suggestions than E114's two-stage policy, while rejecting misleading suggestions on these OOV tests. This is valid evidence of **supervised decision learning on one narrow, structured help workflow**. It does **not** prove autonomous self-correction, general NLP knowledge sharing, continual learning without forgetting, or improved naturally occurring reversal performance. All inherited weights were protected by strict freezing; that alone is not a solution to selective plasticity.

The classic fixed E113 gate still beats E115 on correctable word types, and a conventional deterministic string reversal algorithm beats every model with 100% accuracy. We tested two model variants and report both; the stronger direct candidate head was chosen based on local experimental outcomes, so the same test is not a prospectively unbiased model-selection estimate.

### Verification

Source, test suite, checked saved checkpoints, three per-lineage JSON experiment reports for both approaches, disjoint confirmation lists, results, and source-hash manifest are included in the user ZIP. `python -m pytest -q test_e115_feedback.py` → **9 locally passing tests**; the local stage retraining comparisons reproduced all six gate fingerprints. No paid GPU. Full repository GitHub Actions were **not** verified because the owner's GitHub Actions credits are depleted. Keep the PR draft and do not merge it into `main`.

## Next research hypothesis

We need genuine correction episodes on naturally hard words and explicit source-model uncertainty patterns that resemble actual errors. Generating errors by choosing non-greedy E109 characters produces unrealistic confidence signatures, and training on them does not transfer to the two real E109 mistakes. An independent holdout with genuinely occurring errors, a read-only teacher/corrector, and externally verified feedback is the next defensible test.