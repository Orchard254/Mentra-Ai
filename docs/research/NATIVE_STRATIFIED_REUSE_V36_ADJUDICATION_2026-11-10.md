# Mentra V36 — grammar-stratified neural reuse with conditional statistical certification

**2026-11-10 • Final prospective adjudication: BOUNDED ANNOTATION/KNOWN-POOL QUALITY PASS; EXACT FUNCTIONAL EQUIVALENCE FAIL.** Existing research PR #26 stays **draft/unmerged**. This is a neural adapter-reuse study on a researcher-designed miniature language, **not** general language understanding, autonomous new-skill discovery, or fixed-capacity lifelong neural learning.

## Verified protocol and experiment integrity

The V36 source, scoped unit tests, development records, and preregistration were committed *before* fresh scoring at GitHub commit **`549120f2f7672d8cb06dc452c0f3def7adb3946f`**. The exact seven original Git blob SHA-1 locks and protocol were fetched back from GitHub and **all matched**. **10/10 V36 focused local tests passed** both before fresh scoring and after the five registered runs. Original repository-wide GitHub CI was **not** run. No changes to locked experiment source, hyperparameters or seeds after reading fresh results.

Exactly **five new independent native-model initialization seeds 56801–56805**, six fixed arms each, eleven sequential synthetic language stages per run: **30/30 model-arm runs and 330/330 stage records**. Fresh calls were made separately per seed as preregistered; no fresh-seed process was rerun, dropped or replaced. Five model initializations within each comparison arm share an explicitly provided eight-noun/four-verb active/passive/polarity/tense grammar, and many per-seed stage outcomes are correlated. Native `MentraLM` learns the first skill only, then stays frozen; 624-parameter task readouts are frozen after acquisition. Explicit task identities and output-pointer encoding remain engineered; newly learned routes are trained for exactly 240 optimizer steps×32 current-task labels. Every record asserts no old task-label replay, no future-test target leakage and stable old-parameter fingerprints; read-only independent verifier checks these records, but cannot replace comprehensive external CI or prove absence of all leakage.

## Matched fresh outcomes

Every arm produces **7,040/7,040** correct on 11 known-curriculum tasks ×128 heldout questions ×five seeds. It is possible for an arm to have **perfect ordinary curriculum accuracy while still accepting a subtly different unseen near-match task**. Route decisions and teacher-only negative controls must therefore be evaluated separately.

| Verification | Main distinct labels | Learned adapter reuse /20 | Undertrained adapters reused | False reuse on FORM_EXCEPTION /5 | False reuse on NOUN_EXCEPTION /5 |
|---|---:|---:|---:|---:|---:|
| Full352 at 96% threshold | 19,360 | 19 | 0 | 0 | **5** |
| Full352 at exact-match threshold | 19,360 | 19 | 0 | 0 | **0** |
| Random32 | 12,960 | 20 | **1** | 0 | 1 |
| Disagreement32 (V35 control) | 12,960 | 20 | **1** | 0 | 2 |
| Grammar coverage32 | 12,960 | 20 | **1** | 0 | **4** |
| **32-form + exact finite-pool certification** | **15,522** | **19** | **0** | **0** | **1** |

The certified96 arm saves **3,838 /19,360 = 19.8244%** main distinct current-task label requests against full352, meets its >=15% preregistered annotation gate, and does **not** require more novel-adapter training steps than full352. Every accepted certified reuse uses **24 train+8 validation labels** for 32 known grammar cells plus **65 independent train+53 independent validation labels**, total **150**. Any rejection is charged the full current-task 352 unique labels and 240 training steps. It correctly reused **19/20** known repeated functions, allocated **36 neural adapters across five models** (versus 35 in the three 32-label arms), and performed **8,640 new-adapter AdamW steps** (versus 8,400 in the 32-label arms). Thus its label savings are relative to the 352-label reference, **not** a decrease in cost for genuinely new skills. Total common native-model/adapter parameter slots are 8,232+624 per allocated route per model; the frozen Transformer is not a learned continually plastic representation after skill one.

## Exact meaning of the statistical certificate

The first 32 labels are not assumed random; they are selected to cover all 32 human-specified `(voice, verb, polarity, tense)` cells across current train and validation. After they match a single selected route, V36 uses an **independent seeded random subset without replacement from the remaining** train and validation examples. For 256 train and 96 validation labels, accepting when the extra 65 and 53 random labels show **zero disagreement** gives a conditional at-most-0.025 miss probability per split for a route whose **known finite-pool accuracy** is below 96% (i.e. >=11 train mismatches or >=4 validation mismatches). Bonferroni yields at most 0.05 conditional error probability for that particular underperforming route under the fixed truth, independent-sampling assumptions.

This is **not** a 95% confidence claim about *exact functional equivalence*. A task with three train and one validation mismatch still meets the 96% threshold and may be accepted without contradicting the statistical method. Nor does the finite-population calculation guarantee transfer to unseen noun IDs, new grammar, changes after certification, or an adaptive malicious teacher who knows the deterministic query seed.

The exact limitation materialized on seed **56801**. The NOUN_EXCEPTION teacher gives a different correct answer on **3/256 training examples and 1/96 validation example**; this fits within the allowed 96% quality margin. Certified96 queried **150** correct matching labels and *wrongly reused AGENT*. On that extra hidden task it would have answered **126/128** future requests correctly with **two confident mistakes**. The **full352 96% threshold** also wrongly accepted the same function—even after seeing all 352 labels—because the mismatch count was below its tolerance. The full352 **strict exact-match** arm rejected all five NOUN_EXCEPTION cases, while certified96 rejected four of five. This is a failure of the predeclared hard exact-equivalence gate; do not re-label it a safety success.

## Prospective pass/fail gates

1. **Integrity — PASS:** 7/7 locked source Git blobs and protocol verified before fresh scoring; 10/10 focused local tests passed; 5 seeds×6 arms×11 stages present, all claimed immutability and no-replay checks hold.
2. **Ordinary heldout noninferiority and retention — PASS:** certified96 **7,040/7,040**, equal to full352, with **zero net forgetting**. This is because completed old routes and the native Transformer are frozen, not because shared updating learned to avoid interference.
3. **Main annotation economy — PASS:** certified96 **15,522 vs19,360**, 19.82% fewer (>15% prereg threshold); extra negative-control label requests separately counted.
4. **Known-pool 96% quality — PASS:** zero certified96 accepted routes below the full-training or full-validation 96% reference score. This is an observed five-seed result, not a deterministic guarantee.
5. **Curriculum utility — PASS:** **19/20** known repeats correctly reused (>=16 gate), zero genuine FIRST_NOUN/SECOND_NOUN false reuse, and **8,640 vs8,640** new-route optimizer steps against full352.
6. **FORM_EXCEPTION — PASS:** certified96 false reuse **0/5**. All six arms rejected this specific in-grammar condition on the fresh seeds, so it does not establish comparative superiority here.
7. **NOUN_EXCEPTION exact-equivalence — FAIL:** certified96 **1/5 false reuse**; full_strict 0/5. This is the decisive unsolved safety gate, notwithstanding its 96% known-pool quality pass.
8. **Measured CPU ratio — PASS in this local run:** certified96 aggregate model-arm process CPU **29.534s** vs full352 **33.602s**, ratio **0.879** (<1.5). These local, sequential, cache-sensitive process timings are *not a normalized hardware-invariant inference benchmark*. Additional verification has nonzero computational cost even when measured time happened to be lower.
9. **Comparative controls — NOT A GENERAL SAFETY WIN:** random32 also had only 1/5 false noun control but accepted **one undertrained adapter** in the ordinary curriculum; disagreement32 had 2/5 noun false reuses plus one undertrained; grammar-coverage32 had 4/5 noun false reuses plus one undertrained. Sample size five cannot establish broad statistical superiority.
10. **Scientific scope — BOUNDED ONLY:** source grammar, noun IDs, task types, repeat opportunities and correct-output pointer format are researcher-defined. No demonstration of infinitely extensible capacity, autonomous semantics, updating the shared native Transformer after the first skill, reduced training cost for novel skills, robust teacher trust, or exact equivalence from partial observations.

## Resource and evidence accounting

The six arms across all five models consume **51,120 AdamW steps / 1,635,840 current-task training-example presentations**. Per-arm (optimizer steps, training presentations, separate auxiliary form+noun labels): full352 **(8,640;276,480;3,520)**, full_strict **(8,640;276,480;3,520)**, random32 **(8,400;268,800;154)**, disagreement32 **(8,400;268,800;143)**, stratified32 **(8,400;268,800;252)**, certified96 **(8,640;276,480;457)**. Main annotation totals exclude auxiliary control labels and repeated minibatch presentations, which are reported separately. Teacher labels on all training/validation examples exist in the simulation for post-hoc scoring; the route selector consumes only explicitly queried examples.

Raw fresh per-seed trial files are **not claimed to be uploaded in full to GitHub**. The user evidence archive contains all five full fresh JSONs, three development JSONs, executable source, tests, the locked preregistration, SHA-256 manifest and read-only verifier. The branch contains this adjudication and the compact fresh summary with the verified per-file hashes. No complete original-repository GitHub CI was run. Research PR #26 must remain **draft/unmerged**; all earlier Foundation/V0.45/V17–V35 findings remain untouched.

## Next scientifically distinct idea

**V37 should separate probabilistic 'good enough' skill reuse from claims of exact equivalence.** A high-confidence finite-population certificate can efficiently support a tolerated error rate; exact semantic equivalence cannot be guaranteed without strong structural assumptions or fully observing the relevant domain. Rather than indefinitely optimizing sampling within this toy grammar, test a **behavioral-contract** representation with explicit stated tolerances and a *reject/learn-new* action when source grammar is incomplete, with adversarially held-out noun and voice strata. Compare against full strict reference under complete annotation+compute costs, not only scores on known repeated functions. Then test genuinely unknown lexical items and new grammar with no prewired feature slots. No autonomous learning breakthrough is claimed by V36.
