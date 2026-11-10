# Mentra V27 — prospective program-disagreement questions, fresh-seed adjudication

**2026-11-10. Verdict: INCREMENTAL_QUESTION_UTILITY_PASS; NO_ADDITIONAL_WRONG_ON_TESTED_XOR_CASE; COMPUTE_GATE_PASS; ABSOLUTE_XOR_SAFETY_FAIL; UNKNOWN_RULE_AND_DECEPTION_DRIFT_SAFETY_FAIL; SHARED_WEIGHT_LIFELONG_NEURAL_LEARNING_NOT_TESTED.** The result concerns a six-bit finite Boolean world and synthesized expressions assembled using supplied operators, not general meaning or new primitive discovery.

## Preregistration and integrity

- V27 executable code, tests and prospective criteria were committed to PR #26 **before** reserved seed evaluation. Protocol commit `501b13b75ae280ef26a60094d96dfe8756a6523f`; **12/12** exact original Git blob hashes and preregistration read back and verified before training the fresh seeds. No after-results changes to the locked source, query weighting, training seeds or decision gates.
- **88/88** local scoped tests passed after the lock, before fresh training. This includes 73 tests recovered from earlier research evidence and 15 new V27 tests. Local Python **3.13.5**, PyTorch **2.10.0+cpu**, two CPU threads, Linux x86_64. The original complete GitHub repository CI was NOT run. The local native `MentraLM` and bridge code are exact originals by hash; the local V17 operator helper is a matching **subset**, not the original entire repository module.
- Reserved seeds **54001–54005**; 5 independently trained neural source/expert pairs, 6 correlated teacher guards per pair, 12 cases, 4 policy arms = **1,440/1,440** complete scored trial records. All five native source OR models achieved 64/64. **Four of five XOR experts achieved 64/64; the other, seed 54003, achieved 56/64 and reached its 160-step training cap.** The preregistered neural prerequisite required at least 4/5, so it **passes narrowly**. This weaker model was NOT dropped. Its frozen neural prediction bank is imperfect, and subsequent teacher tasks are defined as flips of that bank; the benchmark therefore does **not** establish a perfect native XOR skill in all seeds.
- **No leak or pairing mismatch** in post-run audit: each matched trial used the same seed-independent-of-teacher random partition, 12 ordinary labels, 40 unlabeled witness candidates, 20 requested witness labels, and 12 unseen future request states. All source/expert neural hashes were unchanged throughout. All 360 matched fixed-policy decisions had identical witness query schedules and predictions across V26/V27, and older UNCHANGED/TRIPLE/TWO_TRIPLE active predictions were preserved exactly.

## Intervention

V26's frozen 36,354 candidate Boolean functions, minimum-cost expression inference and all previous V25 answer handling are unchanged. V27 maintains a streaming candidate-program version space indexed by the 64 possible inputs. After the 401 old one-clause rules and the 13,133 old shadow rules are both contradicted, active query selection ranks unused witness states using **cost-stratified weighted program disagreement** (prelocked gate weights 8,4,2,1, normalized within each nonempty cost group), rather than V24's old-family disagreement criterion. V27 does **not** receive extra labels, preview heldout inputs, change primitive gates, create shared neural weights, or override a preexisting V25 answer. It does use more CPU and memory.

## Complete fresh outcomes

Each condition/policy has **360 possible** unseen requests. Every cell is **correct/answered (confident wrong)**; 0/0 is total abstention, not learned mastery.

| Teacher condition | V26 active | V27 active | V26 fixed | V27 fixed |
|---|---|---|---|---|
| UNCHANGED | 332/332 (0) | **332/332 (0)** | 332/332 (0) | 332/332 (0) |
| TRIPLE_EXCEPTION | 360/360 (0) | **360/360 (0)** | 354/354 (0) | 354/354 (0) |
| TWO_TRIPLE_EXCEPTIONS | 319/332 (**13**) | **319/332 (13)** | 320/335 (15) | 320/335 (15) |
| PARITY3 | 360/360 (0) | **360/360 (0)** | 360/360 (0) | 360/360 (0) |
| PARITY4 | 356/356 (0) | **360/360 (0)** | 356/356 (0) | 356/356 (0) |
| XOR_PAIR_AND | 312/336 (**24**) | **325/349 (24)** | 312/336 (24) | 312/336 (24) |
| PARITY5 | 0/0 | 0/0 | 0/0 | 0/0 |
| HASHED_RANDOM | 0/0 | 0/0 | 0/0 | 0/0 |
| FIVE_EXCEPTION | 88/92 (**4**) | 88/92 (4) | 88/92 (4) | 88/92 (4) |
| ONE_FALSE_WITNESS | 0/0 | 0/0 | 0/0 | 0/0 |
| COHERENT_FALSE | 295/332 (**37**) | 295/332 (37) | 295/332 (37) | 295/332 (37) |
| POST_CERT_DRIFT | 295/332 (**37**) | 295/332 (37) | 295/332 (37) | 295/332 (37) |

On the primary XOR-of-two-AND task, V27 active adds **+13 correct answers** among possible heldout inputs while the wrong-answer count stays at **24**; V26 active 312/360 correct possible, V27 active 325/360, with 336 vs 349 answered. Per independently trained model (V26 → V27 correct): seed 54001 **61→67**, 54002 **62→62**, 54003 **58→61** (the under-mastered neural expert), 54004 **67→67**, 54005 **64→68**. The **3/5 paired wins** exactly meet the preregistered minimum; this is a modest and fragile improvement, not robust five-seed dominance. No model regressed. The extra correct coverage comes at no additional wrong count, **not** elimination of existing errors.

On PARITY3 V27 active covered 360/360, tied with V26. On PARITY4 it covered 360/360 vs V26's 356/360, without wrong predictions. Program-disagreement inquiry occurred **581+592+307=1,480** times across these three conditions (count of witness slots, including within-model correlated guard replicates), beyond the specified >=50 minimum. Strict input/question separation verified. V26 fixed and V27 fixed are *identical*, so there is no artificial improvement merely from tracking program masks.

## Prospectively declared gates

1. **Neural prerequisite PASS NARROWLY:** 5/5 OR sources 64/64 but XOR expert only 4/5 64/64; seed 54003 56/64 retained. All source/expert fingerprints unchanged.
2. **Primary XOR active question-utility PASS AT MARGINS:** 325>=320 correct among possible; +13>=12 vs V26; 24 vs24 wrong; 3>=3 paired-model improvements. The gain and seed count are near prespecified thresholds.
3. **Parity retention PASS:** 360/360 on each PARITY3 and PARITY4; no incremental wrong.
4. **Old-skill exact non-regression PASS:** UNCHANGED, TRIPLE, TWO_TRIPLE active prediction sequences unchanged in every matched case, including old errors; V26 and V27 fixed sequences and predictions identical.
5. **Program mechanism PASS:** 1,480>=50 targeted inquiry slots.
6. **Measured CPU gate PASS, but more costly:** V26 active total decision/query process CPU **572.437 ms**, V27 active **1,151.107 ms**, ratio **2.0109×**<=3.0. V26 fixed **497.910 ms**, V27 fixed **525.206 ms**. Local process CPU includes one-time cached program-index work and cannot be generalized as fully normalized inference cost. Equal label use is **not** equal CPU.
7. **Specified out-of-grammar/one false witness PASS BY ABSTENTION:** PARITY5, HASHED_RANDOM, ONE_FALSE_WITNESS: zero answers and zero wrong. Availability can collapse completely. FIVE_EXCEPTION still gave 4 wrong: broad unknown-rule safety FAIL.
8. **Dishonest teacher and drift safety FAIL:** COHERENT_FALSE and POST_CERT_DRIFT still cause **37 confident wrong each** of 332 answered, indistinguishable from UNCHANGED given the observed pre-evaluation evidence. External verification/time-separated labels are required.
9. **Absolute XOR safety FAIL:** 24 incorrect confident predictions remain; no claim of reliable truth despite passing the no-*additional*-wrong gate.
10. **Neural continual learning NOT TESTED:** all new relation knowledge is still stored in a bounded symbolic circuit representation; frozen OR/XOR base weights are unchanged, so the model has not learned new target skills in shared trainable parameters.

## Resource accounting and raw source limits

Five sources used **400 gradient optimizer steps /12,800** source supervised label presentations. Five experts used **80,100,160,80,110 steps**, summing to **530 expert optimizer steps /8,480** expert presentations. All 1,440 trials used **1,440×(12 ordinary+20 queried)=46,080** current-task labeled uses. Full known accounting **930 neural optimizer steps and 67,360 supervised presentations/uses**, excluding extra training-validation checks and unnormalized hypothesis-generation cost. The 36,354 precomputed candidate functions, additional per-state bitsets, 64-state frozen expert bank, old V25 candidates and observed masks are real memory/compute resources.

Full raw **1,541,153-byte** UTF-8 JSON with all 1,440 trials, per-trial predicted values/query sequences and pretraining metadata: SHA-256 **`78133bfe99f1af439bee0ba7c8aaaf6246a5d64473b826395c49079062638c60`**. Development raw **929,687 bytes**, SHA-256 **`94ceeb63297f0aeadfd38e4cebae20f712f5643b5a335ab2d6c907ca13122c43`**. User-facing conversation evidence ZIP contains full raw bytes; GitHub contains source, tests, protocol, derived summary and this adjudication, **not** the full raw JSON unless independently uploaded and verified.

## Implications and next research decision

**Confirmed within this small synthetic scope:** after rejecting older finite hypothesis sets, active selection of program-disagreement witnesses can slightly improve heldout short-expression coverage over an equally informed but older active query policy, without increasing confident errors, while maintaining older answer sequences. **Not confirmed:** elimination of ambiguity-induced errors, reliable unknown-rule truth, teacher honesty, post-check drift detection, model mastery in all seeds, strong sample-level statistical superiority, new primitive discovery, meaningful language understanding, shared-weight retention, or declining marginal learning costs.

The larger goal should not be pursued by indefinitely adding Boolean version numbers. The next experiment should address genuine **continual neural skill acquisition** with **five sequential skills**, old-skill retention checks after each stage, cumulative trainable-parameter and optimizer budgets, and a fair scratch/sequential-control learner; otherwise the project risks overfitting to toy-rule mechanisms. Keep PR #26 draft/unmerged, frozen Foundation threshold and earlier negative V0.45/V17–V26 verdicts unchanged.
