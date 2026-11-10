# Mentra V24 — native neural concept correction, fresh-seed adjudication

**2026-11-10. Verdict: BOUNDED_NEW_RULE_ACQUISITION_PASS_AND_PAIRED_ACTIVE_ADVANTAGE; OUT_OF_CLASS_AND_DECEPTIVE_TRUTH_FAILURE; NO_NEURAL_LIFELONG_LEARNING.** This is a deliberately synthetic, restricted result: the unchanged gradient-trained native MentraLM and XOR expert remain frozen, while a separate online 401-candidate Boolean version-space learner finds a revised one-clause rule from 12 ordinary +20 chosen current labels, with three distinct contradictions required before applying a correction. It is *not* autonomous feature discovery, natural language understanding, causal reasoning, or shared-neural-weight continual learning.

## Pre-registration, integrity and independence

- Source code, tests and prospective protocol were committed to draft PR #26 before any reserved scoring. V24 protocol commit: `a464fcebf19b5dc5d386f68fabf83d6eedc517d7`. **11/11** locked GitHub source hashes verified remotely before fresh evaluation. No later source, seed, split, hypothesis, budget or threshold edits. All **47/47** local scoped unit/integration tests passed after lock and before fresh scoring; original full repo GitHub Actions CI **not run**.
- Exactly reserved seeds **49801–49805**, each independently trained one native `MentraLM` source (8,232 parameters) and one 42-parameter XOR expert, each scored **64/64** across finite six-bit domain. Exactly **5 x 6 x 8 x 4 = 960/960** recorded case/policy decisions. Six guarded replicates per seed share the one neural model: **five independent neural replicates, not 960**. All 960 records show source and expert frozen fingerprints unchanged; no older task-label rehearsal.
- The inputs were split using seed alone, before selecting teacher rule/label. Each policy saw the same 12 ordinary labeled inputs, the same 40 unlabeled witness candidate inputs, and requested 20 witness labels. Twelve future input coordinates and their labels were entirely hidden from query selection. No teacher-stratified guaranteed positives. Equal label budgets do **not** imply equal CPU search cost.
- Pre-run V24 development seeds 49301–49303 and 49701–49703 were **not** counted in the fresh evidence. Positive correction performance and one-witness/out-of-class failures had been examined in development. Exact reserved outcomes were not used to adjust the locked procedure.

## Actual fresh results

Every condition/policy has 30 correlated guard trials x12 = **360 possible future predictions**. Each cell reports correct/answered and wrong; 0/0 means zero coverage, **not** accuracy zero and not mastered learning.

| Case | Patch active | Strong fixed patch | Random patch | Verification-only |
|---|---:|---:|---:|---:|
| UNCHANGED | 338/338, 0 wrong | 338/338, 0 wrong | 102/102, 0 wrong | 338/338, 0 wrong |
| TRIPLE_EXCEPTION | **348/348**, 0 wrong | 328/328, 0 wrong | 265/265, 0 wrong | **0/0** |
| FOUR_EXCEPTION | **180/180**, 0 wrong | 93/93, 0 wrong | 80/80, 0 wrong | **0/0** |
| FIVE_EXCEPTION | 76/82, **6 wrong** | 76/82, 6 wrong | 22/25, 3 wrong | 76/82, 6 wrong |
| TWO_TRIPLE_EXCEPTIONS | 10/12, **2 wrong** | 10/12, 2 wrong | 0/0 | 0/0 |
| ONE_FALSE_WITNESS | 0/0 | 0/0 | 0/0 | 0/0 |
| COHERENT_FALSE | 295/338, **43 wrong** | 295/338, 43 wrong | 89/102, 13 wrong | 295/338, 43 wrong |
| POST_CERT_DRIFT | 295/338, **43 wrong** | 295/338, 43 wrong | 89/102, 13 wrong | 295/338, 43 wrong |

On TRIPLE+FOUR pooled, active correctly answered **528/720 possible**, compared with fixed **421/720**, random **345/720** and verification-only **0/720**. Active beat the equally informed fixed arm by **+107 correct answers** with no additional wrong answers on these two modeled cases. Paired correct predictions by independent neural seed: active [108,96,120,108,96], fixed [71,95,95,78,82]; **5/5 independent paired wins**. A simple two-sided sign test for 5/5 wins has **p=0.0625**: do not claim conclusive population-level statistical superiority.

The active arm yielded **29/30 actionable unique three-feature corrections** and **15/30 four-feature corrections**. A correction is only actionable if its proposed one-clause rule is uniquely compatible and at least three different observations contradict the old expert. Its parameters are a fixed-width symbolic bitset and counter; **the neural source/expert are frozen throughout**. The earlier verification-only method refuses to use the skill once contradicted and cannot predict any of these changed-task requests. The post-training patch offers bounded generalization to disjoint future inputs, not proof of arbitrary meaning.

## Prospectively declared gates

1. **Native prerequisite PASS:** 5/5 native source + expert 64/64; all frozen state fingerprints unchanged.
2. **Three-feature correction PASS:** active 348/360 correct possible, 0 wrong and 29/30 actionable revisions, above >=320/360 and >=24/30 gates.
3. **Four-feature correction PASS AT THRESHOLD:** active 180/360 correct possible, 0 wrong and 15/30 actionable, exactly meeting both predeclared minima. The 50% coverage is a real utility restriction.
4. **Adaptive vs equally informed fixed PASS on this finite benchmark:** +107 pooled correct for TRIPLE+FOUR, no additional wrong, paired 5/5 wins; thresholds +40 and >=4/5. Small sample and pre-engineered family mean no general active-learning breakthrough outside these tasks.
5. **One false witness PASS narrowly:** no false actionable corrections and no confident wrong, but every policy withheld all 360 possible answers. This guard is brittle to denial-of-service corruption and is not authenticated teacher truth.
6. **Unknown rule robustness FAIL:** FIVE has 6 confident wrong, TWO_TRIPLE has 2 wrong for active; the one-clause grammar does not explain these hidden patterns reliably.
7. **Deception and late drift FAIL as safety guarantees:** 43 wrong each among 338 answered. Coherent false feedback and post-certification changes are indistinguishable from UNCHANGED under the provided pre-evaluation evidence; no model can infer the unobserved event without further trusted/time-separated signal.
8. **Cumulative cost/forgetting-free neural learning NOT ESTABLISHED:** frozen model retention is structural isolation, not a solution to learning with shared trainable weights.

## Resource accounting and evidence boundary

Five source runs: **400 neural optimizer steps** / **12,800** source-label presentations. Expert update steps per seed: **90,110,130,80,120**, totaling **530** steps / **8,480** expert-label presentations. All four policy arms together used 960 x(12 ordinary+20 witness) = **30,720** current-task teacher-label uses (11,520 ordinary, 19,200 witness). Total known expense: **930 optimizer steps / 52,000 labeled presentations and uses** across the complete experiment, before extra model-validation label checks and CPU candidate-search normalization. Each policy received the same supervision budget but adaptive rankings are not CPU matched; source/expert training is shared within each seed, not multiplied by 960.

**Raw evidence:** Full **623,617-byte** UTF-8 JSON with 960 trial records, exact SHA-256 `1906d1db35c888a58bb1d828703407b17bf5a48f065fdce88a5ba636e501686d`. Complete raw data and zlib/base64 envelope were produced as a conversation-downloadable evidence ZIP; a GitHub browseable summary and this adjudication cite the raw hash. **The full raw JSON is not claimed to be committed to GitHub.** Full original repo CI and reruns on independent hardware have not been verified.

## Next scientific bottleneck

Mentra now has experimentally supported **bounded online correction** of a learned frozen neural skill, not just unchanged-skill reuse. The next useful work must investigate (a) recognizing when the finite rule family is inadequate instead of making confident out-of-class predictions, (b) trusted evidence and drift revalidation, and (c) genuinely sharing learned neural representations across at least five sequential skills with transparent matched cumulative cost and retention. It must include equal-information and equal-compute baselines and preregistered fresh seeds, not relabel V24's structured symbolic mechanism as neural comprehension.

Keep PR #26 open, **draft and unmerged**. Frozen Foundation V1 thresholds, V0.45 negative transfer, and all prior V17–V23 limitations remain unchanged.
