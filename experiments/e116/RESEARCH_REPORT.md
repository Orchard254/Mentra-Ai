# Mentra E116 — Research Report

## Executive finding

Training a small neural gate on **real, naturally occurring errors** of the saved E109 reversal pointer substantially improved its *error detection* on withheld dictionary words. Its three 2,177-parameter versions detected 80–81 of 85 actual mistakes; a simple low-confidence threshold detected 26. A **classical logistic classifier trained on the identical examples detected all 85 errors with fewer false alarms**, establishing that the observed signal does not require a neural gate.

Two historic actual E109 failures were flagged by every trained E116 gate and repaired with the already-frozen E112 known-word memory. But in a separate 65,880-case heldout test, E112 had **no appropriate candidate** for any flagged case, so **not one new error was repaired**. The proper conclusion is **error detection progress, not general-purpose self-repair or solved catastrophic forgetting**.

## Provenance and methodology

This study resumes from **E106 synthetic surrogate** (not missing genuine E105 student), then E108, E109, E110, E111, E112 frozen saved checkpoints. It does not load E114/E115 feedback weights into its new detector, and it never modifies earlier weights. Total frozen parents per source seed: **149,039 parameters**; new detector: **2,177**. The exact model identity and output fingerprints were checked before/after the full study.

E109 frozen greedy pointer was run on 112,796 distinct cmudict ASCII-only forms, 4–12 letters. Original exploratory genuine failures: 129 (1301), 79 (1302), 189 (1303). After exclusion of prior-exposed words including E113's two historical known failures, **108,804 lexical forms** remain. New genuine mistakes: **122, 74, 178** respectively, **374 model–word instances**. Every evaluation score here uses this post-exclusion pool.

All three parent-model predictions for a word share a **SHA256(prefix4)** train/dev/test partition, controlling some related-family leakage. It is not a complete morphological-lemma split. Split counts: 193,740 training instances (197 errors); 66,792 development instances (92 errors); 65,880 test instances (85 errors). These are repeated across three parent models, not 326,412 independent lexical types.

Three new gates trained for 250 AdamW updates using *only* actual greedy errors, 197 positive training instances and 6,895 randomly selected correct instances. Feature input consists of the frozen E109 output string's position-dependent confidence/gap/entropy, output length and repetitions. **No true word, reverse-input alignment oracle, or gold letter was passed into inference.** A maximum **0.1% false-alarm budget on the development correct-answer set** determines each threshold. This constraint is not guaranteed on the shifted heldout or nonce distributions.

## Measured outcomes

| Method | True positives / 85 | Missed actual errors | False flags | Test precision |
|---|---:|---:|---:|---:|
| New neural gate seed1301 | **81** | 4 | 105 | 43.55% |
| New neural gate seed1302 | **81** | 4 | 99 | 45.00% |
| New neural gate seed1303 | **80** | 5 | 107 | 42.78% |
| Minimum-confidence dev-threshold | 26 | 59 | 131 | 16.56% |
| Classical logistic (exploratory post-hoc control) | **85** | 0 | **81** | 51.20% |

The logistic model's simpler linear relationship performed **strictly better** than all three neural gates on this test. It was added after preliminary neural results were known: do not call this a prospective, preregistered, or independent head-to-head model selection.

### Historical two-word repair regression

The two actual E109 failures previously discovered in E113 were excluded from E116 gate training/dev/test. All three E116 gates, and the simpler logistic control, flagged the mistakes and accepted E112's existing correct suggestions:

- E109 seed1302 `REVERSE noitarepsaxe` → old `eaasperation` → repaired **`exasperation`**.
- E109 seed1303 `REVERSE ylevisnepxe` → old `eepensively` → repaired **`expensively`**.

For these same two words on the other parent model seeds (4 already-correct predictions), no learned method changed a correct answer. **Those target words were trained in E112** and reviewed in E113–E115, so they are *retrospective regression probes*, not independent blind generalization tests.

### True new-word repair audit

Each of the three gates asked E112 to inspect 180–187 heldout model outputs. E112 has a bank of just 114 familiar words, and **none of the inspected unknown words admitted a confident unique familiar candidate**. Thus across 65,880 heldout predictions per gate: **0 accepted corrections, 0 recovered actual errors, 0 damaged correct answers**.

**Do not conflate '81 errors detected' with '81 errors repaired'.** To repair new words, Mentra needs another correction source that can generate or verify answers beyond its fixed 114-word memory.

### Natural nonce strings (OOD)

The same saved gates examined 1,200 fresh invented spellings against each of three frozen E109 source models. Real E109 failure counts were 25, 17, 36. Gate1301 caught 18, 10, 29 respectively, but produced 12, 12, 16 false flags. Its OOD false-alarm rate climbed to approximately **1.0–1.4%**. The classical logistic detector caught 15, 11, 31 errors with 20, 23, 26 false flags (about **1.7–2.2%**). Neither is reliable enough for unconditional answer replacement.

## Controls and honest limitations

1. A deterministic Python reverse-string algorithm is **100%** on every one of these examples and requires no training.
2. Earlier research fully relied on a **synthetic E106 surrogate**, not a single officially accepted Mentra Academy learner; no continual-learning graduation is established.
3. Frozen weights prove preservation, not recovery from actual catastrophic forgetting. The older heads remain unchanged.
4. Researcher saw aggregate real-error counts before designing this protocol, and classical controls were added after the neural result; no prospective independent sealed exam.
5. A character-probability classifier may discover ordinary model-confidence artifacts rather than transferable semantic relationships.
6. E112's narrow memory bank caps end-to-end correction; unknown words could not be repaired in the true heldout set.
7. Full-repo GitHub CI not run/verified because the owner's Actions credits are exhausted; local regression tests only.

**Recommended next hypothesis:** teach a reusable, learned **candidate-generation and verification** mechanism for genuinely unfamiliar words with a *strict non-regression constraint*. Test it against the exact reversible-string software baseline and genuinely different transformations, not only more threshold tuning.

The full saved data and experiment are in the accompanying ZIP. GitHub draft contains text/code only; no binary checkpoints.