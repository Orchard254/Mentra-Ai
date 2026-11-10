# Mentra V38 — final prospective native lexical/syntax transfer adjudication

**2026-11-10. Verdict: BOUNDED_NATIVE_VOCABULARY_ADAPTATION_PASS; ZERO_OLD_FORGETTING_BY_FREEZING_PASS; SCRATCH_NONINFERIORITY_PASS; SHARED_PLASTICITY_RETENTION_FAIL; MARGINAL_STEP_EFFICIENCY_NOT_DEMONSTRATED; NOVEL_SEMANTIC_SKILL_NOT_TESTED.** Keep research PR #26 **draft and unmerged**, preserve frozen Foundation and V0.45–V37 verdicts.

## Evidence integrity and protocol

The V38 preregistration was committed at **`f0e7bb7`** before any reserved fresh seed. During development an isolated local copy of `MentraLM` was discovered not to match the native repository model byte-for-byte. The deviation, its distinct developmental outcomes, and replacement by the **exact repo model** were documented in append-only a1 at **`adeb881`**, also **before** fresh evaluation. Development then reran using original model bytes. The originally preregistered 5 seeds, 4 arms, 240/240 source/new steps, tests and gates **were not modified**.

GitHub source SHA-1s fetched and remotely checked before fresh:
- Original `mentra/model.py` **`ccd3fa1e626a4438bfa4b4417a3b61a0608731ed`**, identical to the local executed model.
- New `mentra/native_lexical_transfer.py` **`2f9ad0980ed656f4ada1b3b92d1b150523a634fe`**.
- `tests/test_native_lexical_transfer.py` **`1099cb64a0736bc204620613be64bec76967425e`**.

Exactly **5 reserved source models and 20/20 matched arm runs** completed: seeds 58201,58202,58203,58204,58205, with no dropped/rerun fresh record, original source model unchanged in the GitHub repo, new experiment source/test files locked, and the prereg a1 both recorded before evaluation. **11/11 isolated local tests passed both immediately before and after fresh** on Python 3.13.5 and PyTorch 2.10.0+cpu. An independent source-level audit checks 0 old-example optimizer replay and 0 future test targets in gradients in all 20 records, unchanged old route hashes for three transfer/zero-shot arms, and unchanged old embedding rows for the frozen arm. These assertions are supported by source code and recorded hashes but are not a comprehensive external original-repo CI run.

Full fresh raw five-seed UTF-8 JSON **20,780 bytes, SHA-256 `5250470269a807d86788468c614b1bbc0c705909f7a05b7e38150018191c974a`**. The original full raw JSON, two development run records (including the documented local model discrepancy), focused test log, exact tested source and original model copy are in the separate user evidence archive. This branch includes the compact five-seed summary and adjudication; do not claim the entire raw JSON was uploaded to GitHub.

## Exact experiment

This is the native one-layer `MentraLM` causal Transformer hidden stack with a trained **five-way pointer head**, not language generation. The task is identical *AGENT identification* in two known grammars, but the second uses eight newly introduced noun token IDs (32–39), two new voice marker IDs (40–41), and swaps verb/voice positions. The researcher provides exact token IDs, grammar, source task and target label formula. New-example training sees no previous source labels. Train 256 / val 96 / heldout 128 per grammar and seed; directed noun pairs are disjoint between train/val/test within each grammar.

Old source task received 240 AdamW steps×32 examples: **5/5 source seeds scored 128/128 old heldout**. Then, with identical current-new data and 240-step budgets, four arms were compared: `frozen_new_rows` (train new 10 vocabulary embeddings and one new route), `plastic_no_replay` (update shared native Transformer and new route, freeze old route), `scratch` (start a new 42-token native model), and `zero_shot` (reuse old frozen route on new inputs without updates).

## Prespecified heldout and retention

| Arm | New-test correct /640 | Five per-seed new scores | Old-test correct lost after adaptation | First 2 stable validation mastery steps |
|---|---:|---|---:|---|
| **Frozen + new rows** | **640/640** | 128,128,128,128,128 | **0/640** | >240,120,80,40,40 |
| Shared native fine-tuning, no old replay | **640/640** | 128,128,128,128,128 | **358/640** | 120,220,40,40,40 |
| Independent scratch | **579/640** | 128,128,128,128,67 | N/A | 60,60,80,60,>240 |
| Old route zero-shot on new grammar | **325/640** | 57,66,67,73,62 | 0 | none |

A `>240` mastery checkpoint means two successive >=95%-validation checkpoints **were not observed before the preregistered cap**, even if a final heldout result was perfect. In particular frozen seed **58201** ended at 128/128 new heldout but **did not** satisfy the stable two-checkpoint validation mastery definition. Do not replace the censored value with a guessed learning time.

The frozen arm passed all five individually at >=95% new heldout and held **every old task correct** (5×128), with old route and original 32 vocabulary rows unchanged in all five. This is **structural isolation**, not improved shared plasticity. The plastic arm also learned every new answer but lost 358 former correct answers from the old task (old heldout after: 0,61,95,65,61); it is a clear forgetting failure under the tested no-replay strategy. The scratch arm failed to master new heldout in one of five seeds (67/128), which accounts for **all 61** of its pooled mistakes versus frozen; the other four seeds tied. Five correlated synthetic replications do **not** establish general statistical superiority.

## Gate-by-gate status

1. **Integrity: PASS.** GitHub blobs matched before fresh; 11/11 targeted tests; five seeds and twenty arms; exact native source correction transparently documented before fresh. Original whole-repository CI unrun.
2. **Old source qualification: PASS.** 5/5 sources score 128/128.
3. **Frozen old retention: PASS.** Zero net old heldout correct lost, old route and old token rows byte-identical, no past-example gradient replay.
4. **New synthetic acquisition: PASS.** 640/640 across all five fresh heldouts, within provided grammar and output representation.
5. **Scratch accuracy noninferiority: PASS.** Frozen 640 vs scratch579, exceeds the prereg within-10 condition; not automatically a robust superiority claim.
6. **Marginal optimizer-step mastery advantage: NOT MET.** Comparing first stable validation mastery: frozen is faster in 2 seeds (58204,58205), slower in 2 (58201,58202), tied in one (58203). It does not satisfy prereg >=4/5 wins and median-improvement rule. Each trained new arm still uses the **same 240 optimizer steps**.
7. **Plastic retention diagnostic: severe measured failure.** 358/640 old correct lost; 0/640 in frozen.
8. **Zero-shot diagnostic: 325/640, no stable mastery**, confirming new adapter/rows had to learn from new examples.

## Actual resource and capacity accounting

Per seed, the previously learned source costs **240 old-task steps×32=7,680 supervised gradient presentations** from **256 unique old training cases**, plus access to 96 old validation labels; frozen or plastic transfer then costs another **240 new-task steps×32=7,680 presentations** from **256 unique new training cases** plus 96 new validation labels. Thus transferring from a pretrained source costs **480 cumulative optimizer steps /15,360 presentations** per seed, while training a new scratch model from zero on the new task alone costs **240 steps/7,680 presentations**. The source investment cannot be ignored.

The expanded frozen/transfer model contains **9,720 total parameter values**, compared with scratch **9,096**. Frozen new-task optimizer includes a 1,008-element embedding weight tensor plus a 624-weight new route (**1,632 optimizer slots**), but gradient-masks the old 32×24 embedding rows, so only **10×24 +624=864 values** are eligible for second-stage updates. Scratch trains **9,096** parameters on the new task. No fixed-capacity continual-learning claim: new vocabulary rows and a new route **increase model size**.

Marginal new-task measured local CPU process time pooled five seeds: frozen **9.203s**, plastic **14.613s**, scratch **14.981s**. The transfer's source pretraining consumed an additional **13.900s**, making frozen **23.103s cumulative**, greater than scratch's **14.981s**. All times are sequential, local, cache-sensitive process measurements—not a hardware-normalized benchmark. No unique new-task labels, fixed full optimizer steps, or total cumulative training presentations were saved in the primary experiment.

## Scientific conclusion and next controlled hypothesis

V38 advances V37's *proxy-only* evidence by using the exact GitHub `MentraLM` source for real gradient learning. It establishes a successful **bounded neural adaptation with unchanged old behavior** when a familiar symbolic role is expressed using a new but explicit synthetic lexicon and a simple positional rearrangement. It also documents a strong **catastrophic forgetting control** when unrestricted shared-model weights are updated without old-data rehearsal.

**Important unsolved problem:** the new task is NOT a new semantic skill; it is the same source AGENT rule on new vocabulary and reordered markers. Neither 640/640 nor the frozen representation means Mentra knows what a new word refers to, can acquire previously unspecified rules, can grow forever at falling cumulative cost, or can preserve old skills while continually updating a shared fixed-size representation.

**Recommended next distinct V39:** teach a *different* relation (for example, relative order or a new two-clause compositional dependency) after the AGENT task with genuinely new outputs/requirements, compare scratch, frozen growth, and one bounded shared-plasticity mechanism under identical new unique labels and fixed *total* compute. Evaluate a chain of >=5 skills from >=2 rule families with retention after every stage, unknown-input abstention and explicit budget trajectories. Keep a strict negative control where the new rule cannot be computed by simple pointer-index memorization. Pre-register before any reserved work and keep PR #26 draft.
