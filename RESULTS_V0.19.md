# Mentra V0.19 — Matched semantic lessons, fixed versus varied syntax

**Status:** completed controlled research experiment. **No new checkpoint qualified**, no official model promotion, and the independent final test was **not scored**. Official stable model remains V0.3.

## Research question

Given the V0.18 result that the student can recombine familiar words in a familiar sentence format but fails on unfamiliar formats, does exposing it to *four* training formats rather than *one* improve transfer to fresh, held-out sentence formats **without damaging prior capabilities**?

## Frozen, pre-training protocol

- `BENCHMARK_V0.19_PROTOCOL.json` was committed to the GitHub research branch **before training or any model inference on the new evaluation cases**. Frozen-protocol commit: `a568ceac5bece488f4c49e7fc2d250bc919258ca`. Internal SHA-256: `be229bfcd3560201473f678b62cf762b380065910fdd0aface506a32b099f0b0`. It locks the exact source-code SHA-256, checkpoint, semantic splits, syntactic templates, optimization budget, retention tolerances and conditions for accessing final data.
- Source: unchanged research V0.10 contrastive checkpoint, SHA-256 `fe02a354d5a6f8ab4c4d1e01c9cee3bcecf1544ff3110925f3e7f26b62fa4b18`. **Official V0.3 weights were not used or modified.**
- Train: the **four V0.17 sentences** (two actor/action pairs each in both event orders), 16 role-question targets. Fixed arm always renders those events in the V0.17 colon/semicolon format; varied arm uses that format plus three new training formats. Both have exactly the same *semantic pair, event order, question and correct answer* for each new-task minibatch slot. Input-token exposure and string length can differ because the treatment changes formatting.
- Validation: **24 complete two-event sentences** across two new, held-out formats: 8 using familiar semantic pairs and 16 using four previously untrained combinations of known five-letter words. Each sentence has four independently scored first/last actor/action questions. Semantics and exact sentences are disjoint from the training set.
- Sealed final test: two **different** untrained formats, 24 sentences, including four cross-pair groups distinct from validation and known earlier V0.18 cross-pair groups. The final test may be accessed only if a retention-safe checkpoint improves the complete-sentence validation score; **that condition was not met**.
- Training: two independently seeded runs (1919, 1920); **120 CPU optimizer updates per arm**, batch size 16, AdamW learning rate `0.00035`, global gradient clip 1.0, evaluations at steps 40/80/120. Each arm gets the same update order and older-skill training batches; 60% new task, 10% old order, 10% old grammar, 10% old QA, 5% copying, 5% language; old-role rehearsal balanced. No paid teacher or GPU used.
- Eligible checkpoint requires validation improvement **and** the predefined retention gates: at most 10-percentage-point loss on each original QA role; at most 20 points on each grammar role; at most 15 points on each previous order role, plus copying and language-loss checks. Scores are computed on historical retention validation, never the new final test. Selection would prioritize complete four-answer correctness, then the worst validation family and weakest role.

## Results: complete sentences correct on new validation formats

| Seed | Arm | Source / step 0 | Step 40 | Step 80 | Step 120 | Qualifying selected update |
|---|---|---:|---:|---:|---:|---:|
| 1919 | Fixed format | 0/24 | 0/24 | 0/24 | 0/24 | 0 — unchanged source |
| 1919 | Varied formats | 0/24 | 0/24 | 0/24 | 0/24 | 0 — unchanged source |
| 1920 | Fixed format | 0/24 | 0/24 | 0/24 | 0/24 | 0 — unchanged source |
| 1920 | Varied formats | 0/24 | 0/24 | **1/24** | **2/24** | 0 — unchanged source |

**No trained checkpoint passed retention at any check** (0/12 checkpoint assessments). Thus the seed-1920 varied-format validation improvement is **ineligible** and cannot be claimed as a student upgrade. Even its best validation checkpoint had **0% four-of-four accuracy in at least one validation family**. The retained research model for all arms is the unmodified starting checkpoint; no weights were exported.

### Detailed seed-1920 varied-format failure at step 120

- New-format question accuracy by role: **first actor 14/24**, **last actor 16/24**, **first action 16/24**, **last action 13/24**. Even individually reasonable percentages rarely coincide on the same complete sentence (**2/24**).
- Prior **grammar-action accuracy fell by 46.875 percentage points** relative to source, exceeding the 20-point allowance.
- Prior **first-actor order accuracy fell by 38.542 percentage points** and prior **first-action order by 44.792 percentage points**, exceeding the 15-point limit for each role. Prior last-action order also dropped **18.75 points**.
- Historical old QA scores were not sufficient on their own to detect this; individual-role regression checks correctly rejected the candidate.

## Interpretation

**Measured:** Structural variation produced a small, non-replicated, retention-unsafe improvement in one run. No candidate demonstrated consistent four-role correctness across held-out validation formats while retaining historical skills. Independent final accuracy is **unknown**, not zero.

**Not established:** A causal advantage of structural variety, stable structural generalization, new-language vocabulary transfer, real natural language understanding, a better official student, or that more updates would resolve the trade-off. Only two optimizer RNG seeds share one source model and a tiny, correlated lexical domain. This is a controlled synthetic pilot, not a statistically independent benchmark of language intelligence. Sentence lengths and resulting token frequency distributions differ across training arms by design.

## Engineering and resource record

- Module `mentra/format_transfer_v019.py` freezes a source-code hash, verifies exact role/oracle and format isolation, deterministically matches semantic and old-replay minibatches, and refuses report overwrite.
- Protocol and source checkpoints were not modified after freezing. Run report is `benchmarks/v0.19_matched_structure_transfer.json`, derived directly from the original `reports/v0.19_matched_structure_transfer.json`.
- Experiment wall time approximately **32.631 s CPU** across all four training arms, including preparation and scoring. No optimizer outputs were saved.
- All old Library recovery archives remain unchanged; no new ZIP is justified.

## Decision and next priority

**STOP:** Do not run final-test inference; do not expand training or model size; do not promote or archive weights. Preserve this negative study for reproducibility.

**NEXT:** Prioritize a *train-only* examination of why 60% new-task updates still cause 20–47 point regression in specific historical roles. Compare at most two carefully bounded **rehearsal proportion and learning-rate** policies with identical semantic batches and strict per-role gates. Require a retention-safe validation gain before building another independent final test; do not tune to V0.19's sealed final formats.
