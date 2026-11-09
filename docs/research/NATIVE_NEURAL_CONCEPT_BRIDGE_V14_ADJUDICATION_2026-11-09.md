# Mentra V14 — Native neural concept bridge: preregistered five-seed adjudication

**2026-11-09 verdict:** `NATIVE_NEURAL_REPRESENTATION_TRANSFER_FEASIBILITY_PASS_WITH_EXPLICIT_CONCEPT_CHANNEL_WEAK_AND_NO_SHARED_WEIGHT_RETENTION`. This is the **first additive PR #26 research study using the original `mentra/model.py` `MentraLM` PyTorch network for actual gradient-based source learning**, rather than just the synthetic symbolic engine. It remains a small, six-bit artificial task—not general understanding, language learning, autonomous new operator invention, or Foundation V1 certification.

## Locked experiment provenance

Protocol `NATIVE_NEURAL_CONCEPT_BRIDGE_V14_PREREG_2026-11-09.md`, native bridge/study source and 15 V14 tests were committed and Git-blob verified BEFORE evaluating five previously untouched public seeds **31601–31605**. Original native `mentra/model.py` was unchanged and blob-matched at `ccd3fa1e626a4438bfa4b4417a3b61a0608731ed`. Development seeds 31501–31503 and a **failed earlier developmental source-XOR configuration** were excluded from fresh conclusions. **No post-evaluation tuning or source edits.** Isolated CPU Python 3.13.5 / torch 2.10.0+cpu regression suite **193/193 tests passed before and after**, combining V14's 15 with 178 older V5–V13 tests. The full original repository CI / Actions was **not run**.

Research source Git blobs: bridge `7d2082dd7660aa1275960b69fd4798e6b71ba518`; study `3b493db94ba370e629bc801de69f175ad3180232`; tests `150eb1ecdb6ec19ab4e01ff309911a20aab7ee79`. All match locally tested source bytes.

## What the neural student really did

- Source: original native `MentraLM` with **8,232 trainable parameters** learned **OR of two observed bits**, using actual AdamW weight updates. It reached **80/80** on held-out source inputs across five seeds (16 per seed, disjoint from all source training), passing the ≥4/5 perfect-source gate.
- Backbone then froze. Three **594-parameter neural task adapters** separately learned targets (OR-source XOR bit2, OR-source AND bit3, OR-source OR bit4) from new labeled examples with a task-ID one-hot code and six raw input bits. Earlier adapters and the source backbone were never updated as later skills learned.
- Arms: pretrained backbone + exposed concept probability; **the same pretrained backbone** with the probability replaced by constant 0.5; matched randomly initialized, never source-pretrained backbone with the same raw bits and 594-parameter head; and a single shared, task-ID-conditioned neural head trained sequentially without replay.

## Complete five-seed held-out outcome (16 per seed and target)

| Final task | Trained backbone + exposed concept | Same trained backbone, concept masked | Random frozen backbone |
|---|---:|---:|---:|
| OR-source XOR bit2 | **75/80** | 72/80 | 62/80 |
| OR-source AND bit3 | **80/80** | 80/80 | 75/80 |
| OR-source OR bit4 | **78/80** | 78/80 | 72/80 |
| **Combined** | **233/240** | **230/240** | **209/240** |

The preregistered XOR **representation-transfer gate passed: 5/5 paired fresh seeds** had more correct answers with the pretrained backbone and exposed concept than with the random-backbone control. The difference is **13/80 XOR predictions**. A two-sided sign test on 5/5 wins gives **p=0.0625**, so do **not** call this a statistically established broad transfer advantage on this tiny benchmark.

The *explicit concept scalar* improved XOR scores in only **2 seeds**, tied in the other 3, and added just **3/80 correct** over the same trained backbone with masked scalar. There was **no gain on AND or OR**. The important inference is therefore **a useful pretrained neural representation in this one setting**, NOT a validated distinct concept-channel mechanism. The pretrained hidden state already carries much of the source information.

## Retention and the difficult negative result

Frozen backbone fingerprints and all older head fingerprints stayed byte-for-byte unchanged in **5/5 seeds**. Source pretraining resampled its 48 labeled states (2,560 presentations, counted below); after that phase, source and older target labels were NOT replayed while learning new skills. Each new target head used only its current skill labels. Earlier isolated skills retained their exact held-out scores. This is **structural retention by freezing and allocating separate heads**, with memory growing linearly per skill; it is NOT a learned shared-parameter solution to catastrophic forgetting.

The **single shared-head control** had an explicit task identity in its inputs and no replay. It scored **75/80** on XOR immediately after learning XOR and **80/80** on AND immediately after AND; after the third target it had declined to **38/80 XOR**, **39/80 AND**, while scoring **75/80 OR**. This vividly reproduces forgetting in the limited shared-head control. It is **not a capacity-matched** comparison to the three isolated heads.

## Honest sample and compute accounting

Per independent fresh seed:
- Source pretraining: **48 distinct supervised states**, **80 optimizer steps**, **2,560 label presentations**, **8,232 trainable native parameters touched**.
- Each of 3 new target skills: **24 unique labeled states**, **180 optimizer steps**, **2,880 presentations**, **594 neural head parameters touched**. The labels of prior targets are not replayed during later training. The target train sets may share feature vectors with each other, but the target labels/skills differ.
- Cumulative for the pretrained representation arm: **620 optimizer steps and 11,200 supervised label presentations per seed**, and stored **8,232 native parameters + 3×594 = 10,014 parameters** (excluding optimizer state and metadata).
- The random-backbone control has the **same target schedule (540 steps / 8,640 target label presentations)** but **no 80-step / 2,560-presentation source pretraining**. It still carries an 8,232-parameter frozen random backbone and 1,782 target head parameters. Thus this experiment does NOT prove lower cumulative resource cost or fewer required optimizer steps due to reuse.
- Five fresh seeds actually executed, no model reuse/amortization between seeds. CPU only, no neural model checkpoints merged into Foundation and no full repo CI. Training budgets are fixed rather than measured acquisition-time stopping points.

## Evidence storage and scientific decision

Full original **49,186-byte** evaluation JSON is committed as deterministic gzip+base64 text in `NATIVE_NEURAL_CONCEPT_BRIDGE_V14_FRESH_RESULTS_2026-11-09.json.gz.b64`. Decoding (`base64 -d | gzip -d`) must produce SHA-256 **`50d75faf16551c739bf2f5822c591a117799f476966401e0584a999b92ea2a4b`**. The encoded file has Git blob `ac1c5782c8a569cb6378afb3a6eaaf611fc92d0f`; readback verified. Full raw JSON also provided as local conversation artifact. Same-seed replays are NOT independent replications.

**Next decisive step:** integrate actual frozen ConceptGraph / V13 action-meaning interfaces into the native student's token/feature stream with provenance and abstention; add genuinely novel tasks and an architecture with shared trainable parameters that can learn 5+ skills from 2+ families without old-data rehearsal. Compare equal **total** training cost, parameter budget, and all prior-skill accuracies with scratch and replay baselines. Preserve V0.45 negative transfer and Foundation frozen gates; keep PR #26 draft and unmerged.
