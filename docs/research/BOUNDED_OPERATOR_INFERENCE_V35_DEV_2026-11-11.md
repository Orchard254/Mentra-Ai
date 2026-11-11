# Mentra V35 — bounded, feedback-driven neural operator reuse

**2026-11-11. Development verdict:** `BOUNDED_OPERATOR_AND_BIT_RECOVERY_SIGNAL; REHEARSAL_FREE_NEURAL_REUSE_PASS_IN_DEVELOPMENT; UNCONSTRAINED_RULE_DISCOVERY_NOT_PROVEN; COMPLETE_BREAKTHROUGH_FAIL`. Keep PR #26 open, draft, and unmerged. Tested five **development** seeds 55401–55405; protected prospective 55501–55505 are blocked and untouched. V35 builds directly on the oracle-alignment upper bound of V34 and preserves earlier Foundation/V28/V46 verdicts.

## Question and protocol

Could the learner *infer which existing operator and which relevant bit* best explain a new skill from current-task feedback, and reuse neural knowledge without another training stage or any earlier-task labeled examples? In V34, both were provided by hand. V35 removes these two supplied values **only for skill four** and searches a fixed set of **12 candidate mappings** = three prior neural readouts (XOR, AND, OR) × four eligible bit positions (2,3,4,5).

The learner does not receive the true fourth-skill family/bit. It receives a fixed, manually specified family/bit candidate library; a common supplied canonical feature constructor moves each candidate bit into the same raw feature slot. The other four task identities/selected bits and source OR are still provided. This **bounded hypothesis selection is not autonomous rule invention or discovery of unknown primitive operators.**

- Each seed trains the real native MentraLM architecture in the local reconstructed dependency subset on teacher-defined OR(bit0,bit1) using **24 distinct source labels, 80 AdamW optimizer steps ×32 label presentations**, then freezes it. All five source models scored 64/64 on the finite source truth.
- Five sequential skills: XOR(source,bit2), AND(source,bit3), OR(source,bit4), XOR(source,bit5), NAND(source,bit2). Other target skills run 120 AdamW steps ×16 sampled current-task labels. Shared downstream torso: 1,024 parameters, five task-specific 66-parameter readouts, EWC importance/anchor buffer 2,048 floats. Prior readouts freeze exactly. During the fourth skill's candidate-selection arms, the shared torso and readout receive **zero gradient steps**; only a copy of the winning prior readout parameters is made into an already allocated readout.
- Per seed, a fixed **16-state global heldout partition** is never present in source supervised training, in any target training or validation split, or in operator-selection candidate inputs or teacher queries. The other 48 states supply 16/24 current target-training candidates and eight current-task validation states.
- The learner queries exactly **eight distinct current fourth-skill training-pool labels** in the selector arms. Candidates are scored on neural predicted probabilities, with the next query chosen by the posterior-weighted disagreement across the 12 candidates (active); fixed-permuted-order and seeded-random query policies are matched controls. A fresh task-specific readout trained for 120 steps on the **same eight target labels** is an additional equal-teacher-budget control; no-copy, wrong-family/bit and full-knowledge oracle are negative/upper-bound controls. No old task labels appear in the current optimizer, and the selector never uses the heldout answers to choose a candidate.
- The selector performs 12×16 or 12×24 candidate-state neural forward evaluations plus eight posterior/teacher updates. These selection and source-pretraining costs are recorded, not considered free. Tests separately count all teacher *queries*, optimizer steps and supervised label *presentations*.

## Five-seed results: globally unseen heldout states

Five independent source seeds × five tasks × 16 common heldout states per task = **400** final answers per arm. The fourth skill has **80** possible heldout answers.

| Method | Target16: mapping right /5 | Target16: fourth skill /80 | Target16: final /400 | Target24: mapping right /5 | Target24: fourth skill /80 | Target24: final /400 |
|---|---:|---:|---:|---:|---:|---:|
| Active 8-query reuse | 4 | 61 | **359** | **5** | **62** | **365** |
| Fixed 8-query reuse | 4 | 61 | 359 | 4 | 57 | 360 |
| Random 8-query reuse | 4 | 61 | 359 | 3 | 54 | 357 |
| Oracle mapping, no queries | 5 | 64 | 362 | 5 | 62 | 365 |
| Fresh readout, eight teacher labels, 120 steps | n/a | 44 | 346 | n/a | 45 | 348 |
| No-copy, no feedback | n/a | 44 | 342 | n/a | 46 | 349 |
| Wrong-family/bit, no feedback | 0 | 36 | 334 | 0 | 36 | 339 |
| Active-8, source-probability ablated | 4 | 61 | 354 | 4 | 60 | 360 |

At the target24 budget, active query selection recovered the correct earlier XOR operator AND selected bit on **5/5** development seeds, matched the oracle's **62/80** fourth-skill accuracy and **365/400** final accuracy, and exceeded the matched eight-label fresh model by **17 fourth-skill answers /80** and **17 total answers /400**. At target16, all three query policies were correct on only **4/5** seeds and the active query policy had **no advantage**. On the single 16-label failure (seed 55403), active selected XOR with bit2 instead of bit5, whereas fixed selected OR with bit4. This failure is retained, not filtered.

At target24, active selection appears better than fixed (5 vs4) and random (5 vs3) over **only five dependent development trials**, which is insufficient for broad statistical or fresh-seed claims. The raw-only source-probability ablation remains competitive (360/400 vs365/400), so source OR pretraining's independent contribution is not yet established by this particular protocol. Similarity to a teacher-specified canonical feature is still doing important work.

For target24, the active method has **0 net forgetting and 0 worst per-skill heldout drops** across these five development seeds, and completed readout fingerprints remained unchanged. This does **not** certify complete lifelong mastery: final performance is 365/400, the fourth skill only 62/80, and all the other tasks have externally supplied structure. With wrong source mapping or different families, the current candidate library can refuse no out-of-family hypothesis; robust abstention has not been established.

## Marginal and cumulative accounting

Per seed, target24 active reuse requires **96 unique current-target training labels** for skills1,2,3,5, plus **8 current fourth-skill teacher queries**, for **104 unique target labels**, vs 104 for the eight-label scratch control. The source adds **24** labels to both = **128 total distinct source/target labels**. Active reuse pays 4×120=**480** target optimizer steps, fresh eight-label control 5×120=**600**, for a **20% downstream optimizer-step reduction** and **7,680 vs9,600 target label presentations**. Including common source pretraining makes **560 vs680 total optimizer steps**, and **10,240 vs12,160 total supervised label presentations**. Both alternatives have the same model capacity and an additional eight teacher queries/active selector cost. A standard fresh skill with 24 new labels would use **144** total unique labels including the source.

The fourth skill is cheaper specifically because a learned operator is reused; other later tasks still run 120 steps each. **The predeclared requirement that each successive skill becomes cheaper across the entire five-task curriculum remains unproven**. Source training, feature extraction, model inference, and candidate scoring are accounted for separately; CPU process timings are local and exclude some setup outside timed blocks.

## Integrity, reproducibility and remaining gaps

- Python 3.13.5 / PyTorch 2.10.0+cpu, two CPU threads. **35/35 focused V32–V35 local tests passed**, including source and all target global holdout separation; no prior-task labels in gradient-enabled training; exactly eight current-task query labels from unprotected training-pool states; model/readout capacity and no-rehearsal checks; wrong-family and equal-label scratch controls. Earlier V32/V34 injected forgetting FAIL and clean PASS gates remain in the same test suite. Full original repository CI was **not** run.
- The local source model/bridge and V28 routed dependencies are **functional reconstructions from the live repository** but not byte-identically checked out. New V35 source/test bytes are from the actual local run and must be verified against their remote Git blobs after commit.
- Raw JSON SHA256s: 16-label development `704b0e1352e5ab4c05db2461955080903b606b469d20af6cca5dffef615b3f93`; 24-label development `8a432b6c09a1e9a4b580c73c60e147aec13aac7d5d785048e69e14957f1c8735`. Full per-seed, per-stage raw records live in the downloadable evidence package, not assumed committed to the repository; a compact aggregate is committed.
- V35's positive inference is a conditional **developmental mechanism** over a supplied hypothesis class, not prospectively confirmed autonomous compositional learning. Original success still fails on full mastery, genuinely new unsupported rule families, progressive marginal cost reduction, and untouched confirmatory seeds.

**Next gate:** learn candidate input slots and operation families without manually providing a complete library, calibrate out-of-family refusal on genuinely new rule families, and compare total teacher/CPU cost to strong scratch and fixed-order baselines on exact full repository dependencies. Do not open protected seeds 55501–55505 until an independent locked protocol exists; do not merge PR #26.
