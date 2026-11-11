# Mentra V34 — oracle task-bit canonicalization enables zero-supervision XOR reuse

**Date:** 2026-11-11. **Verdict:** `SUPPLIED_ALIGNMENT_NEURAL_REUSE_DEVELOPMENT_PASS; AUTONOMOUS_DISCOVERY_NOT_DEMONSTRATED; FULL_MASTERY_FAIL; STRICT_ORIGINAL_BREAKTHROUGH_NOT_MET`. PR #26 remains draft and unmerged. New developmental seeds **55201–55205** only; protected **55301–55305** blocked and untouched.

## Falsifiable question

V31–V33 repeatedly showed poor acquisition of the fourth skill, XOR(source,bit5), despite prior acquisition of XOR(source,bit2). Hypothesis: the existing task-conditioned shared neural torso/readout does not align a repeated rule across different input bits. If an *oracle* tells the model which bit is relevant, projecting each skill's selected bit into a canonical slot should allow the earlier XOR readout to be reused without old training-data rehearsal or fourth-skill gradient steps. The original goal also requires **discovering** this mapping; that stronger part is not evaluated by V34.

## Protocol and controls

- Five sequential, teacher-defined rules: XOR(OR(bits0,1),bit2), AND(OR(bits0,1),bit3), OR(OR(bits0,1),bit4), XOR(OR(bits0,1),bit5), NAND(OR(bits0,1),bit2). The **rule family and selected bit are explicitly supplied**. This oracle program maps the relevant bit into raw slot2, hides the other downstream raw bit slots, and masks the 24 native hidden channels. Source OR probability remains as one feature; raw bits0/1 remain visible. No extra trainable selector is learned.
- Source MentraLM learns the teacher-provided OR on 24 source states and then freezes; 80 native optimizer steps ×32 label presentations, 8,232 source parameters. The learned-source feature bank has 64×31 floats. The shared downstream torso has 1,024 trainable parameters, five frozen-on-completion 66-parameter readouts, and an EWC-like 2,048-float importance/anchor buffer. Old readouts are never updated after completion. Normal 120-step training of later skills moves the shared torso.
- Every seed reserves a globally unseen 16-state test partition, excluded from source training and from **all** target training/validation. The target training budget is either 16 or 24 labeled states per skill; 8 validation states are reserved from the remaining 48 nonheldout states. Later skill training never sees old skill labels or previous task examples.
- All methods use the same 120 AdamW steps/current skill (LR .025, batch16, EWC strength 120), except the fourth skill where each experimental arm uses 0, 20, or 120 steps. In zero-step arms, **no fourth-skill training target labels are requested or used**; evaluation labels are still read for reporting. The previous XOR readout is copied into the current readout's existing parameter allocation when the supplied family matches. Copying a wrong-family (AND) readout, not copying at all, and copying without bit alignment are critical negative controls.
- The native source pretraining cost is included when comparing total costs. No extra task readout or model capacity is allocated by reuse; initialization transfers trained weights into an already allocated readout. The 20-step copy control is a negative result: additional optimization can make acquisition worse.

## Full five-development-seed results

There are **400** final heldout answers per method/budget (five seeds × five skills ×16 globally unseen states). Fourth-skill acquisition has **80** possible answers per method (five seeds ×16 states).

| Trial | Fourth skill acquired /80 at target16 | Full chain final /400 at target16 | Fourth skill acquired /80 at target24 | Full chain final /400 at target24 |
|---|---:|---:|---:|---:|
| Canonical, fresh readout, 120 steps | 65 | 351 | 60 | 354 |
| Canonical, XOR reuse, **0 steps** | **65** | **351** | **64** | **358** |
| Canonical, fresh readout, **0 steps** | 45 | 331 | 40 | 334 |
| Canonical, wrong-family reuse, **0 steps** | 12 | 298 | 12 | 306 |
| Unaligned, XOR reuse, 0 steps | 40 | 320 | 44 | 336 |
| Canonical, XOR reuse, 20 steps | 64 | 350 | 60 | 354 |
| Canonical, raw-only source representation, XOR reuse 0 steps | 64 | 349 | **64** | **361** |
| Unaligned, fresh readout, 120 steps | 46 | 326 | 58 | 348 |

All canonical arms had exactly **0 net acquired-to-final correct-answer loss** on these development seeds. This establishes a narrow, real rehearsal-free readout-reuse effect *under supplied canonicalization*: copying the previous XOR readout transfers a learned decision function to a different selected bit, requiring **no new target teacher labels and no fourth-skill optimizer steps**. The wrong-family and unaligned controls show why the oracle family/bit mapping is essential. Some scores in an initially mastered task can still be imperfect; zero net forgetting is **not the same as full mastery**.

The raw-only source-control at target24 scored **361/400**, versus the properly pretrained source's **358/400**, showing that native OR pretraining is **not causally necessary** for this easy canonicalized transfer. The causal positive intervention is old neural XOR readout reuse *plus hand-supplied task-bit alignment*, not autonomous invention of the OR primitive.

## Cost and remaining gates

At target16, the zero-step XOR reuse arm trains its other four skills for 4×120=**480** downstream optimizer steps, rather than 5×120=**600** for the fresh-readout control, a **20% reduction in downstream optimizer steps and label presentations**. It needs 4×16=**64** distinct downstream target training labels rather than 5×16=80. Counting source supervision gives **560 vs 680 total optimizer steps**, **10,240 vs 12,160 supervised label presentations**, and **88 vs104 total distinct source/target training labels**. At target24, the corresponding distinct label totals are 120 vs144. These are per complete five-skill runs, not the sum across correlated benchmark arms. Full feature extraction, teacher-provided canonicalization, CPU and memory overhead also exist. Fourth-skill marginal cost is zero, **but skills 2, 3, and 5 still cost 120 steps, so progressively decreasing cost over the entire curriculum is NOT shown**.

V34 is a mechanistic upper bound for what Mentra could achieve if it autonomously recognized shared operators and mapped relevant inputs to canonical roles. The externally provided knowledge makes it insufficient evidence of autonomous rule learning. Moreover XOR fourth-skill zero-shot has **65/80 or 64/80**, not mastery, and whole-chain final accuracy **351/400 or 358/400**; the original five-skill mastery and fresh-seed gates are unmet. The source backbone remains frozen after source pretraining; only the smaller shared torso updates.

## Local verification and reproducibility

- Local Python 3.13.5 / PyTorch 2.10.0+cpu, two Torch threads. **26/26 V32–V34 scoped local tests passed**, including V34 checks that zero-step XOR *never requests target4 labels in a gradient-enabled context*, wrong-family reuse is worse, source and all target splits exclude globally heldout states, source readout fingerprints remain intact, and a deliberately injected forgetting gate failure is correctly rejected. Full original repository test suite/CI **not run**.
- Original native model/bridge/V28 routed dependency files in the local package are **functional reconstructions**, not Git-blob-exact copies of the entire repository. New V34 source/tests are the exact locally executed artifacts; their Git blob identities must be read back after commit. No protected V28/V30/V31/V34 seeds used.
- Full raw development JSON SHA256: `b56cf12f4b216936bda4862faf031316aab4a80be4ca6d4525573d798eb888e1` (per-stage and per-seed test/retention scores, source-cost and adapter-cost accounting); retained in evidence archive rather than assumed committed to GitHub. Published compact summary is enough to verify aggregate comparisons.

## Research next step

Replace the supplied selected-bit/family alignment with a learner that infers candidate relevant slots and operator equivalence from *current-task teacher feedback* under a counted information budget. Compare against the oracle V34 upper bound, a no-reuse control, and a wrong-family control; never conceal the cost of discovering the mapping. Require the mechanism to achieve strict old-skill retention and complete mastery across all five skills before prospective sealed confirmation. Keep PR #26 draft/unmerged.
