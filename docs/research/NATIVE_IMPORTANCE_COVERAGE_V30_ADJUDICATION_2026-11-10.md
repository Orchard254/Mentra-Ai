# Mentra V30 — prospective neural-importance sampling, five-seed adjudication

**2026-11-10. Verdict: PRIMARY_ALL40_SUPERIORITY_FAIL; DIVERSE8_SUPERIORITY_FAIL; ALL40_STRICT_RETENTION_PASS; NEURAL_PLASTICITY_AND_CAPACITY_PASS; CPU_EFFICIENCY_PASS; NO_DECLINING_MARGINAL_COST_RESULT.** Research only; keep PR #26 draft/unmerged. This study asks whether better *CURRENT-task importance sampling* can improve five sequential neural skills without replaying older task labels or increasing persistent neural memory. It is NOT language learning, new primitive discovery, or independent proof of indefinite no-forgetting.

## Integrity and information boundary

- Prospectively locked V30 protocol on the research branch **before** scoring untouched source seeds. Commit **`349ced0633612f31fd77fe9c4c1c98a91369ba92`**. All **5/5** executable source/test dependency Git SHA-1 blobs and the preregistration were read back and matched exactly before the reserved run; original V28 frozen code/verdict and Foundation V1 thresholds unchanged.
- **34/34 scoped local tests** passed after lock (14 new V30 +20 V28), in the local CPU Python/PyTorch environment. Full original repository CI was not run. The original V28 eight-example baseline was independently confirmed **byte-for-byte equivalent in per-stage predictions and shared-weight movement** on a previous *development* seed (54301), and V28 fresh 54401–54405 was NOT rerun/tuned on.
- Five independent **fresh native pretrained source seeds 54801–54805**, all **5/5 64/64** source OR classifications and frozen source state hashes. Within each source, five neural importance-estimation arms run the same hand-defined skills (xor_2, and_3, or_4, xor_5, nand_2) with identical 40 current train/8 validation/16 heldout coordinates, initial weights and minibatch RNG. The task identity and six input bits are explicitly supplied. The native Transformer remains frozen; its output features feed a smaller, **shared trainable** 1,024-parameter torso and five routed 66-parameter readouts.
- Every arm uses exactly 220 optimizer steps ×16 current-task labels ×5 skills per seed, learning rate 0.025, EWC-inspired strength 120, **1,354 allocated neural model parameters and 2,048 extra stored importance/anchor float32 values**. Only the current task's 40 training coordinates can be selected to compute importance after the task; old labeled examples are never replayed during subsequent optimizer steps. Earlier readout parameter hashes remain unchanged after each new task. No validation/heldout results choose training steps or candidates in the fresh run.

## Complete fresh results and cost

Five independent sources ×five skills ×16 unseen answers = **400 possible final test predictions per arm**. Acquisition is just-after-learning heldout correct across all five tasks; net forgotten is summed acquisition minus final performance (negative is possible if later training accidentally improves a skill). Do not confuse five source replications with 400 independent neural model replications.

| Importance sample | Acquired /400 | Final correct /400 | Net forgotten | CPU of importance gradients | Total measured train+importance CPU |
|---|---:|---:|---:|---:|---:|
| **first8**, original V28 method | 388 | **378** | 10 | 0.101 s | 6.101 s |
| **uncertain8**, smallest current margins | 381 | 366 | **15** | 0.107 s | 6.069 s |
| **confident8**, largest current margins | 392 | 376 | **16** | 0.095 s | 6.212 s |
| **diverse8**, feature-space coverage | 383 | **380** | **3** | 0.098 s | 6.162 s |
| **all40**, full current training sample | 381 | 375 | 6 | **0.455 s** | 6.332 s |

All five native source models were correctly learned and frozen; all prior readout hashes were unchanged. Every arm continued to update the shared torso at all later stages, maintaining actual shared neural plasticity. At final skill stage, the model still requires a task identifier; five readouts are allocated, so the capacity is not constant with unlimited tasks.

Final accuracy by independent seed (first8 → diverse8 → all40):

| Seed | first8 | diverse8 | all40 |
|---|---:|---:|---:|
| 54801 | **75** | 74 | 74 |
| 54802 | **75** | 73 | 73 |
| 54803 | 75 | **78** | 74 |
| 54804 | 74 | **75** | **75** |
| 54805 | 79 | **80** | 79 |

This heterogeneity matters. Diverse8 improved in **3/5** independent paired seeds, but was worse in **2/5**. All40 improved in only **1/5** seeds and was worse in three. Neither represents a reliably better default on the prospectively tested population.

## Frozen gate adjudication

1. **Native/label integrity PASS:** 5/5 source accuracy 64/64, pretrained weights frozen, older readout hashes unchanged, no prior task target labels used in later optimizers.
2. **Primary all40 superiority FAIL:** its final 375/400 clears absolute 370 but is **3 fewer** correct than matched first8's 378, instead of the preregistered **+6**; paired seed wins **1/5** instead of 3/5, despite reducing net forgetting to 6 from 10. No confirmed full-importance superiority.
3. **All40 strict retention PASS narrowly:** immediate acquisition **381/400 >=370**, net acquisition-to-final lost **6 <=8**, and **23/25** seed-by-skill cells lost at most one. This is not a general no-forgetting guarantee, especially given only 375/400 final accuracy and two cells losing >1.
4. **Equal-gradient diverse8 superiority FAIL:** final **380/400** is **+2** versus first8, short of **+4**, even though net forgotten **3 vs10** and **3/5** paired wins satisfy separate conjuncts. One seed worsened by two answers. No confirmatory accuracy advantage should be claimed.
5. **Shared plasticity/capacity PASS:** 1,024-parameter shared torso updates after every later task, previous readouts stay frozen; all methods use **1,354 neural parameters +2,048 EWC float values**, excluding the shared frozen native Transformer and temporary Adam optimizer states.
6. **Local CPU gates PASS:** combined training+importance CPU ratio **all40/first8 =1.0379× <=1.30×**, **diverse8/first8 =1.0100× <=1.20×**. Although all40 importance gradients alone used ~4.5 times more CPU than first8 (80 vs16 derivative columns/task), training dominates total measured local CPU. These process timings are not a hardware-normalized study.
7. **Negative arms preserved:** uncertain8 final **366/400** with 15 net lost; confident8 final **376/400** with 16 net lost. More confident or uncertain output examples do not automatically improve retention.
8. **Learning efficiency NOT ESTABLISHED:** every stage still consumes exactly 220 optimizer steps, no reduction in marginal examples/steps as skills accumulate. New importance sampling does not train language or an unrestricted concept learner.
9. **Original repository full CI NOT RUN:** only **34/34 locally scoped unit/integration tests** verified.

## Full resource accounting and evidence

Five pretrained native sources: **5×80=400 optimizer steps /12,800 source supervised presentations**, one source reused across all five importance-selection arms in that seed. Every one of the five neural arms: **5 seeds×5 skills×220=5,500 head optimizer steps**, 88,000 current-task label presentations. Across all five arms: **27,500 head optimizer steps /440,000 current-label presentations**. Whole study: **27,900 optimizer steps /452,800 known labeled presentations**, excluding additional validation scoring and importance-gradient backward columns. Additional importance-gradient CPU (first8 ~0.101 s, diverse8 ~0.098, all40 ~0.455, summed across all five model seeds) is separately accounted for.

**Full raw fresh JSON** (all 5 seeds, every skill stage, all arm reports, source hashes, 40/8/16 partitions, selected importance coordinates, old readout integrity and CPU timings) = **187,212 UTF-8 bytes**, SHA256 **`005f56e37b733050b59e7fdef5fe3bc26dddc0b088f4f475f266f7f30664c788`**. Earlier V30 developmental JSON 187,255 bytes SHA256 **`88f14654e18be66d1ece9d1c8d27e0297e9bc431caae8e9b0c2d36e484bd7b45`**. Raw JSON and tested code are in the user-facing conversation evidence archive; complete raw data are **NOT** falsely claimed to be committed to GitHub. The branch includes the executable research code, preregistration, derived result summary and this dated adjudication.

## Engineering conclusion and next hypothesis

V28 remains the most substantive gain so far: a small shared neural representation genuinely trained on five sequential tasks with substantially improved retention versus identical unprotected weights. V29 and V30 were deliberately tested **against** it and failed their prospective superiority checks. Better importance samples lowered some forgetting, but did not clearly increase final heldout correctness; simply multiplying sensitivity observations is not a reliable fix.

A new bounded research direction should address *gradient conflicts and local interference* directly, with independent task distribution shifts, not indefinitely tune the same six-bit toy task and EWC coefficient. Candidate: a shared-trunk update gate based on **current-task gradient alignment with stored importance**, validated against the same 1,354-parameter/2,048-float control without previous labeled-example rehearsal. Alternatively begin testing real, compositional text-role generalization, where labels and holdouts cannot be enumerated over 64 states. Any new result must use disjoint development/fresh seeds and explicit retention, acquisition, supervision, CPU and memory accounting.

**PR #26 remains draft/unmerged**. Frozen Foundation V1 thresholds and all V0.45/V17–V29 results remain unchanged.
