# Mentra Adaptive Teacher Evidence V2 — five fresh-seed adjudication

Date: 2026-11-09. **Registered feasibility gate: PASS IN RESTRICTED SYNTHETIC DOMAIN.** This is a distinct follow-up designed **after** inspecting V1's noise-abstention failure. The historical V1 decision remains **NOT PASSED**. The preregistration and exact source/test files were committed and GitHub-blob-verified **before any V2 fresh seed scored**. Development seeds 13781–13783 are excluded from prospective results.

## Five fresh seeds, 15 paired trials

| Condition | Fixed 9-answer arm mastered | Adaptive 9+optional 9 arm mastered | Fixed covered/correct/possible | Adaptive covered/correct/possible | Extra nine-answer batches |
|---|---:|---:|---:|---:|---:|
| Sensor rewiring AND true XOR→OR rule change, p=15% wrong teacher answers | 1/5 | **5/5** | 54/54/270 | **270/270/270** | 4 |
| No true change, p=15% independent wrong teacher answers | 2/5 | **5/5** | 108/108/270 | **270/270/270** | 3 |
| No changes, p=0 wrong teacher answers | 5/5 | **5/5** | 270/270/270 | **270/270/270** | 0 |
| **TOTAL** | **8/15** | **15/15** | **432/432/810** | **810/810/810** | **7** |

The adaptive arm achieved complete held-out coverage/correctness in all fifteen trials, with preserved frozen old source and sibling correctness **810/810 each** and **zero** stale child predictions exposed. The baseline withheld 378 test predictions because it encountered unresolved 9-answer votes. Neither arm was observed to return an incorrect prediction on a trial where it produced an answer. The new learner did not spuriously revise the old concept in CLEAN or NOISE_ONLY and detected both sensor and concept change in all five combined-drift trials.

The **registered V2 feasibility gate PASSED**, including strict full coverage, immutable source/target/descendant snapshots, no old training-example replay, source retention, conservative dependent blocking, and at least one strictly useful retry. This is **not** a claim of general semantic understanding, neural lifelong learning, or sealed confirmation.

## Actual learning and sensing cost

- **Shared previous portfolio** per paired trial: 272 supervised label presentations, trained once for both compared arms. Across 15 independent trial conditions, total past setup = **4,080** presentations. Do not double-count this setup as two independent old portfolios.
- **New-room fixed policy:** **291** distinct concept questions ×9 = **2,619** binary teacher responses. It stops early on seven trials; its lower cost does not buy equal utility.
- **New-room adaptive policy:** **382** distinct questions; **3,501** individual teacher responses. Exactly **seven** ambiguous questions triggered a second 9-response batch, **63 direct extra measurements**. The remaining **819-response** difference relative to the baseline came from continuing after the fixed policy abstained (91 further concept questions ×9), not from speculative repeated sampling.
- **Total past+new label presentations:** adaptive **7,581** vs fixed **6,699** across the compared trials. These totals are not a cumulative savings; the benefit is usable coverage at additional supervision cost.
- **Sensor and action calibration:** one reference and one destination calibration of 8 actions ×32 before/after pairs per paired case = **512 paired transitions per case, 7,680 across 15**. Both methods share the same fixed readings in the paired study. Five noisy sensor frames per object, three channels per factor, 26 channels in total.
- **Probe action activations:** 567 adaptive vs 369 fixed across the 15 trials. The difference reflects additional questions reached after the baseline stopped, not merely the seven retry batches. All raw per-seed action costs and question counts are preserved.
- **No raw training example history** saved by the learner. It stores immutable concept evidence summaries, finite rule hypotheses, sensor transition counters, transient query IDs, diagnostic counters/digests, and repeated vote counts. Previous concept-fingerprint retention is tested explicitly.

## Proper controls, provenance and interpretability

Both arms are trained/evaluated using exactly the same prior concept snapshots and recorded sensor conditions. For any shared question, the first nine teacher-response bits are identical. After one policy stops, later question sequences can differ; this is a paired *response-stream* design, not identical training-exposure or equal-compute comparison. The teacher flip probability was fixed at 0.15 for noisy modes and zero for CLEAN **before fresh seed scoring**; independent audit answers are assumed correct.

Fresh runs were executed in two predeclared-order batches: seeds 13801–13802 and then 13803–13805. The combined JSON merely concatenates those completed rows in the original order; **no seed was rerun, omitted or selected**. Full five-seed audit and every per-arm question, label and physical cost in `ADAPTIVE_TEACHER_EVIDENCE_V2_FRESH_RESULTS_2026-11-09.json`.

Post-run regression: **58/58 scoped local tests passed**, separately executed by module (15 V1 joint fault +10 V2 adaptive +15 prior concept revision +11 grounding +7 functional semantic anchors), Python 3.13.5. It is **not** the entire original-repository test suite, and no GitHub Actions workflows, neural training, baseline training, frozen threshold changes or merges occurred.

**External constraints remain:** pre-engineered eight Boolean factors, known stable intervention IDs, 26 redundant noisy channels, two-input concept grammar, independent i.i.d. label noise and an honestly independent audit provider. The old V1 negative-control result — **0/270 correct but 270/270 answered when the same systematic liar supplies both training and audit** — is still unresolved. More independent repetitions of that same lie cannot fix it. Claims of genuine natural-language meaning, autonomous ontology induction, general causal intervention semantics, and lower *cumulative* training cost are unsupported.

## Research decision

**Advance the selective-evidence request mechanism as a bounded research component.** Reject the interpretation that Mentra has achieved a broad learning-and-understanding breakthrough. The next meaningful gate should test **source-trust discovery itself** (not just assuming audit independence), open-set concept mismatch, and intervention identities that can change without a known action reference. Before training on any high-stakes or live setting, require calibrated uncertainty and fail-safe abstention for disputed evidence.
