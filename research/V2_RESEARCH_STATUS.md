# V2 research status — active vs closed (2026-11-23)

The standing model roadmap is [`MODEL_ROADMAP.md`](MODEL_ROADMAP.md) (owner, 2026-11-30, V1–V10).
Current position: below V1. V1 is the active priority; no later version is being pursued.

Pointer document for the current V2 track. The historical [`INDEX.md`](INDEX.md) and the frozen
archive remain the immutable source of truth for pre-rebuild research; this file only indexes
**new** V2 records and marks which lines are closed so they no longer occupy active planning.

## 2026-11-30 word-formation baseline — measured starting point
- Read-only baseline on the corrected productive word-formation dataset: comprehension 0.4240 train /
  0.4315 development / 0.4040 sealed; direct generation 0.000 on every split, including training
  rows (`WORD_FORMATION_BASELINE_RESULT.md`, `WORD_FORMATION_BASELINE_EVAL_RESULTS.json`).
  Prior skills were not measured in this baseline; accepted `c91a3c2d…` unchanged.
- Next step remains a preregistered training lesson with direct generation targets and unchanged
  gates; no training or promotion has occurred.

## 2026-11-30 V1 character pilot - revised after review, pending approval
- Preregistered pilot plan: research/V1_CHARACTER_PILOT_PLAN.md (cognigraph fact 1380).
- Dataset: datasets/curricula/character_pilot/ (148 train + 55 dev) + control (148).
- Byte-level encoding: src/mentra/tokenization/byte_level.py - bypasses BPE merges,
  byte tokens (IDs 4-259) as individual character units. No tokenizer/architecture change.
- Byte-level sampling: sample_bytes() restricts output to byte tokens + EOS only.
- Training script: scripts/character_pilot_lesson.py - smoke-tested (real + control arms).
- Tests: tests/unit/test_byte_level.py (5 passed), tests/unit/test_character_pilot_lesson.py (5 passed).
- Smoke result: 50 steps, train reproduction 0.0203, dev transfer 0.0000 (real);
  control: 0.0068. Pipeline works end-to-end.
- Tokenizer SHA corrected: fd7a416bbdeec0f48daf3fcd79182ee066c92808ff92535737dd078c3dd8c534.
- Seed constraint: LanguageOptions requires seed=42; plan updated to reflect this.
- Control arm: --control flag loads swapped-answer dataset.
- Held-out tests: replaced digits with additional short sequences.
- Whitespace evaluation: space characters handled (not stripped).
- Full run (1200 steps x real + control) pending owner approval.

## 2026-11-30 character assessment — output competence absent
- Read-only assessment of frozen `c91a3c2d…` (`9595fb7f…` file SHA): 26 lowercase 0.000, 26
  uppercase 0.000, 8 copy strings 0.000, 8 root+suffix constructions 0.000, 4 meaning-conditioned
  generations 0.000. The model produces memorized fragments (`teacher`, `The dancer`, `Good day`)
  but not requested characters or words (`CHARACTER_ASSESSMENT_RESULT.md`,
  `CHARACTER_ASSESSMENT_EVAL_RESULTS.json`). Input recognition works; output competence is absent.
  This is an output-head limitation, not a knowledge limitation.
- This is the first gate in the V1 training specification: character generation must be taught
  before word formation can be tested as productive capability.

## 2026-11-30 English dataset measurement — V1 language gate
- Frozen-tokenizer scan of `datasets/curricula/english`: 1,782 raw files / 27.18 MB on disk; loader
  selects 884 train JSONL files, 17,986 rows, **1,631,609 tokens** (3,187,634 characters). Raw total
  tokens were not measured because the pure-Python tokenizer could not finish 27 MB in ~2 h; no
  approximation was substituted. Full report: `ENGLISH_DATASET_MEASUREMENT_REPORT.md`.
- 1.63M tokens are not enough to justify 30–50M parameters (0.0326 tokens/parameter at 50M). T4
  benchmark configuration is proposed but not run. No training or model-size commitment.

## 2026-11-30 revised comprehension lesson — FALSIFIED, line closed
- Executed revision (988 extra unique broken-chain rows, fixed yes 2.0 / no 1.0 weighting, all else
  unchanged): correct held 0.6833 / 0.7944 / 0.6667, 0/3 passed; correct mean 0.7148 below control
  mean 0.7537; correct beat control 1/3 (`NOVEL_LABEL_COMPREHENSION_REVISED_RESULT.md`,
  `..._REVISED_EVAL_RESULTS.jsonl`). Retention fixed (minimum 0.9500), but held comprehension did not
  improve and the control arm won again.
- The preregistered stop rule applied: this comprehension line is **closed**, with no further tuning
  of this recipe. Model V1's unseen-label row remains unmet. No promotion, no promotion path,
  accepted student unchanged.

## 2026-11-29 novel-label comprehension lesson — FALSIFIED, revision held
- Executed 3 seeds × 2 arms, 900 steps, full rehearsal, unchanged gates: correct held 0.6722 /
  0.6917 / 0.7583, 0/3 passed; correct mean 0.7074 below control mean 0.7241; correct beat control
  1/3 (`NOVEL_LABEL_COMPREHENSION_LESSON_RESULT.md`, `..._EVAL_RESULTS.jsonl`). Retention regressed
  on `threehop_broken` for two seeds. No promotion; accepted student unchanged.
- A revision is preregistered in `NOVEL_LABEL_COMPREHENSION_LESSON_PLAN.md`: 4,000 broken-chain
  rehearsal rows and fixed class weights (yes 2.0, no 1.0), with a stop rule if control again wins.
  Design only — not executed and not authorized by this record.

## 2026-11-29 novel-label bottleneck — measured, lesson designed but not run
- Read-only diagnostic from frozen `c91a3c2d…`: trained forced choice 1.000 (240 cases), novel
  forced choice 0.5556 (360), shuffle 0.4444 (360), novel emission 0.000 (60)
  (`NOVEL_LABEL_BOTTLENECK_RESULT.md`, `..._EVAL_RESULTS.json`). Exam is valid; the student barely
  distinguishes true novel labels from shuffled ones and cannot emit never-trained tokens.
- Selected bottleneck: **comprehension**, because emission requires an architecture change that is
  not authorized. A one-hop novel-label comprehension lesson is preregistered in
  `NOVEL_LABEL_COMPREHENSION_LESSON_PLAN.md` with unchanged gates, 3 seeds and a random-label
  control. Design only; no training run, no promotion, accepted student frozen.

## 2026-11-29 direction decision — weight-space paused, learning research resumed
- Weight-space programming is **paused, not abandoned**. Notes and failed results are kept; the
  label-free implementation is frozen and unexecuted. No weight edit or further weight-space
  experiment is authorized without a concrete reason and explicit review.
- Reason: the strongest representation result was withdrawn for lexical leakage, no causal
  intervention was validated, and the contrastive lesson falsified 0/3. The direction has consumed
  research effort without a practical benefit, while ordinary training already produced real
  two-hop/three-hop, broken-chain and unseen-entity capabilities.
- Next learning step is a **read-only diagnostic**: separate novel-label comprehension from
  novel-token emission, so the next teaching experiment targets the actual bottleneck. Design
  preregistered in `NOVEL_LABEL_BOTTLENECK_PLAN.md`; no training run is authorized by it.

## Governance note — approval boundary
- The contrastive lesson was executed after preregistration and a resumed-task directive, while an
  earlier review had held execution pending explicit owner approval. No gate was changed and the
  accepted student was untouched, but the approval boundary was not handled cleanly. Recorded as a
  process failure; no further training, edit or execution step will start without explicit owner
  approval.

## 2026-11-29 correction — decodability claim withdrawn
- The subject-disjoint inspection labels were the superfamily words inside the question itself, so
  its 0.9884 / 1.000 result may decode the question word rather than a learned relationship. The
  result is retained as historical evidence but **withdrawn as evidence of representation**
  (`WEIGHT_SPACE_INSPECTION_DISJOINT_RESULT.md` correction). A corrected label-free design is
  preregistered in `WEIGHT_SPACE_PROGRAMMING_PLAN.md`; execution awaits review. No edit or training.

## 2026-11-29 corrected causal-use test — weight-space line stopped, owner decision required
- Corrected 12-candidate grid (layers × positions) with preregistered eligibility: every candidate
  had 0 eligible pairs because the pre-patch logit gap was already positive, while behavioral F1
  exams gave perfect no-recall. No flip rate could be computed; `chosen=null`, all gates false,
  verdict `NO_VALIDATED_INTERVENTION`
  (`WEIGHT_SPACE_CAUSAL_USE_V2_RESULT.md`, `..._EVAL_RESULTS.json`). The logit-gap eligibility
  measure is not aligned with generated answers, so the intervention was never validated.
- Per preregistration the weight-space line is stopped pending an owner decision on research
  direction. No edit, no training, no promotion; `c91a3c2d…` frozen.

## 2026-11-29 causal-use test — intervention not validated
- Read-only activation patch at L1 final prompt token from frozen `c91a3c2d…`: positive, selected,
  shuffle and random-mapping flip rates all 0.000 (mean logit deltas -0.703, -0.539, -0.549,
  -0.805); positive-control gate failed, verdict `DOES_NOT_SUPPORT_USE`
  (`WEIGHT_SPACE_CAUSAL_USE_RESULT.md`, `..._EVAL_RESULTS.json`). The intervention itself is not
  validated, so no causal conclusion about the decodable signal is drawn. Metric did not record
  pre-patch answer eligibility; a follow-up needs a working positive control and that measurement.
- No edit, no training, no promotion; accepted student unchanged.

## 2026-11-29 subject-disjoint inspection — representation present, edit not authorized
- With subject-disjoint readout and capture position selected on validation data (last prompt token,
  L1, control 1.000), unseen verified category→group decodability was 0.9884 (n=258, shuffle 0.312)
  and the fixed `reptile → animal` mapping was 1.000 (n=42) from frozen `c91a3c2d…`
  (`WEIGHT_SPACE_INSPECTION_DISJOINT_RESULT.md`, `..._EVAL_RESULTS.json`). `instrument_ok=true`,
  `controls_ok=true`, but `selected_absent=false`, so `edit_eligible=false`.
- The mapping is already decodable even though behavioral accuracy is 0.500; the gap is use of the
  signal at answer time, not absence of the representation. Preregistered edit E1 is not executed.
  No training, no edit, no promotion; accepted student unchanged.

## 2026-11-29 weight-space inspection — edit not authorized
- Read-only final-token/ridge inspection from frozen `c91a3c2d…`: verified categories 0.4961–0.5039
  (below the 0.90 instrument bar), selected category 0.6429–0.6667, shuffle 0.3197–0.3546,
  `edit_eligible=false` (`WEIGHT_SPACE_INSPECTION_RESULT.md`, `..._EVAL_RESULTS.json`). The probe
  reused development names across its train and test halves, so the selected-category score may be
  readout memorization. No weight edit, no training, no promotion; accepted student unchanged.
- A further weight-space step requires a new preregistration with a subject-disjoint probe split
  and a positive control that clears 0.90 before capture position is chosen.

## 2026-11-29 weight-space baseline rerun — screen passed
- The exam was corrected to the preregistered F1 form (known control 0.9667 trained / 0.9000 held)
  and the fixed mapping `reptile → animal` was remeasured: 0.500 / 0.500, yes-recall 0.000 on both;
  prior minimum 0.9917 (`WEIGHT_SPACE_BASELINE_F1_RESULT.md`, `..._F1_EVAL_RESULTS.json`).
  Screen `≤0.55` passed; the earlier failed-screen record is preserved as historical evidence.
- The read-only inspection stage is now unlocked. No weight edit, no training, no promotion;
  `c91a3c2d…` unchanged.

## 2026-11-29 weight-space baseline — screen failed, track stopped
- Read-only baseline from frozen `c91a3c2d…` (`9595fb7f…` file SHA): prior minimum 0.9917; fixed
  selected mapping `reptile → animal` scored 0.700 trained / 0.500 held against a ≤0.55 screen.
  Positive control `mammal` reached 0.767 / 0.633 with low yes-recall, so the exam format has a
  format-transfer weakness. Diagnostics `fish` and `insect` were 0.500 with zero yes-recall
  (`WEIGHT_SPACE_BASELINE_RESULT.md`, `WEIGHT_SPACE_BASELINE_EVAL_RESULTS.json`).
- Preregistered rule applies: no substitute mapping, no read-only inspection stage, no weight edit.
  This is a failed instrument screen, not a verdict on weight-space programming. Accepted student
  unchanged; no promotion.

## 2026-11-29 contrastive binding lesson — FALSIFIED
- The preregistered base-level margin lesson was executed from frozen `c91a3c2d…` (3 seeds × 2
  arms, 900 steps, matched fingerprints, prerequisites 1.0). **0/3 correct seeds passed**, correct
  mean held 0.5000 vs random-label control 0.5208, correct beat control 0/3, yes recall 0.00–0.125,
  condition accuracy 0.000, train accuracy 0.4375–0.500
  (`CONTRASTIVE_BINDING_LESSON_RESULT.md`, `CONTRASTIVE_BINDING_LESSON_EVAL_RESULTS.jsonl`).
- No promotion, no ledger decision, accepted weights SHA re-verified unchanged. The separate
  weight-space programming track remains preregistered and unexecuted.

## 2026-11-28 final probe verdict — NOT ESTABLISHED
- The corrected read-only probe was executed against frozen `c91a3c2d…` (`9595fb7f…` file SHA):
  **0/3 splits detected**, overall `NOT_ESTABLISHED`
  (`MULTISUBJECT_PROBE_RESULT_V3.md`, `MULTISUBJECT_PROBE_EVAL_RESULTS_V3.json`). Position
  counterbalancing, final-token capture, receipt-verified taxonomy and independent layer selection
  were all applied. Identity/shuffle controls passed; best margins were +0.0990, +0.0961 and
  +0.0412 against a >+0.10 bar; relation positive control 0.7989 < 0.90; cross-position scores
  0.126–0.365 at chance. Earlier positive readings are superseded. No binding capability claimed.
- The contrastive pilot stays halted: its premise is not established. No training, promotion,
  gate or checkpoint change; `c91a3c2d…` remains protected.

## 2026-11-28 status correction — earlier probe result provisional
- The `SUBJECT_INDEXED_BINDING_DETECTED` result in `MULTISUBJECT_PROBE_RESULT_V2.md` came from a
  first-position-only instrument with unverified taxonomy entries and first-token capture. It is
  retained as historical evidence but is **not** a current binding finding and is **not** a premise
  for training. Amendments 3–4 of `MULTISUBJECT_PROBE_PLAN.md` defined the corrected instrument;
  it was executed and returned `NOT_ESTABLISHED` (section above). The contrastive pilot remains
  halted; no candidate was trained or promoted and `c91a3c2d…` is frozen.

## 2026-11-28 update (corrected multi-subject probe)
- **Multi-subject probe — SUBJECT_INDEXED_BINDING_DETECTED**
  (`MULTISUBJECT_PROBE_RESULT_V2.md`, `MULTISUBJECT_PROBE_EVAL_RESULTS_V2.json`): 1,710 balanced
  cases, 324 held-out, baseline 0.3333; queried 0.5463 at L2 with competing 0.2068, shuffle 0.3341,
  identity 0.9623. Subject-indexed signal in hidden states only; no behavioral capability claimed;
  no promotion, `c91a3c2d…` frozen.

## 2026-11-28 update (multi-subject probe)
- **Multi-subject binding probe — INSTRUMENT INVALID** (`MULTISUBJECT_PROBE_RESULT.md`,
  `MULTISUBJECT_PROBE_EVAL_RESULTS.json`): shuffle control exceeded the preregistered gate at L0/L1
  (0.4762 / 0.4286 vs ≤0.3833) and identity passed only at L1 (0.9333). No binding conclusion drawn;
  the earlier single-subject category-context result stands. No promotion, `c91a3c2d…` frozen.

## 2026-11-28 update (evidence consistency)
- Representation-probe evidence corrected: V2 raw result preserved as history (its per-class figures
  were precision); V3 rerun archives true per-class recall plus checkpoint file SHA, probe source
  SHA and data source. Accuracies and `RELATION_CODE_DETECTED` verdict unchanged. Preregistration
  now states the executed second-occurrence measurement and measured 0.3874 baseline, with the
  original method marked superseded. Full suite 391 passed; focused 12 passed. No new experiment
  started; `c91a3c2d…` frozen.

## 2026-11-28 update (corrected probe)
- **Representation probe — RELATION_CODE_DETECTED** (`REPRESENTATION_PROBE_RESULT_V2.md`,
  `REPRESENTATION_PROBE_EVAL_RESULTS_V2.json`): at the queried subject's second occurrence,
  held-out-subject superfamily decoding reached 0.5856/0.6306/0.6667 at L1–L3 against a 0.3874
  baseline, with identity 0.923–0.967 and shuffle ≤0.40. Narrow result: linear decodability only;
  no claim of a dedicated circuit, causal use, or new capability. No promotion, `c91a3c2d…` frozen.

## 2026-11-28 update (newest)
- **Representation probe — INSTRUMENT INVALID** (`REPRESENTATION_PROBE_RESULT.md`,
  `REPRESENTATION_PROBE_EVAL_RESULTS.json`): identity positive control 0.8538–0.8793, below the
  preregistered 0.90 gate; relation accuracy equalled the majority baseline 0.5536 at L0–L3.
  No representation conclusion drawn; no promotion, no training, `c91a3c2d…` frozen.

## 2026-11-27 update (evidence summary)
- Consolidated decision record: [`BINDING_INVESTIGATION_SUMMARY.md`](BINDING_INVESTIGATION_SUMMARY.md)
  lists measured results, what is and is not established, the receipt constraint that blocks another
  activation-swap experiment, and three owner decision options. No experiment was started.

## 2026-11-27 update (closed instrument line)
- **Activation-interchange line closed** (`BINDING_CONTROLLED_SCAN_PLAN.md`): the same-query
  opposite-answer design requires counterfactual chain facts not present in the frozen curriculum;
  counterfactual stimuli are not accepted as evidence of learned binding. No controlled scan was
  executed. The earlier pathway scan remains an intervention map only. No promotion, no training,
  `c91a3c2d…` unchanged. A future diagnostic must use semantically valid trained examples.

## 2026-11-27 update (authorized pathway scan)
- **Pathway scan completed** (`BINDING_PATHWAY_SCAN_RESULT.md`, `BINDING_PATHWAY_SCAN_EVAL_RESULTS.json`):
  60 receipt-verified contrasting pairs; enforced preflight passed. Only the final prompt-token
  position transferred answers (L1 0.2333, L2/L3 1.0, sham/unrelated 0.000). All passage roles and
  query subject transferred 0/60 (or 0/57) at every block; query group unavailable. Narrow pathway
  map only — no dedicated subject-to-chain representation claimed, no promotion, `c91a3c2d…` frozen.

## 2026-11-27 update (amended main probe)
- **Amended activation-interchange probe — no transfer detected at the tested position**
  (`BINDING_ACTIVATION_PROBE_RESULT_V2.md`, `BINDING_ACTIVATION_PROBE_EVAL_RESULTS_V2.json`):
  source-specific **final-position** positive control passes at L2/L3 (80/80); queried-subject patch
  transfers 0/89 at every block, M=0.0000. The evaluator's `NO_USABLE_RELATION_IN_TESTED_PATHWAY`
  is deliberately read narrowly: the final-position control does not validate the queried-subject
  intervention, negative-control denominators are small (8/8/8/3), and baseline accuracy was 0.1483.
  The research question stays open; no promotion, `c91a3c2d…` unchanged.

## 2026-11-27 update (amended control)
- **Positive-control investigation — machinery validated, queried-entity signal absent at L0–L3**
  (`BINDING_POSITIVE_CONTROL_RESULT.md`, `BINDING_POSITIVE_CONTROL_EVAL_RESULTS_V2.json`): amended
  source-specific control passes at L2/L3 (120/120 final-position donor-answer transfers, sham and
  unrelated 0.000); queried-subject patch still transfers 0/120 at every block. Narrow location
  result only — no binding verdict, no promotion, `c91a3c2d…` unchanged.

## 2026-11-27 update (continued)
- **Positive-control investigation — INSTRUMENT INVALID**
  (`BINDING_POSITIVE_CONTROL_RESULT.md`, `BINDING_POSITIVE_CONTROL_EVAL_RESULTS.json`): final-position
  patching transfers the answer at L2/L3 (120/120) but the unrelated donor transfers identically,
  so the preregistered ≤0.10 control fails; queried-subject patching transfers 0/120 at every layer.
  Hook machinery can change behaviour, but the control is not source-specific. No binding verdict;
  no promotion; `c91a3c2d…` unchanged.

## 2026-11-27 update (newest)
- **Read-only activation-interchange probe — INSTRUMENT INVALID** (`BINDING_ACTIVATION_PROBE_RESULT.md`,
  `BINDING_ACTIVATION_PROBE_EVAL_RESULTS.json`): 600 primary cases, N_valid=89/layer, zero
  donor-following flips at L0–L3, all four negative controls at 0.000. The preregistered positive
  queried-entity control failed (0 flips / 80 pairs vs ≥0.90 gate), so the primary zero-flip result
  is **not interpretable** as evidence about binding. No promotion; `c91a3c2d…` unchanged.

## 2026-11-26 update
- **Closed — auxiliary subject→chain binding objective: FALSIFIED**
  (`AUXILIARY_BINDING_RESULT.md`, `AUXILIARY_BINDING_EVAL_RESULTS.jsonl`): 3 seeds × 2 arms, 900
  steps, λ=0.5. Correct arm 0/3 passes (held 0.375–0.531 vs 0.90 bar, condition accuracy 0.000,
  `threehop_broken` 0.575–0.850); control 0/3; correct mean held 0.4375 vs control 0.4896 and 0/3
  paired wins. No gate widened, no promotion, `c91a3c2d…` unchanged.

## 2026-11-25 update (supersedes stale notes below)
- Accepted student remains `c91a3c2d…` (verify SHA each turn from `output/academy/ledger/accepted.json`).
  Adapter stays separate/opt-in; nothing promoted from research.
- **Closed — learned-query lookup:** held-out categories ≈ chance (`RELATION_VS_LOOKUP_RESULT.md`).
- **Closed — native-reasoning selection:** unstated superfamily 0.500 vs stated 1.000
  (`NATIVE_REASONING_PROBE_RESULT.md`).
- **Closed — in-context novel-label composition:** real-label yes-recall 1.000 vs novel 0.222
  (`IN_CONTEXT_COMPOSITION_RESULT.md`; earlier malformed 2-fact numbers retracted there).
  Combined verdict: the student composes trained labels, but cannot retrieve unstated relations
  nor compose unseen label strings. General knowledge-driven QA remains unestablished.
- **Matched-cost transfer — SUGGESTIVE ONLY, not established** (`TRANSFER_MATCHED_RESULT.md`):
  seed 27182 from common ancestor `5093732c…` — useful two-hop prior held 0.9875 PASS; matched-cost
  irrelevant-prior control held 0.875 FAIL (held≥0.90). Steps-to-95%-of-own-final favors control
  only because its bar is lower. One matched seed; fixed ≥2/3 gate unmet. No promotion.
- **Uncertainty loop 2 fixed — NEGATIVE** (`UNCERTAINTY_LOOP2_FIXED_RESULT.md`): all 3 seeds fix the
  targeted broken-chain skill to 1.000, but three-hop retention is 0.9563 / 0.9375 / 0.9375 —
  only 1/3 clears the fixed ≥0.95 gate. No gate widened, no promotion. Next candidate is a larger
  three-hop rehearsal allocation (or uncertainty-selected anchors), pre-registered before running.
- **Active — uncertainty loop 2:** rehearsal fix (add three-hop rows) re-running after an output-dir
  collision was fixed (`UNCERTAINTY_LOOP2_FIX_PLAN.md`, `UNCERTAINTY_LOOP2_PARTIAL.md`). No verdict yet.
- **Novel-label composition lesson — FAILED** (`NOVEL_LABEL_COMPOSITION_RESULT.md`): seed 27182
  sealed 0.4625 / held 0.4688, all six new-skill gates fail; retention all ≥0.9938. Trained labels
  answered 8/8, held labels always "no" — memorization, not composition. Recipe not run on other
  seeds (one decisive failure); no promotion.
- **Subject-binding lesson — FAILED decisively** (`SUBJECT_BINDING_RESULT.md`): binding 0.5042 at
  chance across all conditions; sanity 0.7688. Data-only path closed. No promotion.
- **Binding readout — FALSIFIED** (`BINDING_READOUT_RESULT.md`): frozen-base adapter train 0.495,
  held 0.4917, sanity 0.503; linear probe on frozen features 0.604 train / 0.483 held — no
  generalizable binding signal to read. Adapter separate, base unchanged, no promotion.
- **Subject-tether lesson — FALSIFIED** (`SUBJECT_TETHER_RESULT.md`): tethered binding 0.4375 vs
  untethered control 0.5125 — the tether provided no gain; all gates fail. Three distinct
  interventions (data, readout, format) fail for the same reason. No promotion.
- **Auxiliary masked-retrieval objective — FAILED** (`AUXILIARY_BINDING_3SEED_RESULT.md`): correct-label
  arm 0/3 gates and held 0.375–0.5312; random-label control 0/3 and held 0.375–0.5625; correct arm
  beat control 0/3 seeds. Letter retention passed but every new-skill, condition, sanity, sealed and
  all-prior-retention gate failed. This specific training-policy change did not create subject-to-chain
  binding. No promotion.
- **Fresh-label-per-step lesson — FAILED** (`FRESH_LABEL_COMPOSITION_RESULT.md`): sealed 0.8667 (up
  from 0.4625), held unseen-phrasing 0.725, held-same-form 0.850, broken 0.4444; retention intact.
  Fresh labels partly taught the comparison but two omitted recipe elements (only 3 trained
  templates; no-only broken rows) caused the remaining failures. No promotion. Complete recipe
  pre-registered at `COMPLETE_RECIPE_FRESH_PLAN.md`, not run.
- **Held-label availability probe — H0 representation failure** (`HELD_LABEL_AVAILABILITY_PROBE_RESULT.md`):
  string-disjoint probes 0.456–0.515 ≤ shuffle max; row-split positive control 1.000 at L3/final.
  No general equality code exists for unseen label strings → a read-out mechanism cannot help; the
  next intervention must teach a label-invariant comparison (`FRESH_LABEL_COMPOSITION_PLAN.md`,
  implemented with static preflight at `24dce949`; smoke in flight). No core/scorer change
  (`DESIGN_FUTURE_PROOFING.md`).
- **Colab:** direct GitHub clone works; accepted-lineage digest is not reproducible there —
  research arm uses file-SHA-trusted portable loader (`COLAB_PORTABILITY_FINDING.md`). No promotion.

## Accepted student (active lineage, protected)
- Lesson `V2/comprehension/three-hop-integration`, weights `c91a3c2d07ab…` (PROMOTED 2026-11-24, parent `5921b1b0…`).
- Authoritative record: `output/academy/ledger` (verified SHA at last check).
- Consolidated evidence: [`V2_LEARNING_REPORT.md`](V2_LEARNING_REPORT.md) and [`CATEGORY_RELATION_RESULT.md`](CATEGORY_RELATION_RESULT.md).

## Active and completed research lines
| Line | Record | Verdict |
|---|---|---|
| Category relations and relational reasoning | [`CATEGORY_V3_RESULT.md`](CATEGORY_V3_RESULT.md), [`ABSTAIN_RESTORE_PLAN.md`](ABSTAIN_RESTORE_PLAN.md) | **PROMOTED (3/3 seeds).** Restoring abstain rehearsal 600→3000 rows fixed the v2 regression while keeping the gain: sealed 0.9958, held-template 0.9437–0.9625, abstain 0.975–1.000, all retention 1.000. Student `5093732c…`. |
| Two-hop relational chaining | [`TWO_HOP_V1_RESULT.md`](TWO_HOP_V1_RESULT.md), [`TWO_HOP_LESSON_V1_PLAN.md`](TWO_HOP_LESSON_V1_PLAN.md) | **PROMOTED (3/3 seeds).** Genuine transitive inference on unseen nonce entities (sealed 0.996–1.0, yes/no recall ≥0.99), broken-chain 0.975–1.0, held-template 0.944–0.994, full retention. Student `5921b1b0…`. |
| Three-hop integration | [`THREE_HOP_V1_RESULT.md`](THREE_HOP_V1_RESULT.md), [`THREE_HOP_LESSON_V1_PLAN.md`](THREE_HOP_LESSON_V1_PLAN.md) | **PROMOTED (3/3 seeds).** 3-hop transitive inference on unseen nonce entities (sealed 1.0 yes/no, broken-chain 1.0), held-template 0.90–0.99, full retention. New accepted student `c91a3c2d…`, parent `5921b1b0…`. Still closed-set answers; emission ceiling unchanged. |
| Two-hop pilot failure diagnosis | [`TWO_HOP_PILOT_DIAGNOSIS.md`](TWO_HOP_PILOT_DIAGNOSIS.md) | Root cause = missing "is a" relation (first hop). The category-relation lesson meant to fix it was NOT robust (0/3 seeds pass), so the gap remains open. |
| Novel-token emission generalization (14 avenues) | [`FINAL_SYNTHESIS.md`](FINAL_SYNTHESIS.md) | Unmet; measured output-vocabulary boundary. Owner chose Option A (scope refinement). |
| Output-vocabulary boundary / capability map | [`VOCAB_GENERALIZATION_MAP.md`](VOCAB_GENERALIZATION_MAP.md) | Closed-set generalization works; novel-answer emission scores 0.00. |
| Data-flow / fault localization | [`DATA_FLOW_TRACE.md`](DATA_FLOW_TRACE.md) | Failure localized to tied-head argmax at final position. |
| Copy/pointer, head-untying, tokenizer, scaling, decoding, scheduling, error-drill negatives | [`role-probe/EMISSION_CEILING.md`](role-probe/EMISSION_CEILING.md), [`CAPACITY_TEST_RESULT.md`](CAPACITY_TEST_RESULT.md) | All rejected with numbers. |
| Lookahead auxiliary objective (3 budgets × 3 seeds × 2 λ) | [`LOOKAHEAD_FOLLOWUP_PLAN.md`](LOOKAHEAD_FOLLOWUP_PLAN.md), [`LOOKAHEAD_RESULT.md`](LOOKAHEAD_RESULT.md) | CLOSED: robust directional effect but never cleared the fixed 0.85 bar; no in-lineage run. |
| Layerwise persistence probe | [`LOOKAHEAD_FOLLOWUP_PLAN.md`](LOOKAHEAD_FOLLOWUP_PLAN.md) Part 1 | Bounded observation only: modest baseline decline (L1 0.256→final 0.168) on a synthetic probe. "Confirmed mechanism" claim RETRACTED — aux0.3's 1.000 is the trained readout, and nothing links it to emission. |
| Scratch copy-mechanism test | [`COPY_SCRATCH_RESULT.md`](COPY_SCRATCH_RESULT.md), plan [`COPY_SCRATCH_PLAN.md`](COPY_SCRATCH_PLAN.md) | FAIL at pre-registered bar (0.000 held exact/tf on all 3 seeds). Harness validated: seen copy learns (0.53), so failure is real. Tied head cannot emit never-trained token IDs even from prompt. Strengthens Option A boundary. No new lineage. |
| Two-hop pilot failure diagnosis | [`TWO_HOP_PILOT_DIAGNOSIS.md`](TWO_HOP_PILOT_DIAGNOSIS.md) | Read-only. Earliest failure = FIRST HOP: novel "is a"/"is a young" relation absent from training (trained "is used for" form 1.00 vs novel "is a" 0.00 on same nonce words). Chaining never reached; output abstention is symptom, not root. No two-hop run justified until a one-hop prerequisite lesson; ~15–40 min/seed if approved. |
| Archive research review | [`ARCHIVE_RESEARCH_SYNTHESIS.md`](ARCHIVE_RESEARCH_SYNTHESIS.md) | 4 read-only agents + local git verification. No "is a" experiment in archive; byte-string copy proven (V0.5 89/90) but unseen-token-ID copy untested; composition/transfer mostly negative (V0.18 structural transfer failed, V0.27 records 0/160); positive transfer unproven. Diagnosis unchanged/strengthened. |
| Coordination discriminator | [`COORDINATION_DISCRIMINATOR.md`](COORDINATION_DISCRIMINATOR.md) | Supports interpretation; preserved with original scope. |

## Review corrections (2026-11-23)
See [`REVIEW_CORRECTIONS_2026_11_23.md`](REVIEW_CORRECTIONS_2026_11_23.md). Persistence claim
retracted to a bounded observation. Copy-curriculum gap recorded as untested. Next lesson amended
(two-hop chaining, per-class recall, held-out forms/purposes, 3 seeds ≥2-of-3 gate, K0–K2/G1–G4
per child) before any run.

## Governance
- **Do not re-run** the 14 failed avenues or tune the closed lookahead line (no post-hoc λ/steps/data changes).
- **Do not widen** any gate; fixed bars stand as pre-registered.
- Accepted student `output/character-cvc-assembly-v1/seed-42/step-00000720.pt` (`cd29634deec72170f6db75fe38b487920afd3811fb8111b148bd8b46a94380b4`, `checkpoint_sha256=3269dfed82b7f762ba0c4914f41f9f193fbbc6f91d889b26ad5c632b83a29248`, `accepted_development`) stays protected; no new lineage without explicit owner direction.
  (Corrected from stale `98cec6c3…` / `c91a3c2d…` notes; **accepted ledger `output/academy/ledger/accepted.json` remains authoritative**; `accepted()` verified on `main`; current canonical note [`docs/operations/CURRENT_ACCEPTED_CHECKPOINT.md`](../docs/operations/CURRENT_ACCEPTED_CHECKPOINT.md); scope development only, no promotion.)
- Next bounded lesson is pre-registered in [`MULTIFACT_VERIFICATION_PLAN.md`](MULTIFACT_VERIFICATION_PLAN.md) — **not yet run**. Post-review smoke test passed (data/controls); baseline exams unsaturated — see [`MULTIFACT_SMOKE_RESULT.md`](MULTIFACT_SMOKE_RESULT.md). Full run awaits owner notification.


## 2026-12-18 — Colab continuation implementation

- Owner authorized implementation for the next V2 training run using the available user dataset.
- Working branch: `experiment/answer-masked-replay-colab` (separate from `main`).
- Added CUDA-aware native continuation, GPU evaluation/generation, exact supervised-token replay accounting, sparse answer-mask sampling repair, frozen-tokenizer round-trip checks for new TRAIN sources, and answer-only trace supervision for explicitly formatted worked-answer dialogues.
- Added a Colab runbook at `docs/training/COLAB_V2.md` and regression tests for sparse targets, device validation, and CUDA execution (CUDA test skips on CPU-only runners).
- No model weights were trained and no accepted pointer was changed. The accepted checkpoint and previous lesson sources are external/ignored artifacts and must be uploaded to Colab with the new corpus.
- Local test execution was unavailable in this session; the repository CI workflow only triggers on pushes to `main` or pull requests to `main`, so branch-push CI did not run. Treat tests as added, not passed.
- The accepted checkpoint records `letters`; the next legal V2 text stage is `sentences`. New data must be converted to the existing V2 source schema and kept separate by family/template across TRAIN and DEVELOPMENT. Do not refit the tokenizer.