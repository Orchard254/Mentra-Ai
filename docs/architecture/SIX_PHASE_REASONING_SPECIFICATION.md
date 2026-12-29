# Mentra — Six-Phase Reasoning Specification

**Status:** Repository reference for canonical v3.0, operational template v2.5 (aligned 2026-12-29)  
**Curriculum stage:** Dataset 01 — reasoning  
**Sequence:** letters → sentences → stories → paragraphs → reasoning → metacognition

> The canonical DOCX was updated in place (Library revision 4, Appendix F9). Its identity is (Library ID `libfile_f30a275fc21481919bbe172c19a6d59b`, SHA-256 `002b06087c7ed20a0b5d156aca89b5442db29dac71df193d25fbd59ee07bbe99`). The full operational specification, including Operational Template v2.5, stress-test cases, frozen gold examples, dataset-generation instructions, and the training/inference boundary, is maintained in the canonical DOCX in the Mentra project Library. This Markdown file is a concise repository reference; it does not replace those appendices. Prior v2.9/v2.4 records and receipts are historical, not current production approval.

After a DOCX edit, run `python scripts/check_reasoning_spec.py "/path/to/specification.docx"` from the repository root. Reconcile changed requirements before updating the reference and validator together. Preserve historical receipts. Revision 4 clarifies cloud generation assignments and the receiving team's checks. The six phase headings and v2.5 record format remain unchanged.

## Generation guidance for new batches (29 December 2026)

See page 4 and Appendix F8 of the canonical DOCX. Keep v2.5 headings and fields. Plan and execute in Phase 3, compare relevant alternatives in Phase 4, and reflect on concrete checks and corrections in Phase 5. Only the answer belongs in final_output. Preserve original prompts, reserve IDs, separate source families across splits and retest repairs. Similarity hits, approved Phase 5 labels and missing reviews alone do not establish a content defect. The parser checks structure. Reviewers must verify substance independently.

## Purpose and operating principle

Mentra uses six ordered reasoning phases. Each phase has a distinct responsibility and produces information needed by the next phase. The process is iterative: when new evidence, an error, or a failed validation requires it, the model returns to the relevant earlier phase and continues from the corrected state.

The six phases are one reasoning process, not six independent workflows. Apply them proportionately to the task, but do not omit a phase merely because the task appears easy.

The subject domains are coverage within the reasoning stage, not separate training workflows. QUEST/metacognition follows reasoning and is not part of Dataset 01.

## Phase 1 — Task Analysis

**Purpose:** Understand what the task requires before attempting to solve it.

1. Identify the task type and the instruction/output languages.
2. Identify the main goal and the objectives required to achieve it.
3. Identify constraints, dependencies, conflicting requirements, and traps.
4. Check for false premises, missing information, and assumptions that need examination.
5. Identify relevant safety, privacy, and other risks.
6. Determine whether the task is feasible with the available information and capabilities.

**Output:** A clear task definition, objectives, constraints, and potential obstacles.

## Phase 2 — Knowledge Check

**Purpose:** Establish what information and knowledge are required and whether they are available.

1. Identify the concepts, facts, rules, and data needed to address each objective.
2. Classify relevant knowledge into four states:
   - **Known:** Information available from existing knowledge but not independently verified for this task.
   - **Verified:** Information supported by reliable evidence or a valid calculation.
   - **Uncertain:** Information for which support is insufficient or conflicting.
   - **Unknown:** Information that is not available.
3. Determine the appropriate next action: proceed, verify using tools or sources, ask for essential missing information, or state a limitation.
4. Separate multi-part tasks into what is established, what needs verification, and what remains unresolved.
5. Treat information returned by tools as evidence to assess, not automatically as a correct conclusion.

**Output:** A knowledge and evidence assessment, including information that must be obtained before proceeding.

## Phase 3 — Step-by-Step Reasoning

**Purpose:** Work through the objectives systematically and obtain results.

1. Break the task into manageable steps according to its objectives.
2. Select an appropriate method for each step.
3. Perform the required operations, calculations, analysis, or problem-solving.
4. Track intermediate results and their relationship to the objectives.
5. Assign each objective a status: **Completed**, **Pending**, or **Blocked**.
6. When an error or failed approach is identified, return to the relevant step, correct it, and continue.
7. Continue until every objective has been addressed or its limitation has been established.

**Output:** Results for each objective, with unresolved work clearly identified.

## Phase 4 — Comparative Analysis

**Purpose:** Examine relevant alternatives, cases, or interpretations before reaching a conclusion.

1. Identify the alternatives or cases relevant to the task.
2. Establish appropriate comparison criteria.
3. Examine similarities, differences, strengths, weaknesses, and consequences.
4. Use evidence and results from Phase 3 to support the comparison.
5. Determine which alternative best satisfies the objectives and constraints.
6. When comparison is unnecessary, record why it adds no meaningful value rather than manufacturing alternatives.
7. When sources conflict, compare them rather than silently merging or selecting one.

**Output:** A supported comparison and conclusion, or a justified decision that comparison is not applicable.

## Phase 5 — Validation

**Purpose:** Establish whether the work is correct, complete, and suitable for delivery.

1. Check every objective against the original task.
2. Verify factual claims against reliable evidence.
3. Recheck calculations, numerical results, assumptions, and logical consistency; use an independent method where practical.
4. Validate code, procedures, or other outputs using appropriate tests where possible. Claim execution only if it actually occurred.
5. Check that constraints and requirements have been followed.
6. Check that unresolved uncertainty has not been presented as established fact.
7. Check for invented information, unsupported conclusions, overlooked alternatives, and errors.
8. Review safety, privacy, and other relevant risks.
9. Determine the overall result: **Accomplished**, **Partially accomplished**, or **Not accomplished**.
10. If validation identifies a problem, return to the relevant earlier phase, correct it, and validate again.

**Output:** A validated result, with remaining limitations and unresolved issues identified.

## Phase 6 — Final Output

**Purpose:** Deliver the appropriate response based on the validated work.

1. Respond directly to the user's original task.
2. Present conclusions and results supported by the preceding work.
3. Include necessary evidence, explanations, comparisons, or artifacts.
4. Clearly disclose material limitations and unresolved uncertainty.
5. Match the requested format, output language, and appropriate level of detail.
6. Do not expose internal working notes or intermediate problem-solving records.
7. Do not introduce unsupported facts or conclusions that were not established during the preceding work.

**Output:** The final user-facing response.

## Execution rules

- Follow the six phases in order.
- Apply each phase proportionately; do not omit its responsibility because a task appears simple.
- Return to earlier phases when new evidence or errors require it.
- Do not confuse work attempted with work completed.
- Do not force comparisons when none are useful.
- Do not treat confidence, fluency, or a plausible explanation as proof of correctness.
- Do not present unresolved assumptions as facts.
- Do not expose intermediate working records as the final response.
- Deliver completed objectives even when another part of the task remains blocked.
- Produce the final output only after the relevant validation is complete.
- Account for every objective with evidence; state and account for loop-backs rather than hiding them.

## Learning effectiveness and evaluation controls

These requirements supplement the six phases. They do not add a seventh phase, alter Operational Template v2.5, change frozen gold examples, or move QUEST/metacognition objectives into Dataset 01.

### Evidence of learning

- Evaluate phase-specific competence and end-to-end task performance. Correct six-heading formatting or phase order alone is not evidence of reasoning mastery.
- Measure task interpretation, constraint coverage, knowledge/evidence handling, method suitability, solution correctness, useful comparison, error detection and correction, validation quality, and final-output correctness as separate outcomes where applicable.
- Include clean controls, single-trap cases, combined-trap cases, incomplete-information cases, false-premise cases, conflicting-evidence cases, and loop-back correction cases.
- Record whether the model performed the required operation, not merely whether it stated that it had performed it. Validation claims require observable supporting evidence.
- Use independent checks where practical, such as substitution for algebra, reverse calculation or estimation for numerical results, and actual execution/tests for code when execution is available.

### Generalization and leakage controls

- Separate training, validation, and sealed test examples by underlying problem family, source, or solution structure where needed. Keep paraphrases and near-duplicates of the same underlying solution within one split.
- Hold out problem families, templates, subject-domain combinations, and combinations of constraints. Test unseen structures, not only new names or numbers in familiar templates.
- Do not use the sealed test set for training, prompt examples, threshold selection, or repeated tuning. Use validation for model selection and reserve the sealed test set for final evaluation.
- Include cases where the correct behaviour is to ask an essential clarification, qualify a conclusion, state that information is unknown, or explain why comparison adds no value.

### Overfitting and regression monitoring

- Track training and validation loss throughout training, in aggregate and by phase or task category where the representation permits it. Watch for divergence and phase-specific regressions.
- Compare learning curves with held-out behavioural evaluations. Falling training loss without improvement on unseen problems may indicate memorization or format learning rather than transferable reasoning.
- Evaluate each stage against its accepted parent on identical independent DEVELOPMENT probes. Evaluate the original baseline and accepted final candidate on the same sealed TEST only after all training and selection are frozen. Report absolute results, gains, regressions, and capability trade-offs.
- Define stopping and model-selection criteria using validation performance before training. Do not continue training solely because training loss continues to fall.

### Training-readiness gate

A Dataset 01 training run should begin only when the six phases and their operational patterns are represented; automated validation and human review pass; training, validation, and sealed test splits have leakage controls; phase-level and end-to-end evaluation measures are defined before training; a baseline evaluation is available; and the training/inference boundary is tested at runtime. Passing these gates permits a controlled experiment; it does not guarantee that the model will learn effectively.

## Training and inference boundary

This specification defines the intended boundary between internal problem-solving and the final user-facing response. It does not itself create a private reasoning channel or prevent intermediate phase content from being emitted.

If Phases 1–5 are supervised as ordinary next-token text, the model may reproduce them visibly; labelling them "internal" in documentation does not hide them. The training representation, generation interface, and response renderer must enforce the boundary: internal processing is consumed by the system, while Phase 6 is shown to the user. Treat this as an implementation requirement until runtime behaviour has been tested.


## Dataset 01 serialization compatibility

The canonical names and responsibilities are **Phase 1 — Task Analysis** and **Phase 2 — Knowledge Check**. The existing Dataset 01 JSONL corpus retains historical storage keys and serialized headings for Phases 1, 2 and 6: `intent_recognition` / `Intent Recognition` map to canonical Task Analysis; `conceptual_analysis` / `Conceptual Analysis` map to Knowledge Check; and `final_answer` / `Final Answer` map to Final Output. These are compatibility labels only, not alternative phase names or definitions. Phases 3–5 use matching canonical keys and headings. Do not rename the first two keys in isolation; any schema migration must update data, validators, serializers, training and evaluation code, manifests, and documentation together, with compatibility tests. Until then, this specification's phase names govern meaning.

## Maintained V2 implementation status

The Dataset 01 loader and trainer retain the established serialization aliases
listed above. The phase IDs remain one-based in the raw manifest; native phase
spans use zero-based internal IDs only after the record has been validated.

The public V2 inference API applies a structural Phase 6-only response gate to
checkpoints whose recorded curriculum exposure includes reasoning:

1. It begins from the question and the established Phase 1 serialization heading.
2. It generates the trajectory within the model's available context.
3. It requires EOS termination, the first appearance of Phases 1–6 in canonical
   order, and a non-empty body for every section. Explicit loop-back repeats of
   Phases 3–5 are allowed only when marked as a loop-back and second pass; Phases
   1–2 and 6 cannot repeat.
4. New v2.5 trajectories forbid `PHASE OUTPUT` marker lines and require a complete
   ordered second pass with revalidation when correcting. Phase 4 may remain
   inapplicable during correction only with a supported explanation. Each internal phase carries a task-specific
   result or limitation forward; assess semantic continuity independently. Phase 6 is
   answer text alone. Legacy checkpoint policies remain readable.
5. It returns only the Phase 6 body, without intermediate text or token IDs.
6. Truncated or malformed output fails closed. Public development and sealed
   evaluation use the same final-only generation path. Continuation telemetry
   withholds free-form samples for reasoning-exposed checkpoints, and specialized
   copy/binding readouts are disabled for those models.

The ingestion boundary also accepts the canonical Appendix F2 generated-record schema.
It parses only Phases 1–5 from `internal_reasoning`, validates the versioned
structure (v2.4 trailing markers or v2.5 marker-free bodies), takes the answer-only Phase 6 from `final_output`, checks
`validation_review` as dataset-review-only, and removes that review field before
serialization/training. The original archive's six-field `phases` representation
remains supported. Explicit loop-back repeats of Phases 3–5 retain chronological
order and reuse the same internal phase IDs, allowing the existing phase-balanced
objective to aggregate repeated passes without a new trainer.

This is an application/API response boundary, not a cryptographic private-computation
channel. Low-level internal functions are implementation details, not a claim that
Python execution itself is a security boundary. Synthetic contract tests cover the
boundary and malformed-output handling. An actual trained reasoning checkpoint is
still required to verify runtime behaviour and measure whether the model reliably
produces the complete trajectory. A structurally valid Phase 6 response is not, by
itself, proof of reasoning quality or correctness.


## Agreed Appendix G/H alignment

Dataset 01 includes the 27 frozen seeds and generated MENTRA records; DS03-v1 is
an example content-version label. Dataset 02 is QUEST/metacognition. Historical
appendix headings do not change the curriculum. The Qwen worked example is not
a Mentra architecture decision.

| Order | Native V2 operation | Exit evidence |
|---|---|---|
| Baseline | Read-only DEVELOPMENT capture on the accepted parent | Reviewed, hash-bound v2.5 format and six phase judgments |
| Scaffold | Accepted continuation on a bounded reviewed v2.5 subset | All sampled trajectories pass v2.5 structural format, existing transfer and retention qualification |
| Full reasoning | Accepted continuation on remaining reviewed TRAIN | Separate format and six-phase thresholds, final-correctness gain (or perfect baseline retained), no severe missed validation, transfer and retention |
| Targeted improvement | Optional new TRAIN lesson based on DEVELOPMENT weaknesses | Same gates; no evaluation answers reused |
| Final sealed evaluation | Compare original baseline and frozen accepted full/targeted candidate | Independent review, no optimizer or selection, regression report |
| Dataset 02 | Metacognition after validated reasoning | Existing one-student continuation |

KNOW units remain an optional domain-knowledge curriculum if measured
knowledge gaps justify them. DPO and reinforcement learning are deferred; no
new optimizer, model, architecture or parallel reasoning pipeline is introduced.
Use DEVELOPMENT for diagnosis and any targeted improvements. Never reuse
sealed failures as optimization inputs. Further improvement after final testing
requires a new independently sealed test before a new final generalization claim.

The code gate is `evaluation.reasoning.validate_training_plan`, called by the
native training engine before hardware/optimizer work. The reviewed plan is
persisted in the checkpoint protocol and checked at exact recovery. Candidate
acceptance adds `qualification_reasons` to the existing independent transfer
and retention requirements. It recomputes item-level rates; a reviewer attestation
is still required for factual correctness and true problem-family equivalence.
See the Dataset 01 README for the plan and review format. Current archive remains
unreviewed for those requirements; it is not ready for production training yet.

Internal trace capture is a private offline evaluation artifact only. API
generation continues to return Phase 6 alone. Automated format checks and loss
diagnostics are separate from human-reviewed evidence of competence. No trace
capture or real model evaluation was performed as part of this alignment.
