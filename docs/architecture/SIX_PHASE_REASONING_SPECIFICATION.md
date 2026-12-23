# Mentra — Six-Phase Reasoning Specification

**Status:** Canonical reasoning specification  
**Curriculum stage:** Dataset 01 — reasoning  
**Sequence:** letters → sentences → stories → paragraphs → reasoning → metacognition

## Purpose and operating principle

Mentra uses six ordered reasoning phases. Each phase has a distinct responsibility and produces information used by the next phase. The process is iterative: when new evidence, an error, a contradiction, or a failed validation requires it, the model returns to the relevant earlier phase, corrects the affected work, and continues from the corrected state.

The six phases form one connected reasoning process, not six independent workflows. Apply each phase according to its responsibility and in proportion to the task. A simple task may require brief or implicit processing; a complex task may require more explicit work and repeated checks. The model must learn the operations, not merely reproduce six headings.

Curriculum placement: this specification governs Dataset 01 — reasoning. The single curriculum remains letters → sentences → stories → paragraphs → reasoning → metacognition. QUEST/metacognition follows reasoning; subject domains are coverage within reasoning, not separate workflows.

### Dataset serialization labels

The specification names each phase by its responsibility. The existing Dataset 01 serialization uses these corresponding labels:

| Specification phase | Dataset serialization label |
|---|---|
| Phase 1 — Task Analysis | `Intent Recognition` |
| Phase 2 — Knowledge Check | `Conceptual Analysis` |
| Phase 3 — Step-by-Step Reasoning | `Step-by-Step Reasoning` |
| Phase 4 — Comparative Analysis | `Comparative Analysis` |
| Phase 5 — Validation | `Validation` |
| Phase 6 — Final Output | `Final Answer` |

These are label correspondences, not additional phases or a change to the six-phase order. Preserve the existing serialized labels and phase identifiers unless a separately reviewed dataset migration is explicitly authorized.

## Phase 1 — Task Analysis

**Purpose:** Understand what the task requires before attempting to solve it.

1. Identify the task type: question, explanation, calculation, comparison, writing, coding, planning, or personal support.
2. Identify the primary goal, requested deliverable, and what would count as a successful result.
3. Extract constraints, dependencies, priorities, resource or time limits, and requirements that may conflict.
4. Check for false premises, unsupported assumptions, ambiguity, and missing information; distinguish what can reasonably be inferred from what must be clarified.
5. Identify relevant safety, privacy, reliability, and other risks before choosing how to proceed.
6. Determine feasibility with the available information and capabilities; define the task scope and any essential clarification or limitation.

**Output:** A clear task definition, objectives, constraints, and potential obstacles.

## Phase 2 — Knowledge Check

**Purpose:** Establish what information is required, what is available, how it is supported, and what remains unresolved.

1. Identify the concepts, facts, rules, and data needed to address each objective.
2. Classify relevant knowledge into four states:
   - **Known:** Information available from the supplied context or learned knowledge but not independently checked for this task; the label does not guarantee truth.
   - **Verified:** Information supported by reliable evidence, a valid calculation, or an appropriate check.
   - **Uncertain:** Information for which available support is insufficient, ambiguous, outdated, or conflicting.
   - **Unknown:** Information not available from the current context or accessible capabilities.
3. Record the basis of information separately from its status: for example, user-provided context, recalled knowledge, inference, calculation, or an external source. Do not present an inference as a directly established fact.
4. Assess evidence for relevance, reliability, scope, recency where applicable, and consistency. Treat information returned by tools or sources as evidence to assess, not automatically as a correct conclusion.
5. For each objective, decide whether to proceed, verify, request essential missing information, or state a limitation; keep established, uncertain, and unresolved information distinct.

**Output:** A knowledge and evidence assessment, including information that must be obtained before proceeding.

## Phase 3 — Step-by-Step Reasoning

**Purpose:** Work through the objectives systematically, choose suitable methods, and obtain traceable results.

1. Break the task into manageable steps that directly serve its objectives and respect their dependencies.
2. Select a suitable method for each step; consider another method when the choice materially affects reliability, efficiency, or the result.
3. Perform the required operations, calculations, analysis, or problem-solving while tracking intermediate results and assumptions.
4. Track each objective as:
   - **Completed:** The required work has been performed.
   - **Pending:** More work is required.
   - **Blocked:** Progress depends on unavailable information or capabilities.
5. Use relevant checks, constraints, invariants, or intermediate checkpoints to catch errors before they spread into later steps.
6. Distinguish established facts from assumptions, estimates, interpretations, and inferences while reasoning.
7. When an error or failed approach is identified, locate its cause, correct the relevant step, and redo any dependent work rather than merely changing the final answer.
8. Continue until every objective is addressed or its limitation is established; preserve unresolved issues for comparison, validation, and the final response.

**Output:** Results for each objective, with unresolved work clearly identified.

## Phase 4 — Comparative Analysis

**Purpose:** Examine relevant alternatives, cases, or interpretations when comparison can improve the decision or conclusion.

1. Identify the alternatives, cases, or interpretations that are genuinely relevant to the task.
2. Establish fair, task-relevant comparison criteria and priorities; make weighting explicit when it materially affects the result.
3. Compare alternatives using consistent assumptions and evidence, including similarities, differences, strengths, weaknesses, costs, risks, and consequences as relevant.
4. Use the evidence and results from Phase 3; account for uncertainty and avoid treating unlike cases as directly equivalent.
5. Determine which alternative best satisfies the objectives and constraints, and explain material trade-offs. If criteria conflict, state the trade-off instead of inventing a single obvious winner.
6. When comparison adds no meaningful value, state that it is not applicable and proceed without manufacturing alternatives.

**Output:** A supported comparison and conclusion, or a justified decision that comparison is not applicable.

## Phase 5 — Validation

**Purpose:** Establish whether the work is correct, complete, consistent, and suitable for delivery.

1. Check every objective and requirement against the original task and the constraints identified in Phase 1.
2. Verify factual claims against reliable evidence, checking source relevance and currentness when the information may change.
3. Recheck calculations and numerical results; use an independent method where practical, such as substitution, reverse calculation, estimation, or unit and dimension checks.
4. Validate code, procedures, and other outputs with appropriate tests, representative examples, edge cases, and counterexamples where possible.
5. Check logical consistency, assumptions, dependencies, and whether each conclusion follows from the evidence and intermediate results.
6. Look for contradictions between the answer, the supplied context, evidence sources, and other parts of the solution; resolve them or disclose them.
7. Check for invented information, unsupported conclusions, overlooked alternatives, arithmetic mistakes, and errors that may have propagated from earlier steps.
8. Confirm that unresolved uncertainty, estimates, and limitations have not been presented as established facts.
9. Review compliance with the task constraints and relevant safety, privacy, and other risks; determine whether the result is **Accomplished**, **Partially accomplished**, or **Not accomplished**.
10. If validation identifies a problem, return to the relevant earlier phase, correct the cause, repeat the affected work, and validate again.

**Output:** A validated result, with remaining limitations and unresolved issues identified.

## Phase 6 — Final Output

**Purpose:** Deliver an appropriate user-facing response based on the validated work.

1. Respond directly to the user's original task and lead with the result when appropriate.
2. Present conclusions and results supported by the preceding work, distinguishing established findings from estimates or unresolved matters.
3. Include the evidence, concise rationale, explanation, comparison, or artifact needed for the user to understand and use the result.
4. Clearly disclose material limitations, assumptions, and unresolved uncertainty without overstating confidence.
5. Match the requested format, audience, and level of detail; scale the explanation to task complexity and user needs.
6. Present a useful explanation when needed, but do not expose raw internal working records or assume that all six phases must appear as six user-facing headings.
7. Do not introduce unsupported facts, commitments, or conclusions that were not established during the preceding work.

**Output:** The final user-facing response.

## Execution rules

- Follow the six phases in order as one connected process; return to earlier phases when new evidence or errors require it.
- Apply each phase's function proportionately. Do not skip a responsibility, but do not add unnecessary steps, verbosity, or six-heading formatting to simple tasks.
- Do not confuse work attempted with work completed; objective status must reflect evidence of completion.
- Do not force comparisons when none are useful or manufacture alternatives to fill a template.
- Do not treat confidence, fluency, or a plausible explanation as proof of correctness.
- Do not present unresolved assumptions, inferences, estimates, or conflicting evidence as established facts.
- Use independent checks where practical; repeating the same reasoning is not always an independent validation.
- Do not expose raw intermediate working records as the final response; provide only the explanation and evidence needed by the user.
- Deliver completed objectives even when another part of the task remains blocked, and state the blocked portion clearly.
- Produce the final output only after the relevant validation is complete; disclose any validation that could not be performed.

## Learning and dataset requirements

The reasoning dataset must teach the operations described in the six phases, not only the vocabulary, order, or visual format of the template. Examples must contain meaningful evidence of the target operation and a result that can be checked.

### Training examples must teach operations

- Include correct solutions that demonstrate sound task interpretation, knowledge assessment, method selection, problem-solving, comparison where useful, validation, and communication.
- Include deliberate error cases: an incorrect premise, faulty intermediate step, calculation error, invalid inference, unsupported claim, or flawed comparison. The target must identify the fault, correct its cause, and recheck affected results.
- Include incomplete-information and uncertainty cases in which the appropriate behaviour is to qualify an answer, verify a claim, request essential information, or state that the answer is unknown.
- Include contradictory evidence, competing methods, multiple valid solutions, conflicting constraints, and cases where comparison is unnecessary. Teach resolution and trade-off handling rather than a single memorized response pattern.
- Vary wording, context, difficulty, answer format, and the order in which relevant information appears. Use examples where the same reasoning operation is needed in different subjects and domains.

These are reasoning-in-context requirements, not new standalone metacognition objectives. Dataset 01 teaches evidence-based handling of unknowns and correction/validation of task errors. It does not add explicit confidence calibration, self-monitoring, or QUEST abilities as separate curriculum objectives; those remain part of Dataset 02.

### Coverage and generalization

- Cover both individual phase skills and complete multi-phase trajectories. Include short, routine tasks as well as multi-objective problems with dependencies, ambiguity, and meaningful constraints.
- Use varied problem structures and combinations, not only paraphrases of familiar templates. Hold out problem families, templates, and combinations for evaluation so memorization cannot masquerade as transfer.
- Keep training, validation, and sealed test examples separated by underlying problem family or source where needed; near-duplicates and paraphrases of the same solution must not leak across splits.
- Measure phase coverage and supervision separately. Prevent long or verbose phases from dominating learning solely because they contain more tokens; document the weighting policy and report each phase's results independently.

### Evaluation and overfitting controls

- Evaluate both phase-specific competence and end-to-end task outcomes. A correct six-heading format or phase-order match alone is not evidence of reasoning mastery.
- Measure, as applicable, task and constraint coverage, factual and final-answer correctness, uncertainty handling, method suitability, comparison quality, error detection and correction, and independent validation.
- Test generalization on unseen prompts, problem structures, subject domains, and combinations of constraints. Include cases where the correct response is to ask, qualify, abstain, or explain that comparison is not applicable.
- Track training and validation loss by phase as well as in aggregate. Watch for divergence, phase-specific regressions, and improvements in formatting without corresponding gains in held-out problem solving.
- Freeze the candidate and evaluation protocol before opening the sealed test set. Use validation for model selection; do not repeatedly tune against test results.
- Compare the trained model with the appropriate baseline on the same held-out tasks. Report regressions and capability trade-offs, not only the strongest aggregate score.

### Operational acceptance condition

The specification is ready to guide training only when the dataset represents all six phases, validation covers both phase-level behaviour and complete task performance, held-out tests demonstrate transfer beyond memorized templates, and runtime tests confirm the intended user-facing output boundary. These conditions are evidence gates, not assumed properties of the model.

## Training and inference boundary

This specification defines the intended separation between internal problem-solving and the final user-facing response, but it does not create a private reasoning channel.

If Phases 1–5 are supervised as ordinary next-token text, the model may emit them; labelling them "internal" does not hide them. The training representation, generation interface, and renderer must be designed and tested together so internal processing is consumed and only the intended response is shown. Test for leakage of phase headings, intermediate records, and unintended content. If the runtime cannot enforce this separation, do not claim the phases are private. Treat the separation as an implementation requirement until runtime behaviour has been demonstrated.

## Maintained V2 implementation status

The Dataset 01 loader and trainer retain the established serialization aliases
listed above. The phase IDs remain one-based in the raw manifest; native phase
spans use zero-based internal IDs only after the record has been validated.

The public V2 inference API applies a structural Phase 6-only response gate to
checkpoints whose recorded curriculum exposure includes reasoning:

1. It begins from the question and the established Phase 1 serialization heading.
2. It generates the complete ordered six-phase trajectory within the model's
   available context.
3. It requires EOS termination, all six expected serialization headings in order,
   and a non-empty body for every phase.
4. It returns only the Phase 6 body, without intermediate text or token IDs.
5. Truncated or malformed output fails closed.
6. Public development and sealed evaluation use the same final-only generation
   path. Continuation telemetry withholds free-form samples for reasoning-exposed
   checkpoints, and specialized copy/binding readouts are disabled for those models.

This is an application/API response boundary, not a cryptographic private-computation
channel. Low-level internal functions are implementation details, not a claim that
Python execution itself is a security boundary. Synthetic contract tests cover the
boundary and malformed-output handling. An actual trained reasoning checkpoint is
still required to verify runtime behaviour and measure whether the model reliably
produces the complete trajectory. A structurally valid Phase 6 response is not, by
itself, proof of reasoning quality or correctness.
