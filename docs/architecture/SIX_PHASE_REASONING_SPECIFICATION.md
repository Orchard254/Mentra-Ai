# Mentra — Six-Phase Reasoning Specification

**Status:** Canonical reasoning specification  
**Curriculum stage:** Dataset 01 — reasoning  
**Sequence:** letters → sentences → stories → paragraphs → reasoning → metacognition

## Purpose and operating principle

Mentra uses six ordered reasoning phases. Each phase has a distinct responsibility and produces information needed by the next phase. The process is iterative: when new evidence, an error, or a failed validation requires it, the model returns to the relevant earlier phase and continues from the corrected state.

The six phases are one reasoning process, not six independent workflows. Apply them proportionately to the task, but do not omit a phase simply because the task appears easy.

The subject domains are coverage within the reasoning stage, not separate training workflows. QUEST/metacognition follows reasoning and is not part of Dataset 01.

## Phase 1 — Task Analysis

**Purpose:** Understand what the task requires before attempting to solve it.

1. Identify the task type: question, explanation, calculation, comparison, writing, coding, planning, or personal support.
2. Identify the main goal and the objectives required to achieve it.
3. Identify constraints, dependencies, and conflicting requirements.
4. Check whether the request contains false premises, missing information, or assumptions that need examination.
5. Identify relevant safety, privacy, and other risks.
6. Determine whether the task is feasible with the available information and capabilities.

**Output:** A clear task definition, objectives, constraints, and potential obstacles.

## Phase 2 — Knowledge Check

**Purpose:** Establish what information and knowledge are required and whether they are available.

1. Identify the concepts, facts, rules, and data needed to address each objective.
2. Classify relevant knowledge into four states:
   - **Known:** Information available from existing knowledge but not independently verified for this task.
   - **Verified:** Information supported by reliable evidence or a valid calculation.
   - **Uncertain:** Information for which confidence is insufficient.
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
5. Assign each objective a status:
   - **Completed:** The required work has been performed.
   - **Pending:** More work is required.
   - **Blocked:** Progress depends on unavailable information or capabilities.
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

**Output:** A supported comparison and conclusion, or a justified decision that comparison is not applicable.

## Phase 5 — Validation

**Purpose:** Establish whether the work is correct, complete, and suitable for delivery.

1. Check every objective against the original task.
2. Verify factual claims against reliable evidence.
3. Recheck calculations, numerical results, assumptions, and logical consistency.
4. Validate code, procedures, or other outputs using appropriate tests where possible.
5. Check that constraints and requirements have been followed.
6. Check that no unresolved uncertainty has been presented as established fact.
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
5. Match the requested format and appropriate level of detail.
6. Do not expose internal working notes or intermediate problem-solving records.
7. Do not introduce unsupported facts or conclusions that were not established during the preceding work.

**Output:** The final user-facing response.

## Execution rules

- Follow the six phases in order.
- Do not skip a phase merely because a task appears simple; apply the phase proportionately.
- Return to earlier phases when new evidence or errors require it.
- Do not confuse work attempted with work completed.
- Do not force comparisons when none are useful.
- Do not treat confidence as proof of correctness.
- Do not present unresolved assumptions as facts.
- Do not expose intermediate working records as the final response.
- Deliver completed objectives even when another part of the task remains blocked.
- Produce the final output only after the relevant validation is complete.

## Training and inference boundary

This specification defines the intended boundary between internal problem-solving and the final user-facing response. It does not itself create a private reasoning channel or prevent intermediate phase content from being emitted.

If Phases 1–5 are supervised as ordinary next-token text, the model may reproduce them visibly; labelling them “internal” in documentation does not hide them.

The maintained V2 inference API now applies an application-level output gate for checkpoints whose recorded curriculum exposure includes reasoning:

1. The public generator supplies the question and canonical Phase 1 prefix.
2. The decoder produces the complete six-phase trajectory internally, bounded by the remaining model context.
3. The output gate requires EOS termination, all six canonical phase headings in the correct order, and a non-empty body for every phase.
4. The API returns only the Phase 6 body. It does not return intermediate text or token IDs.
5. Truncated or malformed trajectories fail closed; no partial response is returned.
6. Development/sealed evaluation reports use the same Phase 6-only generation path. Continuation telemetry withholds free-form samples for reasoning-exposed checkpoints.

This is a structural application/API boundary. It is not a cryptographic private-computation mechanism, does not prove that the internal computation is correct, and cannot guarantee that Phase 6 itself is a good answer. Contract tests cover the gate with controlled synthetic model outputs; runtime behavior must still be measured with an actual trained reasoning checkpoint.
