# ADR0011 — Explicit answer spans and blank prerequisite before grammar

2026-11-15, owner E-BLANK-001 priority / issue172. G01/G02 development engineering,
not automatic Academy graduation. Depends on devicePR171; no model architecture,
frozen4096BPE, locked AdamW, accepted parent or historical evidence change.

Keep default native next-token training. Add explicit `answer-only` supervision:
only separately encoded leading-space+correct-answer+EOS targets get loss;
question, hint, previous-error and teacher prose tokens are masked PAD0. Shift once.
The sparse-label sampler selects nonzero target positions, not context prefixes.
An explicit label budget is separate from padded context length. Report context
work separately; equal answer labels do not equal input-token compute. New masked
lessons require existing student weights; no new canonical initialization.

B0 response readiness → B1 supplied replacement → B2 requested answer mode. A
preregistered step schedule selects level-tagged TRAIN windows. Stop at stage
boundaries to grade only TRAIN prerequisites. Exact same-run recovery preserves
optimizer/RNG/schedule and initial accepted weight hash. All three trained arms
stop at the same failed-prerequisite boundary; no adaptive heldout remediation.
Only after both teaching arms pass may the next stage run. B3 choice/grammar is
separately deferred, never inferred from loss or exposure grade.

Teacher-side literal replacement verifies original source answers and marker
position. It does not answer for the model. Standalone generation remains native
and cannot call a teacher/reconstruction function. Diagnose actual TRAIN mistakes
(empty, heading, wrong answer mode, different observed replacement, wrong observed
order, unmatched text); none alone establishes grammatical misunderstanding.
Explanation contexts refer only to verified accepted-parent TRAIN observations,
are hashed before updates, and receive no direct answer loss themselves.

Compare untouched accepted parent, demonstrations, verified-mistake explanations
and equal-step/label unrelated native control. All start at identical accepted
weights, preserve floor15%previous-source rehearsal, use identical step/LR schedule
and never select an arm using heldout scores. Only the preregistered explanatory
arm is eligible for final acceptance. Require category-complete fresh exact-answer
mastery, format, improvement/control margin, original native train+DEV loss gates
and declared old-stage behavioral retention; otherwise reject with immutable
artifacts. Tests/source correctness do not establish blank competence. Case/punctuation
are exact after trimming outer whitespace, and every raw response/tokenID remains.

Specific TRAIN/exam sources, actual initial observations and thresholds belong in
a separate protocol PR published before heldout scoring. Prevent overlap of full
prompts/answers, task source/template families, frames and replacement text; shared
literal ___ and operation syntax are intrinsic, not evidence of full independence.
Disclose novelty relative to the task bank versus prior language exposure. This
public preregistered experiment is not independently sealed certification. Existing
PR168/169 records are not automatically ingested. No examination-driven retries,
weight overwrite, paid compute, hosted-CI claim or self-merge. After a second distinct
complete failure record a design review before further attempts; retain all gains
and negative research evidence.
