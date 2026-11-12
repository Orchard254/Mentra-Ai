# ADR 0006 — Relational operations before human language

- **Status:** Adopted owner curriculum direction (2026-11-12); all implemented P1 behavior remains research-only until a trusted promotion system exists
- **Updates:** ADR 0005's post-copy sequence (which placed repetition/alternation immediately after copying)
- **Authority:** [Mentra Academy](../../product/LEARNING_CONTRACT.md)

## Reason for change

The owner identified that the student's goal is not to memorize a written alphabet or command words. It must gradually discover **identity, difference, order, combination and transformations**, before we require it to decode English questions. The 132,864-parameter case-identification failure (a constant "uppercase" answer, 0/20 public diagnostic) showed why conventional classroom labels cannot be presumed at initialization. The recent P0 raw copy-calibration achieved 26/26 public diagnostic repetition continuations, but a trivial copy-last-byte program would also achieve 26/26: a useful engineering result, **not** demonstrated rule learning.

## Decision

Teach in ordered prerequisites:

1. **K0.P0: raw symbol copying/continuation.** No command words required. Copy-only calibration, not a novel-rule claim.
2. **K0.P1: equality and difference.** Worked examples teach a compact input convention: 'a|a=' has target '1'; 'a|b=' has target '0'. The digits are distinct *taught labels*, not prior mathematical knowledge. Test changed pairs and symbols absent from the P1 lesson; compare constant-output baselines, class-balanced accuracy, genuine native argmax and retained P0 skill. P0 has previously exposed the full alphabet, so these are **new to P1**, not never-seen model bytes.
3. **K0.P2: ordered JOIN.** Explicitly teach that an operation concatenates input symbols and changes with order, using novel operands and reversed order controls.
4. **K0.P3: REVERSE and REPEAT.** Teach each notation and compare counterexamples where copying the last symbol fails.
5. **K0.P4: fictional symbolic properties and relations.** Use a closed synthetic world with independently explained notation; do not assume English grammar, grounded meaning or vision.
6. **K0.A0 → K0.A1 → K0.A2: English alphabet order, its 26-member size and only then uppercase/lowercase mapping**. Teach numeral conventions before asking for a numeric cardinality response.
7. **K1: syllables/words and increasingly natural language**, taught using accepted earlier representations and the same student weights. Later human-language question templates only come after their words and syntax are introduced.

A command token such as 'COPY', 'JOIN', 'SAME' or 'REVERSE' is itself a symbol to be taught. The first P0 examples therefore do not rely on English instructions; P1 uses a minimal notation inferred from balanced labeled demonstrations, not an assumed understanding of the word SAME.

## Scientific test and control requirements

- **Never claim copying proves general relationship understanding**. P1 uses trained same/other target decisions, not multi-byte English response tokens. Report exact 0/1 outputs and recalls separately.
- **Holdout type is explicit**: new ordered pairings from training symbols vs letter identities withheld from the P1 training split. This is not genuinely unseen symbol vocabulary to the P0-trained student. Completely new input bytes would require a distinct generalization test and may be unsupported by random learned embeddings.
- **No majority or positional shortcuts**: balance P1 train and public validation classes; report per-class recall, balanced accuracy, constant-zero baseline, separate cohort metrics. The public diagnostic includes 16 extra novel negative pairings, so **raw total accuracy alone is particularly misleading**.
- **Same evolving neural weights**: research P1 loads a saved K0.P0 candidate and records its SHA; it is not initialized afresh. Before/after P0 retention is measured. A matched scratch run can be added as a separate scientific control, not the production student.
- **Protected mastery remains unimplemented**: P0 is an unaccepted candidate. Thus P1 can execute only with a conspicuous '--research-only' opt-in and its child remains unaccepted. None of P2+ may run or graduate without accepted prerequisite checkpoint and independent sealed examination.
- **Existing English alphabet dataset remains available** for later-stage benchmarks, never silently treated as mastered prerequisite information.

## Result scope

This ADR specifies instructional design and initial P1 research instrumentation, not evidence that P1 learned equality. Future changes need actual execution logs, source SHA, native checkpoint lineage, heldout results, retention and independent review. Reject claims from a falling loss or full-training-example memorization alone.
