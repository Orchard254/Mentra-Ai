# ADR 0005 — Start at the student's demonstrated representational level

- **Status:** Accepted owner direction (2026-11-12); engineering implementation must still pass tests
- **Supersedes:** The implication in ADR 0004 and early K0 work that letter-case/English-word question answering belongs in the very first lesson
- **Authority:** [Mentra Academy learning contract](../../product/LEARNING_CONTRACT.md)

## Context and falsifying evidence

Owner directive: **Explain how to identify a pattern starting at the student's current level, not at the teacher's assumed knowledge**. A randomly initialized byte-token Transformer can encode bytes, but that is not evidence it knows English, the alphabet, letter case, counting, or what a question requests. We previously started with English prompts such as "Is A uppercase or lowercase?" and generated full "uppercase"/"lowercase" answers before teaching alphabet length and order.

The actual single-skill run used 52 teaching examples, 600 steps and 132,864 parameters. A public diagnostic scored **0/20**. A later verified checkpoint probe found **26/52** familiar answers correct only because the model said "uppercase" for all 52, **0/20** public validation (unterminated repeated symbols), and **0/20** diagnostic ("uuuu" for all). Those tests passed engineering checks but contradicted semantic learning. Decreasing teacher-forced loss is not sufficient evidence. The previously merged 495 JSONL K0 English exercises are preserved as research/development examples, **not** as the starting classroom material.

## Decision: explicit layered prerequisites

1. **K0.P0 — observable raw symbol continuation:** teach the native student to reproduce a next symbol from raw repeated-glyph examples, without assumed English, count words or text labels. This is an interface/echo calibration, **not** learned abstract pattern discovery; compare to a copy-last-symbol baseline.
2. **K0.P1 — recognize relationships:** train and test varied repetition and alternation with unseen operands and lengths, including noncopying controls. This is the first candidate for general *pattern* learning and requires P0 accepted evidence.
3. **K0.P2A — alphabet inventory and order:** introduce the ordered a through z written symbols using non-linguistic examples and newly verified relations. Test changed spans, neighbors and order without trusting recited text.
4. **K0.P2B — alphabet cardinality:** explicitly teach that the written inventory contains **26** elements; establish the numeral/notational representation before requesting a numeric answer. Recalling "26" does not alone prove general counting.
5. **K0.P3 — uppercase/lowercase patterns:** only then teach paired symbol forms and a case distinction. Do not assume an unknown student already understands "capital", "uppercase", or English question phrasing.
6. **K1 and beyond:** teach operation meanings (including + as ordered concatenation) after symbols, formats and prerequisite patterns are mastered; continue one accepted neural checkpoint lineage and recheck retention.

## Machine enforcement and scope

- The source-of-truth stage list is datasets/academy/foundation/lessons.json; src/mentra/curriculum/planner.py validates exact progression and rejects unsupported stages. At this stage **only P0 has a runnable candidate trainer**. No protected exam/acceptance engine exists, so later stages remain blocked rather than taking unverified "mastered" flags.
- New academy-foundation-train and academy-foundation-evaluate use raw-symbol supervised next-byte continuation, native neural weights and explicit data hashes. No English instruction appears in the data. Checkpoints are academy.accepted = false. A held-out public diagnostic is development feedback, never a graduation gate.
- The older academy-train path now fails closed unless explicitly passed --research-only; this is for reproducible negative-control experiments and cannot promote a checkpoint.
- Architecture adds an active curriculum planner with a focused unit gate, and a separate training/foundation.py for the first native novice task. No change to the original Transformer/tokenizer or the legacy exact-corpus resume.
- Every future lesson/PR must document **what the model can already read**, how the next operation is demonstrated, the difference between copying and learning a rule, independent transfer/control tests, and an accepted-prerequisite lineage. Tests reject a skipped stage or case-before-order plan.

## Limitations and nonclaims

P0 is deliberately easy; a last-token copying strategy can score 100%, so high P0 accuracy is **not** scientific evidence of discovered patterns or symbol meaning. P1 needs contrasting patterns and a credible copy baseline. Full native tests, sealed exams, accepted-checkpoint promotion, same-weight transitions and true abstraction remain separate follow-ups. The reported early K0 failures are preserved; documentation and added gates are not proof that the student has learned.
