# Prepared comparison scaffolds (no third training attempt)

Owner approved preparation after review #63. Data preparation excludes every
length-three operand used in earlier COPY and SAME train/validation/exam splits,
plus1184 reconstructed public diagnostic prompts. 2056 strings excluded;2040
eligible. Reserved operand pools:1024train,256validation,256confirmation.
Pools are disjoint; therefore reverse pairs cannot bridge those new splits.
No reserved operand occurred in supplied historical files, including prior exams.

Prepared POS1/POS2/POS3 and SAME rows:512teaching,128validation,128confirmation
per operation. Both classes balanced. SAME negatives equally cover first, middle,
last and all-position differences. Partners chosen randomly among eligible
partners. Pool per-position frequencies and split hashes are in preparation-audit.
No raw reserved confirmation operands/answers are committed. Source generation
is public and local; this is not independently authored or externally sealed.

Finite prerequisites are exhaustive256single-symbol SAME and8ALL combinations.
They require balanced future sampling and are reproduction diagnostics, not
unseen-rule exams. See agents/tasks/COMPARISON_SCAFFOLD.md for review requirements.
Future training budget/control protocol remains to be frozen by independent review.

Executed:53tests passed; new-data-module Ruff passed; package build passed.
Refactored public_groups() returns exactly the1184 prior diagnostic prompts/labels
verified against the captured historical file. No diagnostic model was rerun,
no optimizer was constructed and no third teaching attempt occurred.

Preparation command:
    .venv/bin/python research/comparison-scaffold/prepare.py
Requires all original local run JSONL files. Missing historical files fail closed;
existing reserved output refuses overwrite. The caller must supply complete history;
this function does not certify completeness of an arbitrary caller-provided list.
The execution audit records the explicit28historical source hashes.

Rollback: revert preparation code; retain all earlier checkpoints and failure
records. Independent review is pending; no Academy promotion/efficiency claim.
