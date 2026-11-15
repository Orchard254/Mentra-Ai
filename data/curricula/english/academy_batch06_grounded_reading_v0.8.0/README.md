# Academy Batch 06 (v0.8.0) — Original narrative comprehension and sequencing

**Purpose:** prepare *later-stage* reading comprehension without interfering with Sol's already-preregistered E-BLANK-001 study (PR #175). This is not prerequisite graduation or evidence Mentra has learned these skills.

## Contents

- **12 original stories**, 9 TRAIN and 3 DEVELOPMENT, three TRAIN and one DEVELOPMENT for each provisional G1/G2/G3 editorial level. Uses Mentra's existing **native V2 document schema**, with owner-authorized provenance and reproducible SHA-256 hashes.
- **27 original TRAIN-only guided questions**, three per TRAIN story: one fact, one sequence, and one stated reason. Every guided answer occurs literally inside its supporting `evidence_quote`, and that quote appears in the story text. The question annotations are separate from the native LM corpus and **not automatically ingested**.
- **Zero DEVELOPMENT guided questions** and no final exams. A DEV passage being present in a development corpus is not a sealed test.

## Quality and rights

Original fictional passages only; no KICD or third-party text copied. Official KICD lower-primary materials are broad topic references only, not proof of formal grade alignment. The grade tags are provisional and require qualified review. All TRAIN guided answers require independent educator review before any new supervised-task use.

Author checks confirm unique IDs, unique normalized story texts, consistent SHA-256 and grounded answers. We screened for overlapping 12-word sequences against existing main Academy corpus (216), proposed Batch 04 (#161, 40) and Batch 05 (#165, 16) plus new TRAIN/DEV, and found none. This only checks lexical overlap, **not semantic or protected-exam isolation**.

## Future use

Only after Mentra demonstrates earlier Academy prerequisites and accepted checkpoint/retention gates. Never insert these stories into Sol's already-preregistered E-BLANK-001 train arms, re-fit the frozen tokenizer or overwrite earlier data. When ready, conduct a separate fresh, untouched comprehension evaluation using independent test sources. The author-side checks passed; committed native Python tests have not been rerun in a fresh checkout.
