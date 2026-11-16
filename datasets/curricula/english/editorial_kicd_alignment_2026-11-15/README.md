# Mentra Academy — KICD Early Years Curriculum Alignment Review

**Status:** assistant-side editorial screening, 2026-11-15. **Not** independent educational certification; **not** a modification of the Academy corpus or trained neural weights.

## Why this review exists
KICD's official **English Language Activities, Grade 1, 2 & 3, Revised 2024** explicitly recommends **implicit** grammar instruction in Early Years Education, with **no formal grammatical word-class terminology at Grades 1–3**; formal explicit grammar begins in Grade 4. Our earlier original Mentra data includes some explanations written with terms such as *noun, verb, grammar, word classes, subject* in candidate PP1–Grade 3 lessons. These require attention **before claiming faithful grade alignment**.

Official KICD source **for reference only**:
https://kicd.ac.ke/wp-content/uploads/2024/10/Grade-1-3-English-Activities-Revised-Sept.pdf

No PDF text is copied into any training document. The PDF's copyright is retained by KICD; the revised design does not give permission to reproduce its instructional tables as training text.

## Findings at pinned GitHub source commits
- Source documents reviewed: **256**, comprising PR #160 (216) + PR #161 (40).
- Documents with candidate grades PP1–G3: **184**. Original pilot experimental S0–S3 records **72** have **no certified KICD grade mapping**; do not silently infer one.
- Grade-labelled documents flagged for **formal grammatical terminology** (high-priority manual review): **39**.
- Additional documents flagged for softer terminology/possible contextual usage (medium-priority): **14**.
- All flagged: **53**. A flag is a lexical heuristic, **not** a judgement that the entire lesson is wrong. Some phrases are normal English and should remain if context-appropriate.

`grade_alignment_flags.jsonl` records each source document ID, evidence excerpt, risk class, source PR and a *suggested* editorial action. `unmapped_pilot_records.jsonl` retains pilot records awaiting independent mapping. `audit_summary.json` records counts and pinned commits.

## Recommended remediation
1. **Do not rewrite the accepted/original source texts silently.** Flagged documents retain their original IDs and hashes for reproducibility.
2. For PP1–Grade 3, prefer natural reading, contextual examples, dialogues and implicit sentence structure practice without first teaching formal grammatical classifications.
3. For truly explicit word-class explanations, consider a **separate Grade 4+ teaching corpus**, with its own grade metadata and teacher review.
4. Distinguish **curriculum source** (KICD reference only) from **newly authored Mentra examples**; never falsely claim project data was officially authored/approved by KICD.
5. Keep *neural stage* `letters|sentences|stories|paragraphs` distinct from classroom grade levels. Neither label proves mastered skills.
6. Review and sign off author/teacher corrections before advancing Academy from dataset verification to educational qualification.

This is a data/editorial improvement; Sol's code, frozen tokenizer, model weights, accepted checkpoints, PR branches and the canonical text content remain unchanged.
