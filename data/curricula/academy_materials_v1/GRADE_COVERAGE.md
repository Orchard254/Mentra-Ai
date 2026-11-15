# Mentra Academy — School-grade coverage

**School-grade labels describe authored source material, not Mentra's achieved learning.** No school grade is yet fully mapped to the official curriculum, taught or assessed for mastery.

| Kenyan school level | Train | Development | Total source documents | Status |
|---|---:|---:|---:|---|
| PP1 (Pre-Primary 1) | 29 | 6 | **35** | Draft material available |
| PP2 (Pre-Primary 2) | 28 | 6 | **34** | Draft material available |
| Grade 1 | 38 | 8 | **46** | Draft material available |
| Grade 2 | 39 | 8 | **47** | Draft material available |
| Grade 3 | 41 | 9 | **50** | Draft material available |
| Unassigned / cross-grade | 94 | 22 | **116** | No per-document grade assigned |
| **Total** | **269** | **59** | **328** | **Training not started** |

## Open each grade's dataset references

- [PP1](by_grade/PP1.json)
- [PP2](by_grade/PP2.json)
- [Grade 1](by_grade/G1.json)
- [Grade 2](by_grade/G2.json)
- [Grade 3](by_grade/G3.json)
- [Foundation and unassigned sources](by_grade/UNASSIGNED.json)

Each grade JSON contains **references** to original source documents, their splits, and provisional Academy lesson pointers. Nothing is copied into a second training corpus. The [complete row-by-row grade index](source_grade_index.jsonl) includes assignment rationale; the [machine-readable summary](grade_catalog.json) provides counts.

## Distinguishing a school grade from an Academy stage

- **F1–F4**: prerequisite symbolic learning, *not* Kenyan school grades (18 lesson cards).
- **K0**: preliminarily useful for PP1 and PP2; **K1**: PP2 and Grade 1; **K2**: Grades 1–2.
- **P1**: Grades 1–2; **P2**: Grades 2–3; **P3**: Grade 3. All lesson-to-grade links are **editorial planning suggestions**, not official strand mapping.
- `S0`–`S3` and native `letters`, `sentences`, `stories`, `paragraphs` are *not* school grades.

## Evidence-based grade assignment rules

1. Keep an original `educational_level` or `original_grade` of PP1, PP2, G1, G2 or G3.
2. For Batch 02 only, its explicit `original_stage` of PP1, PP2, G1, G2 or G3 is a preserved school-grade tag.
3. Otherwise mark the document **UNASSIGNED**. This includes 72 original pilot records plus 20 Batch 07 and 24 Batch 08 cross-grade grammar and sentence records, even though they may be useful at several grades.
4. Do not infer grade equivalence from a model's stage name or a passage's apparent difficulty.

All six original source corpora remain **unmodified**. The row index and updated `units.jsonl` provide labels while preserving text hashes and lineage. The public development records are not sealed examinations. Full KICD learning outcomes, independent teacher review, validation and actual model learning remain incomplete. Grades 4–12, Mathematics, Kiswahili and other broader subjects are not covered by this written-English release.

Official reference: [KICD Pre-Primary](https://kicd.ac.ke/cbc-materials/pre-primary/) and [Lower Primary](https://kicd.ac.ke/cbc-materials/lower-primary/). These are grade naming and broad planning references, not evidence of KICD endorsement.
