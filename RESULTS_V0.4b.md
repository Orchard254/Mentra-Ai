# Mentra V0.4b — adaptive versus fixed curriculum

**Status:** Experimental research only; V0.3 remains the official student.

## Objective

Test whether a diagnosis-driven teacher choosing the next *skill* gives better transfer to question wording absent from training than a fixed alternating curriculum, using a comparable training budget.

## Protocol

- Both runs start from the **same V0.3 student weights**, with an original 254,592-parameter Transformer and 64-byte context.
- Training uses 72 source sentences, validation uses 12 distinct source sentences, and the final test uses 12 different source sentences (same vocabulary and sentence template).
- The **question wording** is separately partitioned: 5 trained variations per skill; 2 never-trained validation variations; 2 different final test variations per skill.
- Fixed baseline: alternate Who?/Action? every cycle. Adaptive: use weakest validation skill, balancing ties by previous teaching frequency.
- Each run receives **4 cycles × 80 steps = 320 weight-update steps**; batch size 12; learning rate 0.0004, AdamW, seed 11; CPU.
- Step allocations: 70% target skill, 20% balanced skill rehearsal, 10% previous language rehearsal.
- Select checkpoints **only using validation** if overall validation accuracy improves, original question performance remains at least 75% per skill, and language validation loss does not increase by more than 0.15.
- Test answers are computed only after both arms' checkpoints are selected.
- 64-byte context cap excludes some longer examples. Each reported score includes its actual eligible denominator; test contains **45 prompt instances** drawn from **12 underlying source sentences** per skill, so instances are correlated.
- This is equal step-count and batch-size training, **not** a guarantee of exactly equal training-token counts or runtime.

## Observations

| Student | Unseen wording final test | Original format final test | Language validation loss |
|---|---:|---:|---:|
| Untouched V0.3 | **5/45 (11.1%)** | 24/24 | 0.30487 |
| Fixed curriculum | **13/45 (28.9%)** | 24/24 | 0.27260 |
| Adaptive curriculum | **14/45 (31.1%)** | 24/24 | 0.25358 |

Both trained strategies selected the step-320 checkpoint on the basis of **36/48 (75%)** validation accuracy using separate validation wordings. Initial validation accuracy was 14/48 (29.2%).

### Where the adaptive student still fails

| Untrained prompt | Adaptive correct |
|---|---:|
| \`Name the person:\` | 12/12 |
| \`Identify actor:\` | 1/12 |
| \`What did they do?\` | 0/10 |
| \`Describe deed:\` | 1/11 |

## Interpretation

Both approaches improved over the untouched V0.3 checkpoint on this **specific** benchmark. The adaptive policy gained **one question** over the fixed policy; the difference is far too small, in a single-seed, tiny and highly correlated test, to justify a claim of teacher superiority. The student still does not demonstrate reliable synonym understanding or general semantic reasoning.

The earlier V0.4a result (16/42 vs 12/42) used different test wordings and **cannot be compared directly** with this experiment. This v0.4b design also avoids a V0.4a weakness: taught question wordings do not appear in the validation or final test wording sets.

## Decision

- Keep the original V0.3 weights as the **official stable checkpoint**.
- Preserve V0.4b weights as research artifacts, not official model releases.
- Next study: strengthen foundation language representations and evaluate across genuinely new syntax and more independent examples, with multiple training seeds. Do not expand parameter count or declare adaptive teaching effective yet.

## Reproduction

\`\`\`bash
python -m pytest -q
python -m mentra.compare_curricula --cycles 4 --steps-per-cycle 80 --batch-size 12 --threads 2
\`\`\`

Local verification: **29 automated tests passed** (24 preceding tests plus 5 comparison tests). The machine-readable result is saved to \`reports/compare_v0.4b.json\` and the two trained checkpoints to \`checkpoints/mentra-v0.4b-{fixed,adaptive}.pt\` (excluded from Git by design).
