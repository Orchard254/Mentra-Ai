# F2 failure diagnosis and N2.1 retention experiment preregistration (Issue #84)

**Gate:** Academy curriculum (F2 → retention), supports G01.2-style sequential new-dataset transition evidence. **Not** a G08 scientific graduation.

## Problem statement

The F2 identity/copying development run (Issue #82, contract `agents/tasks/F2_COPYING.md`) executed exactly as preregistered and produced **qualified: false**. All 3 replay-arm seeds fail `length:5` (0.9325 / 0.9250 / 0.8825 vs ≥0.95 required); seed 20261131 also fails `length:6` (0.9000). 0 of 3 replay seeds qualify. Simultaneously, all 3 no-replay ablation arms suffer **catastrophic F1 forgetting**: F1 retention collapses 1.0000 → 0.0000 on the fresh 1120-item retention exam.

Two open questions must be answered before any reworked F2 attempt:
1. **Why does length-5/6 copying underperform under 12.5% disclosed F1 replay?** Length-3 is perfect (1.0000), length-4 near-perfect (≥0.9825), but length-5 fails across all 3 replay seeds. The failure is length-dependent and consistent across seeds, indicating a systematic exposure/budget issue rather than random variance.
2. **Why does F1 knowledge collapse without rehearsal?** All 3 noreplay arms drop F1 from 1.0000 to exactly 0.0000 — complete catastrophic forgetting. Replay at 12.5% (4 of 32 rows) is load-bearing: it preserves F1 perfectly but dilutes F2 batch slots to 28 of 32.

The core tension: more replay preserves F1 but dilutes F2 (hurting longer sequences); less/no replay helps F2 but destroys F1. A reworked F2 attempt must find a retention method that keeps F1 at ≥0.95 **without** relying on disclosed F1 label replay, while still giving F2 enough exposure to pass length-5/6 at ≥0.95.

## Constraint (binding)

**No training, no checkpoint promotion, and no changes to the accepted F1 student (`output/accepted/f1-code-seed-20261112.pt`, digest `26dfe6a9…`, weights `ee76ca7a…`) until separately authorized.** This task produces only a diagnosis document, a comparison of retention methods, and a preregistered N2.1 experiment contract. Any experiment execution requires a new owner green-light.

## Acceptance criteria (all must hold)

1. **Failure diagnosis document** (`research/f2-diagnosis/DIAGNOSIS.md`) that:
   - Recomputes every accuracy from the committed `evidence/results.json` and shows the arithmetic
   - Identifies the length-dependent failure pattern (length-3 perfect → length-4 near-perfect → length-5/6 failing under replay)
   - Quantifies the replay/F1-retention trade-off (replay arms: F1 1.0→1.0, length-5 fails; noreplay arms: F1 1.0→0.0, length-5/6 mostly pass)
   - Rules out alternative explanations (data leakage, label errors, termination bugs, control failures) using the committed evidence
   - Is consistent with the independent review in `research/f2-qualification/REVIEW.md` (findings F-1 through F-6)

2. **Retention-method comparison** (in `DIAGNOSIS.md` or a companion note) that:
   - Enumerates at least 3 distinct no-replay or reduced-replay retention methods (e.g., increased replay %, selective replay, weight freezing, LR scheduling, weight-regularization toward F1, interleaved F1/F2 batches)
   - For each: mechanism, expected effect on F1 retention and F2 length-5/6 acquisition, resource cost, and failure modes
   - Ranks methods by expected ability to satisfy both gates simultaneously (F1 ≥0.95 AND F2 length-5/6 ≥0.95)
   - Makes no claims beyond what the committed evidence supports; labels speculative items as speculative

3. **Preregistered N2.1 experiment contract** (`agents/tasks/N2_1_COPYING_RETENTION.md`) that:
   - Declares one bounded competency (F2 identity copying with F1 retention, no disclosed F1 replay or disclosed minimal replay)
   - Preregisters fresh examinations (new data seeds, disjoint from the F2 development exam and from F1 lesson/confirmation/retention items)
   - Preregisters fair resource budgets (matched steps/tokens/CPU across arms; no all-in efficiency claim)
   - Preregisters strict gates: F2 every category ≥0.95, ≥200 items, termination 1.0; F1 retention every category ≥0.95, termination 1.0; qualification rule ≥2 of 3 trained seeds, no control passes
   - Declares arms, seeds, model config, data splits, selection rule (public validation only), examination policy (opened once per arm, after training)
   - Explicitly states what is NOT claimed (no K0/K1/K2, no general continual-learning proof, no efficiency superiority)
   - States failure/rollback policy matching the F2 contract (no threshold weakening, no exam re-opening, rollback to accepted F1 parent)

4. **Tests** that verify the diagnosis logic recomputes correctly from the committed evidence (a test that loads `evidence/results.json` and checks the per-arm per-category accuracies match the report)

5. **Full suite passes**: `python -m pytest -q`, `mentra doctor`, architecture tests, file-size checks

## Relevant files

| File | Role |
|------|------|
| `research/f2-qualification/evidence/results.json` | Committed F2 development evidence (source of truth for diagnosis) |
| `research/f2-qualification/evidence/protocol.json` | Committed F2 protocol (seeds, arms, splits, gates) |
| `research/f2-qualification/REPORT.md` | F2 development report (verdict, caveats, cost accounting) |
| `research/f2-qualification/REVIEW.md` | Independent review findings (F-1..F-6) |
| `research/f2-qualification/tests.txt` | Verification transcript (exit codes, commands) |
| `agents/tasks/F2_COPYING.md` | F2 preregistered contract (B2-corrected design) |
| `src/mentra/data/copying.py` | F2 lesson generator (lengths 3–6, categories, audit) |
| `src/mentra/data/codes.py` | F1 CODE lesson generator (for retention exam construction) |
| `src/mentra/training/academy.py` | `train_stage()` with disclosed replay mechanism |
| `src/mentra/evaluation/diagnosis.py` | `classify_failure()` (fail-closed retention inventory) |
| `src/mentra/evaluation/operations.py` | `category_gate()`, `qualifies()`, `score_operations()` |
| `src/mentra/artifacts/checkpoints.py` | Checkpoint load/save/fingerprint |

## Non-goals (explicitly NOT claimed)

- No K0, K1, K2, natural language, phonics, or copying of unseen alphabets/lengths
- No proof or disproof of a general continual-learning or transfer advantage
- No F2 acceptance, promotion, or checkpoint change on this evidence
- No training is executed by this task
- The F2 development examination is never re-opened or re-scored for tuning
