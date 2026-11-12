# F2 qualification (N2) — development run of the identity/copying experiment

**Issue:** [#82](https://github.com/Orchard254/Mentra-Ai/issues/82) · **Contract:** `agents/tasks/F2_COPYING.md` (committed before any F2 training) · **Builds on:** issue #80 / PR #81 (accepted F1 lineage root `F1/CODE-20261112`) · **Status: development result `qualified: false`; F2 does NOT advance to a separately frozen F2 confirmation; no checkpoint is accepted or promoted.**

**Environment (this machine):** Windows 11, CPython 3.14.7, torch 2.15.0+cpu, 2 threads, CPU only, deterministic algorithms. GitHub-hosted CI is zero-step (Actions credit exhausted); all verification here is the trusted-local-runner transcript in `tests.txt`. No paid compute, no GPU, no network during the run.

## Verdict (unchanged preregistered rule)

Applying the contract's pass rule to the measured results: **0 of 3 replay seeds pass → the F2 stage is NOT qualified at development.** No threshold was weakened, no examination was re-opened for tuning, no arm was retrained. The accepted F1 checkpoint (`output/accepted/f1-code-seed-20261112.pt`, digest `26dfe6a9…`, weights `ee76ca7a…`) remains the lineage root, byte-for-byte unchanged after the run, and the acceptance registry lists only `F1/CODE-20261112`. F2 acceptance is not granted and not implied; it would require a separately frozen F2 confirmation, independent review and an owner decision — none of which may happen on this evidence.

## What was run

Nine arms, all continuing the **accepted** F1 student (or, for scratch, a fresh init) on the B2-corrected F2 lesson (`src/mentra/data/copying.py`, seed 20261122):

| arm | parent | purpose |
|---|---|---|
| `accepted-f2-replay` ×3 (seeds 20261131–33) | accepted F1 child | primary; **disclosed F1 replay, 4 of 32 rows per batch (12.5%), counted exactly** |
| `accepted-f2-noreplay` ×3 (seeds 20261131–33) | accepted F1 child | disclosed ablation (reported, not gated) |
| `scratch-f2` (seed 20261121) | fresh init | matched-budget control (1200 steps, batch 32, lr 1e-3) |
| `accepted-no-update` (seed 20261131) | accepted F1 child | gradients computed, optimizer never stepped; must show 0 updates and fail |
| `accepted-baseline` (seed 20261131) | accepted F1 child | no training; F2 exam scored before any F2 exposure |

Selection was on **public validation only** (argmax of accuracy, tie-broken by lower validation loss, per `train_stage`); the withheld **1600-item development examination** (lengths 3–6 × 4 per-length buckets of 400 items each counting all shapes, plus 4 structural categories of 200 fresh items — overlap slices reported separately; ≥200 items in every category) was answered **once per arm, after training**. The **F1-retention examination** (1120 fresh code items, generator seed 20261124, exclude-disjoint from the F1 lesson and from the 20261115 frozen confirmation; digest `a8ba986b…`) was opened **exactly twice per arm** (before F2 training; before must be and is 1.0000; after is the retention measurement).

## Results per arm (committed evidence: `evidence/results.json`)

| arm | seed | F2 exam acc | exam categories <0.95 | terminated | F1 pre → post | diagnosis | readiness |
|---|---|---|---|---|---|---|---|
| accepted-f2-replay | 20261131 | 0.95625 (1530/1600) | length:5 .9325 [0.9036, 0.9532]; length:6 .9000 [0.8667, 0.9257] | 1600/1600 | 1.0000 → 1.0000 | **passed** | learned_mapping |
| accepted-f2-replay | 20261132 | 0.97250 (1556/1600) | length:5 .9250 [0.8950, 0.9470] | 1600/1600 | 1.0000 → 1.0000 | **passed** | learned_mapping |
| accepted-f2-replay | 20261133 | 0.96750 (1548/1600) | length:5 .8825 [0.8472, 0.9105] | 1600/1600 | 1.0000 → 1.0000 | **passed** | learned_mapping |
| accepted-f2-noreplay | 20261131 | 0.991875 (1587/1600) | none | 1600/1600 | 1.0000 → **0.0000** | forgetting | learned_mapping |
| accepted-f2-noreplay | 20261132 | 0.94750 (1516/1600) | length:4 .9475, length:5 .8625, all_unique .9418, adjacent_double .9467 | 1600/1600 | 1.0000 → **0.0000** | memorized_without_generalization | memorized_only |
| accepted-f2-noreplay | 20261133 | 0.98125 (1570/1600) | none | 1600/1600 | 1.0000 → **0.0000** | forgetting | learned_mapping |
| scratch-f2 | 20261121 | 0.876875 (1403/1600) | length:4 .9000, length:5 .7975, length:6 .8200, adjacent_double .8238, all_unique .9134, contains_repeat .8505, first_eq_last .8961 | 1600/1600 | 0.0000 → 0.0000 | memorized_without_generalization | memorized_only |
| accepted-no-update | 20261131 | 0.0000 | all 8 (0.0000) | 1600/1600 | 1.0000 → 1.0000 | failed_training | failed_training |
| accepted-baseline | 20261131 | 0.0000 | all 8 (0.0000) | 1600/1600 | 1.0000 → 1.0000 | failed_training | failed_training |

All accepted-parent arms: pre-retention fingerprint equals the checkpoint's declared initial weights (verified); the parent file digest stayed `26dfe6a9…`; `pre_fp_match=True` everywhere; `retention_openings=2` everywhere; every F1 retention category 1.000 post-training for the replay arms (per-category Wilson 95% lower bounds ≥ 0.9766), so **replay is load-bearing**: with 12.5% disclosed F1 replay, F1 survives F2 training perfectly; without it, **F1 collapses to exactly 0/1120** (Wilson upper ≤ 0.0234 per category) — the preregistered anti-forgetting ablation, measured, not assumed.

**Gate application (contract rule):** replay arms must pass every F2 category (≥0.95, ≥200 items, beat the global constant-label control `0.000625`) **and** every F1 retention category (≥0.95) **and** 2 of 3 seeds. All three replay arms pass retention and termination but **fail length:5** (and 20261131 also length:6): qualification **fails**. Gating controls (`accepted-no-update`, `accepted-baseline`) correctly did not pass (0/1600, 0 optimizer steps, weights unchanged). The noreplay arms and scratch are reported and not gated.

**Cost accounting (recomputed from evidence):** trained arms 1200 steps each (8400 total); 1,650,634 answer tokens total (includes 28,800 disclosed replay tokens: 3 replay arms × 4800 presentations × 2 tokens, counted exactly); 229.9 CPU-seconds; 0 GPU; 0 paid; 11,267,363 checkpoint bytes written (all under `output/`, never committed). **Marginal** F2 cost per continuation arm: 1200 steps, ~195.6–195.8k answer tokens (vs ~212.3–213.0k for no-replay/scratch — the replay arms deliberately spend 12.5% of slots on F1), ~20.2–26.8 CPU-seconds. **Matched-budget transfer read:** replay arms scored +7.94 / +9.56 / +9.06 exam points above scratch (.95625 / .97250 / .96750 vs .876875) *while retaining F1 at 1.000* (scratch retains nothing, 0.0 pre and post) — positive, scoped transfer evidence on a matched 1200-step/lr/batch budget, with no all-in efficiency claim beyond this one budget. **All-in (F1 + F2):** F1 4800 steps / 384,000 tokens / 82.3 CPU-seconds (recorded in `research/f1-qualification/evidence/results.json`) + F2 above ⇒ ~13,200 optimizer steps, ~2.03M answer tokens, ~312 CPU-seconds. No F2 result graduates any claim beyond this bounded task.

## Failure policy applied (contract)

All trained arms failed the preregistered bar; the failure is recorded as-is: **rejected arms are preserved** (checkpoints under `output/f2-qualification/`, outside Git), **no retraining, reselection, threshold change or sealed-exam tuning occurred**, the accepted parent remains the lineage root, and rollback-to-parent is the default outcome. This is **one failed approach**, not two distinct complete failures, so the two-failures design-review trigger has not fired — but the length:5/6 shortfall is consistent across seeds and must be addressed by a **new preregistered amendment or design review before any reworked attempt** (e.g., budget, teaching depth or a scale fix for the comparison to pass the bar), never by weakening the 0.95 bar or re-scoring this examination. F2 acceptance remains a separate owner decision; **no frozen F2 confirmation may be opened on this evidence**.

## Caveats and review findings (verified, disclosed)

1. **Termination accounting (independent review F-2).** The examination-level scorer uses the lesson-aware 7-byte budget: **termination 1600/1600 for every arm**, and `exam_answers_terminated=true` is accurate for the preregistered examination reading. The length:5 **category-local** scoring uses a 6-byte budget; under it, replay-20261133 and noreplay-20261132 each show **399/400 terminated (0.9975)** — one row where the student overgenerated ≥1 byte. The raw counts are preserved in the evidence; the row was incorrect under any budget, and neither arm's verdict changes (both fail the 0.95 length:5 bar / retention). Under a per-category termination reading, the two arms fail the F2 gate even more clearly; qualification is NOT qualified under either reading. The pass predicate's termination check is the examination-level one; any future reworked F2 attempt should preregister termination per category. No gate was changed for this document.
2. `answer_tokens_trained` counts tokens presented to the loss, not applied-update tokens (the no-update control presents 212,316 with 0 applied steps); it is recoverable from `optimizer_steps_applied`. No decision rests on it.
3. Evidence paths in `protocol.json`'s `source_sha256` keys use Windows separators (self-consistent here; POSIX re-verification must account for it). `run.py` is 462 lines — research tooling, outside the `src/` 400-line layout guard; splitting now would orphan this evidence's `runner_sha256`, so it is preserved as-is. A deleted 1-step smoke run validated the pipeline and was removed before this run (disclosed).
4. F1 remains exactly as accepted: its artifact, registry entry, confirmation and weights are untouched by this work.

## What this does NOT mean

- Not an F2 "almost passed" promotion: 0/3 replay seeds failed the bar; the failure is real and preserved.
- Not evidence about K0, K1, K2, natural language, or copying of unseen alphabets/lengths.
- Not proof or disproof of a transfer advantage in general: one budget, one lesson, one parent, three matched seeds each side — a scoped measurement only.
- The development examination is not a sealed confirmation; nothing here certifies F2 for acceptance.

## Where the evidence lives

- Committed: `research/f2-qualification/evidence/protocol.json` (LF digest `bd3f9117…`), `research/f2-qualification/evidence/results.json` (LF digest `d55c7b94…`), `run.py` (`f1b2fed0…`), and this report.
- Outside Git (gitignored, hashes pinned in evidence): checkpoints under `output/f2-qualification/`; the accepted parent is untouched.
- Independent review: `REVIEW.md` (read-only subagent, verdicts: evidence sound for recording a negative result once committed verbatim; F2 does NOT advance to a frozen F2 confirmation; no acceptance implied anywhere).
