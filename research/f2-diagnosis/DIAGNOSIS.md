# F2 failure diagnosis — N2 identity/copying development run

**Contract:** `agents/tasks/F2_COPYING.md` (B2-corrected, lengths 3–6) · **Evidence:** `research/f2-qualification/evidence/{protocol.json,results.json}` · **Status:** negative result recorded; F2 NOT qualified; no training, promotion, or checkpoint change.

## 1. What the committed evidence shows

The F2 run executed exactly as preregistered: 9 arms, all continuing the accepted F1 student (or fresh init for scratch), 1200 steps each, batch 32, lr 1e-3, AdamW, public-validation selection, withheld 1600-item examination answered once per arm after training, F1-retention exam (1120 fresh items, seed 20261124) opened exactly twice per arm (before and after).

Per-arm summary (recomputed from `evidence/results.json`; every accuracy == correct/total):

| arm | seed | F2 exam acc | F2 categories <0.95 | terminated | F1 pre → post | diagnosis |
|-----|------|-------------|---------------------|------------|---------------|-----------|
| accepted-f2-replay | 20261131 | 0.95625 | length:5 0.9325; length:6 0.9000 | 1600/1600 | 1.0000 → 1.0000 | passed |
| accepted-f2-replay | 20261132 | 0.97250 | length:5 0.9250 | 1600/1600 | 1.0000 → 1.0000 | passed |
| accepted-f2-replay | 20261133 | 0.96750 | length:5 0.8825 | 1600/1600 | 1.0000 → 1.0000 | passed |
| accepted-f2-noreplay | 20261131 | 0.991875 | none | 1600/1600 | 1.0000 → 0.0000 | forgetting |
| accepted-f2-noreplay | 20261132 | 0.94750 | length:4 0.9475; length:5 0.8625; shape:adjacent_double 0.9467; shape:all_unique 0.9418 | 1600/1600 | 1.0000 → 0.0000 | memorized_without_generalization |
| accepted-f2-noreplay | 20261133 | 0.98125 | none | 1600/1600 | 1.0000 → 0.0000 | forgetting |
| scratch-f2 | 20261121 | 0.876875 | length:4 0.9000; length:5 0.7975; length:6 0.8200; shape:adjacent_double 0.8238; shape:all_unique 0.9134; shape:contains_repeat 0.8505; shape:first_eq_last 0.8961 | 1600/1600 | 0.0000 → 0.0000 | memorized_without_generalization |
| accepted-no-update | 20261131 | 0.0000 | all 8 | 1600/1600 | 1.0000 → 1.0000 | failed_training |
| accepted-baseline | 20261131 | 0.0000 | all 8 | 1600/1600 | 1.0000 → 1.0000 | failed_training |

Recomputation check (every accuracy == correct/total; every category ≥200 items; Wilson 95% intervals recompute; global constant control 0.000625 beaten by all trained arms): confirmed in `research/f2-qualification/REVIEW.md` § Verifier verification that passed unchanged.

## 2. The length-dependent failure pattern

Per-length exam accuracy for the three replay arms (the gating arms):

| length | seed 20261131 | seed 20261132 | seed 20261133 | requirement |
|--------|---------------|---------------|---------------|-------------|
| 3 | 1.0000 | 1.0000 | 1.0000 | ≥0.95 ✓ |
| 4 | 0.9925 | 0.9825 | 0.9975 | ≥0.95 ✓ |
| 5 | 0.9325 | 0.9250 | 0.8825 | ≥0.95 ✗ (all 3 fail) |
| 6 | 0.9000 | 0.9825 | 0.9900 | ≥0.95 ✗ (seed 31 fails) |

**Pattern:** accuracy declines monotonically with sequence length under replay: length-3 perfect, length-4 near-perfect, length-5 consistently below bar, length-6 mixed (one seed fails badly at 0.9000, two pass). The length-5 failure is consistent across all 3 seeds (.9325/.9250/.8825), so it is not random variance — it is a systematic length-dependent shortfall.

For comparison, the noreplay arms (no F1 dilution, 100% F2 batch slots) show the opposite tendency on length-5/6: seeds 31 (.9950/.9900) and 33 (.9550/.9725) pass both; only seed 32 fails length-5 (.8625). This shows the model **can** learn length-5/6 copying when given full F2 batch slots — the problem under replay is insufficient F2 exposure, not an architectural inability.

## 3. Why length-5/6 copying underperforms under replay

### 3.1 Suspected mechanism: batch-slot dilution (hypothesis, not proven)

The committed evidence shows a **correlation**, not a proven causal mechanism:

- Replay arms (12.5% F1 replay, 28/32 F2 slots) all fail `length:5` (.9325/.9250/.8825); seed 31 also fails `length:6` (.9000).
- Noreplay arms (100% F2 slots) pass `length:5` on seeds 31 (.9950) and 33 (.9550) and `length:6` on all 3 seeds.

This pattern is **consistent with** batch-slot dilution: under replay, each optimizer batch holds 28 F2 rows + 4 F1 replay rows, so F2 receives only 87.5% of batch slots. Each F2 example contributes `len(sequence) + 1` answer tokens to the loss, so length-6 (7 tokens) consumes ~75% more answer-token budget than length-3 (4 tokens) within the same number of examples. Per replay arm over 1200 steps, F2 examples presented = 28 × 1200 = 33,600 (vs 38,400 for noreplay), and 4,800 presentations / 9,600 answer tokens are spent on F1 replay.

**This is a suspected mechanism, not a proven cause.** The evidence does not isolate batch-slot dilution from other possible explanations (e.g., optimizer-step count per length, gradient interference between F1 and F2 rows within the same batch, or initialization variance across seeds). The N2.1 experiment is designed to test this hypothesis by giving F2 full 32-slot batches on dedicated F2 steps while preserving F1 on dedicated F1 steps — if length-5/6 then passes under interleaving while F1 is retained, that supports the dilution hypothesis; if not, the cause lies elsewhere and the hypothesis is falsified.

Per replay arm over 1200 steps:
- F2 examples presented: 28 × 1200 = 33,600 (vs 38,400 for noreplay arms)
- F2 answer tokens: varies by length mix; replay arms spend 12.5% of slots (4,800 presentations / 9,600 answer tokens) on F1
- Teaching coverage per length: ~88–107 examples per length in the 384-row teaching set (roughly uniform)

Seed 20261131's length-6 collapse to 0.9000 (vs 0.9825/0.9900 for seeds 32/33) shows the effect is severe enough to flip a passing seed into failure — but this observation alone does not prove the dilution mechanism.

### 3.2 What is NOT the cause (ruled out from committed evidence)

| Hypothesis | Evidence against |
|------------|-----------------|
| Data leakage (train/exam overlap) | `validate_copy_lesson` enforces pairwise split disjointness; `evidence/protocol.json` data_audit confirms train 384 / validation 256 / exam 1600, all disjoint |
| Label errors | `copy_answer()` recomputes every label from the prompt; `validate_copy_lesson` re-verifies all splits; exam categories ≥200 items each |
| Termination bug | Termination rate is 1.0 (or 0.9975 category-local for one row) across all arms; the failing rows are incorrect under any budget (REVIEW finding F-2) |
| Control arms passing | `accepted-no-update` and `accepted-baseline` score 0.0000 on all 8 categories; `category_gate(require_control=True)` is fail-closed |
| Weight reset / parent mismatch | `pre_retention_fingerprint_matches: true` for all arms; parent file digest `26dfe6a9…` unchanged before and after (tests.txt) |
| Optimizer not stepping | All trained arms: `optimizer_steps_applied = 1200`, `changed_parameter_tensors = 28` |

## 4. Why F1 knowledge collapses without replay

| arm | F1 retention pre | F1 retention post | F2 exam acc | diagnosis |
|-----|-----------------|-------------------|-------------|-----------|
| replay ×3 | 1.0000 | **1.0000** | 0.95625 / 0.97250 / 0.96750 | passed (F2 fails length-5) |
| noreplay ×3 | 1.0000 | **0.0000** | 0.991875 / 0.94750 / 0.98125 | forgetting / memorized_without_generalization |

All 3 noreplay arms drop F1 from 1.0000 to exactly 0.0000 on the fresh 1120-item retention exam — complete catastrophic forgetting. Every F1 category collapses: code:Q/R/S/T, structure:uniform_group, structure:mixed_groups, structure:first_is_minority, structure:first_not_smallest all go 0/1120.

**Mechanism:** `train_stage` updates all 28 parameter tensors on F2 examples only. With no F1 rows in any batch, the gradient updates overwrite the F1/CODE representations. The noreplay arms still learn F2 well (0.99/0.95/0.98 exam accuracy) — proving the F2 task is learnable — but F1 is entirely destroyed in the process.

**Replay is load-bearing:** 12.5% disclosed F1 replay (4 rows per 32-row batch) preserves F1 at exactly 1.0000 across all 3 replay seeds, with per-category Wilson 95% lower bounds ≥ 0.9766. But that same 12.5% dilutes F2 enough to break length-5/6. The two objectives are in direct tension at this replay rate.

## 5. Retention-method comparison (no training; analysis only)

The following methods were considered for breaking the F1-vs-F2 tension. None have been trained or evaluated; each is ranked by expected ability to satisfy both gates simultaneously (F1 ≥0.95 on all 8 categories AND F2 length-5/6 ≥0.95 on all 3 seeds).

| # | Method | Mechanism | Expected effect on F1 retention | Expected effect on F2 length-5/6 | Resource cost | Failure modes | Rank |
|---|--------|-----------|---------------------------------|----------------------------------|---------------|---------------|------|
| 1 | **Increased replay %** (e.g., 25% = 8 of 32) | More F1 rows per batch, fewer F2 rows | Better than 12.5% (more F1 exposure) | Worse than 12.5% (fewer F2 slots → longer sequences hurt more) | Same steps, more F1 tokens per batch | May still fail length-6; F1 likely ≥0.95 | 3 |
| 2 | **Selective/category-targeted replay** | Replay only the F1 categories most vulnerable to interference | Targeted preservation of weak F1 categories | More F2 slots than uniform replay (if fewer F1 rows needed) | Same steps, fewer F1 tokens | Risk of missing a vulnerable category; needs per-category F1 vulnerability data not yet measured | 2 |
| 3 | **Weight freezing / partial training** | Freeze layers that encode F1; train only later layers on F2 | High (F1 weights protected) | Moderate (limited capacity for F2) | Same steps, fewer trainable parameters | May under-train F2 if frozen layers are needed; requires identifying which layers encode F1 vs F2 | 4 |
| 4 | **Learning-rate scheduling** (lower LR on F2) | Smaller updates per F2 step, less interference with F1 | Moderate (smaller destructive updates) | Moderate (slower F2 convergence; may need more steps) | Same steps, possibly more steps needed | F2 may not converge in 1200 steps; LR choice is a new hyperparameter | 5 |
| 5 | **Weight regularization toward F1** (L2/EWC toward parent weights) | Penalize deviation from F1 weights during F2 training | High (explicitly preserves F1) | Moderate (regularization fights F2 learning) | Same steps, compute overhead for penalty | May prevent F2 convergence; needs new hyperparameter (lambda) | 6 |
| 6 | **Interleaved F1/F2 batches** (alternate, not mix) | Some steps pure F1, some pure F2 | High (dedicated F1 steps) | High (dedicated F2 steps, full 32 slots) | Same steps, but F1 steps don't advance F2 | Need to tune the F1:F2 step ratio; total steps split between tasks | 1 |

**Recommended direction:** Method 6 (interleaved batches) or Method 2 (selective replay) — both give F2 full batch slots on F2 steps while preserving F1 on dedicated F1 steps/rows. Method 1 (increased replay) is the simplest to try but is expected to worsen length-5/6 (fewer F2 slots), which is exactly the failure mode to avoid.

**Key constraint:** Any method must keep F1 ≥0.95 on all 8 retention categories AND give F2 enough exposure to pass length-5/6 ≥0.95 on ≥2 of 3 seeds. The 12.5% replay rate fails this conjunction; a different retention method is required.

## 6. Preregistered N2.1 experiment

The controlled N2.1 experiment is preregistered in `agents/tasks/N2_1_COPYING_RETENTION.md`. It declares:

- One bounded competency: F2 identity copying with F1 retention, using **interleaved F1/F2 batches** (method 6 above) as the retention mechanism, starting at a disclosed 4:1 F2:F1 step ratio
- A **genuine no-rehearsal arm** (`interleaved-no-rehearsal`): accepted F1 parent, F2 training only, NO F1 rows in any batch — the control that demonstrates catastrophic forgetting without rehearsal
- Fresh examinations with new data seeds; the F1 retention exam (seed 20261125) excludes both `f1_confirmation` AND `f1_retention_20261124` and is verified to produce zero overlap with all prior F1 data; the F2 exam (seed 20261126) uses the new `exclude` parameter of `make_copy_lesson` and is **verified disjoint** from the N2 development exam (overlap zero)
- Matched resource budgets on **total compute** (1200 steps per arm), not on F2 exposure: interleaved arms get 960 F2 + 240 F1 steps; scratch and weight-anchored get 1200 F2 steps (weight-anchored adds an L2 penalty toward F1 weights)
- Strict gates: F2 every category ≥0.95 (≥200 items, termination 1.0); F1 retention every category ≥0.95, termination 1.0; category minimums ≥200 except `structure:uniform_group` ≥160 (justified: pool produces exactly 160)
- Qualification rule: ≥2 of 3 trained seeds pass both gates; no control arm passes (including `weight-anchored` and `interleaved-no-rehearsal`)
- Failure/rollback policy: no threshold weakening, no exam re-opening, rollback to accepted F1 parent
- Batch-slot dilution is a **suspected mechanism**, not a proven cause; N2.1 is designed to test it
- Infrastructure gap disclosed: `train_stage` does not natively support step-level interleaving; a code change or custom training loop is required before N2.1 training can run

**No training is executed by this diagnosis.** The N2.1 contract requires a separate owner green-light before any experiment runs.

## 7. What this does NOT mean

- Not an F2 re-run or re-scoring of the development examination
- Not evidence about K0, K1, K2, natural language, or unseen alphabets/lengths
- Not a claim that interleaved batches will succeed (unvalidated hypothesis)
- Not F2 acceptance or promotion; the accepted F1 student remains unchanged
