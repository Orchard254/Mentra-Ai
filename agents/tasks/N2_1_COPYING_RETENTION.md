# N2.1 — F2 copying with F1 retention, no disclosed replay (preregistered)

**Contract status: PREREGISTERED — no training may run until owner green-light.** Builds on: Issue #80 (accepted F1 `F1/CODE-20261112`), Issue #82 / `agents/tasks/F2_COPYING.md` (F2 development run, NOT qualified), `agents/tasks/F2_FAILURE_DIAGNOSIS.md` (this diagnosis). Gate track: Academy curriculum (supports G01.2); **not** a G08 scientific graduation.

## Why this experiment

The F2 development run (N2) failed: 0 of 3 replay-arm seeds pass `length:5` (≥0.95 required; measured .9325/.9250/.8825), and all 3 no-replay ablation arms suffer catastrophic F1 forgetting (1.0000 → 0.0000). The core tension: 12.5% disclosed F1 replay preserves F1 perfectly but dilutes F2 batch slots enough to break length-5/6; zero replay lets F2 learn but destroys F1.

N2.1 tests one retention mechanism — **interleaved F1/F2 batches** (dedicated pure-F1 steps and pure-F2 steps, alternating) — designed to give F2 full 32-slot batches on F2 steps while preserving F1 on dedicated F1 steps, without any disclosed F1 label replay mixed into F2 batches.

## The one bounded competency

**F2 identity copying with F1 retention:**
- Task: `COPY <sequence>=` → the sequence itself, lengths 3–6 over alphabet `ABCDEFGHIJKLMNOP`
- Retention: F1/CODE (`CODE <operand>=` → code of first symbol) must be retained at ≥0.95 on all 8 categories
- Constraint: **no disclosed F1 label replay mixed into F2 training batches** (the N2 failure mode to avoid). F1 may be trained on dedicated interleaved steps only.
- Not K0/K1/K2, not general language, not a continual-learning proof

## Hypothesis

Interleaved F1/F2 training (e.g., 3 F2 steps : 1 F1 step, or another fixed ratio) will:
1. Keep F1 retention ≥0.95 on all 8 categories (dedicated F1 steps prevent catastrophic forgetting)
2. Allow F2 to reach ≥0.95 on length-5/6 (full 32-slot F2 batches give longer sequences sufficient exposure)
3. Qualify ≥2 of 3 trained seeds with no control arm passing

This is a hypothesis, not an expected result. A negative result is a reportable result.

## Protocol (fixed before any result is read)

**Student:** fresh native `MentraLM` (context 32, d_model 64, n_heads 4, n_layers 2), CPU only, 2 threads, deterministic algorithms. No GPU, no network, no paid service.

**Model config:** identical to F1/F2 — `ModelConfig(context_size=32, d_model=64, n_heads=4, n_layers=2, vocab_size=256, dropout=0.0)`.

**Data:**
- F2 lesson: `make_copy_lesson(seed=20261122)` — same generator as N2 (committed, audited), teaching 384 / validation 256 / exam 1600
- F1 retention exam: fresh items, seed **20261125** (new seed, disjoint from F1 lesson splits, F1 confirmation 20261115, and F1 retention 20261124), constructed via `make_code_confirmation(f1_lesson, seed=20261125, exclude=f1_confirmation)` with `exclude` also covering the 20261124 retention items; validated by `validate_code_confirmation`
- **Fresh F2 examination:** seed **20261126** (new seed, disjoint from the N2 development exam), same categories (4 per-length × 400 + 4 structural × 200 = 1600 items), validated by `validate_copy_lesson`; used **only** for the N2.1 reported score, never for selection
- All examinations are generated and frozen **before** any candidate is scored on them

**Arms (all CPU, same data, same budget):**
| arm | parent | retention method | purpose |
|-----|--------|------------------|---------|
| `interleaved-f2` ×3 | accepted F1 (`F1/CODE-20261112`) | interleaved F1/F2 steps (starting ratio 4:1, disclosed below) | primary; tests whether dedicated F1 steps preserve F1 while full-slot F2 steps pass length-5/6 |
| `interleaved-no-rehearsal` ×1 | accepted F1 (`F1/CODE-20261112`) | **genuine no-rehearsal**: F2 training only, NO F1 rows in any batch | control: demonstrates catastrophic F1 forgetting without any rehearsal (expected: F1 → 0.0, as in N2 noreplay arms) |
| `interleaved-control` ×1 | accepted F1 | no_update (gradients computed, step never applied) | control: must show 0 updates, fail exam |
| `scratch-interleaved` ×1 | fresh init | same interleaved schedule, no F1 parent | matched-budget control: does prior F1 help F2? |

**Interleaved schedule (starting hypothesis, not proven):** 4 F2 steps : 1 F1 step, repeating. Over 1200 total steps: 960 F2 steps + 240 F1 steps. F1 steps train on `make_code_lesson(seed=20261112).train` (the F1 teaching split, 112 rows). F2 steps train on `make_copy_lesson(seed=20261122).train`. No F1 rows appear in F2 batches and no F2 rows appear in F1 batches.

**The 4:1 ratio is a disclosed starting hyperparameter, not a proven-correct value.** It is chosen because it gives F2 80% of steps with full 32-slot batches (addressing the suspected batch-slot dilution) while dedicating 20% of steps to F1 rehearsal. The ratio may be adjusted only as a **disclosed amendment** (e.g., 3:1 or 1:1) with both arms re-examined; the N2.1 result is valid only for the preregistered ratio unless an amendment is recorded before training.

**Budgets (matched across arms):**
- Total steps: 1200 per trained arm
- Batch size: 32
- Learning rate: 1e-3 (AdamW), grad clip 1.0
- Check interval: 50
- Selection: **public validation only** (F2 validation split), argmax of accuracy, tie-broken by lower validation loss — never on either examination
- F1 retention exam: opened exactly twice per accepted-parent arm (before and after); pre must be 1.0000; post is the retention measurement
- F2 examination: answered once per arm, after training; never informs selection or thresholds

**Pass rule per trained seed (all required, no averaging):**
1. F2 examination gate: every category ≥0.95, ≥200 items, beats the global constant-label control (analytic, ~0.000625), termination 1.0
2. F1 retention gate: every category ≥0.95, ≥200 items, termination 1.0 (before→after delta reported with Wilson 95% CIs)
3. Readiness verdict: `learned_mapping` and `fully_verified`
4. Failure-diagnosis classifier: `passed` with explicit prior-skill inventory `['F1/CODE']`
5. Every answer terminated on both examinations

**Qualification rule:** ≥2 of 3 `interleaved-f2` seeds pass all conditions AND no control arm passes (including `interleaved-no-rehearsal`, which is expected to fail F1 retention). Otherwise N2.1 is not qualified; the result is recorded as a failure without weakening gates or tuning exams.

**Cost accounting (reported per arm):** optimizer steps, loop iterations, answer tokens (F2 and F1 counted separately), wall time, checkpoint bytes. Marginal F2 cost and all-in (F1 + F2) reported separately; no efficiency claim without matched-cost comparison to scratch.

## Data separation (binding)

- Train / validation / examination are pairwise disjoint (enforced by `validate_copy_lesson` and `validate_code_confirmation`)
- The fresh F2 examination (seed 20261126) is disjoint from the N2 development examination (seed 20261122)
- The fresh F1 retention exam (seed 20261125) is disjoint from the F1 lesson, the 20261115 frozen confirmation, and the 20261124 retention exam
- Sealed examinations are opened exactly once per arm (F2) or twice (F1 retention, before/after)
- The examination never informs checkpoint selection or threshold setting

## Failure and rollback policy (binding)

- Any retention failure or exam failure: arm rejected; accepted F1 parent remains lineage root; no silent reset; no post-hoc threshold changes; no sealed-exam tuning; rollback to parent is the default
- Failure evidence is preserved as-is (checkpoints under `output/`, outside Git)
- Replay percentage or schedule ratio may be tuned upward only as a **disclosed amendment** with both arms re-examined; deletion of any control arm (including `interleaved-no-rehearsal`) is not allowed
- If all trained arms fail, the design goes to a design review (two distinct failed approaches trigger one), not unbounded retries

## Explicitly NOT claimed

- No K0/K1/K2 competence, no natural language, no phonics, no copying of unseen alphabets/lengths
- No proof of continual-learning advantage; one bounded competency on one bounded task family
- No F2 acceptance or promotion on this evidence; acceptance requires separately frozen confirmation + independent review + owner decision
- The interleaved schedule and the 4:1 ratio are hypotheses; they may fail
- Batch-slot dilution is a **suspected mechanism**, not a proven cause; N2.1 is designed to test it, not to confirm it

## Required artifacts (when the run happens, after separate authorization)

`research/f2-n21-retention/` with: protocol + results evidence (JSON, no weights), per-arm training evidence, F1-retention pre/post records, fresh examination digests, cost tables, preserved rejected arms, review report, issue comment with exact commands and exit codes. Weights never committed to Git.

## Tests required with the change

- Fresh examination generation is disjoint from all prior F1/F2 data (unit test)
- Interleaved schedule produces the declared F1:F2 step ratio (unit test)
- `classify_failure` with `accepted_skills=['F1/CODE']` fails closed on missing/duplicate/unexpected retention rows (existing tests cover this; no new training code)
- Full suite: `pytest -q`, `mentra doctor`, architecture tests, file-size checks
