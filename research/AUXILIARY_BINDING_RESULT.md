# Auxiliary subject→chain binding objective — FALSIFIED (2026-11-26)

Pre-registration: [`AUXILIARY_BINDING_OBJECTIVE_PLAN.md`](AUXILIARY_BINDING_OBJECTIVE_PLAN.md).
Raw per-seed evaluator output: [`AUXILIARY_BINDING_EVAL_RESULTS.jsonl`](AUXILIARY_BINDING_EVAL_RESULTS.jsonl).
Accepted student unchanged: `c91a3c2d…`, checkpoint file SHA `9595fb7f…e558c`.

## Hypothesised mechanism

Additional masked next-token CE on "passage + `Subject: <subject>` → `Chain: <family>`" would encode
a subject-to-chain retrieval relation in the ordinary student, so held binding accuracy would clear
0.90 on unseen subjects/labels/phrasings while all prior skills stayed ≥0.95. A matched
random-label control isolates relationship supervision from extra training volume.

## Executed recipe (unchanged from pre-registration)

Three seeds `27182, 314159, 271831`; 900 steps; λ=0.5; learning rate 1.5e-4, batch 8, clip 1.0;
six candidates (correct + random-label control); nine prior retention exams; fixed gates; paired
adjudication. Both arm fingerprints were verified identical except for the label mapping
(`trainer_sha256`, `tokenizer_sha256`, `optimizer`, seeds, steps, λ, parent and records all match).

## Correct arm — all gates fail

| Seed | Held exact | Yes recall | No recall | Condition min | Sanity | Sealed | Train | Letter Δ | `threehop_broken` | Pass |
|---|---|---|---|---|---|---|---|---|---|---|
| 27182 | 0.4062 | 0.6875 | 0.125 | 0.0000 | 0.2812 | 0.4062 | 0.1250 | +0.1539 | 0.8500 | FAIL |
| 314159 | 0.5312 | 0.5625 | 0.500 | 0.0000 | 0.4375 | 0.4688 | 0.3750 | +0.1043 | 0.6875 | FAIL |
| 271831 | 0.3750 | 0.6250 | 0.125 | 0.0000 | 0.4688 | 0.5312 | 0.4062 | +0.0432 | 0.5750 | FAIL |

`seed_passes=0`; `minib_verdict=FAIL`. Letter retention is within the +0.40 bar on all seeds, but
binding accuracy, yes/no recall, condition accuracy, sanity, sealed and full prior retention all
fail. Eight prior skills remain near 1.000; `threehop_broken` regresses to 0.575–0.850, so the
≥0.95 all-prior-retention gate fails on every correct seed.

## Random-label control — also fails

| Seed | Held exact | Yes recall | No recall | Sanity | Sealed | Train | Letter Δ | `threehop_broken` | Pass |
|---|---|---|---|---|---|---|---|---|---|
| 27182 | 0.5312 | 0.3750 | 0.6875 | 0.4688 | 0.4375 | 0.3750 | +0.0531 | 0.9750 | FAIL |
| 314159 | 0.5625 | 0.3750 | 0.7500 | 0.3125 | 0.5312 | 0.3125 | +0.0476 | 0.6875 | FAIL |
| 271831 | 0.3750 | 0.5625 | 0.1875 | 0.5000 | 0.5000 | 0.5938 | +0.0823 | 0.6875 | FAIL |

`control_seed_passes=0`.

## Paired adjudication

| Measure | Value |
|---|---|
| Correct mean held | 0.4375 |
| Control mean held | 0.4896 |
| Correct beats control seeds | 0 / 3 |
| `correct_supports_mechanism` | `false` |

## Verdict

The hypothesis is falsified under this recipe. The auxiliary objective did not create a
generalizable subject→chain relation: held accuracy is 0.375–0.531 against a 0.90 bar, condition
accuracy is 0.000 on all seeds, and even training accuracy is only 0.125–0.406 — this is not
memorisation of the drills. The correct arm is not better than the random-label control (it is worse
on mean held accuracy and wins no seed), so no gain can be attributed to relationship supervision.
`threehop_broken` retention regressed below the fixed bar. This joins the earlier data-only,
readout and tether failures: four distinct interventions now fail for the same binding-capacity
reason. No gate was widened, no checkpoint promoted, and `c91a3c2d…` remains frozen.

## Raw-field reconciliation

In `AUXILIARY_BINDING_EVAL_RESULTS.jsonl`, `all_prior_retention_measured` is **a gate flag, not a
measurement-status flag**: the evaluator computes it as `min(prior_scores.values()) >= 0.95` and
uses it for the `all_prior_retention>=0.95` gate. All nine prior exams produced numeric scores on
all six seeds (shown in `prior_scores`), so the exams were measured on every seed. `false` on the
three correct seeds means the ≥0.95 bar was missed, driven by `threehop_broken` (0.575–0.850); the
one control seed with `true` is the seed whose `threehop_broken` reached 0.975. The field name was a
misnomer in the committed raw artifact, which is retained byte-identical as historical evidence.
The evaluator now emits `all_prior_retention_passes` for this gate predicate, so future outputs
cannot be misread as a measurement-status claim. The narrative above uses "measured" in the
ordinary sense. No score, gate or verdict changed.

## Integrity of this run

- A first run failed closed on 2/3 seeds because `build_training_records()` depended on a
  module-global ID counter; those candidates were discarded. Fix committed at `7c0b9765` with a
  regression test and cross-process fingerprint checks before the rerun.
- Disk exhaustion interrupted the rerun after two seeds per arm; only the missing seeds were
  retrained from the already-verified fingerprints. No pre-fix candidate entered this adjudication.
- All six candidates passed `verify_checkpoint_provenance()` against their own arm fingerprint.
