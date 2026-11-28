# Corrected multi-subject probe — subject-indexed code detected (2026-11-28)

> **Superseded as provisional (2026-11-28).** An independent review found that this run always
> placed the queried subject's fact FIRST, so the decodable signal may be category-of-first-fact
> rather than subject-indexed selection. In addition, `fish`/`insect`/`reptile` superfamily
> mappings were not receipt-verified, the capture read the subject's first token, and layer
> selection reused evaluation subjects. These numbers are retained as historical evidence only.
> `MULTISUBJECT_PROBE_PLAN.md` Amendment 3 preregisters the corrected instrument; no corrected
> result has been produced yet. Do not use this result as the premise for training.

Preregistration and Amendment 1: [`MULTISUBJECT_PROBE_PLAN.md`](MULTISUBJECT_PROBE_PLAN.md).
Raw output: [`MULTISUBJECT_PROBE_EVAL_RESULTS_V2.json`](MULTISUBJECT_PROBE_EVAL_RESULTS_V2.json).
The first invalid run is preserved in `MULTISUBJECT_PROBE_RESULT.md`. Accepted `c91a3c2d…` frozen.

## What changed from the invalid run

Larger balanced pool (1,710 cases, 324 held-out, 108 per class), deduplicated prompts, competitors
drawn only from the same split, and an eight-permutation averaged shuffle control. The stratified
identity control used the full 3,240-case pool with all subjects in both halves.

## Measured result

Held-out chance baseline `0.3333`.

| Layer | Queried | Competing | Shuffle (8 trials) | Identity | Queried recall |
|---|---:|---:|---:|---:|---|
| L0 | 0.3642 | 0.3302 | 0.3136 | 0.8920 | 0.296 / 0.537 / 0.259 |
| L1 | 0.4475 | 0.2840 | 0.3503 | 0.9457 | 0.278 / 0.667 / 0.398 |
| L2 | **0.5463** | 0.2068 | 0.3341 | 0.9623 | 0.426 / 0.500 / 0.713 |
| L3 | 0.4722 | 0.2407 | 0.3391 | 0.9691 | 0.389 / 0.370 / 0.657 |

Controls passed at L1–L3: identity 0.9457–0.9691 ≥0.90; shuffle ≤ baseline+0.05 (0.3833) at every
layer. Best layer L2 margin over baseline: `0.5463 − 0.3333 = 0.2130`, with competing-label accuracy
0.2068 ≤ baseline+0.05.

**Verdict: `SUBJECT_INDEXED_BINDING_DETECTED`.**

## Interpretation — deliberately narrow

At the queried subject's second occurrence, blocks L1–L3 carry a superfamily signal that a fixed
ridge probe reads for subjects never used in probe training, with a competing fact present. The
competing subject's superfamily stays near chance under the same readout, so the signal is
**subject-indexed** rather than merely category-contextual. This is linear decodability in hidden
states; it is not proof of a dedicated circuit, of causal use at inference, or of correct behavioral
answers. The auxiliary objective still failed 0/3 and binding exams remain at chance. No new
learning capability is claimed.

## Integrity

- Checkpoint file SHA `9595fb7f…`, probe source SHA `b4e30f2d…`, case counts and shuffle trials
  recorded; accepted weights `c91a3c2d…` unchanged.
- Full suite 397 passed; focused tests 6 passed at the committed code revision.
- No training, promotion, architecture or threshold change.
