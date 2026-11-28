# Preregistered multi-subject binding probe on accepted `c91a3c2d…` (2026-11-28)

**Status:** preregistered before execution. Read-only; no training, promotion or threshold change.

## Question

When a passage states TWO different subject→category facts, does the hidden state at the queried
subject's second occurrence encode the superfamily belonging to THAT subject, rather than the
competing subject's superfamily? This is the missing subject-indexed binding test.

## Stimuli

Built only from receipt-verified `category_relation_lesson` TRAIN facts (`<subject> is a <category>.`),
deduplicated by passage, with `SUPERFAMILY[category]` giving `animal`/`plant`/`artifact`. Each probe
passage joins two facts with different subjects and different superfamilies:

`A is a C_A. B is a C_B. Is A in the S_A group?\n`

The superfamily words are **not** stated in either fact, so the queried label cannot be read from
future tokens; the model must apply the learned category→superfamily map and select the queried
subject. Both facts are individually trained and semantically valid. Categories overlap across
train/test; subjects are disjoint, and fact pairs never repeat across partitions.

## Method and controls

- Capture block L residual output at the queried subject's **second occurrence** (after the complete
  passage), L0–L3, with the accepted checkpoint loaded by expected SHA under `@torch.no_grad()`.
- Fixed-alpha ridge probe from hidden state to the queried superfamily; balanced classes; split by
  subject; report accuracy, true per-class recall and per-layer provenance.
- **Positive control**: subject identity on a **subject-stratified** half-split over the same
  subjects (disjoint halves, every subject with ≥2 cases present in both), same position; must
  reach ≥0.90 at some layer. A plain row-random split was rejected because it can leave subjects
  present only in the test half, making part of the control structurally unlearnable.
- **Negative control**: shuffled superfamily labels; gate ≤ measured held-out baseline + 0.05.
- **Competing-label control**: score the same predictions against the OTHER subject's superfamily;
  must stay ≤ baseline + 0.05 for a subject-specific verdict.

## Fixed gates (declared before execution)

- Identity ≥0.90 at some layer and shuffle ≤ baseline+0.05 at every layer; otherwise
  `INSTRUMENT_INVALID`.
- Queried accuracy > baseline+0.10 AND competing accuracy ≤ baseline+0.05 →
  `SUBJECT_INDEXED_BINDING_DETECTED`.
- Queried accuracy ≤ baseline+0.05 → `NO_SUBJECT_INDEXED_CODE`.
- Otherwise `INCONCLUSIVE`. No threshold is widened after the run.

## Amendment 1 — larger pool and calibrated controls (2026-11-28, before rerun)

The first run was `INSTRUMENT_INVALID`: only 21 held-out cases, shuffle accuracy 0.4762/0.4286 at
L0/L1 against a 0.3833 gate, and identity ≥0.90 only at L1. The controls were too noisy at that
sample size, not evidence about binding. Before any rerun:
- Generate several distinct competitors per verified fact and cap facts per subject, so the balanced
  held-out pool is substantially larger while every fact pair stays within its split.
- Average the shuffled-label control over multiple fixed permutations; gate on the mean.
- Keep the subject-stratified identity half-split over the full unbalanced pool, with every eligible
  subject in both halves.
- Record the case counts, number of shuffle permutations, all accuracies and the checkpoint/source
  hashes. All scientific gates and the interpretation rule are unchanged.

## Amendment 2 — positional counterbalance (2026-11-28, before second rerun)

An independent review found that Amendment 1's prompt template always placed the queried subject's
fact **first** and the competing subject's fact second. The detected signal could therefore be the
superfamily of the first fact rather than the queried subject's chain. Before any further run:
- Emit both orders for every fact/competitor pair: queried-first (`Fact_A Fact_B Is A…?`) and
  queried-second (`Fact_B Fact_A Is A…?`), with an explicit `position` field.
- Balance the held-out pool by `(position, superfamily)` so each position is independently
  balanced; keep subject-disjoint splits, same-split competitors, dedup and the identity control.
- Capture at the queried subject's second occurrence in **both** orders; the readout position is
  found by subject span, so it is not a fixed token offset.
- Record per-position queried accuracy, competing accuracy and case counts.
- **New positional gate (strengthening, not a relaxation):** a `SUBJECT_INDEXED_BINDING_DETECTED`
  verdict stands only if, at the selected layer, both positions individually clear queried accuracy
  `> baseline+0.10` and competing accuracy `≤ baseline+0.05`; otherwise the verdict is
  `POSITION_CONFOUNDED`. All pre-existing gates and thresholds are unchanged.

## Interpretation

A detected result is linear decodability of the queried subject's superfamily with a competing fact
present; it is not proof of a dedicated circuit or causal use at inference. No learning capability
is claimed. No training, promotion or checkpoint change is authorized.
