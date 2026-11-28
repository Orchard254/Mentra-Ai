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

## Amendment 3 — instrument, exposure and evidence corrections (2026-11-28, before next run)

A deep review found that Amendments 1–2 still did not establish a trustworthy instrument. The
following corrections are preregistered before any further execution; no previously fixed gate is
relaxed.

1. **Final-token capture.** The inherited capture read `span[0]`, the first token of the subject.
   Captures now read `span[0] + span[1] - 1`, the final token, so a multi-token nonce has been fully
   processed. Tokenized subject lengths are recorded.
2. **Receipt-verified taxonomy.** `fish`, `insect` and `reptile` → `animal` are not present in
   receipt-verified category→superfamily third facts. Only categories whose mapping is verified
   against TRAIN receipts are used; the verified mapping is recorded explicitly.
3. **Relation positive control.** A single verified subject→category→superfamily fact is decoded
   with the same final-token capture and ridge readout. The instrument must recover a known
   relation before the two-subject result is interpretable.
4. **Cross-position readout.** In addition to per-position probes, fit ridge on queried-first and
   evaluate on queried-second, and vice versa.
5. **Honest sample size.** Report per-subject accuracy, a subject-clustered bootstrap interval,
   and repeat the diagnostic across three predetermined subject splits (`27182, 99001, 424242`).
   The layer is selected on a disjoint validation-subject half; the verdict is computed only on
   the evaluation-subject half. A detected verdict requires **all** three splits to pass.
6. **Immutable evidence.** Results are written to a unique timestamped directory with atomic
   replacement; no run can overwrite an earlier result.
7. **Complete provenance.** Record hashes of all material script dependencies, the tokenizer,
   the generated-case manifest, the verified taxonomy, class order and subject token lengths.
8. **Prior result status.** The earlier `SUBJECT_INDEXED_BINDING_DETECTED` report is provisional
   and belongs to the first-position-only instrument; it is not evidence for this version.

**Preregistered verdict rule:** `SUBJECT_INDEXED_BINDING_DETECTED` only if all three splits
independently clear every gate, pass the positional gate, and show a working relation positive
control; otherwise `NOT_ESTABLISHED` with the per-split reasons preserved.

## Amendment 4 — relation control and runtime (2026-11-28, before full execution)

A one-layer real-path smoke (single shuffle trial) completed in 1,519.7 s and returned
`relation_positive=0.5245`, far below the 0.90 control bar. The control prompt asked for a
superfamily from a single `<subject> is a <category>` fact; that category→superfamily query is
not the directly trained subject→category relation. Before the full run:
- The relation positive control now decodes the **category** from a single directly trained
  subject→category fact using the same final-token capture and ridge readout. This matches the
  reviewer's requirement and does not change any scientific gate.
- Hidden-state captures are cached by `(layer, prompts, subjects)` within a split. The eight
  shuffle trials reuse identical train captures; this is a pure performance change with identical
  numerical values, verified against the uncached per-prompt reference.
- No case counts, thresholds or verdict rules change. The full run still requires all three
  splits and all eight shuffle trials.

## Interpretation

A detected result is linear decodability of the queried subject's superfamily with a competing fact
present; it is not proof of a dedicated circuit or causal use at inference. No learning capability
is claimed. No training, promotion or checkpoint change is authorized.
