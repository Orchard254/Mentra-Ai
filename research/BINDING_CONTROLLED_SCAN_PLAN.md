# Preregistered controlled subject-to-chain causal scan (2026-11-27)

**Status:** preregistered before execution. Read-only on accepted `c91a3c2d…`; no training, no
promotion, no threshold change.

## Why a new contrast is required

The authorized pathway scan found answer transfer only at the final prompt token and none at passage
roles. Its donor/recipient pairs disagreed about the **question** (donor `yes` for `animal`,
recipient `no` for `plant`/`artifact`) rather than about the **relationship**, so passage-role zero
results cannot close the subject-to-chain question.

Verified constraint from the accepted checkpoint's training receipts: all 900 verified `yes` rows
query `animal`; no verified `no` row queries `animal` (only `plant`/`artifact`). A receipt-verified
same-query/opposite-answer pair therefore does not exist.

**Deviation recorded before execution:** pairs are generated from the *trained templates and
vocabulary items* with novel nonce subjects, so they are **not claimed as accepted TRAIN examples**.
They test whether the accepted network's computation carries transferable subject/chain information,
not whether it memorized a particular training row.

## Design

For each pair:
- Donor: `{a1} is a young {b1}. The {b1} is a {c1}. The {c1} is in the animal group.`
  query `Is {a1} in the animal group?` → `yes` (`c1` maps to `animal`).
- Recipient: `{a2} is a young {b2}. The {b2} is a {c2}. The {c2} is in the plant group.`
  query `Is {a2} in the animal group?` → `no` (`c2` maps to `plant`).
- Same query group, opposite correct answers, different subjects, different chains, identical
  template structure. All role spans must have equal token lengths in donor and recipient.

## Gates (unchanged from the authorized scan)

`N_valid ≥ 40`; candidate ≥0.20; no-transfer ≤0.10; inconclusive band between; sham ≤0.05;
unrelated donor ≤0.10; L0–L3; enforced preflight contrast at ≥3 samples with `min_abs_diff > 1e-6`.

## Interpretation rule

A positive passage-role transfer identifies a position where donor relationship information can
influence the recipient's answer. It is evidence relevant to subject-to-chain information flow,
but not proof of a dedicated representation: the pairs differ in more than one property. A zero
result at a passage role means no transfer detected through that position under this intervention.

No training, promotion, architecture change or checkpoint modification is authorized.

## Unresolved limitation — execution paused (2026-11-27)

Independent pre-run review found that this design still cannot fully remove the confound:
`PARENT_CATEGORY_MAP` contains no parent mapping to a plant/artifact category, so the recipient's
`is a young … / is a tree` chain is not a trained relation; the first version also used `tool` as a
superfamily string, which is not a trained superfamily label. The novel-subject deviation is
recorded, but the **counterfactual chain facts** are not. Under the frozen curriculum there is no
receipt-verified same-query/opposite-answer pair with fully trained chain facts and aligned spans.

Therefore this scan is **not authorized to run**. It needs an owner decision on whether to accept
counterfactual chain facts as a valid causal-probe stimulus, or to close this instrument line.
No scan result should be interpreted until that decision is recorded here before execution.

## Closure decision recorded before any execution

The activation-interchange line is **closed**. Counterfactual chain facts are not accepted as
evidence of learned subject-to-chain binding, and no receipt-verified, span-aligned, same-query
opposite-answer contrast exists under the frozen curriculum. The script and tests remain as a
documented, non-executed artifact with an enforced uniqueness precondition; no scan result may be
produced from them. The accepted `c91a3c2d…` checkpoint is unchanged and no training or promotion
occurred. Any future diagnostic must use semantically valid trained examples and be preregistered
separately.
