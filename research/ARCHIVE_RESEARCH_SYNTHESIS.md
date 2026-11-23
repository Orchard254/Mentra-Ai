# Archive research review — synthesis (2026-11-23)

Four read-only agents searched the archive (commit `606169f40461ac0fc3e27b7f38beade5edcd1df1`,
ref `archive/pre-rebuild-2026-11-12`) for prior work bearing on the two-hop diagnosis and the
copy/relation gaps. Original verdicts preserved verbatim; nothing reinterpreted or upgraded.
Load-bearing claims re-verified locally with `git show` at that SHA.

## 1. Category-membership ("is a") relation — NONE in archive
No hypernym / "is a" / kind-of / class-inclusion experiment exists in any of the 408 archive
blobs. Nearest work (V0.25 hidden semantic factors, V0.27 relation-records) is role/record tasks.
"Unseen words" in the archive are five-letter role-binding strings, never taxonomy operands.
The `"is a"` template is **current-tree only** (`scripts/sanitize_kicd.py:72`,
`scripts/kicd_lineage.py:97`), not archive and not in the accepted student's training.
⇒ No archive precedent to reuse; a one-hop relation lesson would be genuinely new.

## 2. Copy mechanism — byte-alphabet copy PROVEN, unseen-token-ID copy untested
- `mentra/copy_curriculum.py` (V0.5): verbatim `Copy: {s}\nAnswer: `, 9-letter byte alphabet,
  disjoint 1500/90/90 split. `RESULTS_V0.5.md`: copy test **0/90 → 89/90 (98.9%)**.
- BUT: *"did not spontaneously transfer to novel-name or action extraction"* (new actor 0/12,
  action 0/12); *"Do not promote this checkpoint as a broadly improved language model."*
- V0.6 span copy only 53.3%; V0.34–V0.37 copy→actor/span variants not qualified for promotion.
- No pointer/copy-head mechanism and no held-out **token-ID** test in the archive.
⇒ The gap is now precise: copy works for held-out **byte strings**; V2 tied-head emission of
**token IDs never trained as outputs** remains untested in the archive and failed in our scratch
test (0.000 all seeds). These are different tasks — do not conflate them.

## 3. Chaining / composition — mostly negative, one narrow bridge
- V0.18: 31/32 exact answers and 7/8 complete sentences for new combinations in the **same**
  format, but **0/8 and 0/16 for changed formats** → *"STRUCTURAL TRANSFER FAILED."*
- V0.25: *"Negative result for compositional transfer"*; voice×negation 0/48.
- V0.26: narrow positive — polarity bridge **46/48** vs 0/48 control, but all-four only 1/48
  (auxiliary bridge helped one component, not joint binding).
- V0.27: held-out direct QA 29/160 vs relation-records 0/160; *"Do not promote or enlarge
  Mentra because of V0.27."*
- Failure causes named: memorization of positional slots, forgetting, joint role binding,
  underfitting. No literal two-hop/transitive experiment exists.
⇒ Prior composition work failed at structural/format transfer and joint binding — consistent
with the current first-hop diagnosis. Chaining is not established by the archive.

## 4. Positive transfer / retention / memorization — cautionary
- V0.46-a2: **INCONCLUSIVE_PRETRAIN** (6/10 seeds only; ~8–10× total examples). V0.45:
  **NEGATIVE_TRANSFER_CONFIRMED** (slower 10/10). `PROJECT_STATUS.md` scorecard: prior learning
  reducing later-skill cost → **NO**. Strict-disjoint reuse beat no-reuse on 2 seeds but report
  says *not* proof of progressively cheaper total cost.
- Forgetting: shared/frozen methods failed full 6-task retention across 3 seeds; only weight
  isolation retained mastery, and that is *not* proof of transfer.
- Memorization: V0.4a taught paraphrases improved but untrained forms **dropped 38.1%→28.6%**;
  V0.27 new names 0/64. *"scientific transfer remains UNPROVEN"* (`NEURAL_TRANSFER_DIAGNOSTIC`).
⇒ Any new-relation lesson must pre-register retention and untrained-form gates, not just new-skill
accuracy or training loss.

## Net effect on decisions
- The two-hop pilot diagnosis is **unchanged and strengthened**: first-hop relation coverage is
  the root cause; no archive result contradicts this. (One wording correction applied to
  `TWO_HOP_PILOT_DIAGNOSIS.md` re: where the "is a" template lives.)
- The archive makes a one-hop category-relation lesson the only justified next experiment, but
  lowers expectations: design must include a matched control, untrained-form retention, prior-skill
  retention, and a ≥2-of-3 seed bar. No evidence suggests chaining will work even after one-hop.
- The copy-capability gap is narrowed but not closed: byte-string copy is proven in the archive;
  V2 unseen-token-ID copy is still open and our scratch test failed it.

## Governance
Read-only. Four subagents + local `git show`; no checkout, no file edits to source/checkpoint/ledger,
no training, no CPU experiment. Accepted student `98cec6c3…` verified intact. The only file
changes were documentation corrections/synthesis (this file and `TWO_HOP_PILOT_DIAGNOSIS.md`).
No experiment authorized or started; awaiting owner decision.
