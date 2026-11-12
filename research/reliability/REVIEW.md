# Reliability corrections after owner review of PR66

Verified main eca1d95971d09e39b1f70b8116e233b08bb6b14f and actual files on PR59/60.
The supplied review was correct about the remaining selection, K0 access,
qualification and restoration gaps. This task implements reliability corrections,
not another model-learning experiment. Old results are preserved without relabeling.

## Implemented

1. score_operations reports negative-position counts and observed operand lengths.
   SAME requires first/last/all groups at length2 and first/middle/last/all at
   length3, with missing required coverage scored0. Binary class metrics and prior
   retained scores all enter the selection minimum. Selection ranks that minimum,
   then negative public validation answer loss. Training loss no longer breaks
   ties. Qualification thresholds remain in qualifies, independent of ranking.
   Native optimizer tests show a robust subgroup candidate beats higher overall
   accuracy; missing groups, class failures and retention affect ranking.
2. train_academy_k0 fails before data/output side effects unless research_only=True.
   CLI exposes --research-only and README examples use it. Explicit experiments
   remain unaccepted. Normal advancement is deliberately blocked because an
   independently accepted prerequisite/transition mechanism remains unavailable.
   The lower-level corpus trainer remains an infrastructure research path, not
   an Academy admission path. This is safe blocking, not an implemented admission
   validator accepting arbitrary caller-provided evidence.
3. Actual durable candidate restored to a separate workspace directory from
   libfile_39e6293404548191933db0ffc8caabdc. Trusted expected SHA256 and weight
   digest fetched from the committed PR66 research report. Restored SHA256:
   7cebe66f4bba554386543add6908d1e276472049c90ebafa71685ef029ccbaf6.
   Weight fingerprint16df354987af7f9f6bcb605467b50b3c38e2a97c17b228da07f8988da3f317ae.
   Fresh isolated Python (`-I`) loaded safely/strictly and reproduced all8raw
   response-byte/termination records. Accuracy was not assessed by that comparison:
   the candidate's known mistakes must reproduce too. Automated offline regression
   trains real native weights, verifies round-trip logits, rejects corruption before
   loading and rejects wrong weight fingerprints. Provider retrieval was a live
   authenticated check, not a network dependency in offline pytest. This is a fresh
   process restoration test, not a separate human/agent scientific review.
4. Fresh public hard-negative data prepared:256teaching/128validation, balanced
   answer classes and four negative-position categories. All28historical source
   hashes verified; all previous and reserved operand pools plus new recovery
   diagnostic operands excluded.504eligible strings; disjoint teaching/validation
   pools. Raw new public rows saved locally, audit hashes/provenance committed.
   No reserved confirmation EXAMPLE files opened. Reservation metadata is used
   only for exclusion. New data are public adaptive development, not sealed exams.

## Live result with corrected checks

The original candidate is unchanged. On its old PUBLIC validation it still scores
126/128, with first-only14/16. New qualification returns FALSE and selection
minimum0.875. Other negative groups16/16, binary equal64/64/different62/64.
Thus the known first-position weakness is now enforced rather than hidden by
aggregate accuracy. The weakness itself has not been trained away in this task.

65tests passed, changed-source Ruff and wheel/sdist build passed. Original model
and tokenizer hashes unchanged; source modules stay under400lines. Tiny native
training occurs only in regression tests; no new learning/efficiency evidence.

## Reconciliation of open work

PR59's backend research-only guard is adapted to current trainer/CLI without
activating its alternative raw-pattern planner or conflicting ADR0005. PR60's
per-class/cohort reporting and explicit research/parent-check principles agree
with the current safeguards, but its one-byte relation path and stacked graph
are a different implementation. Both remain open; neither old branch was merged,
closed or silently declared superseded. Further reconciliation needs an explicit
scope decision after comparing executable capabilities, not blanket old-branch merge.

## Still outstanding

- First-only comparison mastery remains below target; fresh development data are
  ready for a bounded subsequent teaching trial using corrected selection/gates.
- At least3continuation seeds comparing uniform16 and targeted16 from the identical
  parent, model and datasets with frozen budgets are required for conditional
  robustness evidence. Distinguish continuation randomness from independently
  initialized/trained entire student lineages; the latter needs additional cost.
  Record both acquisition and retention and all prior/replay/new learning costs.
- Independent review, independently prepared protected confirmation and formal
  accepted-checkpoint promotion remain unimplemented/unexecuted. Existing locally
  reserved confirmation does not become independent merely by staying unread.
- No positive selection result, historical test count or restored file alone
  establishes general equality mastery, language readiness or efficiency superiority.

## Reproduction and rollback

Tests/logs and public assessment attached. Live restoration reference contains
byte hashes, predictions and independent-process result; checkpoint binary stays
outside Git. Run check_recovery.py with restored bytes and prediction-reference.json.
prepare_fresh.py reproduces new public data using recorded old local artifacts;
explicit missing/hash-mismatched history fails, and existing outputs are protected.

Revert this PR for code rollback. Preserve original candidate and old report hashes.
Guard and ranking changes are deliberate behavior changes, documented in README;
new exact-source experiments must not be conflated with old protocol outcomes.

## Additional curriculum flaw discovered and corrected for future trials

Historical prepare_scaffolds POS positives were identical strings and negatives
changed only the requested position. A whole-string equality shortcut could solve
all those examples without using the position instruction. Earlier positional
scores therefore support only those narrow exercises; they do not establish
selective positional comparison. Historical generator/output/verdicts are kept
for provenance, but cannot qualify the new selective-comparison requirement.

New public positional contrasts include identical positives, off-target-different
positives, target-only negatives and target-with-other-change negatives. Selection
and qualification now require every context, and missing contexts score0. A whole
string equality oracle gets only75% on the new balanced contrasts; target-index
comparison gets100%. This deterministic negative control is a dataset test, not
a student-model achievement. New POS public rows:128teaching/64validation per
position, derived from the newly unused operand pools; no student trained on them.
Existing public scaffold files intentionally lack required distractor contexts
and will now fail safe qualification. Future studies must use the corrected
contrast files and explicit new source/data hashes, not silently regenerate or
reclassify historical evidence. No protected confirmation example was inspected.
