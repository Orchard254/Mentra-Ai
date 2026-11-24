# Learned-query harness note (2026-11-24)

## First run INVALIDATED (null bug, not a result)
The first learned-query run reported exact 1.0 AND shuffled null 1.0 on all seeds. The exact was
real; the null was malformed: it permuted statement hidden states and then REMAPPED the model's
prediction back through the permutation (`perm[argmax]`), which guarantees a hit for a content-based
model — it was a second copy of the real test, not a null. Verified by logic check.

## Proper null (fixed)
Permute statement hidden states `ss[:, perm]` but do NOT remap the prediction. A content-based model
selects the target statement's NEW position `perm.index(t)`, so comparing `shuf_pred == t` yields
~chance — the correct control. Fixed and re-run; verdict read only from the corrected run's
`learned_query_out/results.json`.

## Discipline
Same class of bug as the earlier word-shuffle null (`COMBINED_VARLEN_RESULT.md`) — a "control" that
preserves the signal is not a control. Rule 1 applied: a passing number from a broken harness proves
nothing. No gate widened; accepted student `c91a3c2d…` frozen throughout.
