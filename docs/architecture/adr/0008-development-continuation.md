# ADR 0008 — V2 development continuation and measured replay

2026-11-15, implementing #147 under locked #143. Self-reviewed under the owner's
explicit waiver of a separate reviewer. Activate the existing curriculum domain
with actual V2 development acceptance behavior and tests; do not activate memory,
teachers or concepts. The reserved-domain policy test is updated to require the
real planner/tests while continuing to reject legacy Academy/memory claims.

The immutable V1 model, lesson code, F1/F2 evidence and Academy contract remain
unchanged. V2 development acceptance is not official F1/F2/K0, sentence mastery,
sealed confirmation or G00 passage. Existing historical domain README descriptions
predate this activation; the executable registry and this ADR give current status.

Before teaching, pin a development policy: training and public heldout loss must
both improve strictly over the lesson's initial weights; prior-stage public losses
may increase by at most **0.25 nats per stage**, with identical source digests and
complete prior coverage. This modest-loss tolerance is a development policy, not a
proof of perfect retention. Nonfinite/missing metrics, unchanged weights, incomplete
budget or failed prior-stage retention rejects the candidate. Policy amendments
cannot silently accompany a lesson; the active policy must match the accepted
parent's recorded policy. This default is selected before new-lesson target runs.

Each new lesson loads the most recent hash-verified accepted V2 development parent,
never a newly initialized substitute. Its initial weight fingerprint must equal
that exact parent. Preserve every candidate, reset AdamW explicitly at the boundary,
record global/per-lesson counters and source hashes. A new source/lesson is separate
from exact same-run recovery, which retains optimizer/sampler/RNG and rejects changed
sources/protocol/tokenizer. Prior accepted source content must remain hash-identical.

For a lesson with N token presentations, allocate floor(0.15*N) old-lesson labels
using a cumulative per-step quota, and N minus that quota current labels. This has
less than one-token rounding error from 15% and is accounted in checkpoint fields.
Rows remain document-isolated; masks determine token presentations, not row counts.
Public per-stage retention losses and identical-seed model samples are collected
before/after. No grammar rules or teacher output replace the model.

Ledger decisions are immutable JSON records; an atomic accepted pointer advances
only on pass. Rejection leaves the most recent accepted pointer unchanged and
preserves the failed candidate/report. An exclusive local lock prevents concurrent
acceptance races. Final official skill promotion still needs its own specification
and evidence. Tests use disposable smoke ledgers, clearly labeled by profile.
Rollback code via revert; rollback model use the unchanged accepted pointer.
