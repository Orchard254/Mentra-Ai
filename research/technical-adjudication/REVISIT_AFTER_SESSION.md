# Revisiting the 13 research ideas after the 2026-11-21 evidence

The decision record listed 18 ideas; 5 were retained (A, B, E, L, O). This
document revisits the other **13** — the 7 "test before adopting" (P, Q, F, H,
J, M, N) and 6 "rejected/deferred" (C, D, G, I, K, R) — against measurements
made this session. Only read-only evidence and curriculum changes are cited;
no new architecture has been adopted.

## Ideas whose "evidence needed" is now satisfied

### P — Predictive interference control → TESTED, negative
The record required the cosine/conflict of lesson vs replay gradients. Measured
earlier: overall gradient cosine **0.0402**, per-group near zero
(`attention-diagnostic/gradient_interference.json`). This session added: the
readout-alignment aux loss target and the four data arms never triggered a
guard collapse from interference. **Verdict unchanged:** no destructive
interference; no interference-control mechanism justified.

### Q — Representation availability control → measured, mechanism localized
The record required "gradient conflict evidence + capability-level
specialization matrix," and deferred it. This session supplied the missing
capability-level probes:
- role identity encoded at layers 1–2 (0.82 vs ~0.5 shuffled control);
- tied head reads taught identity 0.983 at the correct token position;
- unseen-noun copy: `||e_correct|| > ||e_winner||` (not magnitude),
  `cos(h,e_correct) 0.168 < cos(h,e_winner) 0.241` (readout basis);
- attention-to-source high and equal for success/failure (0.62 vs 0.56);
- four data/method arms plateau at 85–88%.
**Verdict:** representation availability IS the bottleneck, localized to the
final-state→tied-head basis alignment. The cheapest fix (readout-alignment aux
loss, no new params) is being gated. NOT an expansion or new head.

### F — Knowledge revision / uncertainty → evidenced at curriculum level
The record required "demonstrated failure on contradictory evidence." This
session found the closest thing: **false abstention** — the student said
"I do not know." when the answer WAS in the passage (miscalibrated uncertainty),
and confidently answered with a familiar noun when it should abstain. The
accepted `uncertainty-repair` lesson used those errors as the selection signal.
**Verdict:** uncertainty miscalibration is real and was repaired, but this is
curriculum-level counterexample handling, not a parametric knowledge-revision
mechanism. F stays deferred as architecture.

### H — Evidence-guided interpretation → evidenced at curriculum level
Required "a task where the model's first answer is wrong but diagnosable." The
two-fact verification failure was exactly that: 8/10 errors were `no` answered
`yes`, diagnosed as template-match shortcut; a minimal pair fixed it to 95%.
**Verdict:** diagnosis-guided lesson design works; no dedicated evaluator
module was added. H stays deferred as architecture.

### K — Uncertainty-directed knowledge seeking → partially evidenced, boundary unchanged
Required a retrieval loop + reserved `memory` domain. This session built an
uncertainty-guided **rehearsal selector** (fragile-example anchors) and an
error-selected lesson loop — but kept it at the curriculum/data level, NOT by
activating the reserved `memory` domain. **Verdict:** the "seeking" is selecting
the next lesson from measured uncertainty; the reserved-domain activation
remains at the owner boundary, unchanged.

## Ideas still without new evidence (unchanged decisions)

- **J** adaptive stopping: fixed-depth forward pass has no new evidence that
  refinement would help; still deferred.
- **M** higher-order relationships: no unseen relational-transfer exam run;
  still deferred. The role probe was about identity readout, not M.
- **N** adaptive abstraction depth: no new distinction-preservation/transfer
  measurement; still deferred.
- **C/D** event representations & coordination: two-fact verification is
  within-passage, not event identity; no new evidence; still deferred.
- **G** unified representation dynamics / energy-based: still rejected.
- **I** need-driven coordination / MoE: still rejected — no evidence current
  capacity is insufficient; in fact gradient interference is ~0 and the gap is
  readout alignment, not capacity.
- **R** representation splitting/recombination: still deferred — no persistent
  conflict measured; the readout issue is alignment, not competing contents.

## Meta-pattern across all 13

Seven ideas (P, Q, F, H, K + the retained L/O) reduce to ONE root cause found
this session: **correct information exists but a prior wins at the decision
point** (template match, familiarity, false abstention, frequent byte-pair).
Every successful fix made the discriminating evidence the only reliable signal
via a minimal pair or an error-selected lesson — a curriculum/learning-method
change, never an architecture addition.

The adjudication's §5 conclusion ("no architectural change now; progress comes
from curriculum design and strict gating") is **confirmed and strengthened** by
this session. The one exception under evaluation is Q's readout-alignment loss,
which changes the *learning method* while keeping parameters, shapes, tokenizer
and lineage fixed. If it passes, it is a method improvement, not an architecture
change — consistent with the original decision.

## Status
Read-only synthesis. No decision reversed without evidence; no reserved domain
activated; no expansion. Updates the record rather than rewriting it.
