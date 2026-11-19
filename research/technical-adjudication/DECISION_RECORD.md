# Consolidated technical decision record — Mentra V2

Date: 2026-11-19. Author: coding agent, acting under the owner's delegation for
technical prioritisation. This is an **adjudication**, not a feature list.

## 1. What the research established

- **Accepted baseline verified:** `V2/comprehension/facts` (`3092a6e1…`), foundation
  profile 4 layers × 4 heads = 16 head instances, d_model 256, frozen 4096 BPE.
  V1/F3 (`ba465456…`) is archived history and is not the baseline.
- **Real curriculum capability:** the accepted V2 student passes greetings,
  roles, word classes, transformations, theme construction, three-sentence theme
  paragraphs and single-fact passage lookup, each on unseen examples with full
  guard suites. This is frame-and-rule learning, not open language understanding.
- **Head diagnostic** (`research/attention-diagnostic/REPORT.md`): heads are
  *unevenly necessary* (L0H2, L3H1, L0H1, L0H3 catastrophic; several redundant),
  layers differ, random single-head ablation is harmless. **No per-capability
  specialization, no learning-availability measurement.**
- **Metric defect found and verified:** the diagnostic's gold-token log-prob
  used an off-by-one label alignment (masked one position too many). On a
  known-correct SMS, correct `answer_windows` alignment gives loss **0.0001**;
  the diagnostic's alignment gives **17.50**. Exact-match results are unaffected;
  log-probability rankings are invalid and must be recomputed before use.
- **Active capability gap:** step-2 multi-fact passages scored **70%** and was
  rejected (all guards passed, retention +0.08). The accepted model still handles
  only single-fact passages. This is a learning gap, not yet an architectural one.
- **Space:** 13.74 GB of unreferenced binaries removed; manifest preserved.

## 2. What Mentra already supports (retain)

| Research idea | Existing support | Decision |
|---|---|---|
| A Selective iterative coordination | 4 attention layers, residual stream, causal masking | **Retain** — sufficient coordination for current exams |
| B Relational role binding | `V2/meaning/roles` 100% on unseen combinations | **Retain at curriculum level**; no new binding module |
| E Memory/consolidation | Ledger, parent lineage, 15% replay, retention verdicts | **Retain**; do not activate reserved `memory` domain without ADR |
| L Facts → reusable understanding | roles, transformations, construction, paragraph, facts all pass unseen | **Retain and continue** — this is the working direction |
| O Selective knowledge reuse | replay + before/after retention + accepted lineage | **Retain**; no explicit sharing control needed yet |

## 3. Useful but not yet implemented (test before adopting)

| Idea | Gap | Decision | Evidence needed |
|---|---|---|---|
| P Predictive interference control | No gradient-alignment measurement | **TEST FIRST (read-only)** | Cosine/conflict of current-lesson vs replay gradients on the accepted parent |
| Q Representation availability control | Retrieval asymmetry observed; learning availability untested | **Defer** | Gradient conflict evidence + capability-level specialization matrix |
| F Knowledge revision / uncertainty | No uncertainty estimator or counterexample handling | **Defer** | Demonstrated failure on contradictory evidence |
| H Evidence-guided interpretation | No evaluator beyond exact-match exams | **Defer** | A task where the model's first answer is wrong but diagnosable |
| J Progress evaluation / adaptive stopping | Fixed-depth forward pass | **Defer** | Evidence that extra refinement would help a measured task |
| M Higher-order relationships | Untested | **Defer** | Unseen relational transfer exam |
| N Adaptive abstraction depth | Untested | **Defer** | Distinction-preservation + transfer measurements |

## 4. Rejected or deferred without near-term evidence

| Idea | Decision | Reason |
|---|---|---|
| C Event representations | **Defer** | No current task requires event identity; would add structure without measured gain |
| D Event-to-event coordination | **Defer** | Depends on C; no evidence of failure |
| G Unified Representation Dynamics / energy-based reasoning | **Reject for now** | No implementation, high complexity, puzzle results do not imply language gains |
| I Need-driven coordination / MoE routing | **Reject for now** | Adds parameters/routing overhead; no evidence current capacity is insufficient |
| K Uncertainty-directed knowledge seeking | **Defer to owner boundary** | Needs retrieval loop + reserved `memory` domain activation |
| R Representation splitting/recombination | **Defer** | Requires demonstrated persistent conflict; none measured |

## 5. Recommended architecture direction

**No architectural change now.** Keep the frozen tokenizer, 4-layer foundation
student, full-model AdamW, replay and ledger exactly as they are. The project's
progress has come from curriculum design and strict gating, not from architectural
additions. Adopt a change only if a cheap measurement shows a failure that the
current architecture cannot resolve.

Explicit decisions made (no owner input needed):
- **Do not freeze or gate heads based on ablation rank.** Ablation shows necessity,
  not safety of modification.
- **Do not use the diagnostic's log-probability rankings** until alignment is fixed.
- **Do not activate reserved `memory`/`concepts` domains** or add parameters.
- **Preserve the cleanup manifest and all lineage evidence**; no further bulk
  deletion without reconciling lineage again.

## 6. Smallest next experiment (recommended, not started)

Two cheap, isolated steps, in this order:

1. **Read-only gradient-interference measurement** on the accepted parent: compute
   cosine similarity between gradients of a bounded grammar/passage lesson and
   replay/prior-skill batches. No training, no checkpoint writes. This resolves
   whether destructive interference (P) is real before any availability mechanism.
2. **If interference is low:** repair the failed multi-fact passage lesson by
   increasing the passage task's share of training (the same fix that took
   construction from 0% to 95%), keeping all eleven guard exams. This is a
   curriculum fix, not an architecture change. If interference is high, propose a
   single gradient-masking arm for approval.

## 7. Risks and unresolved questions

- Head-to-capability specialization is unmeasured; the ablation ranking is a
  single-seed, coarse intervention (channel zeroing, not weight redistribution).
- Gradient similarity is local update compatibility, not semantic similarity;
  a low-conflict result does not guarantee future retention.
- The +0.40 pathway retention tolerance is a deliberate, owner-authorized scope;
  it must not be widened for architecture experiments.
- Multi-fact comprehension at 70% may be a capacity limit rather than a data-share
  issue; the proposed curriculum repair will distinguish these.
- Expansion (target profile 6×6 or DEN/PNN) requires owner direction and measured
  saturation; it is not self-authorizable.

## 8. Implementation decisions made

None. No source, architecture, training behaviour, checkpoint, config or ledger
was changed in producing this record. One metric defect was identified and
documented; no code was altered to fix it (the diagnostic script lives outside
the repository).

## 9a. Gradient-interference measurement (executed after this record)

`research/attention-diagnostic/gradient_interference.json`: overall cosine
**0.0402** between averaged gradients of a multi-fact passage lesson and replay
on the accepted parent; per-group values near zero (embedding 0.008, layers 0–3
between −0.003 and 0.032), with 10 small negative tensors. No meaningful
destructive interference was detected. This confirms the adjudication: no
interference-control or head-availability mechanism is justified; the remaining
passage gap is a curriculum/data-share problem.

## 9. Verification evidence and model progression

- Accepted ledger: `V2/comprehension/facts`, weights `3092a6e1…`, file present.
- Head diagnostic data: `research/attention-diagnostic/results.json`;
  report: `REPORT.md`; architecture assessment:
  `research/architecture-assessment/ASSESSMENT.md`.
- Metric verification (this turn): correct loss 0.0001 vs diagnostic alignment
  17.50 on a known-correct answer.
- Model progression this turn: **none** — intentionally, per the investigation
  boundary. The next accepted student, if any, will be recorded after the
  proposed experiment is run under the existing gates.
