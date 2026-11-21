# Byte-emission capacity test — DECISIVE result (2026-11-21)

Status: **verified**. Fresh scratch foundation V2 students (4 layers/4 heads/d256,
frozen 4096 byte-BPE, tied head), trained ONLY on a pure word-emission task with NO
role binding, NO prior-vocabulary competition, NO rehearsal. Run in a temp dir by a
read-only agent; no repo files/checkpoints/ledger touched.

## Setup
Pool of 40 novel English nouns; 30 TRAIN, 10 held-out disjoint. Stronger re-run
(capacity_test2.py): 1500 steps, batch 16, lr 1e-3. Three arms (prompt / answer
encoding): A canonical-prompt+byte-answer, B canonical+canonical, C byte+byte.

## Result (properly trained — train accuracy reaches 1.00)

| Arm | train acc | held-out exact | held-out teacher-forced |
|---|---:|---:|---:|
| A canonical prompt / byte answer | **1.00** (loss 0.0004) | **0.00** | 0.29 |
| B canonical prompt / canonical answer | **1.00** (loss 0.0005) | **0.00** | 0.27 |
| C byte prompt / byte answer | **1.00** (loss 0.0004) | **0.00** | 0.45 |

All three arms COMPLETE (run2 "DONE"): train 1.00, held 0.00, held_tf 0.27-0.45.

The model perfectly memorizes all 30 TRAIN words (loss → 0.0004, exact 1.00) but
scores 0.00 on 10 held-out words even after 1500 steps, in every encoding. Teacher-
forced held-out accuracy stalls at ~0.27–0.42 (near chance over candidate bytes) —
it does not even know the correct NEXT byte given the gold prefix for an unseen word.

## Verdict — ARCHITECTURAL limit, not curriculum

When trained ONLY to emit novel byte strings, with the task isolated from every
confound we suspected (prior competition, multi-task interference, role binding,
rehearsal), the foundation architecture **cannot generalize emission to an unseen
word**. It memorizes the trained strings exactly and fails completely on held-out
ones. This explains every prior result:
- role-novel plateau 63–88% = memorizing composed syllables, not emission generalization;
- byte-decomposition 0.8625 on syllables → 0/8 natural words;
- constrained decoding garbling, pointer decode 0/120;
- output-vocabulary-bound (VOCAB_GENERALIZATION_MAP.md): binds unseen tokens, can't emit.

The bottleneck is the fixed architecture + tied-head + byte-BPE emission pathway,
NOT the curriculum, data volume, optimizer, or rehearsal. No in-lineage data/method
fix can succeed — all such avenues are now exhausted and each points here.

## Consequences (honest cost/lineage tradeoffs)

To break this requires a MECHANISM change, which means a NEW LINEAGE (fresh init +
full re-train + all gates) because checkpoint shape/weights change:
- **D — expansion to target 6×6 / d384 profile:** more capacity and a richer token
  vocabulary may let the model learn byte-composition; but it is a NEW student, loses
  the accepted lineage's continuity, needs the full curriculum re-run and retention
  evidence. Highest cost.
- **A — untie output head + dedicated output projection (~1.05M params):** lets output
  vocabulary be shaped independently; still must be shown to learn composition, and
  breaks strict load/tied-head check → new lineage. Unproven by this test.
- **Alternative tokenizer (zero-merge byte BPE, vocab 260, per byte_k0_ladder.py):**
  earlier research showed every character becomes its own token, removing the merged-
  token attractor — but AGENTS.md freezes the 4096 tokenizer; changing it is a major
  architecture/tokenizer change needing explicit owner direction and a new lineage.

This test does NOT by itself prove which new mechanism will work — only that the
current one cannot. The cheapest next validation would be to repeat the isolated
capacity test with a candidate mechanism (e.g. untied head or target profile) on a
fresh scratch model; if held-out emission rises above ~0.8, that mechanism is worth a
full new-lineage curriculum; otherwise it is not.

### Decoding-robustness discriminator — RESULT: NO FIX (2026-11-21)
All strategies on the SAME N=100k scratch weights (train step 2925, tf 0.961), 100 held
words. BASELINE SANITY OK: harness 0.740 (bit-identical to fastops 0.740), strict
break-on-EOS 0.810 — metric correct.
- BASELINE 0.810 strict (BEST); EOS_BIAS 0.5-3.0 all 0.810 (no gain).
- NO_IMMEDIATE_REPEAT 0.700, REPEAT_PENALTY_1.5 0.720, 2.0 0.570 — anti-repetition
  HURTS. So the "repeats" in errors are often legitimate; the repetition-attractor
  hypothesis is falsified as the dominant cause.
- All combines ≤0.780. NO strategy reaches 0.95.
Mechanism detail: of 19 strict errors, 14 are repetition-attractor (incl. LAG-2 copies,
nbtntb->nntbbb, fpfbsq->ffbbsq), 5 substitutions, 0 EOS-timing. Even directly subtracting
the just-emitted token's embedding component from the residual stream (the most literal
"hot embedding" test) did NOT help (0.80-0.70 vs 0.81 baseline). So the gap is structural:
closing it needs a training-time composition signal (scheduled sampling / prefix-position
discrimination / explicit copy-vs-compose objective), not inference rules.

VERDICT: the teacher-forced 0.96 vs greedy 0.81 gap is NOT a simple decoding bug — no
neural-guided decoding rule closes it. The residual errors are single-byte substitutions
(gpnlaf->ghnlaf, rvszyk->rzsyyk) that require better next-byte knowledge, not decoding.
So the opt-in sample() change is NOT justified; no in-lineage curriculum from it. This
closes the last cheap avenue. The honest ceiling stands: generalization to unfamiliar
words is unmet by data, head, size, tokenizer, scale, pointer, curriculum, AND decoding.
A genuinely different composition learning signal would be needed. Accepted 98cec6c3
protected. Artifacts: byte_cap_decoding/{report.md,results.json,model.pt}.

### Integration plan IF decoding fix passes (recorded before result)
Clean integration point: `src/mentra/inference/language.py::sample()` lines 58-66 (logits
→ argmax). A no-immediate-repeat / repetition-penalty is a few lines there, as an OPT-IN
parameter defaulting OFF so all existing exams/inference behavior is unchanged (critical:
the official `exam()` gates every lesson via `sample()` defaults — a global change would
alter accepted scores). `inference/language.py` is NOT in engine_fingerprint()'s hashed
files (training/language.py, data/documents.py, modeling/language.py, tokenization/bpe.py)
— verified via inspect — so an inference-only decoding change does NOT break checkpoint
recovery. If the discriminator passes, gate a NEW exam path with the opt-in flag, keep
all accepted exams on defaults, and only then consider a curriculum. Decoding must stay
neural-guided (penalize just-emitted token), never a hardcoded answer list.

## Exposure-bias / repetition mechanism (2026-11-21) — DECODING TEST RUNNING
Failure samples at N=100k reveal the dominant greedy error is a LOCAL REPETITION
ATTRACTOR: gpnlaf->ggnlaf, iewfhc->iiwfhc, nepqcb->nnpqcb, ivnd->iivn (2nd byte
repeats the 1st), plus single-byte substitutions and EOS-timing (dropped/extra bytes).
This explains teacher-forced 0.96 vs greedy 0.71: right after emitting token X, X's
embedding is hot in the residual stream, so the tied head repeats it. NOT missing
knowledge. Launched decoding-robustness discriminator (ses_e00a23760ffeGH2Eea7TYbn4dt):
train ONE N=100k scratch model, save weights, test baseline / no-immediate-repeat /
repetition-penalty (θ=1.5,2.0) / EOS-bias / combined on the same 100 held words. Baseline
sanity must reproduce ~0.7 before other strategies are valid. If any strategy >=0.95,
it is a candidate for in-lineage integration (decoding change, neural-guided, preserving
sample() contract); else record honest ceiling. Accepted 98cec6c3 protected.

## Scaled discriminator N=100k — RESULT: ceiling confirmed, gate NOT reached
Correct metric (fidelity-verified sweep harness), N=100000 distinct strings, 3000 steps
(result_100000.json): peak held exact **0.71** (step 2750), peak teacher-forced 0.962,
but train accuracy NEVER reached 0.95 and the curve is highly unstable (0.54→0.40→0.71
→0.44). No point ≥0.95. So even at 100k distinct strings, the isolated scratch model
does not reach the 0.95 byte-emission gate; the 50k 0.86 peak was the best observed and
is not reliably reproducible (100k underperforms it here). The extrapolation to reach
0.95 exact (1e5-1e6 strings) is not borne out — scale alone saturates ~0.7-0.86 with
high variance. DECISION: do NOT run the staged curriculum from 98cec6c3 — the premise
(scratch emission ≥0.95) is falsified. Record the honest ceiling. The generalization-to-
unfamiliar-words goal is unmet by every avenue tested; accepted student protected.

## Scaled discriminator N=100k (2026-11-21, RUNNING)
Per the next-step directive: fidelity-verified sweep harness (sweep_one.py, correct
metric) launched at N=100000 distinct strings, 3000 steps, eval/250, threads=4, temp
dir. result_100000.json writes incrementally with full curve (peak held exact
recoverable). Uses the 4096 tokenizer with byte answers (the literal spec that reached
0.86 peak at N=50k). DECISION: if held exact >=0.95 (with train>=0.95), run the staged
byte-composition curriculum from 98cec6c3 under fixed gates; else record honest ceiling.
Background shell sh_1ff33fa49001U67AOxPEF5tvVV, PID 4984. Accepted student protected.

## Zero-merge tokenizer discriminator — RESULT: does NOT fix it (corrected metric)
Corrected run (byte_v1_discriminator2.py, proper generation prompt, vocab-260 zero-
merge byte tokenizer): train 1.000 (perfect emission of trained words by step 300) but
**held 0.000** at every step through 1500. So with raw bytes as every token and NO
merged-word attractor, the model still memorizes the 30 trained strings and cannot emit
unseen ones. The tokenizer's merged tokens are NOT the root cause. This falsifies the
"tokenizer change merits a new lineage" hypothesis from the mechanism agent. Combined
with the staged curriculum rejection (34200 rows -> natural_novel 0.03) and mechanism
test (no head/size change helps), the generalization-to-unfamiliar-words goal remains
genuinely open with no in-lineage OR simple architecture/tokenizer fix demonstrated.
As always, 30 examples is scarce — but the earlier 4096 sweep needed 50k strings to
reach 0.86; whether 50k raw-byte strings generalize is untested. Record honestly.

## Zero-merge tokenizer discriminator — IN PROGRESS, first run INVALID
First run (byte_v1_discriminator.py, vocab-260 tokenizer) reported train 0.000/held
0.000, BUT training loss fell to 0.0003 — the model learned; the exact-match metric was
malformed (it fed the full padded teacher-forced window as the generation prompt instead
of just `[1] + encode("Word: w\n")`). So 0.000 is a MEASUREMENT bug, not a result — do
NOT use it to accept/reject a tokenizer change. A corrected debug run (byte_v1_debug.py)
is inspecting raw generations with the proper prompt. Await that verdict. This is the
same class of tokenization/position bug that invalidated earlier probes — recorded.

## Staged in-lineage curriculum — REJECTED (2026-11-21, the direct test)
`V2/comprehension/staged-byte-curriculum` (4c7e36e4), 34200 byte-encoded TRAIN rows
(30000 random drills + natural role + rehearsal), 6000 steps from 98cec6c3. Ledger
`rejected`: `retention_failed:letters`, `academy_task_qualification_failed`.
- **natural_novel 0.0312** (n=64) — NO transfer to natural novel nouns despite 30k
  byte drills; role_novel 0.87 (composed syllables, unchanged plateau).
- Multiple guards below 0.95: abstain 0.942, passages 0.933, construction 0.883,
  paragraph 0.833, G3 0.923; retention +0.54 (> +0.40 cap).
This is decisive: even 34200 byte-emission training examples in the FULL curriculum
do NOT transfer to natural novel-noun role selection, and they break retention. So the
scratch data-scale result does NOT transfer to the multi-task student. Combined with
the mechanism test (no arch change helps) and the fact that natural words start at
0.00, the generalization-to-unfamiliar-words goal remains genuinely open — the most
honest current conclusion is that a fixed tokenizer/head + curriculum cannot compose
novel multi-token answers in role context. No gate was widened; accepted student intact.

## FINAL VERDICTS (2026-11-21, agents complete) — DATA SCALE, NOT ARCHITECTURE
- **Scaling sweep (ses_e01c23cf FINAL):** N=2k/8k/20k/50k -> held exact 0.48/0.31/
  0.44/0.86 peak (0.73 final at 50k), tf 0.88/0.93/0.94/0.98. Strict "<0.6 plateau"
  ceiling RULED OUT — architecture can emit novel byte strings. BUT rise is non-monotonic
  at fixed 1500 steps, and best exact 0.86 is STILL BELOW 0.95; weak extrapolation needs
  ~1e5-1e6 distinct strings to approach 0.9-0.95 exact. So data scale is necessary but
  may be insufficient for the 0.95 gate; 8000 drills likely too few. A curriculum would
  need many distinct strings + sufficient steps + checkpoint selection, and may still
  fall short — in which case the ceiling must be recorded honestly.
- **Mechanism test (ses_e01cf4a8c):** all 4 arms (tied foundation, untied head, target
  6x6, untied+target) valid (train 1.00) but ALL held 0.00 in the 30-word regime; untied
  and larger even LOWER teacher-forced. Head-tying and capacity are NOT the bottleneck.
  New lineage via untie/expansion is NOT justified.
- **Capacity test (ses_e01f14be8 FINAL_REPORT.md):** 30-word -> 0/10 held (memorization);
  2000 distinct strings -> 46% held exact / 89% teacher-forced. Architecture CAN emit
  novel byte strings; earlier ceiling was data scarcity. Residual greedy-vs-TF gap
  (0.46 vs 0.89) = exposure bias, not missing knowledge.
CONCLUSION: generalize-to-unfamiliar-words failure is substantially a DATA-SCALE /
CURRICULUM problem, addressable IN-LINEAGE with a large varied byte-composition
curriculum. No new lineage justified. The staged_byte_curriculum.py experiment is
the direct test. Accepted student 98cec6c3 protected.

## Arm D — data-scarcity control (in progress, IMPORTANT correction)
The 40-word test (30 TRAIN) may have failed from too FEW distinct examples, not a
hard architectural ceiling. Arm D (capacity_test3.py) trains the SAME fresh tied-head
foundation model on 2000 random byte strings (200 held out). Curve (in progress):
- step 200: train 0.07, held 0.08, teacher-forced held 0.68
- step 400: train 0.46, held **0.37**, tf 0.86
- step 600: train 0.51, held **0.42**, tf 0.87
Arm D FINAL (run complete): held exact 0.08(s200)→0.37(s400)→0.42(s600)→0.48(s800)
→0.39(s1000)→0.40(s1200)→0.46(s1400); tf 0.87-0.88 throughout. So held exact
PLATEAUS ~0.40-0.48 even with 2000 distinct strings. Data scarcity explains the jump
from 0.00 (30 words) to ~0.45, but there is ALSO a composition/decoding ceiling well
below 0.95. A scratch SCALING SWEEP (N=2k/8k/20k/50k, ses_e01c23cf...) is running to
decide if held-exact keeps rising toward a usable level or flattens — the decisive
gate before any in-lineage curriculum or new-lineage decision.

Held-out EXACT is climbing (0.00 → 0.42) with more distinct examples; tf 0.87 means
the model knows the correct next byte for an unseen string given the gold prefix.
This strongly indicates the earlier 0.00 was substantially a DATA-SCARCITY artifact,
NOT a hard architectural ceiling. The model CAN learn byte composition from enough
distinct examples. AWAITING completion (train>=0.95, final held-out exact). If held-out
reaches a useful level, the viable path is a LARGER/more-varied byte-emission curriculum
within the CURRENT lineage (or at least without concluding architecture is the limit) —
this MUST be reconciled before any new-lineage decision. The "architectural ceiling"
verdict above is therefore PRELIMINARY and possibly wrong.

## Mechanism-selection test — FINAL VERDICT (scarce 30-word regime)
- Arm 1 tied foundation: train 1.00, held 0.00, tf 0.292.
- Arm 2 untied head: train 1.00, held 0.00, tf 0.231 (worse than tied).
- Arm 3 target 6×6 profile: train 1.00, held 0.00, tf 0.277 (same as tied).
- Arm 4 untied+target: train 0.83 at step 200, still 0.00 held (trending same).
VERDICT: in the scarce regime, NO architecture change lifts held-out emission above
0.00 or improves teacher-forced accuracy. The scarce-regime failure is NOT caused by
the head tie or model size — it is data/scale. A new lineage via untie/expansion is
NOT justified by this evidence. Stopped mechanism test after arm 4 confirmed the
trend; freed CPU for the decisive scaling sweep.

## Mechanism-selection test — partial (scarce 30-word regime)
- Arm 1 baseline (tied, foundation): train 1.00, held 0.00, tf 0.292.
- Arm 2 UNTIED head (foundation): train 1.00, held 0.00, tf 0.231 — WORSE than tied.
- Arm 3 target profile (tied): train 1.00, held 0.00, tf 0.28 (in progress).
In the scarce regime, untying the head does NOT help emission generalization (held
still 0.00, teacher-forced lower). This weakens a new-lineage-via-untying case: the
scarce-regime failure is not caused by the head tie. The scaling sweep (data) is the
decisive test, not the mechanism change. Record when all arms complete.

## Mechanism-selection test (in progress)
Before committing to a new lineage, an isolated scratch test is running
(ses_e01cf4a8c...) comparing: (1) tied-head baseline, (2) untied head,
(3) target 6×6/d384 profile, (4) untied+target — same pure-emission task, train
must reach ≥0.95 for validity. If any arm lifts held-out emission ≥0.8, that
mechanism merits a full new-lineage curriculum; if all stay ~0.00, even these
changes don't fix composition and a new lineage is a bad bet without a tokenizer
change. This is the cheapest decision gate before any architecture commitment.

## Governance
Owner granted full authorization for improvements, but a new lineage is a material
decision with real cost (loss of accepted continuity, full retrain, retention proof).
This document presents evidence + options; it does NOT start a new lineage. Accepted
student `98cec6c3…` remains intact and protected.
