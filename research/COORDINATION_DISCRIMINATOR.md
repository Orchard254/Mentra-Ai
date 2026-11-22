# Coordination vs sequential-prediction discriminator — pre-registered (2026-11-22)

Status: **pre-registered, not started**. Owner's directive: stop the composition-fix
cycle (10 failed variants of "improve the next prediction") and return to the coordination
research. This is a READ-ONLY test of the coordination hypothesis itself — no new mechanism,
no parameters, no training in the repo.

## The hypothesis (owner's)
Composition may not be primarily a sequential-prediction problem. It may be a COORDINATION
problem: learned components interact, constrain, and revise one another to form a coherent
whole, and coherence must be maintained as the output develops. This connects research
directions 2 (contextual coordination), 1 (distributed representations), 11 (splitting/
recombination) and 8 (availability).

## The cleanest discriminating question
We now possess a scratch foundation V2 that SUCCEEDS at the in-domain emission task
(byte_cap_decoding/model.pt, step 2925, greedy 0.74 / teacher-forced 0.96). Ask HOW it
succeeds:

- **Holistic/coordination view:** the answer-position hidden state encodes a multi-byte
  PLAN (bytes at positions ≥2 are decodable above chance before any are generated),
  distributed across heads/layers that jointly constrain the output.
- **Purely-sequential view:** the state encodes only the NEXT byte; success is just better
  local prediction, and no multi-byte plan exists.

This is a real fork: if the successful model has no holistic plan, the coordination
hypothesis (as framed) is not how success works, and we should not pursue it here.

## Read-only pre-test protocol
Model under study: scratch `byte_cap_decoding/model.pt` (successful emitter), frozen.
Tokenizer: runs/fresh-academy-v2/tokenizer.json. Task: `Word: {w}\n` -> byte answer.

1. **Multi-byte lookahead probe (primary).** For held-out words, capture the final
   prompt-position hidden state h (pre-head). Fit a linear probe from h to answer byte at
   offset k = 0,1,2,3,... on TRAIN nouns; score on HELD nouns. Train probes on a disjoint
   word set from the one used to fit the emission model where possible; report held
   top-1 accuracy per offset vs chance (1/256 for raw bytes). A well-above-chance offset
   k≥2 = a multi-byte plan exists in the state (supports coordination/holistic).
2. **Distribution across heads/layers.** Repeat the probe using per-head and per-layer
   outputs (captured via hooks). Is the plan concentrated in one head/layer or distributed
   across several? Distributed supports coordination; single-source suggests a dedicated
   lookahead feature, not general coordination.
3. **Plan-vs-generation coherence.** For each held word, compare the probed plan (predicted
   byte sequence) to what greedy actually emits. Does greedy follow the coherent plan, or
   drift from it? If a correct plan exists but greedy drifts, the bottleneck is plan
   READOUT/coordination at generation — exactly the owner's hypothesis.
4. **Falsification control.** Shuffle word->answer assignments and re-fit probes; accuracy
   must collapse to chance. (Guards against a probe artifact, per the lesson of prior
   invalidated probes.)

## Pre-registered outcomes
- **SUPPORTS coordination** if (a) held lookahead accuracy at offset ≥2 is materially
  above chance AND passes the shuffle control, AND (b) the plan is distributed across
  >1 head/layer OR greedy drifts from a correct plan. → Then design a curriculum that
  cultivates this coordination, still with fixed gates, accepted student protected.
- **REFUTES / needs reformulation** if lookahead at offset ≥2 is at chance (only next byte
  decodable) — success is purely local prediction, and the coordination framing is not
  the mechanism here. Record honestly; do not force it.

## Governance
Read-only: no repo/checkpoint/ledger/src changes. Owner granted full authorization for
improvements; engineering safety still applies. No reserved module, no expansion. Gates
fixed before running. Accepted student `98cec6c3…` protected throughout.

## Cross-mechanism synthesis — CONFIRMED PATTERN + one untried combination (2026-11-22)
Full synthesis (agent ses_dfe0f3a7affexPxRzbcSjtt2bO):
- **DEEPEST SHARED PATTERN (verified, not a breakthrough):** every failure is a NOVEL-
  OUTPUT-VOCABULARY test — the answer must itself be an unseen token string emitted by
  greedy argmax (agent/patient/transformations/construction/paragraph/novel-purpose-facts/
  answerable-abstention → 0.00). Every success draws the answer from a SMALL CLOSED TRAINED
  SET (verify yes/no 95-98%, abstention fixed phrase 0.85, word classes 0.975/1.00-nonce,
  greetings 1.00, novel-subject facts 1.00). The student is OUTPUT-vocabulary-bound. At
  scale the same shape: TF 0.95-0.98 vs greedy 0.71-0.86 — correct info present, a prior
  wins the autoregressive decision. This UNIFIES the 10 failures; it is a reinterpretation,
  not a new achievement.
- **Overlooked positives (skeptically checked):** byte-decomp 0.86 is NOT composition
  (trained syllables; net novel ~0.70; natural 0/8); frequency-crossing 0.33→0.02 is a
  genuine causal finding but skill stayed 63%; word-classes 1.00 nonce and scratch 0.86
  are genuine but already-counted. Two-stage decode→surface is NOT a win (constrained 0.467
  < 0.500, pointer 0/120).
- **ONE UNTRIED COMBINATION (the owner's "something shared/combined"):** the PROVEN recipe
  — error-selected minimal pairs + rehearsal + retention gating (what made verify/abstention/
  retention-repair pass) — was NEVER applied to byte emission. Staged drills were RANDOM
  strings (staged_byte_curriculum.py:64-77, build_drill_words line 73; grep confirmed
  probe_bad/select appears only in uncertainty_guided_lesson.py & rehearsal_selector.py).
  Experiment: derive byte drills from the accepted student's OWN substitution errors,
  minimal-pair the contested byte across frequency, from 98cec6c3, all guards ≥0.95,
  retention ≤+0.40. Falsifiable bar: a cheap scratch stage-1 must beat baseline 0.73 greedy
  first, then official natural_novel ≥0.95. NOT yet run; do not claim it works.
This is a RESEARCH DIRECTION motivated by evidence, not an achievement. Accepted 98cec6c3
protected.

## Cross-mechanism synthesis (owner question 2026-11-22, agent running)
Owner asked: what do all failed mechanisms share, or what COMBINATION could be an
achievement? Early reading surfaced a concrete gap:
- What WORKED: minimal pairs + error-selected lessons (verify c9d34705 95%, abstention
  508a4420 97.5%, retention repair 98cec6c3) — content chosen by the student's OWN errors.
- What FAILED: every byte-emission/novel-word arm used RANDOM or uniform data. The staged
  curriculum (34k drills) generated random strings (staged_byte_curriculum.py:73) — it
  NEVER used error-selected drills from the student's own emission failures.
- VOCAB_GENERALIZATION_MAP: generalization succeeds when the required OUTPUT is from a
  small closed trained set (word classes 1.00 nonce, fixed phrases, taught purposes) and
  fails when the output must itself be a novel token sequence (all 0.00).
Synthesis agent ses_dfe0f3a7affexPxRzbcSjtt2bO is doing a full read to confirm/refute the
deep pattern and propose the ONE combined experiment with a falsifiable bar. Await it.

## RESULT (2026-11-22): PRE-REGISTERED VERDICT = SUPPORTS coordination
Probe ran (agent ses_dfe140b31ffeGlMNTyMeVOIZVb, artifacts temp/coord_probe/results.json).
Validity: strict model load (step 2925, greedy 0.74/TF 0.961); prompt = byte_prompt ending
in newline (tok.encode('\n')=[14]); h_pre captured at newline position before answer byte 0
(prompt-only forward, no teacher forcing); 2000 fit / 400 test random a-z strings disjoint
from each other and from the 110k training pool. ALL validity checks passed.
- Multi-byte lookahead held top-1: offset0 1.000, offset1 0.353, **offset2 0.200**, offset3
  0.111 — all ≫ effective chance 1/26=0.0385 (offset2 = 5.2×). A multi-byte PLAN is
  decodable from the pre-generation state.
- Shuffle control: offset2 real 0.200 → shuffled mean 0.039, max 0.055 across 16 seeds,
  = effective 1/26 null. Real > all shuffled at every offset → control passes, not an artifact.
- Distribution: offset-2 plan present in 22/25 sources (layers 0-3, many heads); top
  layer2_head0 0.253, layer2_attn_output 0.215, h_pre 0.200. Distributed, not single-source.
- Plan-vs-generation: greedy fully correct 0.830. Position-level: greedy correct 0.940 vs
  plan 0.360; 36/2344 positions (1.54%) where plan holds correct byte but greedy drifts.
Both pre-registered conditions met → SUPPORTS. Addendum: the 'plan' is partial/noisy
(offset2 0.20, full sequence almost never correct 0.0025) — it is a distributed, partially
available multi-byte signal, and greedy already exceeds the linear probe on full sequences.
So the honest reading: a multi-byte plan EXISTS in the state and is distributed, and there
are concrete plan-correct/greedy-drift positions — consistent with coordination/availability
as a real factor, but the probe is not a clean oracle. This is a RESEARCH FINDING, not a
capability improvement. No checkpoint/model changed; accepted 98cec6c3 protected.

## Status
Pre-registered before any probe so outcomes cannot be reinterpreted after the fact.
