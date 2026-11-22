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

## Status
Pre-registered before any probe so outcomes cannot be reinterpreted after the fact.
