# Readout adapter integration check — RESULT (2026-11-24)

Pre-registered in `READOUT_ADAPTER_CHECK_PLAN.md`. A small position-addressed readout was trained on
FROZEN SEP summaries from the accepted student `c91a3c2d…` and stored as a separate adapter artifact.
No checkpoint, ledger, or `src/mentra` change; the accepted student remains the ledger student.

## Result: ALL gates pass
| Gate | Result |
|---|---|
| Base checkpoint file SHA & weights digest unchanged | PASS — `c91a3c2d…` SHA verified |
| Default inference (no COPY cue) identical to `sample()` | PASS — byte-identical on accepted-skill prompts |
| Novel-word copy via adapter, sealed held-token-ID exam | exact 1.000, per-token 1.000 |
| Constant-position control | 0.000 (< 0.20) |
| Termination | 1.000 |

Artifact: `output/readout-adapter/readout.pt`, SHA-256 `53ef7dd80e5599e195f2232a86bcdfddd8b7e676e2541e02a872dd610b74a04d`.
Schema `mentra-readout-v1`, parent weights `c91a3c2d…`, tokenizer SHA recorded, length 6.
Loads with `torch.load(..., weights_only=True)`; tensors `pos.weight`, `step.weight`, `wq.weight`,
`wk.weight`. Raw numeric result in `research/READOUT_ADAPTER_RESULT.json`.

## What this is
A **verified, reversible capability add-on**: with an opt-in COPY cue, the neural readout emits a
token-ID sequence containing IDs never trained as inputs — copied from the prompt by position.
Zero forgetting by construction (base frozen); no gate widened; no lineage change.

## What it is NOT (milestone ≠ goal)
- Not promoted into the ledger; `sample()` is unchanged; no general inference path was modified.
- It copies a marked 6-token span. It does NOT compose novel sentences, choose which span to copy
  from unstructured text, or reason — those are the next design questions.
- Not a claim that the accepted student itself can emit unseen answers; it is an adapter artifact.

## Honest conclusion on the long-horizon goal
The sub-goal "generalize to unfamiliar words in the answer position" now has a working MECHANISM in
a verified adapter, but the goal is not met: the capability is not wired into default inference, is
length-fixed, and is narrow. Per the objective, a milestone is not the goal. Next work: prove the
readout can select a span from an unmarked passage and handle variable lengths, with fixed gates —
not simply promote this adapter. Accepted student `c91a3c2d…` stays protected.
