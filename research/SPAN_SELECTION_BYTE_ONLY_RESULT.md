# Byte-only span selection — RESULT (2026-11-24): FAIL

Corrected retest of `SPAN_SELECTION_RESULT.md`: held words restricted to BYTE tokens (ids 4..259),
which were all trained as inputs. Frozen accepted base + content-addressed START pointer + position
read. Scratch only, `c91a3c2d…` untouched.

## Result: FAIL — 0/3 seeds
| Seed | held exact | start accuracy | control |
|---|---:|---:|---:|
| 4321 | 0.210 | 0.22 | 0.210 |
| 777 | 0.220 | 0.21 | 0.220 |
| 999 | 0.220 | 0.25 | 0.220 |

## What this falsifies
The hypothesis in `SPAN_SELECTION_PLAN.md` — that byte tokens' trained embeddings would let a
content-addressed pointer select a word — is FALSE here. Even with all tokens trained, the START
pointer cannot locate the cued word (start ~0.22 ≈ chance over ~4 words). Control ≈ held → no
selection signal. This is distinct from the v3 untrained-embedding failure: the cause now is that
the frozen base's hidden states do not make the cue and passage positions alignable for a small
learned projection, i.e. the representation lacks a task-usable content address (consistent with
`CONCEPTUAL_MODEL.md`: availability vs successful use are different problems).

## Hypothesis for next (from CROSS_DOMAIN_SPAN_INSPIRATION.md, NOT run)
Use the base's raw TOKEN-ID EMBEDDINGS (not context hidden states) as keys/query — identical token
IDs have identical embedding vectors, so matching is structural (airplane wing geometry), and byte
embeddings are trained (stealth signature coheres). If start ≈ chance still, debug the readout
query design; do not blame the model (Rule 6).

## What stands
Marked-span copy via position-addressed readout remains verified (`READOUT_ADAPTER_RESULT.md`).
Unmarked-span selection is NOT achieved. Milestone ≠ goal. Accepted student `c91a3c2d…` protected.
