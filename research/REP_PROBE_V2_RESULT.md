# Surface-independent representation probe — RESULT (2026-11-24)

Fixes the invalid probe in `REP_PROBE_INVALID.md`. Read-only, accepted student `c91a3c2d…` untouched.

## Design validity
Passage states only `A is a young B. The B is a C.` — the superfamily S is NEVER written. Question
`Is A in the S group?` (yes) or a different group (no). Answer requires the unstated link C→S from
learned knowledge. Confirmed by check: `animal` not in `glot is a young hen. The hen is a bird.`
Fit ridge probes on 600 TRAIN-nonce prompts; score 300 HELD-nonce prompts; 16-seed label shuffle.

## Result: valid positive
| Layer | held | shuffle mean | shuffle max |
|---|---:|---:|---:|
| L0 | 1.000 | 0.476 | 0.710 |
| L1 | 1.000 | 0.486 | 0.640 |
| L2 | 1.000 | 0.476 | 0.657 |
| L3 | 1.000 | 0.493 | 0.627 |
| final | 1.000 | 0.492 | 0.610 |

Held = 1.0 at every layer; shuffle ≈ 0.5 = chance for binary. Control passes (real ≫ shuffled at
every layer). Unlike the discarded probe, the target is not surface-visible, so this is not a
lexical-copy artifact.

## What this establishes / does not
Establishes: the model's hidden states carry a decodable, derivable relation (C→superfamily) that
is not in the prompt — a reusable representation surviving to the readout point. This is the
"reusable representation" the objective asks for, measured with a valid control.
Does NOT establish: that the model *uses* this for free-form generation (probes are decodability,
not behavior); general reasoning; or understanding. Consistent with, but weaker than, the three-hop
behavioral result (1.0 sealed). This is a research finding, no checkpoint change.

## Next
This is one bounded positive. The open capabilities remain: unmarked-span location (controlled test
running), transfer (unmeasured), uncertainty-driven learning (one loop). Keep `c91a3c2d…` protected.
