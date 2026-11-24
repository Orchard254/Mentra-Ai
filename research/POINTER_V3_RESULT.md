# Pointer v3 RESULT — content-key distribution shift (2026-11-24)

Design `POINTER_V3_DESIGN.md`: token-disjoint split, fresh strings, one-pass pointer. Fixed bar
train+held ≥0.95 all 3 seeds, control <0.20. Scratch only.

## Result: FAIL — 0/3 pass, but with a precise reason
| Seed | train | held | control |
|---|---:|---:|---:|
| 4321 | 1.000 | 0.005 | 0.00 |
| 777 | 1.000 | 0.000 | 0.00 |
| 999 | 1.000 | 0.000 | 0.00 |

Train 1.0 with loss ~0 on all seeds; held ~0 from step 500 onward. Samples show wrong source
positions chosen (repeat/reshuffle), never a failure to emit a held ID.

## Debugged cause (evidence, not blame)
`pointer_v3.py`: `keys = self.wk(avg[:, 2:2+LEN, :])` — keys are computed from CONTENT hidden states
at the source positions. Those hidden states include the embeddings of the source tokens.
- Held tokens 256..359 NEVER appeared in training strings → their embedding rows stayed at random
  initialization (never updated by any loss).
- The pointer learned query→key matching against keys built from TRAINED embeddings. At test time
  keys are built from UNTRAINED embeddings → distribution shift → wrong positions selected.
- This is a design fault (addressing by content when content is unseen), not a machine limitation.
  Rule 6: a reason exists and was found.

## Consequence for the design (Rule 3 + 5)
Do NOT tune this design. Choose the best one: **address by position, not content**.
- Chemistry: a catalyst works by structure, not by the identity of the molecule — the readout must
  be identity-independent.
- Biology: tRNA recognizes a codon by structure, not by having memorized that codon's identity.
- Math: learn an operator `read(i)` equivariant to token identity — position is the coordinate.

v4 design: KEY = learned POSITION embedding of source positions 2..7 (not content hidden states);
QUERY = learned step coordinate. This makes the read independent of token embeddings entirely, so
untrained/hidden-token IDs cannot cause a shift. Pre-register bar unchanged. Keep `c91a3c2d…`.
