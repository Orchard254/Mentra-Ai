# Weakness probe for uncertainty loop 2 — RESULT (2026-11-25)

Read-only probe of accepted `c91a3c2d…` on fresh held material to find a REAL weakness (the loop
plan forbids manufacturing a lesson). No training, no checkpoint change.

| Skill variant | accuracy |
|---|---:|
| three-hop held-template | 0.983 (yes-rec 0.967, no-rec 1.0) |
| abstention fresh pool | 0.988 |
| **two-hop broken-chain** | **0.856** ← material weakness |

## Finding
The accepted student has a genuine weakness at **two-hop broken-chain** cases (a false chain where
the second fact is about a different parent — answer should be `no`): 0.856, below the 0.95 gate.
This is the correct target for uncertainty loop 2: it is a real error the student makes, not one we
invented. The student's own wrong answers on a fresh held pool become the training selection signal.

## Honest note
Two-hop broken-chain was previously reported at 1.0 in `TWO_HOP_V1_RESULT.md` — that was on the
two-hop model's OWN exam; on `c91a3c2d…` with a fresh pool it is 0.856. Different exam/pool; no
contradiction, and it confirms the value of fresh held material for finding weaknesses.
