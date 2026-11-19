# Mentra — result sheet (plain language)

What was verified, lesson by lesson. Each lesson was trained, then tested on
examples it had never seen. A lesson was kept only if it passed its unseen test.

## Final accepted student

`mentra-final.pt` — lesson `V2/KICD/surface-form/cue-free`, weights `b9205039…`.
File SHA-256: `e3c3ea02ca860bc8ab0ed53a98c52cb858b4fb06e2faa3bc9c7d440ba16802d5`.
Stable weight digest: `0f5eebd73ae56943241fa51d374e684b6839a2b98f789588c2f2eb2f8c3686a8`.

| Check | Unseen test on the final model | Result |
|---|---:|---|
| Answer **without** the `Student:` cue (four formats, new words) | 98.5% | PASS |
| G1 — simple sentence (cued) | 100% | PASS |
| G2 — short paragraph (cued) | 100% | PASS |
| G3 — short composition (cued) | 97.4% | PASS |
| G4 — short SMS (cued) | 100% | PASS |

The model now answers from a plain request plus a newline. The runner's
`prompt_suffix` is just `"\n"` — the `Student:` cue is no longer needed.

Earlier this year the accepted model could only answer with the cue, and a
re-exam showed it had forgotten three of the four writing formats (0% / 0% /
0% / 100%). Consolidation restored all four; this lesson removed the cue.

## Honest boundaries

- These are **fixed-format answers** (a specific pattern with new words filled in). Mentra generalizes to words it never saw — real learning — but does not write freely.
- It answers cleanly only in the formats it was taught, and only when the prompt ends with a newline. A completely bare prompt with no trailing newline can produce an empty answer.
- Broader surface-form independence (arbitrary rewordings and argument shapes) was attempted twice and **failed**; both candidates were rejected by the ledger and are kept as evidence. The student still binds some phrasings to specific answers.
- **Retention cost:** this lesson raised early-letter development loss by 0.16, inside the +0.25 policy. The earlier consolidation used an owner-authorized +0.60 tolerance for consolidation lessons only; normal lessons still use +0.25.
- No larger model was used. No broad internet text was used. Training was local, one verified lesson at a time.

## What was tried and failed (kept as honest record)

- First/last-character identification: rejected (could not generalize).
- Two broad surface-form lessons: rejected (wording generalization stalled at ~65–68%; one also broke retention).
- Free-form generation from a bare prompt: messy — but a trailing newline is now enough, with no `Student:` cue.
