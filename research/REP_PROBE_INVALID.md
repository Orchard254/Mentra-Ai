# Representation probe on c91a3c2d — INVALID, not a finding (2026-11-24)

Read-only probe intended to test whether composed relational info (category C, superfamily S) is
decodable from final hidden states on held nonce entities, with a 16-seed shuffle control.
Temp script `rep_probe.py`; no checkpoint/ledger change. Result: **INVALID — discard, do not cite.**

## Why invalid (evidence)
Probe passed a surface check: held accuracy was 1.0 for C and S on train forms. But the shuffle
control was ALSO at ceiling: S shuffle mean = 1.000 (max 1.000) at every layer; C shuffle ≈ 0.72
(null should be ~1/11 = 0.09 for C, ~1/3 = 0.33 for S).
Reason: the target tokens are literally present in the prompt. The passage states
"A young B. B is a C. C is in the S group" and the question asks "Is A in the S group?" — so S
(and C) are surface-visible. A linear probe can read them from the prompt representation without
any learned relation; shuffling fit labels cannot remove that surface signal. This is the SAME
confound that caused the earlier layerwise "persistence confirmed" claim to be retracted
(`LOOKAHEAD_FOLLOWUP_PLAN.md`), and the coordination probe's own "not a clean oracle" caveat
(`COORDINATION_DISCRIMINATOR.md:122-128`).

## What this means (Rule 1)
A high held number with a passing-shuffle requirement FAILING is not evidence. I will not report
"representations are reusable" from this probe. No claim, no capability conclusion.

## Correct design for a future probe (NOT run)
Probe a target NOT present in the prompt: e.g. the answer YES/NO to a *withheld* transitive query
whose category is never stated, or a randomly relabelled target learned only from training rows
(like the original coordination probe's offset-2 next-byte, whose null is 1/26). Require per-class
held > all 16 shuffled replicates. Only then is a "composition reaches the readout" claim valid.
