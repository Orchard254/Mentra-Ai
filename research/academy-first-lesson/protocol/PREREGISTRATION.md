# ARTICLES-001 — first bounded Academy experiment (preregistered)

2026-11-15. Publish this contract before canonical baseline scoring or updates.
Read plan.json and examination.jsonl for exact digests, source IDs and criteria.

Skill: return the appropriate ordinary English indefinite article, a or an, for a
short printed noun phrase. Teach only the two approved TRAIN documents on articles
from PR #160: pilot S1-06 and Batch 01 TR-007. They include worked questions and
natural text; no extracted answer index, generated grammar engine or exam text is
used as training. The 32 new examination prompts are original, balanced 16/16;
full prompts must be absent from all prior/candidate TRAIN text and tokenizer
pieces. Familiar lexical items may recur; this is recombination within an exposed
task type, not a test of novel languages, spoken phonics or advanced reasoning.

Accepted parent: V2/sentences-001, file SHA
`deaa56a12deb93b4e2944a97d5174e74963ecdd9aa1751f76c09db978dbb4101`,
weights `91d6e51c0d87726d3911235cf1f4694ab328301ba52c31cdc9adf52875d30835`.
Frozen tokenizer SHA
`317a8cc7ad74f1d56e5ff6a6458e31f920da871eeed65f183f5720347bf622d8`.
Architecture/AdamW/seed 42 remain locked by #143. Restore a verified copy of the
existing acceptance ledger; never overwrite the backup or accepted weights.

Budget per arm: 128 optimizer steps × 128 non-PAD labels = 16,384 presentations;
2,457 rehearsal and 13,927 focus/control labels (floor rounding of 15%). Context
128 within unchanged target context 1024. Peak LR 3e-4, 2% warmup/cosine to 10%,
AdamW (.9,.95), eps 1e-8, WD .1, global clip 1. Hardware probe precedes training;
300-second training runtime limit per arm, no spending or paid compute. Save all
candidates as immutable files. No best-checkpoint selection using examination
scores, no retries or adaptive exam-driven lesson selection in this experiment.

Controls: the unmodified accepted parent (no-update); constant-label baseline
(maximum 50% on a balanced set); equal-budget unrelated verbs/adjectives teaching
(pilot S1-02/S1-03), with identical parent, optimizer, rehearsal, steps/tokens and
sampling seed. Control weights are experimental only and cannot advance the
accepted pointer. Neither arm starts from random weights.

Primary measurement: first emitted answer word equals the authored a/an answer,
after whitespace/case and boundary punctuation normalization. Preserve the entire
unedited output, token IDs and full-response exactness as distinct measures. A
correct article followed by nonsensical prose is not a grammatical sentence.
Secondary: forced-choice model likelihood of space + a/an + newline, no EOS, with
prompt and completion separately encoded. This secondary ranking is not used to
rewrite model responses and cannot alone establish success. Parent/control/candidate
are scored on the same frozen 32 probes, once each after the single bounded run.

Success requires candidate first-answer accuracy ≥75%, improvement over parent
≥25 percentage points, margin over unrelated control ≥12.5 points, and forced
choice accuracy ≥75%. Also require real native weight change, completed budget,
strict improvement in train AND public stage-development next-token loss and
no old-stage development loss increase >0.25 nats (the existing accepted policy).
Missing/nonfinite/mismatched metrics fail closed. Previous accepted abilities are
loss-based development, not certified grammar skills; explicitly limit retention
claims to those recorded diagnostics. Record unedited 8-token before/after
continuations for the fixed legacy prompts `The`, `A small bird`, `In the morning`;
these are observational retention samples, not an invented prior grammar exam.

This public, precommitted diagnostic is genuinely absent from training but is not
an independently sealed examination. One seed and 32 questions cannot prove broad
understanding. Do not use its errors for corrective teaching: correction software
may use only verified TRAIN-practice mistakes under a separately named plan.
Failure preserves the old accepted pointer, all reports/candidates and controls.
The owner explicitly accepts scientifically valid failure over unsupported claims.
