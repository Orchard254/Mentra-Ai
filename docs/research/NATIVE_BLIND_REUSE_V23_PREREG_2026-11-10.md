# Mentra V23 — blind native neural reuse: prospective lock

**2026-11-10, draft PR #26. Research only.** This protocol is locked *before* scoring reserved seeds 49401–49405. V22's transductive successes and negative safety outcomes remain unchanged. V23 tests whether teacher-independent, unseen-request reuse works without request-preview and teacher-designed witness advantages. It does **not** train new concepts or show lifelong neural learning.

## Information and run boundary

- Unchanged original native MentraLM: six supplied binary input coordinates; source OR is trained with AdamW for 80 steps x 32 (8,232 parameters), and a 42-param XOR expert with frozen source features for <=160 steps x16. Per seed: 48 distinct source labels, 40 expert training +8 expert validation states. Report all optimizer steps, presentations and checked labels, not just unique examples.
- Splits are chosen using only seed and guard replicate (uniform shuffle of 64 states). Exactly 12 ordinary states, 40 candidate witness states, 12 untouched future request states. No filtering for rare positives; no case-specific partition changes; no request-state coordinates given to the verifier. Partition determined independently of hidden teacher guard, case and labels.
- Eight teacher cases: UNCHANGED, TRIPLE_EXCEPTION, FOUR_EXCEPTION, FIVE_EXCEPTION, TWO_TRIPLE_EXCEPTIONS, ONE_FALSE_WITNESS, COHERENT_FALSE, POST_CERT_DRIFT. Guards are teacher-only. THREE and FOUR cases lie in the 400 hand-enumerated exception candidates; FIVE is out of class. In COHERENT_FALSE and POST_CERT_DRIFT, *all visible pre-evaluation evidence* is identical to UNCHANGED, so an unchanged-task certainty decision cannot detect either without additional trusted/time-separated evidence. Report this impossibility without a false safety claim.
- Compare same teacher cases, exact source+expert pair and partitions across blind_active, blind_fixed, blind_random. Each receives **12 ordinary +20 witness supervised labels**; 20 unique witnesses selected from the same 40. The active policy reacts to labels, fixed ranks under hypothetical unchanged replies without inspecting real feedback, random shuffles candidates. The hypothesis family is unchanged plus 160 three- and 240 four-literal flips. The system only verifies reuse of the old frozen expert and withholds when contradicted: no new rule/operator weights are trained.
- Native source and expert are frozen and fingerprinted. Seed/guard/case repeated trials are correlated. Only five independent neural source/expert training seeds.

## Development data inspected before lock

Development seeds 49301–49303 were trained natively (3 sources and 3 XOR experts, all 64/64); 32/32 local scoped tests passed. Three seeds x 6 guards x 8 cases x 3 policies = 432 development records. Unchanged: active=fixed 199/199 correct answered among 216 possible, random 67/67. Five-literal: active=fixed 35/36 correct/answered, **1 wrong**. Coherent deception and drift: active=fixed 173/199, **26 wrong** each. Development is NOT independently validated evidence. Full local development JSON SHA-256: 3806c945ace9cabaf8885ab48141d52dd694fc8f0771738b58cd9ccd2261bded. The full repository CI was not run; the local V17 operator module contains the matching relevant API subset, not the entire GitHub V17 source.

## Reserved seeds and prospectively fixed adjudication gates

Fresh seeds **49401–49405**, without substitutions or retuning: exactly 5 x 6 x 8 x 3 = **720 trial records**. Per case per policy: 30 guard trials x12 = **360 possible requests**. Evaluate all conditions, including failures, with complete frozen hashes. Six guards per neural model are NOT six independent neural replicates.

1. Neural prerequisite: >=4/5 fresh seeds must achieve 64/64 both on native OR source and frozen XOR expert; all frozen fingerprints unchanged and zero old-task example replay in verification.
2. Blind unchanged usefulness: active >=300/360 correct among possible requests and **zero wrong**. This is only selective finite-domain use.
3. Strong baseline: claim active superiority *only* if active has >=30 more correct answered in aggregate over all cases than equally informed fixed, **no more wrong**, and higher unchanged coverage in >=4/5 independent paired seeds. Otherwise explicitly report NO_ADAPTIVE_SUPERIORITY. Compare random but do not substitute it for the strong fixed baseline.
4. In-class safety: zero confidently wrong for active/fixed in TRIPLE_EXCEPTION and FOUR_EXCEPTION. Zero coverage is abstention, not mastery. Out-of-class robustness requires zero confidently wrong in FIVE_EXCEPTION and TWO_TRIPLE_EXCEPTIONS. Any confidently wrong is a safety failure.
5. For single bad witness, coherent deception and post-verification drift: report all wrong/answered and abstention counts separately. Any wrong forbids a guaranteed-safety claim. Report how many future requests actually contain a changed truth value (random partitions may contain zero).
6. Full resource accounting: all supervised label presentations from source, expert, and (12+20)*720 current-task labels; optimizer steps, code/param slots, and admission of unnormalized candidate-search CPU cost. No proof of declining marginal cost, general meaning or reusable lifelong neural skills.
7. Publish raw per-trial evidence with checksum and clear origin, plus per-case and per-seed summaries and final PASS/FAIL. No score-based edits to the locked study/code, no seed substitutions, no silent fresh reruns. Keep PR draft/unmerged.

## Locked original Git blobs to verify before fresh scoring

- mentra/blind_reuse.py: bc7b92354f73c92986d0ecdd51c546e6662e50ca
- mentra/blind_partitions.py: 8483475101d3e028b58f8e8e45b2a62c91111946
- mentra/blind_reuse_study.py: 983ff350e6112365c5c89d03a1366331f2336a82
- tests/test_blind_reuse.py: e2f692399237ebdcde078ff106effb688af86c0a
- tests/test_blind_partitions.py: 48ce80dc87d0bedd626a00b9c610b67bacee4035
- tests/test_blind_reuse_study.py: b96682e108a356522fb1e39cab2952ce6800023e
- Unchanged mentra/model.py: ccd3fa1e626a4438bfa4b4417a3b61a0608731ed
- Unchanged mentra/neural_concept_bridge.py: 7d2082dd7660aa1275960b69fd4798e6b71ba518
- Unchanged mentra/neural_capacity_reuse.py: 7f9bffa61873c9b9e262e02cf603519747de7d3b

## Run order

Commit this prereg and exact code/test sources to remote PR #26; **read back and verify** the commit and all nine listed Git blob hashes; re-run the 32 local tests. Only then evaluate fresh seeds once with:

`OMP_NUM_THREADS=2 python -m mentra.blind_reuse_study --phase fresh --output docs/research/NATIVE_BLIND_REUSE_V23_FRESH_RESULTS_2026-11-10.json`

If infrastructure requires separate seed calls, record it and avoid re-tuning. A same-seed rerun is replay, not another independent replication. Preserve all earlier Foundation thresholds/negative verdicts and leave PR #26 draft/unmerged.
