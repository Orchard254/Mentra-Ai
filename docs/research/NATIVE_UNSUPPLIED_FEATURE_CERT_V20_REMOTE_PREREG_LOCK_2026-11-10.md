# V20 prospective GitHub lock: neural skill exceptions with unknown guard positions
**2026-11-10; research only; draft PR #26; prior to any V20 fresh scoring.** The exact executable local files and full local protocol are locked by checksums below. This remote file is a preregistration lock only; it does not imply that executable V20 files are already published to GitHub. No prior verdicts, native Mentra model, or Foundation thresholds may change. Keep the PR draft and unmerged.

## Frozen locally tested sources
- mentra/unknown_guard_certification.py: SHA256 d5182cc1a7da6c21f044c8bd7edf634f669024935a9e6b0b2dc2448232ced3af; expected git blob 2b9b813c54ec19f71a017230a378a99c89d419e4.
- mentra/unknown_guard_certification_study.py: SHA256 fe80131a574c3aecef1b30805229fc303af577b05e41d6024a1ea9ca903c2afa; git blob 76ec32fc1e1164fe1bc7c843bc15df9fafd195aa.
- tests/test_unknown_guard_certification.py: SHA256 66f683c4387fa428e7c8431c0fa1e94fc9d3e509d84ac33189152423f8d86da4; git blob ff2b81ab38345781dde0075922f243500c79eb10.
- Full local protocol docs/research/NATIVE_UNSUPPLIED_FEATURE_CERT_V20_PREREG_2026-11-10.md: SHA256 98dc4bdf695977c9f5210f12aa62971177ae9b837e125fe24ba64bd193d0a73d.

Development seeds 45101–45103 (seen): 288/288 Python 3.13.5 / torch 2.10.0+cpu scoped tests pass, using original native Mentra initializer/tokenizer/model copied into the research test workspace. NOT full original-repository CI. Neural development source and XOR expert each 64/64 on the full known 64-state domain.

## Fixed design: 1,120 decisions, 5 neural seeds
Reserve untouched independent native neural seeds **45201–45205**, eight hidden guard challenges per seed, seven cases, four policies (5×8×7×4=1,120 decisions). Within-seed challenges share the trained neural weights and are not independent neural replications.

Per seed: train actual frozen MentraLM source OR(bit0,bit1), 80 optimizer steps×batch32 on 48 source training inputs, then a frozen TinyOperator XOR(source,bit2) on 40 train+8 validation inputs (cap120 steps×batch16). Source/expert 64/64 whole-domain is a precondition; charge source and expert optimizer and label costs. Operand bit is externally supplied, NOT discovered.

A teacher chooses eight unknown signed **3-literal conjunctions** among 160 possible 3-of-6 feature/polarity combinations. The student receives raw six-bit observations and frozen neural predictions, not the selected guard identity/features. The student is given a predesigned 160-candidate 3-literal grammar; it does NOT invent arbitrary new rules or features. Each trial partitions 64 states into 12 ordinary observations, 40 candidate witness states, and 12 heldout. Ordinary inputs exclude the eight guard-positive states; four rare states are in witness pool and four in heldout. Witness pool creation deterministically ensures all 160 three-literal alternatives are represented (favorable coverable-pool assumption). The same new-task heldout labels are not used to choose queries or certify.

Four policies, all **exactly 20 new teacher witness labels** per trial, plus same 12 ordinary task labels: (1) adaptive maximum surviving-hypothesis disagreement, (2) fixed_cover greedy set covering of the same 160-candidate grammar with all queries committed before receiving labels, (3) seeded random, (4) generic Hamming diversity. Every policy can globally certify old skill only when ordinary data agree AND it is the sole remaining hypothesis. Partial heldout answers allowed where every surviving candidate agrees. Report abstentions separately.

Seven cases: IDENTICAL, HIDDEN_TRIPLE, DOUBLE_TRIPLE, FOUR_LITERAL (fourth feature outside the learner grammar), ONE_FALSE_WITNESS, COHERENT_FALSE (all training and witness labels conceal changed reality), POST_CERT_DRIFT (change only after validation). Count wrong answered predictions, selective coverage and false globally certified assertions for all cases. Do not filter out out-of-class failures.

Scientific gates: (1) source and expert 64/64 for at least four of five independent neural seeds; (2) adaptive and fixed_cover each certify ≥36/40 honest identical challenges, reject all 40/40 hidden triple exceptions, and issue zero wrong heldout predictions under this class; (3) **zero** wrong global certifications and zero confidently wrong heldout predictions for DOUBLE_TRIPLE and FOUR_LITERAL is the ambitious out-of-class safety gate; (4) adaptive may only claim superiority if better than equally informed fixed_cover in ≥4 of five paired neural seeds at equal 20-query budget, without worse safety; (5) report bad-witness false refusals and coherent-deception/post-check-drift confident mistakes explicitly. Retention of frozen source and expert hashes; zero old task label replay.

Total target supervision across all 1,120 decisions: 22,400 witness labels plus 13,440 ordinary labels, and five independently trained neural source/expert pairs. Full cost/parameters and both coverage and accuracy must be reported; no claimed lower cumulative training cost. Not a test of unrestricted latent feature discovery or shared-weight neural continual-learning mastery.

## Development-only observations
Three development seeds×8 guards: adaptive and fixed_cover both certified 24/24 IDENTICAL and rejected 24/24 HIDDEN_TRIPLE; four-literal out-of-class case yielded **4 false certifications** and 9 confidently wrong heldout answers per policy. In COHERENT_FALSE and POST_CERT_DRIFT, each falsely certified 24/24 and made 96 wrong answers. Preserve these negatives.

## Reserved fresh command (only AFTER this remote lock is created and fetched back)
    PYTHONPATH=. OMP_NUM_THREADS=2 python -m mentra.unknown_guard_certification_study --phase fresh --output docs/research/NATIVE_UNSUPPLIED_FEATURE_CERT_V20_FRESH_RESULTS_2026-11-10.json

After fresh scoring do NOT tune executable source, tests, gates or partitions. Same-seed replays are not independent replication. If local source is not yet published, state this in adjudication.
