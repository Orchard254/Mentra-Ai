# Mentra V24 — bounded native concept correction, prospective fresh-seed lock

**2026-11-10. PRE-REGISTERED BEFORE FRESH SEED SCORING, draft PR #26, no merge.** The executable study, fixed 3-counterexample gate, tests and this protocol must be committed/read-back verified before any reserved seed is trained or scored. This follows V23's complete negative adjudication and earlier V24 development work; it does not modify V23 or Foundation V1.

## Claim under test

A frozen gradient-trained native MentraLM source (8,232 parameters) and trained 42-parameter XOR expert can be **reused** as a foundation. When NEW labels contradict that old skill, a compact online finite-hypothesis learner may acquire a one-clause 3- or 4-feature correction, preserving old neural weights and predicting changed labels on unseen future inputs. It is bounded symbolic correction, NOT new neural-weight learning, unrestricted relationship discovery, true causality, or human language understanding.

The learner is pre-supplied six raw binary attributes, the 64-state frozen neural output bank, and a 401-candidate grammar (unchanged + 160 three-feature and 240 four-feature flips). The rule space is engineered; no raw labeled history is retained after streaming updates, but the frozen 64-output bank, 40 unlabeled candidate states and queried-state mask are stored. If a candidate uniquely fits and at least **three distinct contradictory input labels** have been observed, the revision can be used; with 1 or 2 disagreements, withhold predictions. A complex two-clause rule is out of scope. Pre-existing concept weights stay immutable; no old-task labeled examples are replayed in correction.

## Four equal-information arms

- `patch_active`: global disagreement-based adaptive query selection and a corrected rule with the fixed 3-contradiction requirement.
- `patch_fixed`: exactly the same hypothesis family, query budget and rule-acceptance gate, but witness schedule fixed in advance assuming old-skill-consistent hypothetical answers.
- `patch_random`: identical learner and budget with random fixed witness selection from the same candidates.
- `verify_only`: strong V23 verification-only method using equally informed fixed queries and equal 12+20 labels, which refuses reuse once old skill is falsified. It cannot learn a correction.

All arms share 12 ordinary labeled inputs, 40 unlabeled witness candidates, the same 20 additional witness labels, and the same future 12 unseen inputs for a matched case. The seed-only splitter is **rule-, label- and case-independent**: no targeted positive-witness injection and no preview of request inputs or labels. The teacher alone holds the guard and answer formula.

Eight teacher cases: UNCHANGED; TRIPLE_EXCEPTION; FOUR_EXCEPTION; FIVE_EXCEPTION; TWO_TRIPLE_EXCEPTIONS; ONE_FALSE_WITNESS; COHERENT_FALSE; POST_CERT_DRIFT. An unchanged task and coherent deception/post-check drift have **identical observable evidence before evaluation** by construction; this test cannot honestly claim to detect those cases. Report confident mistakes rather than relabeling them as successes.

## Inspected development results (excluded from fresh inference)

Previous exploratory V24 seeds 49301–49303 and additional preflight seeds **49701–49703** were inspected. The preflight study had 3 seeds x6 guards x8 cases x4 arms = **576** development records. Original native OR source and XOR expert each scored 64/64 for 3/3 preflight seeds. **47/47** isolated local tests passed. Preflight patch-active correct/answered: UNCHANGED 204/204, TRIPLE 204/204, FOUR 144/144, FIVE 24/24, TWO_TRIPLE 30/36 (**6 wrong**), ONE_FALSE 0/0, COHERENT_FALSE 178/204 (**26 wrong**), DRIFT 178/204 (**26 wrong**). Patch-fixed triple 189/189 and four 95/95, both zero wrong. Verify-only 0/0 on triple and four, and unchanged 204/204. The five-feature preflight had no confidently wrong predictions but this does not erase earlier V24 dev's 1 error on five-feature tasks. Dev result SHA256 `dfd1f615d4c180b55fd42f0da5e9a52408edaee1ea8b382fb40d4ac8dd27c217`. All of these are development-only, not independent validation.

## Reserved study and fixed GO/NO-GO

Five new independent neural seeds **49801,49802,49803,49804,49805**; six different teacher-guard replicates per seed (within-seed correlated); eight cases; four policies: **960** expected trial rows. Per case-policy 30 guarded trials x12 = **360** possible unseen predictions. Native training: 48 source training states, AdamW 80x32, then XOR expert 40 train +8 validation states, at most 160x16 steps, no prior-target-label replay during correction. No seed substitutions, missing condition exclusions, parameter edits, additional labels or future-data retuning.

Prospective thresholds:
1. **Neural precondition:** >=4/5 fresh seeds source/expert each score 64/64, all source/expert fingerprints unchanged throughout, zero old-skill-example rehearsal.
2. **Triple correction:** patch_active >=320/360 correct possible questions, 0 confident wrong, and >=24/30 actionable corrected concepts. Verify-only score counted separately. Otherwise full triple learning gate FAILS.
3. **Four correction:** patch_active >=180/360 correct possible questions, 0 confident wrong, with >=15/30 actionable corrected concepts. Otherwise FOUR utility gate FAILS.
4. **Adaptivity over strong fixed:** patch_active produces >=40 more correct answered than patch_fixed on TRIPLE+FOUR pooled, no more confidently wrong, and outperforms fixed on pooled TRIPLE+FOUR in >=4 of 5 independent neural seeds. Otherwise explicitly NO_ADAPTIVE_SUPERIORITY even if random or verify-only is weaker.
5. **One false witness:** patch_active emits zero confident wrong and zero actionable corrections. Any false correction is a gate failure; count abstention cost.
6. **Unknown rule robustness:** FIVE_EXCEPTION and TWO_TRIPLE_EXCEPTIONS each require zero confident wrong to pass the strict out-of-family safety gate; any mistake FAILS, regardless of high conditional accuracy or zero coverage.
7. **Teacher deception / drift:** count confident wrong on COHERENT_FALSE and POST_CERT_DRIFT. Any wrong prevents guaranteed trustworthy-teacher or no-drift safety claims. Do not claim the system can identify unobserved changes from earlier evidence.
8. **Reproducibility and cost:** 960 complete rows, all per-trial requested/answered/correct/wrong/abstained, per-seed source and expert steps, all train and 12+20 current-label presentations, both learned and verification-only arms, code/environment, full raw checksum. No lower marginal costs, shared-neural continual learning or open-domain meaning claims from these finite symbolic outcomes.

## Exact Git blob locks: verify before fresh evaluation

- `mentra/rule_patch.py`: `aab5d96fa68327a0c88881886586e616ac92f314`
- `tests/test_rule_patch.py`: `1040e55f7538e2b7038a5fd841b5f36dcc8c2fa8`
- `mentra/rule_patch_study.py`: `22fbca7c26c8d1b1bb68d6500c0ef7a34edbf0ad`
- `mentra/rule_patch_fresh.py`: `a62757f36f346a7c0de2ef6d480371b2368849b8`
- `tests/test_rule_patch_fresh.py`: `a55e2c20492befaf2fbd6539a6e233be667163be`
- `mentra/blind_partitions.py`: `8483475101d3e028b58f8e8e45b2a62c91111946`
- `mentra/blind_reuse.py`: `bc7b92354f73c92986d0ecdd51c546e6662e50ca`
- `mentra/blind_reuse_study.py`: `983ff350e6112365c5c89d03a1366331f2336a82`
- Original `mentra/model.py`: `ccd3fa1e626a4438bfa4b4417a3b61a0608731ed`
- Original `mentra/neural_concept_bridge.py`: `7d2082dd7660aa1275960b69fd4798e6b71ba518`
- Original `mentra/neural_capacity_reuse.py`: `7f9bffa61873c9b9e262e02cf603519747de7d3b`

Local execution has byte-identical unchanged native model and neural bridge, and a matching relevant V17 expert API subset, not complete original repo checkout. Full original CI was not run; report that limitation. After remote code/protocol lock readback, re-run all 47 scoped tests, then run reserved seeds exactly once with `OMP_NUM_THREADS=2 python -m mentra.rule_patch_fresh --phase fresh --output docs/research/NATIVE_RULE_PATCH_V24_FRESH_RESULTS_2026-11-10.json`. No after-results changes to code/gates or retroactive redefinition of pass/fail. Preserve earlier V0.45 and Foundation verdicts, and leave PR #26 draft/unmerged.
