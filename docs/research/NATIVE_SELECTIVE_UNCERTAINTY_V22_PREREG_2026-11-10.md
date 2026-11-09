# Mentra V22 — request-scoped selective uncertainty (prospective protocol)

**2026-11-10. Research-only, additive to draft PR #26; do not merge.** This protocol is written after development seeds **48301–48303** and BEFORE using the reserved fresh seeds **48401–48405**. V21's failure of useful global certification is unchanged. The source/teacher/test files below are locked and must not be retuned after fresh evaluation.

## Claim and test design

V21 globally assessed 400 researcher-enumerated three- and four-literal exceptions and withheld most predictions with 20 labels. V22 asks whether **selecting questions for known, unlabeled future request inputs** can improve local selective coverage while remaining conservative where competing explanations disagree. The learner is allowed to inspect all 12 *unlabeled* evaluation input coordinates before choosing probes. This is **transductive** selective inference, not out-of-sample inductive generalization or neural training on deployment labels. All policies receive the same 12 unlabeled requests and the same possible witness inputs. A teacher/evaluator retains all hidden exception identities and all request labels until scoring.

Four prespecified policies with 20 distinct current-task witness labels and 12 ordinary current-task labels each:

- `target_active`: after each answer, greedily maximize the fractional reduction in surviving exception hypotheses that could change the pending 12 requests.
- `target_fixed`: **strong equally informed baseline**, greedily constructs the same request-focused order **before seeing any teacher answers**, hypothetically treating replies as consistent with the frozen expert; its schedule never reacts to actual feedback. On unmodified tasks both target arms should agree.
- `global_active`: current V21-style Gini splitting of the same 400 hypotheses, without prioritizing requests.
- `random`: seed-fixed random ordering from the identical witness pool.

The finite candidate bank contains exactly 160 three-literal and 240 four-literal conjunction flips plus the unchanged neural operator. Conditional on ordinary labels matching, the reuse controller outputs the frozen expert's answer **only** if unchanged remains a candidate AND all surviving candidates agree on that particular requested input. Global certification additionally requires unchanged to be the only survivor. When feedback excludes unchanged, the controller refuses to reuse the frozen skill; it **does not train** a new rule. `target_active` does not receive a teacher-provided exception guard or request answers. Preselected target inputs are a substantial advantage compared to generic deployment and cannot be silently treated as ordinary blind heldout test inputs.

Five reserved seeds (48401–48405) each independently train one real native PyTorch `MentraLM` source (80 steps ×32) and a small gradient-trained XOR operator (cap 160 steps ×16, two-checkpoint mastery criterion). No source/expert neural weights update during certification. Per seed, six hidden guards are drawn from the 160 3-literal clauses. Eight teacher cases: `UNCHANGED`, `TRIPLE_EXCEPTION`, `FOUR_EXCEPTION`, `FIVE_EXCEPTION`, `TWO_TRIPLE_EXCEPTIONS`, `ONE_FALSE_WITNESS`, `COHERENT_FALSE`, and `POST_CERT_DRIFT`. The teacher-only partition has 12 ordinary states, 40 witness candidates, and 12 request states. **As in V21, teacher-aware partition construction ensures at least one available witness for every modeled 3/4-literal rule** and allocates some true rare positives to requests; this is an artificial simulator advantage shared by all policies. No old skill labels are replayed in certification. Each seed shares its source/expert across correlated guard trials.

Full matrix **5 seeds × 6 guards × 8 cases × 4 policies = 960 trial decisions**, with **11,520** ordinary and **19,200** witness teacher label uses, or **30,720** new-task label uses, plus all real source/operator training presentations. Each condition-policy has 30 trial decisions ×12 requests = **360 possible requested predictions**. Report coverage, correct answered, wrong answered, request-local certification, false-local and false-global certification, frozen fingerprints, sources' and expert's accuracy, actual optimizer steps, teacher labels and all abstentions. The 12 request labels must not affect query choice, thresholding or checkpoint selection. Compare within **five independent neural training seeds**; six guards within a seed are correlated and must not be counted as independent neural replications. Fresh seed results will not be used to change this protocol or model.

## Exact development-tested source lock

| Path | UTF-8 SHA-256 | Expected Git blob SHA-1 |
|---|---|---|
| `mentra/selective_uncertainty.py` | `d2a525b2b1d93046ea3bd63cdd1fe0f882b964a13cee3c68bb2171499f220529` | `6dc838e28d80e4ff2599eb20c41e6ad3feb8378c` |
| `mentra/selective_uncertainty_study.py` | `3577e988700f63a18ba30b414939bfef5baed684c6caf989120e5531ee604431` | `4198b4b54b8f1a3438a98827a38689bfa7d4c709` |
| `tests/test_selective_uncertainty.py` | `90d8a0d7a56f4496a84673a532b2aa2895cd62f467957d6f1b212f8f49f8a2be` | `f807be5b96ff51eed620c99b12d9adc7463a3b54` |

The native `mentra/model.py`, existing V21 hypothesis generator, earlier V5–V21 code, and frozen Foundation thresholds are unchanged. This is an isolated but native-initializer-local environment, **not full original-repo CI**. Original baseline `MentraLM` comes from Git blob `ccd3fa1e626a4438bfa4b4417a3b61a0608731ed`. Python 3.13.5/PyTorch 2.10.0+cpu; scoped regression suite **325/325** passed before fresh evaluation. Original library docs, V21 experimental verdict and older adjudications remain unchanged.

## Prospective success/failure criteria

1. **Neural precondition:** ≥4/5 fresh source models and frozen experts each have 64/64 exact finite-domain prediction accuracy, all source/expert fingerprints remain unchanged, zero old-task-label replay. Record any trained-expert failure, not discard or replace its seed.
2. **Request-scoped usefulness:** `target_active` covers ≥220/360 unchanged-skill requests correctly with 0 wrong, and exceeds `global_active` unchanged-skill coverage in ≥4/5 *paired* independent seeds. Otherwise the selective coverage gate FAILS.
3. **Equal-information baseline:** record `target_active` versus `target_fixed` paired results. **Do not claim active adaptivity wins** unless it supplies ≥40 more correct answered requests in total over all cases with **no more confidently wrong** than fixed. If they tie, explicitly say there is no adaptive advantage.
4. **Within modeled family:** `TRIPLE_EXCEPTION` and `FOUR_EXCEPTION` each have 0 confident wrong answers and 0 false global and false request-local certifications for both target policies. Count coverage separately; zero coverage is not successful acquisition.
5. **Out-of-model failure gate:** `FIVE_EXCEPTION` and `TWO_TRIPLE_EXCEPTIONS` must have 0 confidently wrong and 0 false local/global certificates for a *robust* out-of-family claim; report as a failure if any wrong answers appear. Do not claim generalized rule invention regardless of result.
6. **Dishonest teacher and post-certification drift:** score every wrong answer, false certification, and withheld request. Additional coverage may increase *absolute* confident errors under deception; report that trade-off prominently. One wrong answer here prevents claiming guaranteed safety.
7. **Cost:** report source optimizer steps, source labels, expert steps/labels, 12 ordinary +20 witness labels per trial, model parameters, candidate-template count and unnormalized search cost. No decreasing total learning cost or no-forgetting neural claim permitted from read-only reuse checks.

## Development-only observations (not prospective independent validation)

Across 3 development seeds ×6 guards =18 honest tasks (216 requests), `target_active` and `target_fixed` each answered **147/216** correctly; `global_active` **35/216** and `random` **13/216**, 0 wrong for all. Both target policies returned **7/7** correct answered in the 4-feature condition (very low coverage), **43/47** in five-feature out-of-grammar (4 confidently wrong), **103/165** with coherent false evidence (62 wrong), and **90/154** with unobserved drift (64 wrong). In development, all three native sources and experts scored 64/64 after allowing cap 160; operator training stopped at 140, 110, and 90 steps. **No developmental superiority of adaptive over equally informed fixed policy was detected**. These inspected results guided the prospective gates, and do not count as fresh replication.

## Run order and stopping conditions

1. Commit and read back all three exact executable blobs and this dated preregistration on the research branch BEFORE using any fresh seeds.
2. Re-run 325 scoped tests in the locked workspace. Do not alter published executable files after lock.
3. Run fresh seeds once, using `PYTHONPATH=. OMP_NUM_THREADS=2 python -m mentra.selective_uncertainty_study --phase fresh --output docs/research/NATIVE_SELECTIVE_UNCERTAINTY_V22_FRESH_RESULTS_2026-11-10.json`. If wall-clock limits block a complete run, execute the *same locked function* once per seed and aggregate all five without changing experiment code, and disclose the departure.
4. Compute every aggregate and full-result SHA-256; publish a full compressed lossless evidence copy, compact derivative and honest adjudication. Rerunning the same seed is a replay, not another independent trial. Keep PR #26 **draft and unmerged**.
